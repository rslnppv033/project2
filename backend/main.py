import csv
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .benchmark_engine import run_scientific_benchmark
from .cv_engine import DISEASE_KB, MODEL_SPECS, run_model_inference
from .database import (
    delete_scan,
    get_latest_benchmark,
    get_scans,
    init_db,
    insert_scan,
    save_benchmark_run,
    verify_scan,
)
from .economics_engine import calculate_dosage, calculate_moldova_roi
from .sample_generator import SAMPLES_DIR, ensure_samples

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="AgroEdge Offline Edge-AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    ensure_samples()
    if get_latest_benchmark() is None:
        res = run_scientific_benchmark(150)
        save_benchmark_run(res["n_trials"], res)


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(str(STATIC_DIR / "manifest.json"), media_type="application/manifest+json")


@app.get("/sw.js")
def serve_sw():
    return FileResponse(str(STATIC_DIR / "sw.js"), media_type="application/javascript")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "offline_capable": True,
        "cloud_egress_bytes": 0,
        "models": list(MODEL_SPECS.keys()),
    }


@app.get("/api/samples")
def list_samples():
    return {"samples": ensure_samples()}


@app.post("/api/analyze")
async def analyze_leaf(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    model_id: str = Form("mobilenetv3_int8_pruned"),
    crop_type: str = Form("apple_orchard"),
    area_ha: float = Form(1.0),
    lat: float = Form(47.1414),
    lng: float = Form(28.8622),
    plot_zone: str = Form("Zone A-1 (North)"),
):
    bgr_img = None
    if file is not None:
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif sample_id:
        sample_path = SAMPLES_DIR / f"{sample_id}.png"
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample image not found")
        bgr_img = cv2.imread(str(sample_path))

    if bgr_img is None:
        raise HTTPException(status_code=400, detail="Valid image file or sample_id required")

    inference = run_model_inference(bgr_img, model_id=model_id)
    dosage = calculate_dosage(
        disease_key=inference["disease_key"],
        severity_pct=inference["severity_pct"],
        area_ha=area_ha,
        crop_type=crop_type,
    )

    ts = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    scan_record = {
        "timestamp": ts,
        "crop_type": crop_type,
        "disease_key": inference["disease_key"],
        "disease_name": inference["disease_name"],
        "confidence": inference["confidence"],
        "severity_pct": inference["severity_pct"],
        "severity_grade": inference["severity_grade"],
        "model_id": inference["model_id"],
        "latency_ms": inference["latency_ms"],
        "lat": lat,
        "lng": lng,
        "plot_zone": plot_zone,
        "fungicide_name": dosage["fungicide_name"],
        "dosage_ml": dosage["dosage_ml"],
        "water_l": dosage["water_l"],
        "human_verified": 0,
        "verified_by": "",
        "agronomist_note": "",
    }
    scan_id = insert_scan(scan_record)
    scan_record["id"] = scan_id

    return {
        "scan": scan_record,
        "inference": inference,
        "dosage": dosage,
    }


@app.get("/api/scans")
def list_scans(disease: str = "all", limit: int = 100):
    return {"scans": get_scans(disease_filter=disease, limit=limit)}


class VerifyRequest(BaseModel):
    verified_by: str = "Agronomist (Stand Review)"
    note: str = "Verified via human-in-the-loop inspection."
    override_disease_key: Optional[str] = None


@app.post("/api/scans/{scan_id}/verify")
def verify_scan_endpoint(scan_id: int, req: VerifyRequest):
    override_name = None
    if req.override_disease_key and req.override_disease_key in DISEASE_KB:
        override_name = DISEASE_KB[req.override_disease_key]["name"]
    updated = verify_scan(
        scan_id=scan_id,
        verified_by=req.verified_by,
        note=req.note,
        override_disease_key=req.override_disease_key,
        override_disease_name=override_name,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Scan not found")
    return {"scan": updated}


@app.delete("/api/scans/{scan_id}")
def delete_scan_endpoint(scan_id: int):
    ok = delete_scan(scan_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Scan not found")
    return {"deleted": True}


@app.get("/api/benchmark/latest")
def latest_benchmark():
    data = get_latest_benchmark()
    if not data:
        data = run_scientific_benchmark(150)
        save_benchmark_run(data["n_trials"], data)
    return data


@app.post("/api/benchmark/run")
def trigger_benchmark(n_trials: int = 150):
    n_trials = max(60, min(300, n_trials))
    data = run_scientific_benchmark(n_trials)
    run_id = save_benchmark_run(data["n_trials"], data)
    data["run_id"] = run_id
    data["timestamp"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    return data


class EconomicsRequest(BaseModel):
    crop_type: str = "apple_orchard"
    area_ha: float = 10.0
    infection_zone_pct: float = 32.0
    sprays_per_season: int = 10
    currency: str = "EUR"


@app.post("/api/economics/calculate")
def economics_calculate(req: EconomicsRequest):
    return calculate_moldova_roi(
        crop_type=req.crop_type,
        area_ha=req.area_ha,
        infection_zone_pct=req.infection_zone_pct,
        sprays_per_season=req.sprays_per_season,
        currency=req.currency,
    )


@app.get("/api/export/spray-plan")
def export_spray_plan(format: str = "geojson"):
    scans = get_scans(limit=200)
    if format.lower() == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "ID", "Timestamp", "Crop", "Plot Zone", "Lat", "Lng",
            "Disease", "Severity %", "EPPO Grade", "Confidence %",
            "Fungicide", "Dosage (mL)", "Water (L)", "Human Verified"
        ])
        for s in scans:
            writer.writerow([
                s["id"], s["timestamp"], s["crop_type"], s["plot_zone"],
                s["lat"], s["lng"], s["disease_name"], s["severity_pct"],
                s["severity_grade"], s["confidence"], s["fungicide_name"],
                s["dosage_ml"], s["water_l"], bool(s["human_verified"])
            ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=agroedge_spray_plan.csv"},
        )

    features = []
    for s in scans:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [s["lng"], s["lat"]]},
            "properties": {
                "id": s["id"],
                "plot_zone": s["plot_zone"],
                "disease": s["disease_name"],
                "severity_pct": s["severity_pct"],
                "eppo_grade": s["severity_grade"],
                "fungicide": s["fungicide_name"],
                "dosage_ml": s["dosage_ml"],
                "human_verified": bool(s["human_verified"]),
            },
        })
    geojson = {"type": "FeatureCollection", "features": features}
    return JSONResponse(
        content=geojson,
        headers={"Content-Disposition": "attachment; filename=agroedge_spray_plan.geojson"},
    )
