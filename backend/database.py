import json
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta

DB_PATH = Path(__file__).resolve().parent.parent / "agroedge.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            crop_type TEXT NOT NULL,
            disease_key TEXT NOT NULL,
            disease_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            severity_pct REAL NOT NULL,
            severity_grade INTEGER NOT NULL,
            model_id TEXT NOT NULL,
            latency_ms REAL NOT NULL,
            lat REAL NOT NULL,
            lng REAL NOT NULL,
            plot_zone TEXT NOT NULL,
            fungicide_name TEXT NOT NULL,
            dosage_ml REAL NOT NULL,
            water_l REAL NOT NULL,
            human_verified INTEGER NOT NULL DEFAULT 0,
            verified_by TEXT DEFAULT '',
            agronomist_note TEXT DEFAULT ''
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            n_trials INTEGER NOT NULL,
            results_json TEXT NOT NULL
        )
        """
    )

    cur.execute("SELECT COUNT(*) FROM scans")
    count = cur.fetchone()[0]
    if count == 0:
        _seed_initial_scans(cur)

    conn.commit()
    conn.close()


def _seed_initial_scans(cur: sqlite3.Cursor) -> None:
    now = datetime.utcnow()
    # Realistic Moldovan orchard GPS coordinates (Cricova / Orhei region)
    seed_rows = [
        ("Apple Orchard", "apple_scab", "Apple Scab (Venturia inaequalis)", 96.4, 18.2, 3, "mobilenetv3_int8_pruned", 22.4, 47.1412, 28.8615, "Zone A-1 (North)", "Difenoconazole 250 EC", 145.0, 290.0, 1, "Dr. I. Popescu", "Confirmed early-stage scab cluster on lower canopy."),
        ("Apple Orchard", "healthy", "Healthy Leaf Tissue", 98.7, 0.4, 0, "mobilenetv3_int8_pruned", 19.8, 47.1415, 28.8621, "Zone A-1 (North)", "None Required (Skip Spray)", 0.0, 0.0, 1, "Dr. I. Popescu", "Clean foliage; excluded from spray pass."),
        ("Apple Orchard", "powdery_mildew", "Powdery Mildew (Podosphaera leucotricha)", 94.1, 14.6, 2, "mobilenetv3_int8_pruned", 24.1, 47.1419, 28.8628, "Zone A-2 (East)", "Sulfur 80 WG (Micro-Granule)", 420.0, 210.0, 1, "A. Rusu", "Targeted spot-spray scheduled."),
        ("Apple Orchard", "cedar_apple_rust", "Cedar Apple Rust (Gymnosporangium)", 95.3, 22.8, 3, "mobilenetv3_int8_pruned", 23.6, 47.1408, 28.8632, "Zone A-2 (East)", "Myclobutanil / Copper Oxychloride", 180.0, 260.0, 0, "", ""),
        ("Apple Orchard", "healthy", "Healthy Leaf Tissue", 99.1, 0.2, 0, "mobilenetv3_int8_pruned", 18.9, 47.1404, 28.8619, "Zone B-1 (South)", "None Required (Skip Spray)", 0.0, 0.0, 1, "Dr. I. Popescu", "Verified healthy."),
        ("Vineyard", "grape_black_rot", "Grape Black Rot (Guignardia bidwellii)", 95.8, 26.5, 4, "mobilenetv3_int8_pruned", 25.2, 47.1399, 28.8611, "Zone B-2 (Vineyard)", "Azoxystrobin + Mancozeb", 310.0, 310.0, 1, "A. Rusu", "High-priority perimeter treatment."),
        ("Vineyard", "healthy", "Healthy Leaf Tissue", 97.9, 0.6, 0, "mobilenetv3_int8_pruned", 20.1, 47.1396, 28.8624, "Zone B-2 (Vineyard)", "None Required (Skip Spray)", 0.0, 0.0, 0, "", ""),
        ("Apple Orchard", "apple_scab", "Apple Scab (Venturia inaequalis)", 93.2, 11.4, 2, "yolov8n_fp32", 68.4, 47.1421, 28.8608, "Zone C-1 (West)", "Difenoconazole 250 EC", 110.0, 220.0, 0, "", ""),
        ("Tomato Greenhouse", "tomato_early_blight", "Tomato Early Blight (Alternaria solani)", 96.1, 29.4, 4, "mobilenetv3_int8_pruned", 24.7, 47.1410, 28.8640, "Greenhouse Sector 1", "Chlorothalonil / Bacillus subtilis", 260.0, 200.0, 1, "Dr. I. Popescu", "Lower leaves pruned + bio-fungicide applied."),
        ("Apple Orchard", "healthy", "Healthy Leaf Tissue", 98.4, 0.3, 0, "mobilenetv3_int8_pruned", 19.3, 47.1425, 28.8617, "Zone C-1 (West)", "None Required (Skip Spray)", 0.0, 0.0, 0, "", ""),
        ("Apple Orchard", "powdery_mildew", "Powdery Mildew (Podosphaera leucotricha)", 91.8, 9.5, 2, "mobilenetv3_int8_pruned", 23.0, 47.1416, 28.8637, "Zone A-3 (Ridge)", "Sulfur 80 WG (Micro-Granule)", 350.0, 175.0, 0, "", ""),
        ("Vineyard", "healthy", "Healthy Leaf Tissue", 98.9, 0.1, 0, "mobilenetv3_int8_pruned", 20.5, 47.1401, 28.8631, "Zone B-3 (Slope)", "None Required (Skip Spray)", 0.0, 0.0, 1, "A. Rusu", "Clean canopy."),
    ]
    for idx, row in enumerate(seed_rows):
        ts = (now - timedelta(hours=(len(seed_rows) - idx) * 3)).isoformat(timespec="seconds") + "Z"
        cur.execute(
            """
            INSERT INTO scans (
                timestamp, crop_type, disease_key, disease_name, confidence,
                severity_pct, severity_grade, model_id, latency_ms, lat, lng,
                plot_zone, fungicide_name, dosage_ml, water_l,
                human_verified, verified_by, agronomist_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, *row),
        )


def insert_scan(data: dict) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO scans (
            timestamp, crop_type, disease_key, disease_name, confidence,
            severity_pct, severity_grade, model_id, latency_ms, lat, lng,
            plot_zone, fungicide_name, dosage_ml, water_l,
            human_verified, verified_by, agronomist_note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["timestamp"],
            data["crop_type"],
            data["disease_key"],
            data["disease_name"],
            data["confidence"],
            data["severity_pct"],
            data["severity_grade"],
            data["model_id"],
            data["latency_ms"],
            data["lat"],
            data["lng"],
            data["plot_zone"],
            data["fungicide_name"],
            data["dosage_ml"],
            data["water_l"],
            int(data.get("human_verified", 0)),
            data.get("verified_by", ""),
            data.get("agronomist_note", ""),
        ),
    )
    scan_id = cur.lastrowid
    conn.commit()
    conn.close()
    return scan_id


def get_scans(disease_filter: str = None, limit: int = 100) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    if disease_filter and disease_filter != "all":
        cur.execute(
            "SELECT * FROM scans WHERE disease_key = ? ORDER BY id DESC LIMIT ?",
            (disease_filter, limit),
        )
    else:
        cur.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def verify_scan(scan_id: int, verified_by: str, note: str, override_disease_key: str = None, override_disease_name: str = None) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    if override_disease_key and override_disease_name:
        cur.execute(
            """
            UPDATE scans
            SET human_verified = 1, verified_by = ?, agronomist_note = ?,
                disease_key = ?, disease_name = ?
            WHERE id = ?
            """,
            (verified_by, note, override_disease_key, override_disease_name, scan_id),
        )
    else:
        cur.execute(
            """
            UPDATE scans
            SET human_verified = 1, verified_by = ?, agronomist_note = ?
            WHERE id = ?
            """,
            (verified_by, note, scan_id),
        )
    conn.commit()
    cur.execute("SELECT * FROM scans WHERE id = ?", (scan_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def delete_scan(scan_id: int) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def save_benchmark_run(n_trials: int, results: dict) -> int:
    conn = get_connection()
    cur = conn.cursor()
    ts = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    cur.execute(
        "INSERT INTO benchmark_runs (timestamp, n_trials, results_json) VALUES (?, ?, ?)",
        (ts, n_trials, json.dumps(results)),
    )
    run_id = cur.lastrowid
    conn.commit()
    conn.close()
    return run_id


def get_latest_benchmark() -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    data = json.loads(row["results_json"])
    data["run_id"] = row["id"]
    data["timestamp"] = row["timestamp"]
    return data
