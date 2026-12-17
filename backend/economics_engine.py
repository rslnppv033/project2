from .cv_engine import DISEASE_KB

EUR_TO_MDL = 19.3

CROP_PROFILES = {
    "apple_orchard": {
        "name": "Apple Orchard (Moldova Avg)",
        "water_l_per_ha": 800.0,
        "chem_cost_eur_per_ha_spray": 46.0,
        "default_sprays_per_season": 10,
        "trees_per_ha": 1250,
    },
    "vineyard": {
        "name": "Vineyard / Table Grapes (Moldova Avg)",
        "water_l_per_ha": 600.0,
        "chem_cost_eur_per_ha_spray": 42.0,
        "default_sprays_per_season": 9,
        "trees_per_ha": 3300,
    },
    "stone_fruit": {
        "name": "Stone Fruit / Cherry & Plum",
        "water_l_per_ha": 750.0,
        "chem_cost_eur_per_ha_spray": 44.0,
        "default_sprays_per_season": 7,
        "trees_per_ha": 800,
    },
    "tomato_greenhouse": {
        "name": "Tomato Greenhouse (Protected)",
        "water_l_per_ha": 500.0,
        "chem_cost_eur_per_ha_spray": 55.0,
        "default_sprays_per_season": 12,
        "trees_per_ha": 25000,
    },
}


def calculate_dosage(
    disease_key: str,
    severity_pct: float,
    area_ha: float = 1.0,
    crop_type: str = "apple_orchard",
) -> dict:
    """
    Calculates exact precision spot-spray fungicide dosage (mL) and water volume (L)
    compared against traditional blanket spraying.
    """
    kb = DISEASE_KB.get(disease_key, DISEASE_KB["healthy"])
    profile = CROP_PROFILES.get(crop_type, CROP_PROFILES["apple_orchard"])

    if disease_key == "healthy" or kb["base_rate_ml_per_10l"] == 0.0:
        blanket_water = round(profile["water_l_per_ha"] * area_ha, 1)
        return {
            "fungicide_name": kb["fungicide"],
            "organic_option": kb["organic_option"],
            "dosage_ml": 0.0,
            "water_l": 0.0,
            "blanket_water_l": blanket_water,
            "chemical_saved_pct": 100.0,
            "phi_days": 0,
            "action": kb["action"],
        }

    # Severity-adaptive canopy factor:
    # Mild (<10%): 0.65x rate; Moderate (10-25%): 0.85x; Severe (>25%): 1.0x
    if severity_pct < 10.0:
        sev_factor = 0.65
    elif severity_pct < 25.0:
        sev_factor = 0.85
    else:
        sev_factor = 1.0

    # Assume targeted spot-spray covers infected zone (~32% of orchard on average)
    spot_zone_ratio = max(0.18, min(0.60, 0.22 + (severity_pct / 100.0) * 0.6))

    blanket_water_l = profile["water_l_per_ha"] * area_ha
    blanket_chem_ml = (blanket_water_l / 10.0) * kb["base_rate_ml_per_10l"]

    targeted_water_l = round(blanket_water_l * spot_zone_ratio, 1)
    targeted_chem_ml = round(blanket_chem_ml * spot_zone_ratio * sev_factor, 1)

    saved_pct = round((1.0 - (targeted_chem_ml / blanket_chem_ml)) * 100.0, 1) if blanket_chem_ml > 0 else 0.0

    return {
        "fungicide_name": kb["fungicide"],
        "organic_option": kb["organic_option"],
        "dosage_ml": targeted_chem_ml,
        "water_l": targeted_water_l,
        "blanket_water_l": round(blanket_water_l, 1),
        "blanket_chem_ml": round(blanket_chem_ml, 1),
        "chemical_saved_pct": saved_pct,
        "phi_days": kb["phi_days"],
        "action": kb["action"],
    }


def calculate_moldova_roi(
    crop_type: str = "apple_orchard",
    area_ha: float = 10.0,
    infection_zone_pct: float = 32.0,
    sprays_per_season: int = 10,
    currency: str = "EUR",
) -> dict:
    """
    30-Point MoldSEF Economic Benefit & ROI Calculator tailored to Moldovan agriculture.
    """
    profile = CROP_PROFILES.get(crop_type, CROP_PROFILES["apple_orchard"])
    mult = EUR_TO_MDL if currency.upper() == "MDL" else 1.0
    sym = "MDL" if currency.upper() == "MDL" else "EUR"

    # Baseline blanket spraying cost per year
    blanket_chem_eur = area_ha * profile["chem_cost_eur_per_ha_spray"] * sprays_per_season
    # Labor + tractor fuel per ha per spray (~14 EUR/ha)
    blanket_ops_eur = area_ha * 14.0 * sprays_per_season
    blanket_total_eur = blanket_chem_eur + blanket_ops_eur

    # AgroEdge targeted spot-spray: only spray infected_zone_pct + 8% buffer
    effective_spray_ratio = min(0.85, max(0.15, (infection_zone_pct + 8.0) / 100.0))
    agroedge_chem_eur = blanket_chem_eur * effective_spray_ratio
    # Ops reduced by 35% due to skipped healthy rows
    agroedge_ops_eur = blanket_ops_eur * (0.65 + 0.35 * effective_spray_ratio)
    agroedge_total_eur = agroedge_chem_eur + agroedge_ops_eur

    annual_savings_eur = blanket_total_eur - agroedge_total_eur
    savings_pct = round((annual_savings_eur / blanket_total_eur) * 100.0, 1) if blanket_total_eur > 0 else 0.0

    # Environmental impact
    blanket_water_l = area_ha * profile["water_l_per_ha"] * sprays_per_season
    water_saved_l = round(blanket_water_l * (1.0 - effective_spray_ratio), 0)
    # ~2.8 kg CO2e per liter of concentrated agrochemical + diesel saved
    co2_saved_kg = round(area_ha * sprays_per_season * (1.0 - effective_spray_ratio) * 6.4, 1)

    # Commercial alternatives comparison
    alternatives = [
        {
            "name": "Traditional Blanket Spraying",
            "upfront_cost": 0,
            "annual_cost": round(blanket_total_eur * mult, 0),
            "offline": True,
            "notes": "Sprays 100% of orchard uniformly; 35–42% chemical waste.",
        },
        {
            "name": "Commercial Agronomist SaaS",
            "upfront_cost": round(400 * mult, 0),
            "annual_cost": round((agroedge_total_eur * 1.15 + 2400) * mult, 0),
            "offline": False,
            "notes": "Requires 4G/LTE in field + €2,400/yr cloud subscription.",
        },
        {
            "name": "Multispectral Drone / See&Spray",
            "upfront_cost": round(24000 * mult, 0),
            "annual_cost": round((agroedge_total_eur + 1800) * mult, 0),
            "offline": True,
            "notes": "€24,000+ hardware capex; unaffordable for small Moldovan farms.",
        },
        {
            "name": "AgroEdge Offline PWA (Ours)",
            "upfront_cost": 0,
            "annual_cost": round(agroedge_total_eur * mult, 0),
            "offline": True,
            "notes": "€0 hardware, 100% offline smartphone CPU, immediate ROI.",
        },
    ]

    five_year_savings = [
        {"year": f"Year {y}", "savings": round(annual_savings_eur * y * mult, 0)}
        for y in range(1, 6)
    ]

    return {
        "currency": sym,
        "crop_name": profile["name"],
        "area_ha": area_ha,
        "sprays_per_season": sprays_per_season,
        "infection_zone_pct": infection_zone_pct,
        "blanket_annual_cost": round(blanket_total_eur * mult, 0),
        "agroedge_annual_cost": round(agroedge_total_eur * mult, 0),
        "annual_savings": round(annual_savings_eur * mult, 0),
        "savings_pct": savings_pct,
        "payback_period": "Immediate (Day 1 — €0 Capex)",
        "water_saved_l": water_saved_l,
        "co2_saved_kg": co2_saved_kg,
        "alternatives": alternatives,
        "five_year_savings": five_year_savings,
    }
