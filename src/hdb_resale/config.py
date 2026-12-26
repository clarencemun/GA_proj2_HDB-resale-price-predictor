"""Paths and constants shared by every stage of the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TRANSACTIONS = PROCESSED / "transactions.parquet"
BLOCKS = PROCESSED / "blocks.parquet"
SCHOOLS = PROCESSED / "schools.csv"
DATAGOV_RESALE = RAW / "datagov_resale_2017_onwards.csv.gz"
DATAGOV_BUILDINGS = RAW / "datagov_hdb_building_centroids.csv"
DATAGOV_PROPERTY = RAW / "datagov_hdb_property_information.csv"
COVERAGE_FILE = REPORTS / "coverage.json"
MODEL_FILE = MODELS / "valuer.joblib"
METRICS_FILE = REPORTS / "metrics.json"
PREMIUM_FILE = REPORTS / "school_premium.json"

# Raffles Place, the conventional reference point for the CBD.
CBD = (1.2831, 103.8511)
LEASE_YEARS = 99

# P1 registration gives priority by home-school distance in these bands.
SCHOOL_BANDS_M = (1000, 2000)
# A school is "popular" if its 2021 applications/vacancies ratio is in the top
# quarter of all schools. The share is set here so the analysis can vary it.
POPULAR_TOP_SHARE = 0.25

CATEGORICAL = ["town", "flat_type", "flat_model"]
NUMERIC = [
    "floor_area_sqm", "storey_mid", "max_floor_lvl", "remaining_lease",
    "lat", "lon", "cbd_dist_km",
    "mrt_dist", "mrt_interchange", "bus_interchange", "bus_stop_dist",
    "mall_dist", "malls_1km", "hawker_dist", "hawkers_1km",
    "total_dwelling_units", "has_rental_units",
    "commercial", "market_hawker", "multistorey_carpark",
]
SCHOOL_FEATURES = [
    "nearest_sch_dist", "schools_1km", "schools_2km",
    "popular_1km", "popular_1_2km", "best_ratio_1km",
]
FEATURES = CATEGORICAL + NUMERIC + SCHOOL_FEATURES
