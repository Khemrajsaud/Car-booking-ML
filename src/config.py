"""
Configuration constants for the vehicle recommendation system.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

RAW_DATA_PATH = os.path.join(DATA_DIR, "nepali_cars_knn_kathmandu_valley_1200.csv")

# Saved artifact filenames
KNN_MODEL_FILE = os.path.join(MODEL_DIR, "knn_model.joblib")
SCALER_FILE = os.path.join(MODEL_DIR, "scaler.joblib")
ENCODER_FILE = os.path.join(MODEL_DIR, "encoder.joblib")
FEATURE_COLUMNS_FILE = os.path.join(MODEL_DIR, "feature_columns.joblib")
ORIGINAL_DATA_FILE = os.path.join(MODEL_DIR, "original_data.joblib")

# ── Feature definitions ───────────────────────────────────────────────────────
NUMERICAL_FEATURES = [
    "year",
    "price_per_day",
    "seating_capacity",
]

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "type",
    "fuel_type",
    "location",
]

# ── Model hyper-parameters ────────────────────────────────────────────────────
N_NEIGHBORS = 6          # 5 recommendations + the query itself
KNN_ALGORITHM = "brute"
KNN_METRIC = "euclidean"
