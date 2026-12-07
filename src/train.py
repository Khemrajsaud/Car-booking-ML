"""
Train the KNN recommendation model and save all artifacts.

Usage:
    python -m src.train
"""

import os
import sys
import joblib
from sklearn.neighbors import NearestNeighbors

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    MODEL_DIR,
    KNN_MODEL_FILE,
    N_NEIGHBORS,
    KNN_ALGORITHM,
    KNN_METRIC,
)
from src.preprocess import (
    load_data,
    fit_scaler,
    fit_encoder,
    build_processed_df,
    save_artifacts,
)


def train() -> None:
    # ── 1. Load raw data ──────────────────────────────────────────────────────
    print("Loading data …")
    df = load_data()
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns.")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("Fitting scaler …")
    scaler, scaled_df = fit_scaler(df)

    print("Fitting encoder …")
    encoder, encoded_df = fit_encoder(df)

    print("Building processed feature matrix …")
    df_processed = build_processed_df(scaled_df, encoded_df)
    feature_columns = list(df_processed.columns)
    print(f"  Feature matrix shape: {df_processed.shape}")

    # ── 3. Train KNN model ────────────────────────────────────────────────────
    print(f"Training KNN (n_neighbors={N_NEIGHBORS}, metric={KNN_METRIC}) …")
    knn_model = NearestNeighbors(
        n_neighbors=N_NEIGHBORS,
        algorithm=KNN_ALGORITHM,
        metric=KNN_METRIC,
    )
    knn_model.fit(df_processed)
    print("  Model trained successfully.")

    # ── 4. Save everything in one file ───────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_bundle = {
        'knn_model': knn_model,
        'scaler': scaler,
        'encoder': encoder,
        'feature_columns': feature_columns,
        'original_data': df
    }
    joblib.dump(model_bundle, KNN_MODEL_FILE)
    print(f"  All artifacts saved to {KNN_MODEL_FILE}")
    print("\nTraining complete ✓")


if __name__ == "__main__":
    train()
