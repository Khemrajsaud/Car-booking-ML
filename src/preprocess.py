"""
Preprocessing pipeline – load data, scale, encode, and persist artifacts.
"""

import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    RAW_DATA_PATH,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    SCALER_FILE,
    ENCODER_FILE,
    FEATURE_COLUMNS_FILE,
    ORIGINAL_DATA_FILE,
    MODEL_DIR,
)



def load_data(path: str | None = None) -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame."""
    path = path or RAW_DATA_PATH
    df = pd.read_csv(path)
    return df


def fit_scaler(df: pd.DataFrame) -> tuple[StandardScaler, pd.DataFrame]:
    """Fit a StandardScaler on numerical features and return (scaler, scaled_df)."""
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[NUMERICAL_FEATURES])
    scaled_df = pd.DataFrame(scaled_array, columns=NUMERICAL_FEATURES, index=df.index)
    return scaler, scaled_df


def fit_encoder(df: pd.DataFrame) -> tuple[OneHotEncoder, pd.DataFrame]:
    """Fit a OneHotEncoder on categorical features and return (encoder, encoded_df)."""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_array = encoder.fit_transform(df[CATEGORICAL_FEATURES])
    encoded_cols = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    encoded_df = pd.DataFrame(encoded_array, columns=encoded_cols, index=df.index)
    return encoder, encoded_df


def transform_scaler(scaler: StandardScaler, df: pd.DataFrame) -> pd.DataFrame:
    """Transform numerical features using a pre-fitted scaler."""
    scaled_array = scaler.transform(df[NUMERICAL_FEATURES])
    return pd.DataFrame(scaled_array, columns=NUMERICAL_FEATURES, index=df.index)


def transform_encoder(encoder: OneHotEncoder, df: pd.DataFrame) -> pd.DataFrame:
    """Transform categorical features using a pre-fitted encoder."""
    encoded_array = encoder.transform(df[CATEGORICAL_FEATURES])
    encoded_cols = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    return pd.DataFrame(encoded_array, columns=encoded_cols, index=df.index)


def build_processed_df(scaled_df: pd.DataFrame, encoded_df: pd.DataFrame) -> pd.DataFrame:
    """Concatenate scaled numerical and encoded categorical DataFrames."""
    return pd.concat([scaled_df, encoded_df], axis=1)


def preprocess_single_record(
    record: dict,
    scaler: StandardScaler,
    encoder: OneHotEncoder,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Preprocess a single vehicle record (dict) into the same feature space
    used during training. Missing encoded columns are filled with 0.
    """
    row_df = pd.DataFrame([record])

    scaled_df = transform_scaler(scaler, row_df)
    encoded_df = transform_encoder(encoder, row_df)
    processed = build_processed_df(scaled_df, encoded_df)

    # Align columns with training feature space
    processed = processed.reindex(columns=feature_columns, fill_value=0)
    return processed


def save_artifacts(
    scaler: StandardScaler,
    encoder: OneHotEncoder,
    feature_columns: list[str],
    original_df: pd.DataFrame,
) -> None:
    """Persist preprocessing artifacts to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(encoder, ENCODER_FILE)
    joblib.dump(feature_columns, FEATURE_COLUMNS_FILE)
    joblib.dump(original_df, ORIGINAL_DATA_FILE)
    print(f"Artifacts saved to {MODEL_DIR}/")


def load_artifacts() -> tuple[StandardScaler, OneHotEncoder, list[str], pd.DataFrame]:
    """Load preprocessing artifacts from disk."""
    scaler = joblib.load(SCALER_FILE)
    encoder = joblib.load(ENCODER_FILE)
    feature_columns = joblib.load(FEATURE_COLUMNS_FILE)
    original_df = joblib.load(ORIGINAL_DATA_FILE)
    return scaler, encoder, feature_columns, original_df
