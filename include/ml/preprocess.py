"""
PropVal Analytics — Starter Data Validation & Preprocessing Module
==================================================================
Provides schema validation, null checks, and the shared scikit-learn
preprocessing transformer so preprocessing always travels inside the
serialized model Pipeline.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null values, and numeric dtypes."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    violations: list[str] = []

    if (df["MedInc"] <= 0).any():
        count = int((df["MedInc"] <= 0).sum())
        violations.append(f"MedInc <= 0 ({count} rows)")

    if (df["HouseAge"] < 0).any():
        count = int((df["HouseAge"] < 0).sum())
        violations.append(f"HouseAge < 0 ({count} rows)")

    if (df["AveRooms"] <= 0).any():
        count = int((df["AveRooms"] <= 0).sum())
        violations.append(f"AveRooms <= 0 ({count} rows)")

    if (df["AveBedrms"] <= 0).any():
        count = int((df["AveBedrms"] <= 0).sum())
        violations.append(f"AveBedrms <= 0 ({count} rows)")

    if (df["Population"] <= 0).any():
        count = int((df["Population"] <= 0).sum())
        violations.append(f"Population <= 0 ({count} rows)")

    if (df["AveOccup"] <= 0).any():
        count = int((df["AveOccup"] <= 0).sum())
        violations.append(f"AveOccup <= 0 ({count} rows)")

    lat_invalid = (df["Latitude"] < 32.0) | (df["Latitude"] > 42.5)
    if lat_invalid.any():
        count = int(lat_invalid.sum())
        violations.append(f"Latitude outside [32.0, 42.5] ({count} rows)")

    lon_invalid = (df["Longitude"] < -125.0) | (df["Longitude"] > -114.0)
    if lon_invalid.any():
        count = int(lon_invalid.sum())
        violations.append(f"Longitude outside [-125.0, -114.0] ({count} rows)")

    if require_target and (df[TARGET_COLUMN] <= 0).any():
        count = int((df[TARGET_COLUMN] <= 0).sum())
        violations.append(f"{TARGET_COLUMN} <= 0 ({count} rows)")

    if violations:
        raise ValueError(
            "Domain-range validation failed: " + "; ".join(violations)
        )


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )