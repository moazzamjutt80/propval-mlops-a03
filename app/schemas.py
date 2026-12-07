"""
PropVal Analytics — Pydantic v2 Request & Response Schemas
==========================================================
Defines strict input validation bounds for the 8 California Housing features
(returning HTTP 422 on missing keys or out-of-range values) and structured
response contracts for all six FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PropertyFeatures(BaseModel):
    """Single California census block group valuation input (8 numeric features)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984127,
                "AveBedrms": 1.02381,
                "Population": 322.0,
                "AveOccup": 2.555556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        },
    )

    MedInc: float = Field(
        ...,
        gt=0.0,
        description="Median income in block group (tens of thousands of dollars, > 0).",
    )
    HouseAge: float = Field(
        ...,
        ge=0.0,
        le=150.0,
        description="Median house age in block group (years, >= 0).",
    )
    AveRooms: float = Field(
        ...,
        gt=0.0,
        description="Average number of rooms per household (> 0).",
    )
    AveBedrms: float = Field(
        ...,
        gt=0.0,
        description="Average number of bedrooms per household (> 0).",
    )
    Population: float = Field(
        ...,
        gt=0.0,
        description="Block group population (> 0).",
    )
    AveOccup: float = Field(
        ...,
        gt=0.0,
        description="Average number of household members (> 0).",
    )
    Latitude: float = Field(
        ...,
        ge=32.0,
        le=42.5,
        description="Block group latitude within California [32.0, 42.5].",
    )
    Longitude: float = Field(
        ...,
        ge=-125.0,
        le=-114.0,
        description="Block group longitude within California [-125.0, -114.0].",
    )


class BatchPredictRequest(BaseModel):
    """Batch inference payload containing between 1 and 50 property records."""

    records: List[PropertyFeatures] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of 1 to 50 property feature records.",
    )


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: Literal["ok"]
    model_loaded: bool
    model_version: str


class PredictResponse(BaseModel):
    """Exact response contract for POST /predict."""

    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: Literal["local", "sagemaker"]


class BatchPredictResponse(BaseModel):
    """Response model for POST /predict/batch with predictions and summary stats."""

    predictions: List[float]
    count: int
    mean: float
    min: float
    max: float
    model_version: str
    latency_ms: float
    inference_source: Literal["local", "sagemaker"]


class ModelInfoResponse(BaseModel):
    """Response model for GET /model/info."""

    model_version: str
    model_family: str
    feature_names: List[str]
    rmse: float
    mae: float
    r2: float
    trained_at: str
    promoted_at: Optional[str] = None
    inference_mode: Literal["local", "sagemaker"]


class StatsResponse(BaseModel):
    """Response model for GET /stats combining live API audit stats and Airflow batch stats."""

    total_predictions_served: int
    total_requests_logged: int
    mean_latency_ms: float
    model_version: str
    inference_mode: Literal["local", "sagemaker"]
    batch_scoring_summary: Optional[Dict[str, Any]] = None


class ModelReloadResponse(BaseModel):
    """Response model for POST /model/reload."""

    status: Literal["reloaded"]
    previous_model_version: str
    new_model_version: str
    model_family: str
    reloaded_at: str
