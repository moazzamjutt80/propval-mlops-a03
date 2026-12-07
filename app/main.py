"""
PropVal Analytics — Production FastAPI Inference Service
========================================================
Exposes the six required endpoints for California Housing valuation:
  - GET  /health
  - POST /predict
  - POST /predict/batch
  - GET  /model/info
  - GET  /stats
  - POST /model/reload

Supports INFERENCE_MODE=local (loads artifacts/champion/model.joblib via FastAPI
lifespan) and INFERENCE_MODE=sagemaker (forwards inference to an Amazon SageMaker
endpoint via boto3 using environment/IAM credentials only).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, status

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    ModelReloadResponse,
    PredictResponse,
    PropertyFeatures,
    StatsResponse,
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("propval.api")

FEATURE_COLUMNS: List[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def _get_settings() -> Dict[str, Any]:
    """Read service configuration strictly from environment variables."""
    inference_mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
    if inference_mode not in ("local", "sagemaker"):
        raise ValueError(
            f"Invalid INFERENCE_MODE='{inference_mode}'. Must be 'local' or 'sagemaker'."
        )

    return {
        "model_path": Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib")),
        "metadata_path": Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json")),
        "batch_stats_path": Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json")),
        "prediction_log_path": Path(
            os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")
        ),
        "api_host": os.getenv("API_HOST", "0.0.0.0"),
        "api_port": int(os.getenv("API_PORT", "8000")),
        "inference_mode": inference_mode,
        "sagemaker_endpoint_name": os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip(),
        "aws_region": os.getenv("AWS_REGION", "").strip(),
    }


def _load_champion_from_disk(
    model_path: Path,
    metadata_path: Path,
    require_model: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Load champion model.joblib and metrics.json from disk, failing fast if missing."""
    if not metadata_path.exists():
        msg = f"Champion metadata file not found at '{metadata_path.resolve()}'."
        logger.error(msg)
        raise FileNotFoundError(msg)

    metadata: Dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
    required_meta = {"model_version", "model_family", "rmse", "mae", "r2", "trained_at"}
    missing_meta = required_meta - set(metadata.keys())
    if missing_meta:
        msg = f"Champion metrics.json missing required keys: {sorted(missing_meta)}"
        logger.error(msg)
        raise ValueError(msg)

    model: Any = None
    if model_path.exists():
        model = joblib.load(model_path)
    elif require_model:
        msg = f"Champion model artifact not found at '{model_path.resolve()}'."
        logger.error(msg)
        raise FileNotFoundError(msg)

    return model, metadata


def _build_sagemaker_client(region_name: str) -> Any:
    """Create a boto3 SageMaker Runtime client using environment/IAM credentials only."""
    import boto3

    return boto3.client("sagemaker-runtime", region_name=region_name)


def _append_prediction_log(
    log_path: Path,
    lock: threading.Lock,
    entry: Dict[str, Any],
) -> None:
    """Background task that appends a structured JSON line to the audit log."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry) + "\n"
        with lock:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception:
        logger.exception("Failed to append audit entry to '%s'.", log_path)


def _read_live_audit_stats(
    log_path: Path,
    lock: threading.Lock,
    started_at_iso: str,
) -> Tuple[int, int, float]:
    """Compute (total_predictions_served, total_requests_logged, mean_latency_ms) since startup."""
    if not log_path.exists():
        return 0, 0, 0.0

    total_predictions = 0
    total_requests = 0
    total_latency_ms = 0.0

    with lock:
        lines = log_path.read_text(encoding="utf-8").splitlines()

    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue

        ts = str(record.get("timestamp", ""))
        if ts < started_at_iso:
            continue

        total_requests += 1
        total_predictions += int(record.get("batch_size", 1))
        total_latency_ms += float(record.get("latency_ms", 0.0))

    mean_latency = round(total_latency_ms / total_requests, 2) if total_requests > 0 else 0.0
    return total_predictions, total_requests, mean_latency


def _invoke_sagemaker_predictions(
    client: Any,
    endpoint_name: str,
    records: List[Dict[str, float]],
) -> List[float]:
    """Send 8-feature housing records to Amazon SageMaker Runtime and parse numeric predictions."""
    ordered_rows = [[row[col] for col in FEATURE_COLUMNS] for row in records]
    payload = json.dumps({"instances": ordered_rows}).encode("utf-8")

    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=payload,
    )
    raw_body = response["Body"].read().decode("utf-8")
    parsed = json.loads(raw_body)

    if isinstance(parsed, dict) and "predictions" in parsed:
        preds = parsed["predictions"]
    elif isinstance(parsed, list):
        preds = parsed
    else:
        raise ValueError(f"Unexpected SageMaker response payload: {parsed!r}")

    return [float(val) for val in preds]


def _run_inference(
    app_state: Any,
    records: List[PropertyFeatures],
) -> Tuple[List[float], str, Literal["local", "sagemaker"]]:
    """Run single or batch inference via local joblib model or SageMaker Runtime."""
    mode: Literal["local", "sagemaker"] = app_state.settings["inference_mode"]
    dicts = [rec.model_dump() for rec in records]

    with app_state.model_lock:
        model = app_state.model
        metadata = app_state.metadata
        model_version = str(metadata["model_version"])

    if mode == "sagemaker":
        endpoint_name = app_state.settings["sagemaker_endpoint_name"]
        try:
            preds = _invoke_sagemaker_predictions(
                client=app_state.sagemaker_client,
                endpoint_name=endpoint_name,
                records=dicts,
            )
        except Exception as exc:
            logger.exception("SageMaker inference failed for endpoint '%s'.", endpoint_name)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"SageMaker inference error: {exc}",
            ) from exc
        return preds, model_version, "sagemaker"

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Champion model is not loaded in memory.",
        )

    df = pd.DataFrame(dicts, columns=FEATURE_COLUMNS)
    raw_preds = model.predict(df)
    preds = [float(val) for val in raw_preds]
    return preds, model_version, "local"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load champion model and metadata once at startup; fail fast if artifacts are missing."""
    settings = _get_settings()
    app.state.settings = settings
    app.state.model_lock = threading.Lock()
    app.state.log_lock = threading.Lock()
    app.state.started_at = datetime.now(timezone.utc).isoformat()
    app.state.sagemaker_client = None

    mode = settings["inference_mode"]
    if mode == "sagemaker":
        if not settings["sagemaker_endpoint_name"] or not settings["aws_region"]:
            msg = (
                "INFERENCE_MODE=sagemaker requires both SAGEMAKER_ENDPOINT_NAME "
                "and AWS_REGION environment variables to be set."
            )
            logger.error(msg)
            raise RuntimeError(msg)
        app.state.sagemaker_client = _build_sagemaker_client(settings["aws_region"])
        logger.info(
            "Initialized SageMaker Runtime client (region=%s, endpoint=%s).",
            settings["aws_region"],
            settings["sagemaker_endpoint_name"],
        )

    model, metadata = _load_champion_from_disk(
        model_path=settings["model_path"],
        metadata_path=settings["metadata_path"],
        require_model=(mode == "local"),
    )
    app.state.model = model
    app.state.metadata = metadata

    logger.info(
        "PropVal API startup complete | mode=%s | champion=%s v%s | rmse=%.4f | r2=%.4f",
        mode,
        metadata["model_family"],
        metadata["model_version"],
        float(metadata["rmse"]),
        float(metadata["r2"]),
    )
    yield
    logger.info("PropVal API shutting down.")


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    description=(
        "Production-structured FastAPI inference service serving the promoted "
        "California Housing champion model with batch scoring, asynchronous "
        "audit logging, and zero-downtime hot reload."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    """Return service readiness and active champion version."""
    state = request.app.state
    with state.model_lock:
        metadata = state.metadata
        mode = state.settings["inference_mode"]
        model_loaded = (
            state.sagemaker_client is not None
            if mode == "sagemaker"
            else state.model is not None
        )
        version = str(metadata["model_version"])

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        model_version=version,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(
    payload: PropertyFeatures,
    background_tasks: BackgroundTasks,
    request: Request,
) -> PredictResponse:
    """Predict median house value (hundreds of thousands USD) for a single property record."""
    t0 = time.perf_counter()
    preds, model_version, source = _run_inference(request.app.state, [payload])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    predicted_val = round(preds[0], 4)

    audit_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict",
        "model_version": model_version,
        "inference_source": source,
        "latency_ms": latency_ms,
        "batch_size": 1,
        "predicted_median_value": predicted_val,
    }
    background_tasks.add_task(
        _append_prediction_log,
        request.app.state.settings["prediction_log_path"],
        request.app.state.log_lock,
        audit_entry,
    )

    return PredictResponse(
        predicted_median_value=predicted_val,
        model_version=model_version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(
    payload: BatchPredictRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> BatchPredictResponse:
    """Predict median house values for 1 to 50 property records with summary statistics."""
    t0 = time.perf_counter()
    preds, model_version, source = _run_inference(request.app.state, payload.records)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    rounded_preds = [round(v, 4) for v in preds]
    count = len(rounded_preds)
    mean_val = round(sum(rounded_preds) / count, 4)
    min_val = round(min(rounded_preds), 4)
    max_val = round(max(rounded_preds), 4)

    audit_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict/batch",
        "model_version": model_version,
        "inference_source": source,
        "latency_ms": latency_ms,
        "batch_size": count,
        "predictions_mean": mean_val,
    }
    background_tasks.add_task(
        _append_prediction_log,
        request.app.state.settings["prediction_log_path"],
        request.app.state.log_lock,
        audit_entry,
    )

    return BatchPredictResponse(
        predictions=rounded_preds,
        count=count,
        mean=mean_val,
        min=min_val,
        max=max_val,
        model_version=model_version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
def model_info(request: Request) -> ModelInfoResponse:
    """Return active champion metadata and held-out evaluation metrics."""
    state = request.app.state
    with state.model_lock:
        meta = dict(state.metadata)

    return ModelInfoResponse(
        model_version=str(meta["model_version"]),
        model_family=str(meta["model_family"]),
        feature_names=list(meta.get("feature_names", FEATURE_COLUMNS)),
        rmse=float(meta["rmse"]),
        mae=float(meta["mae"]),
        r2=float(meta["r2"]),
        trained_at=str(meta["trained_at"]),
        promoted_at=str(meta.get("promoted_at") or meta["trained_at"]),
        inference_mode=state.settings["inference_mode"],
    )


@app.get("/stats", response_model=StatsResponse, tags=["Monitoring"])
def stats(request: Request) -> StatsResponse:
    """Return live serving stats derived from prediction_log.jsonl plus Airflow batch_stats.json."""
    state = request.app.state
    total_preds, total_reqs, mean_latency = _read_live_audit_stats(
        log_path=state.settings["prediction_log_path"],
        lock=state.log_lock,
        started_at_iso=state.started_at,
    )

    batch_stats: Optional[Dict[str, Any]] = None
    batch_stats_path: Path = state.settings["batch_stats_path"]
    if batch_stats_path.exists():
        try:
            batch_stats = json.loads(batch_stats_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Could not parse batch stats file at '%s'.", batch_stats_path)

    with state.model_lock:
        version = str(state.metadata["model_version"])

    return StatsResponse(
        total_predictions_served=total_preds,
        total_requests_logged=total_reqs,
        mean_latency_ms=mean_latency,
        model_version=version,
        inference_mode=state.settings["inference_mode"],
        batch_scoring_summary=batch_stats,
    )


@app.post("/model/reload", response_model=ModelReloadResponse, tags=["Model"])
def reload_model(request: Request) -> ModelReloadResponse:
    """Hot-reload champion model.joblib and metrics.json from disk without restarting Uvicorn."""
    state = request.app.state
    settings = state.settings
    mode = settings["inference_mode"]

    try:
        new_model, new_metadata = _load_champion_from_disk(
            model_path=settings["model_path"],
            metadata_path=settings["metadata_path"],
            require_model=(mode == "local"),
        )
    except Exception as exc:
        logger.exception("Hot reload failed; preserving existing in-memory champion.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to reload champion artifacts: {exc}",
        ) from exc

    with state.model_lock:
        previous_version = str(state.metadata["model_version"])
        state.model = new_model
        state.metadata = new_metadata
        new_version = str(new_metadata["model_version"])
        model_family = str(new_metadata["model_family"])

    reloaded_at = datetime.now(timezone.utc).isoformat()
    logger.info(
        "Hot-reloaded champion model: v%s -> v%s (%s)",
        previous_version,
        new_version,
        model_family,
    )

    return ModelReloadResponse(
        status="reloaded",
        previous_model_version=previous_version,
        new_model_version=new_version,
        model_family=model_family,
        reloaded_at=reloaded_at,
    )


if __name__ == "__main__":
    import uvicorn

    cfg = _get_settings()
    uvicorn.run(
        "app.main:app",
        host=cfg["api_host"],
        port=cfg["api_port"],
        reload=False,
    )
