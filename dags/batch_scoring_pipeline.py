"""
PropVal Analytics — DAG 2: Scheduled Batch Inference & Monitoring Summary
=========================================================================
Airflow 3 TaskFlow DAG running every 6 hours ("0 */6 * * *") that:
  1. check_inputs_and_model: Verifies champion model, champion metrics, and
     data/incoming_scoring.csv exist and pass schema/range validation.
  2. run_batch_inference: Loads the active champion model and scores all
     incoming property records, writing intermediate scored records to disk.
  3. Parallel fan-out post-processing:
       - save_batch_predictions: Writes timestamped predictions CSV to
         artifacts/predictions/batch_<run_id>.csv.
       - compute_monitoring_stats: Computes record_count, mean_prediction,
         min_prediction, max_prediction, extreme_prediction_count (<0.5 or >5.0),
         model_version, and generated_at -> artifacts/batch_stats.json.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
import pendulum
from airflow.sdk import dag, task

PROJECT_ROOT = Path(
    os.environ.get("PROPVAL_PROJECT_ROOT", Path(__file__).resolve().parents[1])
).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
STAGING_DIR = ARTIFACTS_DIR / "staging"
BATCH_STATS_PATH = ARTIFACTS_DIR / "batch_stats.json"


def _sanitize_run_id(run_id: str) -> str:
    """Convert Airflow run_id into a cross-platform filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_") or "manual_run"


@dag(
    dag_id="batch_scoring_pipeline",
    description="Scheduled batch inference and monitoring summary for PropVal Analytics.",
    schedule="0 */6 * * *",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=20),
    },
    tags=["propval", "mlops", "batch-scoring", "monitoring"],
)
def batch_scoring_pipeline() -> None:
    @task
    def check_inputs_and_model() -> Dict[str, Any]:
        """Pre-flight guard verifying champion artifacts and incoming scoring CSV schema."""
        model_path = CHAMPION_DIR / "model.joblib"
        metrics_path = CHAMPION_DIR / "metrics.json"
        input_path = DATA_DIR / "incoming_scoring.csv"

        missing_files = [
            str(p) for p in (model_path, metrics_path, input_path) if not p.exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Pre-flight check failed; missing required file(s): {missing_files}"
            )

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        required_metric_keys = {"model_version", "model_family", "rmse", "mae", "r2"}
        missing_keys = required_metric_keys - set(metrics.keys())
        if missing_keys:
            raise ValueError(
                f"Champion metrics.json is missing required fields: {sorted(missing_keys)}"
            )

        df_incoming = pd.read_csv(input_path)
        validate_dataframe(df_incoming, require_target=False)

        logger.info(
            "Pre-flight check PASSED: model=%s v%s | incoming_scoring rows=%d",
            metrics["model_family"],
            metrics["model_version"],
            len(df_incoming),
        )

        return {
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "input_path": str(input_path),
            "model_version": str(metrics["model_version"]),
            "model_family": str(metrics["model_family"]),
            "input_rows": int(len(df_incoming)),
        }

    @task
    def run_batch_inference(
        preflight: Dict[str, Any],
        **context: Any,
    ) -> Dict[str, Any]:
        """Load the active champion model and generate predictions for incoming_scoring.csv."""
        model = joblib.load(preflight["model_path"])
        df_incoming = pd.read_csv(preflight["input_path"])
        validate_dataframe(df_incoming, require_target=False)

        X_scoring = df_incoming[FEATURE_COLUMNS].copy()
        predictions = model.predict(X_scoring)

        run_id = str(context.get("run_id", "local_run"))
        safe_run_id = _sanitize_run_id(run_id)
        scored_at = datetime.now(timezone.utc).isoformat()

        scored_df = X_scoring.copy()
        scored_df["predicted_median_value"] = predictions
        scored_df["model_version"] = preflight["model_version"]
        scored_df["scored_at"] = scored_at

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        staging_path = STAGING_DIR / f"batch_scored_{safe_run_id}.csv"
        scored_df.to_csv(staging_path, index=False)

        logger.info(
            "Completed batch inference for %d records with %s v%s -> staging=%s",
            len(scored_df),
            preflight["model_family"],
            preflight["model_version"],
            staging_path,
        )

        return {
            "scored_staging_path": str(staging_path),
            "run_id": run_id,
            "safe_run_id": safe_run_id,
            "model_version": preflight["model_version"],
            "model_family": preflight["model_family"],
            "record_count": int(len(scored_df)),
            "scored_at": scored_at,
        }

    @task
    def save_batch_predictions(inference_info: Dict[str, Any]) -> Dict[str, Any]:
        """Persist timestamped batch predictions to artifacts/predictions/batch_<run_id>.csv."""
        staging_path = Path(inference_info["scored_staging_path"])
        df_scored = pd.read_csv(staging_path)

        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = PREDICTIONS_DIR / f"batch_{inference_info['safe_run_id']}.csv"
        df_scored.to_csv(output_path, index=False)

        logger.info(
            "Saved %d batch predictions (v%s) to %s",
            len(df_scored),
            inference_info["model_version"],
            output_path,
        )

        return {
            "predictions_path": str(output_path),
            "record_count": int(len(df_scored)),
            "model_version": inference_info["model_version"],
        }

    @task
    def compute_monitoring_stats(inference_info: Dict[str, Any]) -> Dict[str, Any]:
        """Compute batch monitoring statistics and write artifacts/batch_stats.json."""
        staging_path = Path(inference_info["scored_staging_path"])
        df_scored = pd.read_csv(staging_path)
        preds = df_scored["predicted_median_value"]

        extreme_mask = (preds < 0.5) | (preds > 5.0)
        stats: Dict[str, Any] = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": int(extreme_mask.sum()),
            "model_version": str(inference_info["model_version"]),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        BATCH_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        BATCH_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        logger.info(
            "Saved batch monitoring stats to %s: count=%d, mean=%.4f, min=%.4f, "
            "max=%.4f, extreme=%d (v%s)",
            BATCH_STATS_PATH,
            stats["record_count"],
            stats["mean_prediction"],
            stats["min_prediction"],
            stats["max_prediction"],
            stats["extreme_prediction_count"],
            stats["model_version"],
        )

        return stats

    preflight = check_inputs_and_model()
    inference_info = run_batch_inference(preflight)
    save_batch_predictions(inference_info)
    compute_monitoring_stats(inference_info)


batch_scoring_pipeline()
