"""
PropVal Analytics — DAG 1: Automated Retraining & Champion-Challenger Promotion
===============================================================================
Daily Airflow 3 TaskFlow DAG that:
  1. Merges data/baseline_train.csv and data/new_batch.csv and validates schema,
     nulls, dtypes, and California Housing domain ranges.
  2. Trains two candidate pipelines in parallel (random_state=42):
       - Model A: RandomForestRegressor
       - Model B: HistGradientBoostingRegressor
  3. Evaluates both candidates on data/eval_holdout.csv (RMSE, MAE, R²), passing
     only lightweight summaries and artifact paths through XCom.
  4. Compares the best challenger against the active Champion in
     artifacts/champion/metrics.json via @task.branch:
       - Promotes if R² >= 0.78 AND ΔR² >= 0.005 (archives old champion to
         artifacts/archive/v<old>/ and writes incremented semantic version).
       - Otherwise keeps the current champion untouched.
  5. Joins both branches with log_pipeline_summary
     (TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pendulum
from airflow.sdk import dag, task

try:
    from airflow.sdk import TriggerRule
except ImportError:  # Fallback for older Airflow 3.0 builds
    from airflow.task.trigger_rule import TriggerRule  # type: ignore[no-redef]

PROJECT_ROOT = Path(
    os.environ.get("PROPVAL_PROJECT_ROOT", Path(__file__).resolve().parents[1])
).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from include.ml.train import train_model

logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
STAGING_DIR = ARTIFACTS_DIR / "staging"

RANDOM_STATE = 42
MIN_PROMOTION_R2 = 0.78
MIN_R2_IMPROVEMENT = 0.005


def _sanitize_run_id(run_id: str) -> str:
    """Convert Airflow run_id into a cross-platform filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_") or "manual_run"


def _increment_major_version(version: str) -> str:
    """Increment a semantic version string's major component (e.g., 1.0.0 -> 2.0.0)."""
    parts = version.strip().lstrip("v").split(".")
    try:
        major = int(parts[0]) + 1
    except (ValueError, IndexError):
        major = 2
    return f"{major}.0.0"


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Automated retraining and champion-challenger promotion for PropVal Analytics.",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["propval", "mlops", "retraining", "champion-challenger"],
)
def retrain_and_promote_pipeline() -> None:
    @task
    def merge_and_validate_data(**context: Any) -> Dict[str, Any]:
        """Merge baseline_train.csv and new_batch.csv, validate, and persist staging table."""
        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing baseline training data: {baseline_path}")
        if not new_batch_path.exists():
            raise FileNotFoundError(f"Missing new batch training data: {new_batch_path}")

        baseline_df = pd.read_csv(baseline_path)
        new_batch_df = pd.read_csv(new_batch_path)
        merged_df = pd.concat([baseline_df, new_batch_df], ignore_index=True)

        # Enforce schema, non-null, numeric dtype, and California Housing domain bounds
        validate_dataframe(merged_df, require_target=True)

        run_id = str(context.get("run_id", "local_run"))
        safe_run_id = _sanitize_run_id(run_id)
        run_dir = STAGING_DIR / f"retrain_{safe_run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        merged_path = run_dir / "merged_train.csv"
        merged_df.to_csv(merged_path, index=False)

        target_mean = round(float(merged_df[TARGET_COLUMN].mean()), 4)
        target_std = round(float(merged_df[TARGET_COLUMN].std()), 4)

        logger.info(
            "Validated merged training set: baseline=%d + new_batch=%d -> total=%d rows "
            "(target mean=%.4f, std=%.4f) saved to %s",
            len(baseline_df),
            len(new_batch_df),
            len(merged_df),
            target_mean,
            target_std,
            merged_path,
        )

        return {
            "merged_data_path": str(merged_path),
            "run_dir": str(run_dir),
            "baseline_rows": int(len(baseline_df)),
            "new_batch_rows": int(len(new_batch_df)),
            "total_rows": int(len(merged_df)),
            "target_mean": target_mean,
            "target_std": target_std,
        }

    @task
    def train_random_forest(data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Train Candidate Model A (RandomForestRegressor) on the merged training set."""
        run_dir = Path(data_info["run_dir"])
        model_path = run_dir / "model_a_random_forest.joblib"

        train_model(
            data_path=data_info["merged_data_path"],
            output_path=model_path,
            model_name="random_forest",
            random_state=RANDOM_STATE,
        )

        return {
            "candidate_id": "model_a",
            "model_name": "random_forest",
            "model_family": "RandomForestRegressor",
            "model_path": str(model_path),
            "run_dir": str(run_dir),
            "train_rows": int(data_info["total_rows"]),
            "random_state": RANDOM_STATE,
        }

    @task
    def train_hist_gb(data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Train Candidate Model B (HistGradientBoostingRegressor) on the merged training set."""
        run_dir = Path(data_info["run_dir"])
        model_path = run_dir / "model_b_hist_gb.joblib"

        train_model(
            data_path=data_info["merged_data_path"],
            output_path=model_path,
            model_name="hist_gb",
            random_state=RANDOM_STATE,
        )

        return {
            "candidate_id": "model_b",
            "model_name": "hist_gb",
            "model_family": "HistGradientBoostingRegressor",
            "model_path": str(model_path),
            "run_dir": str(run_dir),
            "train_rows": int(data_info["total_rows"]),
            "random_state": RANDOM_STATE,
        }

    @task
    def evaluate_candidates(
        rf_info: Dict[str, Any],
        hgb_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate both candidate models on eval_holdout.csv and return lightweight summaries."""
        eval_path = DATA_DIR / "eval_holdout.csv"
        if not eval_path.exists():
            raise FileNotFoundError(f"Missing evaluation holdout dataset: {eval_path}")

        candidate_summaries = []
        for cand in (rf_info, hgb_info):
            run_dir = Path(cand["run_dir"])
            metrics_path = run_dir / f"{cand['candidate_id']}_metrics.json"
            metrics = evaluate_model(
                model_path=cand["model_path"],
                eval_path=eval_path,
                metrics_path=metrics_path,
                model_version="candidate",
                model_family=cand["model_family"],
                random_state=RANDOM_STATE,
            )
            candidate_summaries.append(
                {
                    "candidate_id": cand["candidate_id"],
                    "model_name": cand["model_name"],
                    "model_family": cand["model_family"],
                    "model_path": cand["model_path"],
                    "metrics_path": str(metrics_path),
                    "eval_rows": int(metrics["eval_rows"]),
                    "rmse": float(metrics["rmse"]),
                    "mae": float(metrics["mae"]),
                    "r2": float(metrics["r2"]),
                    "trained_at": str(metrics["trained_at"]),
                }
            )

        best_candidate = max(
            candidate_summaries,
            key=lambda item: (item["r2"], -item["rmse"]),
        )

        logger.info(
            "Best challenger: %s (%s) -> RMSE=%.4f | MAE=%.4f | R2=%.4f",
            best_candidate["candidate_id"],
            best_candidate["model_family"],
            best_candidate["rmse"],
            best_candidate["mae"],
            best_candidate["r2"],
        )

        return {
            "eval_path": str(eval_path),
            "candidates": candidate_summaries,
            "best_candidate": best_candidate,
        }

    @task.branch
    def compare_champion_and_challenger(eval_summary: Dict[str, Any]) -> str:
        """Gate promotion: require best R² >= 0.78 and ΔR² >= 0.005 over current champion."""
        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        if not champion_metrics_path.exists():
            raise FileNotFoundError(
                f"Active champion metadata not found at {champion_metrics_path}. "
                "Train and evaluate Champion v1.0.0 before running this DAG."
            )

        champion_metrics = json.loads(champion_metrics_path.read_text(encoding="utf-8"))
        champion_r2 = float(champion_metrics["r2"])
        champion_version = str(champion_metrics["model_version"])
        champion_family = str(champion_metrics["model_family"])

        best = eval_summary["best_candidate"]
        best_r2 = float(best["r2"])
        delta_r2 = best_r2 - champion_r2

        meets_min_r2 = best_r2 >= MIN_PROMOTION_R2
        meets_delta = delta_r2 >= MIN_R2_IMPROVEMENT

        logger.info(
            "Champion [%s v%s] R2=%.4f vs Best Challenger [%s] R2=%.4f (Delta R2=%+.4f) | "
            "Thresholds: R2>=%.2f (%s), Delta>=%.3f (%s)",
            champion_family,
            champion_version,
            champion_r2,
            best["model_family"],
            best_r2,
            delta_r2,
            MIN_PROMOTION_R2,
            meets_min_r2,
            MIN_R2_IMPROVEMENT,
            meets_delta,
        )

        if meets_min_r2 and meets_delta:
            logger.info("Promotion gate PASSED -> routing to promote_challenger.")
            return "promote_challenger"

        logger.info("Promotion gate NOT met -> routing to keep_current_champion.")
        return "keep_current_champion"

    @task
    def promote_challenger(**context: Any) -> Dict[str, Any]:
        """Archive current champion and promote winning challenger to artifacts/champion/."""
        ti = context["ti"]
        eval_summary: Dict[str, Any] = ti.xcom_pull(task_ids="evaluate_candidates")
        best = eval_summary["best_candidate"]

        champion_model_path = CHAMPION_DIR / "model.joblib"
        champion_metrics_path = CHAMPION_DIR / "metrics.json"

        old_metrics = json.loads(champion_metrics_path.read_text(encoding="utf-8"))
        old_version = str(old_metrics["model_version"])
        old_r2 = float(old_metrics["r2"])

        # Archive existing champion artifacts into artifacts/archive/v<old_version>/
        archive_target = ARCHIVE_DIR / f"v{old_version}"
        archive_target.mkdir(parents=True, exist_ok=True)
        if champion_model_path.exists():
            shutil.copy2(champion_model_path, archive_target / "model.joblib")
        if champion_metrics_path.exists():
            shutil.copy2(champion_metrics_path, archive_target / "metrics.json")

        # Promote winning challenger model and write incremented semantic version metadata
        new_version = _increment_major_version(old_version)
        promoted_at = datetime.now(timezone.utc).isoformat()
        CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best["model_path"], champion_model_path)

        new_metrics: Dict[str, Any] = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": int(best["eval_rows"]),
            "rmse": round(float(best["rmse"]), 4),
            "mae": round(float(best["mae"]), 4),
            "r2": round(float(best["r2"]), 4),
            "random_state": RANDOM_STATE,
            "trained_at": best["trained_at"],
            "promoted_at": promoted_at,
            "previous_version": old_version,
            "r2_improvement": round(float(best["r2"]) - old_r2, 4),
        }
        champion_metrics_path.write_text(
            json.dumps(new_metrics, indent=2),
            encoding="utf-8",
        )

        logger.info(
            "Archived Champion v%s to %s and promoted %s as Champion v%s "
            "(RMSE=%.4f, MAE=%.4f, R2=%.4f, Delta R2=%+.4f).",
            old_version,
            archive_target,
            best["model_family"],
            new_version,
            new_metrics["rmse"],
            new_metrics["mae"],
            new_metrics["r2"],
            new_metrics["r2_improvement"],
        )

        return {
            "decision": "promoted",
            "previous_version": old_version,
            "new_version": new_version,
            "model_family": best["model_family"],
            "rmse": new_metrics["rmse"],
            "mae": new_metrics["mae"],
            "r2": new_metrics["r2"],
            "r2_improvement": new_metrics["r2_improvement"],
            "archive_dir": str(archive_target),
            "champion_model_path": str(champion_model_path),
            "champion_metrics_path": str(champion_metrics_path),
        }

    @task
    def keep_current_champion(**context: Any) -> Dict[str, Any]:
        """Log comparison details and preserve the existing champion without modification."""
        ti = context["ti"]
        eval_summary: Dict[str, Any] = ti.xcom_pull(task_ids="evaluate_candidates")
        best = eval_summary["best_candidate"]

        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        champion_metrics = json.loads(champion_metrics_path.read_text(encoding="utf-8"))
        champion_r2 = float(champion_metrics["r2"])
        best_r2 = float(best["r2"])
        delta_r2 = round(best_r2 - champion_r2, 4)

        reasons = []
        if best_r2 < MIN_PROMOTION_R2:
            reasons.append(f"best R2 ({best_r2:.4f}) < minimum ({MIN_PROMOTION_R2:.2f})")
        if (best_r2 - champion_r2) < MIN_R2_IMPROVEMENT:
            reasons.append(
                f"delta R2 ({delta_r2:+.4f}) < required improvement ({MIN_R2_IMPROVEMENT:.3f})"
            )
        reason_str = "; ".join(reasons) or "promotion criteria not met"

        logger.info(
            "Keeping active Champion [%s v%s] (R2=%.4f). Best challenger [%s] (R2=%.4f) "
            "not promoted because: %s. artifacts/champion/ was not modified.",
            champion_metrics["model_family"],
            champion_metrics["model_version"],
            champion_r2,
            best["model_family"],
            best_r2,
            reason_str,
        )

        return {
            "decision": "kept_current_champion",
            "active_version": str(champion_metrics["model_version"]),
            "active_model_family": str(champion_metrics["model_family"]),
            "champion_r2": champion_r2,
            "best_challenger_family": best["model_family"],
            "best_challenger_r2": best_r2,
            "r2_delta": delta_r2,
            "reason": reason_str,
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(**context: Any) -> Dict[str, Any]:
        """Join task summarizing candidate metrics, branch decision, and active champion."""
        ti = context["ti"]
        eval_summary: Dict[str, Any] = ti.xcom_pull(task_ids="evaluate_candidates") or {}
        promoted_result = ti.xcom_pull(task_ids="promote_challenger")
        kept_result = ti.xcom_pull(task_ids="keep_current_champion")

        outcome = promoted_result if promoted_result is not None else kept_result
        active_metrics = json.loads(
            (CHAMPION_DIR / "metrics.json").read_text(encoding="utf-8")
        )

        logger.info("=== PropVal Retraining Pipeline Summary ===")
        for cand in eval_summary.get("candidates", []):
            logger.info(
                "Candidate %-28s | RMSE=%.4f | MAE=%.4f | R2=%.4f",
                cand["model_family"],
                cand["rmse"],
                cand["mae"],
                cand["r2"],
            )
        logger.info(
            "Branch outcome: %s | Active Champion: %s v%s (RMSE=%.4f, MAE=%.4f, R2=%.4f)",
            outcome.get("decision") if isinstance(outcome, dict) else "unknown",
            active_metrics["model_family"],
            active_metrics["model_version"],
            active_metrics["rmse"],
            active_metrics["mae"],
            active_metrics["r2"],
        )

        return {
            "decision": outcome.get("decision") if isinstance(outcome, dict) else "unknown",
            "active_model_version": active_metrics["model_version"],
            "active_model_family": active_metrics["model_family"],
            "active_rmse": active_metrics["rmse"],
            "active_mae": active_metrics["mae"],
            "active_r2": active_metrics["r2"],
            "summary_logged_at": datetime.now(timezone.utc).isoformat(),
        }

    data_info = merge_and_validate_data()
    rf_info = train_random_forest(data_info)
    hgb_info = train_hist_gb(data_info)
    eval_summary = evaluate_candidates(rf_info, hgb_info)
    branch_decision = compare_champion_and_challenger(eval_summary)

    promoted = promote_challenger()
    kept = keep_current_champion()
    summary = log_pipeline_summary()

    branch_decision >> [promoted, kept] >> summary


retrain_and_promote_pipeline()
