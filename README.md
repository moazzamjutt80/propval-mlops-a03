# propval-mlops-a03

PropVal Analytics — End-to-End MLOps system for California Housing valuation using Apache Airflow (Astronomer Astro), FastAPI, and AWS Free Tier.

## Milestone 1: Workflow Orchestration (Apache Airflow with Astro)

### Prerequisites
- Python 3.11+ (tested with Python 3.14 and Astro Runtime `3.4-1`)
- Docker Desktop (WSL 2 backend on Windows) or Docker Engine on Linux
- Astronomer Astro CLI (`astro`)

### 1. Install Local Dependencies & Generate Dataset Splits
```bash
pip install -r requirements.txt
python include/ml/load_data.py --output-dir data --seed 42
```

This creates four deterministic (`random_state=42`) CSV partitions in `data/`:
- `data/baseline_train.csv` (12,384 rows, 60%)
- `data/new_batch.csv` (4,128 rows, 20%)
- `data/eval_holdout.csv` (2,064 rows, 10%)
- `data/incoming_scoring.csv` (2,064 rows, 10%, features only)

### 2. Train & Evaluate Baseline Champion v1.0.0 (Ridge)
```bash
python include/ml/train.py \
  --data-path data/baseline_train.csv \
  --model-name ridge \
  --output-path artifacts/champion/model.joblib \
  --seed 42

python include/ml/evaluate.py \
  --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 \
  --model-family Ridge \
  --seed 42
```

### 3. Validate & Launch Local Apache Airflow (Astro Runtime 3)
```bash
astro dev parse
astro dev pytest
astro dev start
```

Open the Airflow 3 UI at `http://localhost:8080` (default credentials: `admin` / `admin`):
1. Unpause and trigger **`retrain_and_promote_pipeline`** (`@daily`):
   - Merges & validates `baseline_train.csv` + `new_batch.csv`
   - Trains `RandomForestRegressor` (Model A) and `HistGradientBoostingRegressor` (Model B) in parallel (`random_state=42`)
   - Evaluates both on `data/eval_holdout.csv`
   - Branches via `@task.branch`: promotes `HistGradientBoostingRegressor` to `v2.0.0` (`R² >= 0.78` and `ΔR² >= 0.005`), archiving `v1.0.0` into `artifacts/archive/v1.0.0/`
   - Runs `log_pipeline_summary` (`TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS`)
2. Unpause and trigger **`batch_scoring_pipeline`** (`0 */6 * * *`):
   - Validates active champion model, metadata, and `data/incoming_scoring.csv`
   - Generates predictions and fans out to write `artifacts/predictions/batch_<run_id>.csv` and `artifacts/batch_stats.json`
3. Controlled Failure & Retry Recovery Test (DAG 2):
   - Temporarily rename `data/incoming_scoring.csv` to `data/incoming_scoring.csv.bak`
   - Trigger `batch_scoring_pipeline` and observe the 2 automatic retries failing in `check_inputs_and_model`
   - Restore `data/incoming_scoring.csv.bak` back to `data/incoming_scoring.csv`
   - Trigger a clean recovery run and confirm all tasks succeed

Stop the Airflow stack when finished:
```bash
astro dev stop
```
