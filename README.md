# propval-mlops-a03

PropVal Analytics — End-to-End MLOps system for California Housing valuation using Apache Airflow (Astronomer Astro), FastAPI, Streamlit, Docker, and AWS Free Tier.

## Repository Structure
- `dags/`: Airflow 3 TaskFlow DAGs (`retrain_and_promote_pipeline.py`, `batch_scoring_pipeline.py`)
- `include/ml/`: Data partitioning, validation/preprocessing, training, and evaluation modules
- `app/`: Production FastAPI backend (`main.py`, `schemas.py`)
- `frontend/`: Slim HTTP-only Streamlit web card (`app.py`)
- `client/`: Automated endpoint verification suite (`test_client.py`)
- `Dockerfile` & `.dockerignore`: Lean non-root `python:3.11-slim` backend container
- `.env.example`: Environment variable configuration template

---

## Milestone 1: Workflow Orchestration (Apache Airflow with Astro)

### 1. Install Dependencies & Generate Dataset Splits
```bash
pip install -r requirements.txt
python include/ml/load_data.py --output-dir data --seed 42
```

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
*(Note: The Astro Runtime 3 `Dockerfile` is in the Milestone 1 commit; from Milestone 2 onward, `Dockerfile` packages the FastAPI backend.)*
```bash
astro dev parse
astro dev pytest
astro dev start
```

Open `http://localhost:8080` (`admin` / `admin`):
1. Trigger `retrain_and_promote_pipeline` (`@daily`) to promote `HistGradientBoostingRegressor` to `v2.0.0` and archive `v1.0.0` in `artifacts/archive/v1.0.0/`.
2. Trigger `batch_scoring_pipeline` (`0 */6 * * *`) to generate `artifacts/predictions/batch_<run_id>.csv` and `artifacts/batch_stats.json`.
3. Stop Airflow with `astro dev stop`.

---

## Milestone 2: Local Model Serving, Slim Frontend & Containerization

### 1. Configure Environment Variables (Optional)
```bash
cp .env.example .env
```
Defaults work out of the box (`INFERENCE_MODE=local`, `MODEL_PATH=artifacts/champion/model.joblib`, `METADATA_PATH=artifacts/champion/metrics.json`, `API_BASE_URL=http://127.0.0.1:8000`).

### 2. Launch FastAPI Backend Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 3. Launch Slim Streamlit Frontend (Second Terminal)
```bash
streamlit run frontend/app.py --server.port 8501
```
Open `http://localhost:8501`. The frontend communicates strictly over HTTP with `API_BASE_URL` and never imports `joblib`.

### 4. Run Automated Verification Client
```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

### 5. Sample Payload Generator & Quick `curl` Check
```bash
python -c "from sklearn.datasets import fetch_california_housing; import json; d=fetch_california_housing(); print(json.dumps(dict(zip(d.feature_names, map(float, d.data[0])))))"
```

### 6. Build & Verify Lean Non-Root Docker Container Locally
```bash
docker build -t propval-api:2.0.0 .
docker run --rm -p 8000:8000 propval-api:2.0.0
```
In another terminal, verify the running container:
```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```
