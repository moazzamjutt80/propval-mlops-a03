# PropVal Analytics — Lean Non-Root FastAPI Backend Container
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=artifacts/champion/model.joblib \
    METADATA_PATH=artifacts/champion/metrics.json \
    BATCH_STATS_PATH=artifacts/batch_stats.json \
    PREDICTION_LOG_PATH=artifacts/prediction_log.jsonl \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    INFERENCE_MODE=local

WORKDIR /app

# Install pinned backend dependencies (exclude Streamlit UI to keep image lean)
COPY requirements.txt ./
RUN grep -Ev '^(streamlit)==' requirements.txt > /tmp/requirements-backend.txt \
    && pip install --no-cache-dir -r /tmp/requirements-backend.txt \
    && rm -f /tmp/requirements-backend.txt

# Create dedicated non-root user
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

# Copy backend source and champion artifacts with non-root ownership
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser include/ ./include/
COPY --chown=appuser:appuser artifacts/champion/ ./artifacts/champion/
COPY --chown=appuser:appuser artifacts/batch_stats.jso[n] ./artifacts/

RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app/artifacts

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000}"]
