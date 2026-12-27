# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    RAG_DB_PATH=/app/data/qdrant_db \
    RAG_API_LOG_PATH=/app/logs/api_calls.jsonl

WORKDIR /app

# Install curl for container healthcheck and clean apt metadata to keep image slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid pulling CUDA/cuDNN wheels on non-GPU containers,
# then install remaining Python dependencies for optimal Docker layer caching
COPY requirements.lock /app/requirements.lock
RUN pip install --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" \
    && pip install --no-cache-dir -r /app/requirements.lock

# Copy only application source code & entity config (never bake .env, API keys, or Qdrant DB into image)
COPY src/ /app/src/
COPY config/ /app/config/

# Prepare mount points and run as non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/qdrant_db /app/logs /app/.cache/huggingface \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--no-access-log"]
