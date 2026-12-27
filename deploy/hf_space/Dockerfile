# syntax=docker/dockerfile:1
# Build from repository root:
#   docker build -f deploy/hf_space/Dockerfile -t verifiable-rag-hf-demo .
#   docker run --rm -p 7860:7860 verifiable-rag-hf-demo
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    RAG_FACT_STORE=on

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/hf_space/requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy source code, synonym/entity configs, precomputed examples, and Space app
# (never bake .env, API keys, PDFs, or Qdrant binaries into the image)
COPY src/ /app/src/
COPY config/ /app/config/
COPY demo/examples.json /app/demo/examples.json
COPY deploy/hf_space/app.py /app/hf_app.py

# Hugging Face Spaces standard non-root UID 1000
RUN useradd -m -u 1000 user \
    && mkdir -p /app/data /app/logs \
    && chown -R user:user /app

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["uvicorn", "hf_app:app", "--host", "0.0.0.0", "--port", "7860"]
