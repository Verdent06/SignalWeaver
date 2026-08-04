# syntax=docker/dockerfile:1
# SignalWeaver API — CPU embeddings, LLM off by default (see USE_LLM).
FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMBEDDING_DEVICE=cpu \
    USE_LLM=false \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --upgrade pip && pip install -r requirements-docker.txt

COPY backend ./backend
COPY analysis ./analysis
COPY data ./data
COPY models ./models
COPY utils ./utils
COPY config ./config
COPY scripts ./scripts

# clf pickle may be absent in git; image still boots for /health.
# Mount or COPY models/trained_financial_clf.pkl for full /analyze.

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
