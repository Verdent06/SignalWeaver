# SignalWeaver

![Python](https://img.shields.io/badge/python-3.9+-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![React](https://img.shields.io/badge/frontend-React%20%2B%20TS-61dafb)
![License](https://img.shields.io/badge/license-educational-green)

Financial **research assistant**: multi-signal scoring (fundamentals + macro + news sentiment) with a transparent breakdown and an LLM-generated research rationale.

**Not investment advice.** The product, UI, and prompts never emit buy / sell / hold recommendations or position-sizing language — only “here’s what the signals say and why.”

Formerly *FinGPT Research Assistant*. The core analysis modules (`analysis/`, `data/`, `models/`) are wrapped by a new FastAPI + LangGraph + Postgres/pgvector + React stack branded **SignalWeaver**.

---

## Table of Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Existing analysis assets](#existing-analysis-assets)
- [Project structure](#project-structure)
- [Quick start (local)](#quick-start-local)
- [Docker](#docker)
- [API](#api)
- [Frontend](#frontend)
- [Instrumentation](#instrumentation)
- [CI & deploy](#ci--deploy)
- [Honesty notes (metrics & models)](#honesty-notes-metrics--models)
- [License](#license)

---

## What it does

Given a ticker (e.g. `AAPL`), SignalWeaver:

1. **Fetch** — fundamentals (yfinance), macro (FRED), news (Finnhub)
2. **Classify** — news sentiment via MPNet embeddings + sklearn logistic regression (optional LLM article channel)
3. **Embed** — store article embeddings in Postgres + **pgvector** (768-d, matching `all-mpnet-base-v2`)
4. **Score** — composite research score from config weights (calibrated offline via `analysis/train_weights.py`)
5. **Explain** — natural-language rationale under a hard research-only system prompt (no advice framing)

Results are persisted for history and semantic search.

---

## Architecture

```
┌─────────────────┐      ┌──────────────────┐      ┌─────────────────┐
│  React + TS      │─────▶│  FastAPI backend  │─────▶│  PostgreSQL      │
│  frontend         │◀─────│  (async)          │◀─────│  + pgvector      │
└─────────────────┘      └────────┬─────────┘      └─────────────────┘
                                    │
                                    ▼
                          ┌──────────────────┐
                          │  LangGraph agent  │
                          │  Fetch→Classify→  │
                          │  Embed→Score→     │
                          │  Explain          │
                          └────────┬─────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
            fundamentals    MPNet + LogReg     regression
            + FRED macro    (+ optional LLM)    weights (config)
```

| Layer | Role |
|--------|------|
| `backend/` | SignalWeaver FastAPI app, LangGraph pipeline, services, DB |
| `frontend/` | React + TypeScript UI (dashboard, history, semantic search) |
| `analysis/` | Original scoring / sentiment / macro / weight training |
| `data/` | Finnhub, Yahoo, PhraseBank, sentiment cache |
| `models/` | MPNet embedder, clf pickle loader, optional GGUF LLM |
| `api/` | Legacy FastAPI shell (superseded by `backend/`) |
| `main.py` | Legacy CLI entrypoint |

---

## Existing analysis assets

Wrapped as services — not rewritten from scratch:

- **Fundamentals** — earnings, valuation, momentum, analyst, sector, maturity (`analysis/fundamentals.py`)
- **Macro** — FRED UNRATE / CPI / FEDFUNDS (`analysis/macro.py`)
- **Sentiment** — `sentence-transformers/all-mpnet-base-v2` (**768-d**) + `models/trained_financial_clf.pkl` (sklearn `LogisticRegression`); optional local GGUF via `llama-cpp-python`
- **Composite weights** — `analysis/train_weights.py` + `data/training_data.csv` → `config/config.json`
- **Dataset prep** — `scripts/prepare_dataset.py` (PhraseBank → Alpaca-style JSONL)

---

## Project structure

```
├── backend/
│   ├── main.py                 # FastAPI app + lifespan
│   ├── agents/                 # LangGraph pipeline + explain prompt
│   ├── api/routes/             # /analyze, /history, /search, /tickers
│   ├── services/               # fundamentals, sentiment, regression, embeddings
│   ├── db/                     # SQLAlchemy models + SQL migration
│   └── core/                   # config, logging, metrics
├── frontend/                   # Vite + React + TS + recharts
├── analysis/                   # Core research math (unchanged logic)
├── data/                       # External data handlers
├── models/                     # Embedder / clf / LLM loaders + artifacts
├── tests/                      # CI smoke tests (no GPU required)
├── .github/workflows/ci.yml
├── docker-compose.yml          # db + api + web
├── Dockerfile                  # API (CPU embeddings, USE_LLM=false)
├── render.yaml / fly.toml      # Deploy blueprints
├── requirements.txt            # Full local stack (incl. llama-cpp)
├── requirements-docker.txt     # Container stack (CPU torch, no llama)
├── requirements-ci.txt         # Fast CI deps
└── logs/metrics/               # JSONL instrumentation (gitignored contents)
```

---

## Quick start (local)

### Prerequisites

- Python 3.9+ (3.11 recommended)
- Node 22+ (frontend)
- Docker (Postgres + pgvector)
- `.env` from `.env.example` with `FRED_API_KEY`, `FINNHUB_API_KEY`
- Local artifacts (gitignored): `models/trained_financial_clf.pkl`; optional GGUF via `LLAMA_MODEL_PATH`

### 1. Database

```bash
docker compose up -d db
# Postgres on localhost:5433  (user/pass/db: signalweaver)
```

### 2. Backend

```bash
# from repo root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Apple Silicon: keep embeddings on CPU to avoid Metal OOM with the GGUF LLM
export EMBEDDING_DEVICE=cpu
# Optional: export USE_LLM=false   or   LLAMA_N_GPU_LAYERS=0

.venv/bin/uvicorn backend.main:app --reload --port 8000
```

Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### 3. Frontend

```bash
cd frontend
npm ci
npm run dev
```

UI: [http://localhost:5173](http://localhost:5173) (Vite proxies API calls to `:8000`)

### Legacy CLI

```bash
python main.py
```

---

## Docker

Full stack (API + nginx UI + Postgres):

```bash
docker compose up --build
# UI  http://localhost:8080
# API http://localhost:8000/health
```

- API image uses **CPU** embeddings and `USE_LLM=false` by default (reliable packaging; GGUF not required in the image).
- First API build is slow (PyTorch + sentence-transformers).
- Mount or bake `models/trained_financial_clf.pkl` for full `/analyze` inside Docker.

---

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness; includes `models_ready` |
| `POST` | `/analyze/{ticker}` | Full LangGraph pipeline |
| `GET` | `/history/{ticker}` | Past scores from Postgres |
| `GET` | `/search?q=` | Semantic search over stored news (`ticker`, `max_distance` optional) |
| `GET` | `/tickers/recent` | Recently scored tickers (popular seeds if empty) |

Responses are research-framed (composite score + component breakdown + rationale + disclaimer). No recommendation labels.

---

## Frontend

React + TypeScript (Vite):

- **Landing** — ticker input + recent/popular chips
- **Dashboard** — composite score, signal breakdown chart, research rationale
- **History** — score over time for a ticker
- **Semantic search** — visible pgvector demo over stored news

---

## Instrumentation

Metrics append automatically to `logs/metrics/metrics_YYYY-MM-DD.jsonl`:

- `/analyze` endpoint latency
- LangGraph per-node timing (`fetch`, `classify`, `embed`, `score`, `explain`)
- Classifier batch / per-article timing
- pgvector search latency + result count (when `/search` is used)
- Errors with cause / type

**Rule:** resume numbers come from these logs (or held-out eval scripts), never from memory. If a metric isn’t logged, it isn’t claimed.

---

## CI & deploy

**CI** (`.github/workflows/ci.yml` on push/PR):

- Frontend: `npm ci` + production build
- Backend: install `requirements-ci.txt` + `pytest`
- Docker API image build on `main`/`master`

**Deploy blueprints:**

- [Render](https://render.com) — `render.yaml`
- [Fly.io](https://fly.io) — `fly.toml`

Set secrets: `DATABASE_URL` (pgvector-capable Postgres), `FRED_API_KEY`, `FINNHUB_API_KEY`.

---

## Honesty notes (metrics & models)

- **Sentiment classifier in this repo** is MPNet (**768-d**) + sklearn `LogisticRegression`, not an in-repo LoRA Llama-3.1 fine-tune. Do not claim LoRA accuracy unless that artifact and held-out eval exist separately.
- **Early bring-up logs** (see Phase 6 review) included one successful end-to-end `AAPL` analyze and several handled failures (ticker upsert race, Finnhub/session errors, Metal GPU OOM). That is not yet a production p50/p99 sample — collect more runs before quoting latency percentiles on a resume.
- **pgvector dimension** is **768** (verified against the trained clf), not 384.

---

## License

Personal and educational use. For commercial use, contact the author.
