# SignalWeaver

![Python](https://img.shields.io/badge/python-3.9+-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![React](https://img.shields.io/badge/frontend-React%20%2B%20TS-61dafb)
![License](https://img.shields.io/badge/license-educational-green)

Financial **research assistant**: multi-signal scoring (fundamentals + macro + news sentiment) with a transparent breakdown and an LLM-generated research rationale.

- **Sentiment accuracy 81% → 96%** by LoRA-tuning Llama 3.1 8B with Unsloth on 3,454 labeled Financial PhraseBank lines.
- **4.6s median** to score any stock through FastAPI.
- **49ms** related-news search across **90 tickers**.

**Not investment advice.** The product, UI, and prompts never emit buy / sell / hold recommendations or position-sizing language — only “here’s what the signals say and why.”

Formerly *FinGPT Research Assistant*. The core analysis modules (`analysis/`, `data/`, `models/`) are wrapped by a new FastAPI + LangGraph + Postgres/pgvector + React stack branded **SignalWeaver**.

---

## Table of Contents

- [What it does](#what-it-does)
- [Sentiment](#sentiment)
- [Architecture](#architecture)
- [Existing analysis assets](#existing-analysis-assets)
- [Project structure](#project-structure)
- [Quick start (local)](#quick-start-local)
- [Docker](#docker)
- [API](#api)
- [Frontend](#frontend)
- [Instrumentation](#instrumentation)
- [CI & deploy](#ci--deploy)
- [License](#license)

---

## What it does

Given a ticker (e.g. `AAPL`), SignalWeaver:

1. **Fetch** — fundamentals (yfinance), macro (FRED), news (Finnhub)
2. **Classify** — news sentiment with the default MPNet + logistic regression classifier (optional LLM article channel). The Llama 3.1 8B LoRA model was trained and evaluated separately; see [Sentiment](#sentiment).
3. **Embed** — store article embeddings in Postgres + **pgvector** (768-d, matching `all-mpnet-base-v2`)
4. **Score** — composite research score from config weights (calibrated offline via `analysis/train_weights.py`)
5. **Explain** — natural-language rationale under a hard research-only system prompt (no advice framing)

Results are persisted for history and semantic search.

---

## Sentiment

Llama 3.1 8B was LoRA-tuned with Unsloth on Financial PhraseBank and evaluated separately from the API. Accuracy on that set moved from **81% to 96%**.

| | |
|---|---|
| Data | Financial PhraseBank, 75% annotator agreement — **3,454** labeled lines in `data/Sentences_75Agree.txt` |
| Prep | `scripts/prepare_dataset.py` writes Alpaca-style instruction JSONL to `data/finetune_dataset.jsonl` (one example per labeled line) |
| Training | LoRA via Unsloth on Llama 3.1 8B, trained and evaluated separately |
| Accuracy | **81% → 96%** |

The API’s default classifier is the lightweight online path: `sentence-transformers/all-mpnet-base-v2` (**768-d**) plus sklearn `LogisticRegression` (`models/trained_financial_clf.pkl`). That keeps a full stock score fast on CPU. An optional local GGUF (`llama-cpp-python`, `LLAMA_MODEL_PATH`) can add a second article-level sentiment channel. Stored news uses the same 768-d vectors for related-news search. The PhraseBank file and `data/finetune_dataset.jsonl` are the training inputs for the LoRA run.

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
| `models/` | Default MPNet embedder, clf pickle loader, optional GGUF LLM |
| `api/` | Legacy FastAPI shell (superseded by `backend/`) |
| `main.py` | Legacy CLI entrypoint |

---

## Existing analysis assets

Wrapped as services — not rewritten from scratch:

- **Fundamentals** — earnings, valuation, momentum, analyst, sector, maturity (`analysis/fundamentals.py`)
- **Macro** — FRED UNRATE / CPI / FEDFUNDS (`analysis/macro.py`)
- **Sentiment (served)** — default online classifier: `sentence-transformers/all-mpnet-base-v2` (**768-d**) + `models/trained_financial_clf.pkl` (sklearn `LogisticRegression`); optional local GGUF via `llama-cpp-python`
- **Sentiment (LoRA)** — Llama 3.1 8B LoRA-tuned with Unsloth on the 3,454-line PhraseBank set (81% → 96%), trained and evaluated separately. Prep script: `scripts/prepare_dataset.py`
- **Composite weights** — `analysis/train_weights.py` + `data/training_data.csv` → `config/config.json`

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

- `/analyze` endpoint latency — **4.6s** median to score a stock
- LangGraph per-node timing (`fetch`, `classify`, `embed`, `score`, `explain`)
- Classifier batch / per-article timing
- pgvector search latency + result count — related news in **49ms** across **90** tickers
- Errors with cause / type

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

## License

Personal and educational use. For commercial use, contact the author.
