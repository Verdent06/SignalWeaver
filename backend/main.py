"""
SignalWeaver FastAPI application.

Phase 2: LangGraph Fetch → Classify → Embed → Score → Explain, with
per-node metrics. Existing analysis/ modules remain the source of truth
for fundamentals, MPNet sentiment, and composite weights.
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is on sys.path so analysis/, data/, models/ import.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.agents.graph import build_research_graph  # noqa: E402
from backend.api.routes import analyze, history, search, tickers  # noqa: E402
from backend.core.config import get_settings  # noqa: E402
from backend.core.logging import setup_logging  # noqa: E402
from backend.core.metrics import log_metric  # noqa: E402
from backend.db.init_db import init_db  # noqa: E402
from backend.services.embeddings import EmbeddingService  # noqa: E402
from backend.services.sentiment import SentimentService  # noqa: E402

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.debug)
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)

    # Soft-load models so Docker/CI can boot /health without local GGUF/pickle.
    embedder = None
    clf = None
    llm = None
    try:
        from models import clf_handler, llm_handler, mpnet_embedder

        try:
            embedder = mpnet_embedder.get_embedder(settings.embedding_model)
        except Exception as exc:
            logger.error("Embedder load failed: %s", exc)
            log_metric(
                "startup.embedder",
                ok=False,
                error_type=type(exc).__name__,
                error=str(exc),
            )

        try:
            clf = clf_handler.load_trained_clf()
        except Exception as exc:
            logger.error("Classifier load failed: %s", exc)
            log_metric(
                "startup.clf",
                ok=False,
                error_type=type(exc).__name__,
                error=str(exc),
            )

        if settings.use_llm:
            try:
                llm = llm_handler.load_llm()
            except Exception as exc:
                logger.error("LLM load failed: %s", exc)
                llm = None
    except Exception as exc:
        logger.error("Model package import failed: %s", exc)

    app.state.embedder = embedder
    app.state.clf = clf
    app.state.llm = llm
    app.state.sentiment_service = (
        SentimentService(clf=clf, embedder=embedder, llm=llm)
        if embedder is not None and clf is not None
        else None
    )
    app.state.embedding_service = (
        EmbeddingService(embedder=embedder) if embedder is not None else None
    )
    app.state.research_graph = build_research_graph()
    app.state.models_ready = embedder is not None and clf is not None

    try:
        await init_db()
        log_metric("startup.db_ready", ok=True)
    except Exception as exc:
        logger.error("DB init failed (persistence/search will error): %s", exc)
        log_metric(
            "startup.db_ready",
            ok=False,
            error_type=type(exc).__name__,
            error=str(exc),
        )

    log_metric(
        "startup.models_loaded",
        use_llm=bool(llm),
        models_ready=app.state.models_ready,
        pipeline="langgraph",
    )
    yield

    if llm is not None and hasattr(llm, "close"):
        llm.close()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Financial research assistant: multi-signal scoring with transparent "
            "breakdown. Not investment advice — no buy/sell/hold recommendations."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(analyze.router)
    app.include_router(history.router)
    app.include_router(search.router)
    app.include_router(tickers.router)

    @app.get("/health")
    async def health():
        models_ready = getattr(app.state, "models_ready", False)
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "models_ready": models_ready,
        }

    return app


app = create_app()
