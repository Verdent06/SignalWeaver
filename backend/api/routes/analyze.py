"""POST /analyze/{ticker} — LangGraph research pipeline (Phase 2)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.graph import PipelineContext
from backend.core.metrics import log_metric, timed
from backend.db.session import get_db
from backend.models.schemas import AnalyzeResponse, ScoreBreakdown

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analyze"])


@router.post("/analyze/{ticker}", response_model=AnalyzeResponse)
async def analyze_ticker(
    ticker: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> AnalyzeResponse:
    """
    Expensive path: LangGraph Fetch → Classify → Embed → Score → Explain.

    Endpoint latency: analyze.endpoint_latency
    Per-node latency: langgraph.node.{fetch,classify,embed,score,explain}
    """
    ticker = ticker.upper().strip()
    graph = request.app.state.research_graph
    if (
        request.app.state.sentiment_service is None
        or request.app.state.embedding_service is None
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "ML models not loaded (missing clf pickle / embedder). "
                "API is up for /health; mount models/trained_financial_clf.pkl to enable analyze."
            ),
        )
    ctx = PipelineContext(
        sentiment=request.app.state.sentiment_service,
        embeddings=request.app.state.embedding_service,
        db=db,
        llm=request.app.state.llm,
    )

    with timed("analyze.endpoint_latency", ticker=ticker) as meta:
        try:
            result = await graph.ainvoke(
                {"ticker": ticker},
                config={"configurable": {"ctx": ctx}},
            )

            if result.get("error"):
                raise RuntimeError(result["error"])

            breakdown = result.get("breakdown") or {}
            if not breakdown:
                raise RuntimeError("Pipeline completed without a score breakdown")

            meta["article_count"] = result.get("article_count", 0)
            meta["embeddings_stored"] = result.get("embeddings_stored", 0)
            meta["composite_score"] = breakdown.get("composite_score")
            log_metric("analyze.ticker_completed", ticker=ticker, pipeline="langgraph")

            return AnalyzeResponse(
                ticker=ticker,
                company_name=result.get("company_name"),
                sector=result.get("sector"),
                breakdown=ScoreBreakdown(
                    fundamental_score=float(breakdown.get("fundamental_score", 0)),
                    sentiment_score=float(breakdown.get("sentiment_score", 0)),
                    mpnet_score=float(breakdown.get("mpnet_score", 0)),
                    llm_score=float(breakdown.get("llm_score", 0)),
                    macro_score=float(breakdown.get("macro_score", 0)),
                    composite_score=float(breakdown.get("composite_score", 0)),
                    weights_applied=breakdown.get("weights_applied") or {},
                ),
                rationale=result.get("rationale") or "",
                article_count=int(result.get("article_count") or 0),
            )
        except Exception as exc:
            log_metric(
                "error",
                cause="analyze",
                ticker=ticker,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise HTTPException(
                status_code=400,
                detail=f"Analysis failed for {ticker}: {exc}",
            ) from exc
