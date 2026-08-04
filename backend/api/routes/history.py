"""GET /history/{ticker} — past computed scores from Postgres."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.metrics import timed
from backend.db.models import Score
from backend.db.session import get_db
from backend.models.schemas import HistoryItem, HistoryResponse

router = APIRouter(tags=["history"])


@router.get("/history/{ticker}", response_model=HistoryResponse)
async def history_for_ticker(
    ticker: str,
    limit: int = Query(50, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> HistoryResponse:
    ticker = ticker.upper().strip()
    with timed("history.query", ticker=ticker, limit=limit) as meta:
        stmt = (
            select(Score)
            .where(Score.ticker == ticker)
            .order_by(Score.computed_at.desc())
            .limit(limit)
        )
        result = await db.execute(stmt)
        rows = result.scalars().all()
        meta["result_count"] = len(rows)

    if not rows:
        # Empty history is valid (never analyzed); not a 404.
        return HistoryResponse(ticker=ticker, scores=[])

    return HistoryResponse(
        ticker=ticker,
        scores=[
            HistoryItem(
                id=r.id,
                ticker=r.ticker,
                computed_at=r.computed_at,
                fundamental_score=r.fundamental_score,
                sentiment_score=r.sentiment_score,
                mpnet_score=r.mpnet_score,
                llm_score=r.llm_score,
                macro_score=r.macro_score,
                composite_score=r.composite_score,
                rationale=r.rationale,
            )
            for r in rows
        ],
    )
