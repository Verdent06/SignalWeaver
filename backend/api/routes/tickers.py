"""GET /tickers/recent — recently scored tickers for the landing page."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.session import get_db
from backend.models.schemas import RecentTicker, RecentTickersResponse

router = APIRouter(tags=["tickers"])

# Static seeds so the landing page is usable before any analyzes exist.
POPULAR_TICKERS = [
    {"ticker": "AAPL", "name": "Apple", "sector": "Technology"},
    {"ticker": "MSFT", "name": "Microsoft", "sector": "Technology"},
    {"ticker": "NVDA", "name": "NVIDIA", "sector": "Technology"},
    {"ticker": "JPM", "name": "JPMorgan", "sector": "Financials"},
    {"ticker": "XOM", "name": "Exxon Mobil", "sector": "Energy"},
]


@router.get("/tickers/recent", response_model=RecentTickersResponse)
async def recent_tickers(
    request: Request,
    limit: int = Query(12, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
) -> RecentTickersResponse:
    embedding_svc = request.app.state.embedding_service
    if embedding_svc is None:
        rows = []
    else:
        try:
            rows = await embedding_svc.recent_tickers(db, limit=limit)
        except Exception:
            rows = []

    if not rows:
        rows = [
            {
                "ticker": t["ticker"],
                "name": t["name"],
                "sector": t["sector"],
                "composite_score": None,
                "computed_at": None,
            }
            for t in POPULAR_TICKERS
        ]

    return RecentTickersResponse(tickers=[RecentTicker(**r) for r in rows])
