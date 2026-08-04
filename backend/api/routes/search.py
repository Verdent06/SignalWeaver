"""GET /search?q= — semantic search over stored news via pgvector."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.session import get_db
from backend.models.schemas import SearchHit, SearchResponse

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse)
async def semantic_search(
    request: Request,
    q: str = Query(..., min_length=1, max_length=2000, description="Search query"),
    limit: int = Query(10, ge=1, le=50),
    ticker: Optional[str] = Query(
        None, description="Optional ticker scope (e.g. AAPL)"
    ),
    max_distance: Optional[float] = Query(
        None,
        ge=0.0,
        le=2.0,
        description="Max cosine distance (lower = tighter). Typical useful band ~0.0–0.6",
    ),
    db: AsyncSession = Depends(get_db),
) -> SearchResponse:
    embedding_svc = request.app.state.embedding_service
    if embedding_svc is None:
        raise HTTPException(
            status_code=503,
            detail="Embedder not loaded; semantic search unavailable.",
        )
    try:
        hits = await embedding_svc.semantic_search(
            db,
            q,
            limit=limit,
            ticker=ticker,
            max_distance=max_distance,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Search failed: {exc}") from exc

    return SearchResponse(
        query=q,
        result_count=len(hits),
        ticker_filter=ticker.upper() if ticker else None,
        results=[SearchHit(**h) for h in hits],
    )
