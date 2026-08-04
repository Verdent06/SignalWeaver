"""GET /search?q= — semantic search over stored news via pgvector."""

from __future__ import annotations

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
    db: AsyncSession = Depends(get_db),
) -> SearchResponse:
    embedding_svc = request.app.state.embedding_service
    try:
        hits = await embedding_svc.semantic_search(db, q, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Search failed: {exc}") from exc

    return SearchResponse(
        query=q,
        result_count=len(hits),
        results=[SearchHit(**h) for h in hits],
    )
