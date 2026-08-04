"""Pydantic response schemas — research framing only, no advice labels."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ScoreBreakdown(BaseModel):
    fundamental_score: float
    sentiment_score: float
    mpnet_score: float = 0.0
    llm_score: float = 0.0
    macro_score: float = 0.0
    composite_score: float
    weights_applied: dict[str, float] = Field(default_factory=dict)


class AnalyzeResponse(BaseModel):
    ticker: str
    company_name: str | None = None
    sector: str | None = None
    breakdown: ScoreBreakdown
    rationale: str
    article_count: int = 0
    # Explicit product framing for API consumers / interview demos
    disclaimer: str = (
        "Research assistant output only. Not investment advice. "
        "No buy, sell, or hold recommendation is implied."
    )


class HistoryItem(BaseModel):
    id: int
    ticker: str
    computed_at: datetime
    fundamental_score: float | None
    sentiment_score: float | None
    mpnet_score: float | None
    llm_score: float | None
    macro_score: float | None
    composite_score: float | None
    rationale: str | None


class HistoryResponse(BaseModel):
    ticker: str
    scores: list[HistoryItem]


class SearchHit(BaseModel):
    id: int
    ticker: str
    source_text: str
    created_at: str | None
    distance: float
    similarity: float = 0.0


class SearchResponse(BaseModel):
    query: str
    result_count: int
    ticker_filter: str | None = None
    results: list[SearchHit]


class RecentTicker(BaseModel):
    ticker: str
    name: str | None = None
    sector: str | None = None
    composite_score: float | None = None
    computed_at: str | None = None


class RecentTickersResponse(BaseModel):
    tickers: list[RecentTicker]


class ErrorDetail(BaseModel):
    detail: str
    error_type: str | None = None
