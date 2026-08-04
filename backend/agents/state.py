"""Shared LangGraph state for the SignalWeaver research pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from typing_extensions import TypedDict


class ResearchState(TypedDict, total=False):
    ticker: str
    company_name: Optional[str]
    sector: Optional[str]

    fundamentals: Dict[str, Any]
    fundamental_score: float
    macro_score: float
    macro_indicators: Dict[str, float]

    articles: List[Dict[str, Any]]
    article_results: List[Dict[str, Any]]
    mpnet_score: float
    llm_score: float
    sentiment_score: float
    article_count: int

    embeddings_stored: int

    breakdown: Dict[str, Any]
    rationale: str

    # Populated on hard failures inside a node (route maps to HTTP error).
    error: Optional[str]
