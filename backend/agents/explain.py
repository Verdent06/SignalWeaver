"""
Explain-node rationale generation.

Non-negotiable product rule: research assistant framing only.
Never emit buy/sell/hold, position sizing, or "you should" language.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from backend.services.regression import build_research_rationale

logger = logging.getLogger(__name__)

EXPLAIN_SYSTEM = """You are SignalWeaver, a financial *research assistant*.

Your job is to explain what the multi-signal research scores say and why,
in clear plain language. You are NOT an investment advisor.

Hard rules (never violate):
- Do NOT give buy, sell, or hold recommendations.
- Do NOT use words: buy, sell, hold, overweight, underweight, long, short,
  allocate, position size, target price, or "you should".
- Do NOT tell the reader what action to take with money or shares.
- Describe signals and evidence only (fundamentals, news sentiment, macro).
- Keep the rationale under 120 words.
- End with: "This is research signal context, not investment advice."
"""


def _build_user_prompt(
    ticker: str,
    company_name: Optional[str],
    sector: Optional[str],
    breakdown: Dict[str, Any],
    article_count: int,
) -> str:
    name = company_name or ticker
    return (
        f"Ticker: {ticker}\n"
        f"Company: {name}\n"
        f"Sector: {sector or 'Unknown'}\n"
        f"Composite research score (-1..+1): {breakdown.get('composite_score', 0):.3f}\n"
        f"Fundamentals: {breakdown.get('fundamental_score', 0):.3f}\n"
        f"News sentiment (combined): {breakdown.get('sentiment_score', 0):.3f}\n"
        f"  MPNet channel: {breakdown.get('mpnet_score', 0):.3f}\n"
        f"  LLM channel: {breakdown.get('llm_score', 0):.3f}\n"
        f"Macro: {breakdown.get('macro_score', 0):.3f}\n"
        f"News articles scored: {article_count}\n\n"
        "Write a research rationale describing what these signals indicate "
        "and which components drove the composite. Follow the hard rules."
    )


_ADVICE_PATTERN = re.compile(
    r"\b(buy|sell|hold|overweight|underweight|allocate|long|short|"
    r"target price|you should|position size)\b",
    re.IGNORECASE,
)


def _sanitize_rationale(text: str) -> str:
    """Strip accidental advice phrasing; fall back if model ignores constraints."""
    cleaned = text.strip()
    if not cleaned or _ADVICE_PATTERN.search(cleaned):
        return ""
    if "not investment advice" not in cleaned.lower():
        cleaned = (
            cleaned.rstrip(".")
            + ". This is research signal context, not investment advice."
        )
    return cleaned


def generate_explain_rationale(
    llm: Any,
    ticker: str,
    breakdown: Dict[str, Any],
    company_name: Optional[str] = None,
    sector: Optional[str] = None,
    article_count: int = 0,
) -> str:
    """
    Prefer local GGUF completion under the research-only prompt.
    If LLM missing/fails/violates framing, use deterministic template.
    """
    fallback = build_research_rationale(
        ticker=ticker,
        breakdown=breakdown,
        company_name=company_name,
        sector=sector,
        article_count=article_count,
    )

    if llm is None:
        return fallback

    prompt = (
        f"### System:\n{EXPLAIN_SYSTEM}\n\n"
        f"### User:\n{_build_user_prompt(ticker, company_name, sector, breakdown, article_count)}\n\n"
        f"### Assistant:\n"
    )

    try:
        output = llm(
            prompt,
            max_tokens=220,
            stop=["###", "\n\n\n"],
            echo=False,
            temperature=0.2,
            top_p=0.9,
        )
        raw = output["choices"][0]["text"].strip()
        sanitized = _sanitize_rationale(raw)
        if sanitized:
            return sanitized
        logger.warning(
            "Explain LLM output failed advice filter for %s; using template",
            ticker,
        )
    except Exception as exc:
        logger.warning("Explain LLM failed for %s: %s", ticker, exc)

    return fallback
