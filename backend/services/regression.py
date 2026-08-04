"""
Composite scoring — wraps config weights + train_weights.py regression outputs.

The offline regression (analysis/train_weights.py) writes weights into
config/config.json. At request time we apply those weights; we do not
re-fit on live traffic (that would contaminate any future held-out eval).

Framing: returns a composite *research score* and component breakdown.
Never emits buy/sell/hold recommendations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.score_calculator import calculate_fundamental_score
from backend.core.metrics import timed
from utils.config_loader import CONFIG


def apply_composite_weights(
    fundamentals: dict[str, Any],
    sentiment_combined: float,
    macro_score: float | None = None,
    mpnet_score: float | None = None,
    llm_score: float | None = None,
) -> dict[str, float]:
    """
    Apply config weights to produce a clipped composite in [-1, 1].

    Why config weights rather than live re-fit: train_weights.py is the
    offline calibration step; request-time must stay deterministic and
    evaluation-safe (no train/test leakage from production traffic).
    """
    with timed("service.regression_score") as meta:
        weights = CONFIG.get("weights", {})
        fund_score = float(calculate_fundamental_score(fundamentals))

        w_fund = float(weights.get("fundamentals", 0.6))
        w_sent = float(weights.get("sentiment", 0.4))
        w_macro = float(weights.get("macro", 0.0))

        composite = w_fund * fund_score + w_sent * float(sentiment_combined)
        if macro_score is not None and w_macro > 0:
            # Re-normalize so weights still sum sensibly when macro is present.
            total = w_fund + w_sent + w_macro
            composite = (
                (w_fund / total) * fund_score
                + (w_sent / total) * float(sentiment_combined)
                + (w_macro / total) * float(macro_score)
            )

        composite = float(np.clip(composite, -1, 1))
        meta["composite_score"] = composite

        return {
            "fundamental_score": fund_score,
            "sentiment_score": float(sentiment_combined),
            "mpnet_score": float(mpnet_score) if mpnet_score is not None else 0.0,
            "llm_score": float(llm_score) if llm_score is not None else 0.0,
            "macro_score": float(macro_score) if macro_score is not None else 0.0,
            "composite_score": composite,
            "weights_applied": {
                "fundamentals": w_fund,
                "sentiment": w_sent,
                "macro": w_macro,
            },
        }


def build_research_rationale(
    ticker: str,
    breakdown: dict[str, float],
    company_name: str | None = None,
    sector: str | None = None,
    article_count: int = 0,
) -> str:
    """
    Deterministic Phase-1 rationale (no LLM).

    Explicitly research-framed: describes what the signals say, not what
    to do. Phase 2 Explain node will replace this with an LLM call under
    the same non-advice system prompt constraint.
    """
    name = company_name or ticker
    sector_bit = f" ({sector})" if sector else ""
    parts = [
        f"Research summary for {name}{sector_bit}:",
        f"Composite research score is {breakdown['composite_score']:.3f} "
        f"(range -1 to +1; positive = net constructive signal mix).",
        f"Fundamentals contributed {breakdown['fundamental_score']:.3f}; "
        f"aggregated news sentiment {breakdown['sentiment_score']:.3f} "
        f"(MPNet channel {breakdown['mpnet_score']:.3f}, "
        f"LLM channel {breakdown['llm_score']:.3f}); "
        f"macro context {breakdown['macro_score']:.3f}.",
        f"News sample size: {article_count} article(s).",
        "This is a multi-signal research breakdown, not investment advice "
        "and not a buy, sell, or hold recommendation.",
    ]
    return " ".join(parts)
