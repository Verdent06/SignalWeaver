"""
Wraps analysis/fundamentals.py and analysis/macro.py.

Does not rewrite scoring formulas — those already have verified behavior.
"""

from __future__ import annotations

from typing import Any

from analysis.fundamentals import get_fundamentals
from analysis.macro import calc_macro_score, get_macro_info
from analysis.score_calculator import calculate_fundamental_score
from backend.core.metrics import timed


def fetch_fundamentals(ticker: str) -> dict[str, Any]:
    with timed("service.fundamentals", ticker=ticker.upper()) as meta:
        data = get_fundamentals(ticker.upper())
        score = calculate_fundamental_score(data)
        meta["fundamental_score"] = float(score)
        return {
            "ticker": ticker.upper(),
            "components": data,
            "fundamental_score": float(score),
        }


def fetch_macro() -> dict[str, Any]:
    with timed("service.macro") as meta:
        indicators = get_macro_info()
        # Convert numpy scalars to plain floats for JSON/DB.
        clean = {k: float(v) for k, v in indicators.items()}
        score = float(calc_macro_score(clean))
        meta["macro_score"] = score
        return {"indicators": clean, "macro_score": score}
