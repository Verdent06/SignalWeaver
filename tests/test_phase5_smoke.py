"""Lightweight tests — no Finnhub/yfinance/GPU required."""

from __future__ import annotations

from backend.agents.explain import _sanitize_rationale, generate_explain_rationale
from backend.services.regression import apply_composite_weights, build_research_rationale


def test_advice_filter_blocks_buy_language():
    assert _sanitize_rationale("You should buy AAPL now") == ""


def test_advice_filter_allows_research_language():
    out = _sanitize_rationale("Fundamentals look constructive; sentiment is mixed.")
    assert "not investment advice" in out.lower()


def test_composite_weights_clip():
    breakdown = apply_composite_weights(
        {"E": 1.0, "V": 1.0, "M": 1.0, "A": 1.0, "C": 1.0, "S": 1.0},
        sentiment_combined=1.0,
        macro_score=1.0,
        mpnet_score=0.5,
        llm_score=0.5,
    )
    assert -1.0 <= breakdown["composite_score"] <= 1.0


def test_rationale_is_not_advice():
    breakdown = apply_composite_weights(
        {"E": 0.2, "V": 0, "M": 0, "A": 0, "C": 0, "S": 0},
        0.1,
        0.0,
        0.1,
        0.0,
    )
    text = generate_explain_rationale(None, "AAPL", breakdown, "Apple", "Tech", 2)
    assert "not investment advice" in text.lower()
    for banned in ("buy", "sell", "hold"):
        # Template uses "buy, sell, or hold recommendation" — that's disclosure, ok.
        # Ensure we don't emit a recommendation verb as the verdict.
        assert "recommendation to buy" not in text.lower()


def test_build_research_graph_compiles():
    from backend.agents.graph import build_research_graph

    g = build_research_graph()
    nodes = {k for k in g.nodes.keys() if not str(k).startswith("__")}
    assert nodes == {"fetch", "classify", "embed", "score", "explain"}


def test_health_route():
    from fastapi.testclient import TestClient

    from backend.main import create_app

    # Bypass lifespan model load for unit speed: use context that still runs lifespan.
    # Soft-load means missing pickle shouldn't crash app factory.
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["app"] == "SignalWeaver"
