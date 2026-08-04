"""
LangGraph research pipeline — Phase 2.

Nodes: Fetch → Classify → Embed → Score → Explain

Why LangGraph (vs a plain function chain): explicit node boundaries so we can
log per-node latency as first-class metrics. That makes "built an agentic
pipeline" specific (node timings in logs/metrics) rather than a vague claim.

Classify uses the in-repo MPNet + LogReg path (not LoRA — see sentiment service).
Explain enforces research-assistant framing in prompt + post-filter.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.explain import generate_explain_rationale
from backend.agents.state import ResearchState
from backend.core.metrics import log_metric, timed
from backend.db.models import Score
from backend.services.regression import apply_composite_weights

if TYPE_CHECKING:
    from backend.services.embeddings import EmbeddingService
    from backend.services.sentiment import SentimentService

logger = logging.getLogger(__name__)


@dataclass
class PipelineContext:
    """Runtime deps injected via RunnableConfig.configurable['ctx']."""

    sentiment: "SentimentService"
    embeddings: "EmbeddingService"
    db: AsyncSession
    llm: Any = None


def _ctx(config: Optional[RunnableConfig]) -> PipelineContext:
    if not config:
        raise RuntimeError("Missing RunnableConfig for research graph")
    configurable = config.get("configurable") or {}
    ctx = configurable.get("ctx")
    if ctx is None:
        raise RuntimeError("PipelineContext missing from config.configurable['ctx']")
    return ctx


def _aggregate_sentiment(
    mpnet_results: list,
    llm_scores: list,
) -> dict:
    from utils.config_loader import CONFIG

    mpnet_score = (
        float(np.mean([n["sentiment_score"] for n in mpnet_results]))
        if mpnet_results
        else 0.0
    )
    llm_score = float(np.mean(llm_scores)) if llm_scores else 0.0
    split = CONFIG.get("sentiment_split", {"mpnet": 0.5, "llm": 0.5})
    combined = float(split.get("mpnet", 0.5)) * mpnet_score + float(
        split.get("llm", 0.5)
    ) * llm_score
    return {
        "mpnet_score": mpnet_score,
        "llm_score": llm_score,
        "sentiment_score": combined,
    }


def build_research_graph():
    """Compile once at app startup; pass PipelineContext per invoke."""

    async def fetch_node(state: ResearchState, config: RunnableConfig) -> dict:
        # Lazy imports: keep graph compile importable without full ML/data stack.
        from backend.services import fundamentals as fund_svc
        from data.yahoo_handler import get_stock_info
        from utils.helpers import extract_company_name

        ticker = state["ticker"].upper()
        with timed("langgraph.node.fetch", ticker=ticker) as meta:
            try:
                info, _ = await asyncio.to_thread(get_stock_info, ticker)
                company_name = extract_company_name(info.get("longName", ticker))
                sector = info.get("sector", "Unknown")

                fund = await asyncio.to_thread(fund_svc.fetch_fundamentals, ticker)

                try:
                    macro = await asyncio.to_thread(fund_svc.fetch_macro)
                    macro_score = float(macro["macro_score"])
                    macro_indicators = macro.get("indicators", {})
                except Exception as exc:
                    logger.warning("Macro fetch failed in fetch node: %s", exc)
                    log_metric(
                        "error",
                        cause="langgraph.fetch.macro",
                        ticker=ticker,
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                    macro_score = 0.0
                    macro_indicators = {}

                ctx = _ctx(config)
                company_from_news, articles = await asyncio.to_thread(
                    ctx.sentiment.fetch_news, ticker
                )
                company_name = company_name or company_from_news

                meta["article_count"] = len(articles)
                meta["fundamental_score"] = fund["fundamental_score"]
                return {
                    "ticker": ticker,
                    "company_name": company_name,
                    "sector": sector,
                    "fundamentals": fund["components"],
                    "fundamental_score": float(fund["fundamental_score"]),
                    "macro_score": macro_score,
                    "macro_indicators": macro_indicators,
                    "articles": articles,
                    "article_count": len(articles),
                }
            except Exception as exc:
                log_metric(
                    "error",
                    cause="langgraph.node.fetch",
                    ticker=ticker,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                return {"error": f"fetch failed: {exc}"}

    async def classify_node(state: ResearchState, config: RunnableConfig) -> dict:
        """
        MPNet+LogReg once, then optional LLM article channel.
        Avoids Phase-1 double MPNet by not calling get_hybrid_sentiment.
        """
        if state.get("error"):
            return {}
        ticker = state["ticker"]
        articles = state.get("articles") or []
        ctx = _ctx(config)

        with timed(
            "langgraph.node.classify",
            ticker=ticker,
            article_count=len(articles),
        ) as meta:
            if not articles:
                meta["mpnet_score"] = 0.0
                return {
                    "article_results": [],
                    "mpnet_score": 0.0,
                    "llm_score": 0.0,
                    "sentiment_score": 0.0,
                    "article_count": 0,
                }

            from analysis.mpnet_sentiment import mpnet_analyzer

            label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
            # Cap batch size so encode + LLM don't spike peak RAM/VRAM together.
            articles_for_clf = articles[:40]

            def _mpnet():
                return mpnet_analyzer(
                    articles_for_clf,
                    ctx.sentiment.clf,
                    ctx.sentiment.embedder,
                    label_map,
                )

            import time as _time

            t0 = _time.perf_counter()
            article_results = await asyncio.to_thread(_mpnet)
            mpnet_ms = (_time.perf_counter() - t0) * 1000
            per_article_ms = round(mpnet_ms / max(len(articles_for_clf), 1), 2)
            log_metric(
                "classifier.inference_per_article_ms",
                ticker=ticker,
                mean_ms=per_article_ms,
                n=len(articles_for_clf),
                source="langgraph.classify",
            )

            llm_scores: list = []
            if ctx.llm is not None:
                from analysis.llm_sentiment import LLMSentimentAnalyzer
                from data.sentiment_cache import get_cached_sentiment, update_cache

                analyzer = LLMSentimentAnalyzer(ctx.llm)

                def _llm_channel():
                    scores = []
                    # Cap LLM article calls for latency + Metal memory pressure.
                    for article in articles_for_clf[:8]:
                        text_key = (
                            f"{article.get('title', '')}. "
                            f"{article.get('description', '')}"
                        )
                        cached = get_cached_sentiment(text_key)
                        if cached:
                            scores.append(
                                cached["score"] * cached.get("confidence", 1.0)
                            )
                        else:
                            result = analyzer.analyze_single_article(article)
                            update_cache(text_key, result)
                            scores.append(
                                result["sentiment_score"]
                                * result.get("confidence", 1.0)
                            )
                    return scores

                llm_scores = await asyncio.to_thread(_llm_channel)

            agg = _aggregate_sentiment(article_results, llm_scores)
            meta["mpnet_score"] = agg["mpnet_score"]
            meta["llm_score"] = agg["llm_score"]
            meta["sentiment_score"] = agg["sentiment_score"]
            meta["llm_articles_scored"] = len(llm_scores)
            meta["mpnet_batch_ms"] = round(mpnet_ms, 2)
            meta["mpnet_per_article_ms"] = per_article_ms
            meta["articles_classified"] = len(articles_for_clf)

            return {
                "article_results": article_results,
                "mpnet_score": agg["mpnet_score"],
                "llm_score": agg["llm_score"],
                "sentiment_score": agg["sentiment_score"],
                "article_count": len(articles),
                # Embed only what we classified — same texts, bounded GPU/CPU work.
                "articles": articles_for_clf,
            }

    async def embed_node(state: ResearchState, config: RunnableConfig) -> dict:
        if state.get("error"):
            return {}
        ticker = state["ticker"]
        ctx = _ctx(config)
        articles = state.get("articles") or []

        with timed(
            "langgraph.node.embed",
            ticker=ticker,
            article_count=len(articles),
        ) as meta:
            await ctx.embeddings.ensure_ticker(
                ctx.db,
                ticker,
                name=state.get("company_name"),
                sector=state.get("sector"),
            )
            stored = await ctx.embeddings.store_news_embeddings(
                ctx.db, ticker, articles
            )
            # Commit embeddings so /search can see them even if later nodes fail.
            await ctx.db.commit()
            meta["embeddings_stored"] = stored
            return {"embeddings_stored": stored}

    async def score_node(state: ResearchState, config: RunnableConfig) -> dict:
        if state.get("error"):
            return {}
        ticker = state["ticker"]
        with timed("langgraph.node.score", ticker=ticker) as meta:
            breakdown = apply_composite_weights(
                fundamentals=state.get("fundamentals") or {},
                sentiment_combined=float(state.get("sentiment_score") or 0.0),
                macro_score=float(state.get("macro_score") or 0.0),
                mpnet_score=float(state.get("mpnet_score") or 0.0),
                llm_score=float(state.get("llm_score") or 0.0),
            )
            meta["composite_score"] = breakdown["composite_score"]
            return {"breakdown": breakdown}

    async def explain_node(state: ResearchState, config: RunnableConfig) -> dict:
        if state.get("error"):
            return {}
        ticker = state["ticker"]
        ctx = _ctx(config)
        breakdown = state.get("breakdown") or {}

        with timed("langgraph.node.explain", ticker=ticker) as meta:
            rationale = await asyncio.to_thread(
                generate_explain_rationale,
                ctx.llm,
                ticker,
                breakdown,
                state.get("company_name"),
                state.get("sector"),
                int(state.get("article_count") or 0),
            )
            meta["rationale_chars"] = len(rationale)

            # Persist score row after rationale exists (full research record).
            score_row = Score(
                ticker=ticker,
                fundamental_score=breakdown.get("fundamental_score"),
                sentiment_score=breakdown.get("sentiment_score"),
                mpnet_score=breakdown.get("mpnet_score"),
                llm_score=breakdown.get("llm_score"),
                macro_score=breakdown.get("macro_score"),
                composite_score=breakdown.get("composite_score"),
                rationale=rationale,
            )
            ctx.db.add(score_row)
            await ctx.db.commit()

            return {"rationale": rationale}

    graph = StateGraph(ResearchState)
    graph.add_node("fetch", fetch_node)
    graph.add_node("classify", classify_node)
    graph.add_node("embed", embed_node)
    graph.add_node("score", score_node)
    graph.add_node("explain", explain_node)

    def _after_fetch(state: ResearchState) -> str:
        # Fail fast: do not burn classifier/LLM time if fetch already failed.
        return END if state.get("error") else "classify"

    graph.add_edge(START, "fetch")
    graph.add_conditional_edges("fetch", _after_fetch, {"classify": "classify", END: END})
    graph.add_edge("classify", "embed")
    graph.add_edge("embed", "score")
    graph.add_edge("score", "explain")
    graph.add_edge("explain", END)

    return graph.compile()
