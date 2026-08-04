"""
Sentiment service — wraps the existing MPNet + sklearn LogReg classifier
and optional LLM article sentiment (GGUF via llama-cpp).

Honesty note for resume/architecture claims:
  What exists in-repo is NOT a LoRA-fine-tuned Llama-3.1-8B classifier.
  The deterministic path is sentence-transformers/all-mpnet-base-v2 (768-d)
  + LogisticRegression pickle (models/trained_financial_clf.pkl).
  Claim only what held-out eval of THAT path actually measured.
"""

from __future__ import annotations

import time
from typing import Any

from analysis.mpnet_sentiment import mpnet_analyzer
from analysis.score_calculator import get_hybrid_sentiment
from backend.core.metrics import log_metric, timed
from data.news_handler import fetch_company_news
from data.yahoo_handler import get_stock_info
from utils.helpers import extract_company_name


class SentimentService:
    def __init__(self, clf: Any, embedder: Any, llm: Any | None = None):
        self.clf = clf
        self.embedder = embedder
        self.llm = llm

    def fetch_news(self, ticker: str) -> tuple[str, list[dict]]:
        info, _ = get_stock_info(ticker.upper())
        company_name = extract_company_name(info.get("longName", ticker))
        with timed("service.fetch_news", ticker=ticker.upper()) as meta:
            articles = fetch_company_news(ticker.upper(), company_name)
            meta["article_count"] = len(articles)
        return company_name, articles

    def classify_articles(self, articles: list[dict], ticker: str) -> list[dict]:
        """
        Run MPNet+LogReg per article and log per-item inference time.
        This is the cost/latency signal analogous to CaseStudyPrep's VAD bullet.
        """
        if not articles:
            return []

        label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        per_article_ms: list[float] = []
        results: list[dict] = []

        # mpnet_analyzer batches; time the whole call then attribute mean per item.
        with timed(
            "service.classifier_batch",
            ticker=ticker.upper(),
            article_count=len(articles),
        ) as meta:
            t0 = time.perf_counter()
            results = mpnet_analyzer(articles, self.clf, self.embedder, label_map)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            per_item = elapsed_ms / max(len(articles), 1)
            meta["per_article_ms_mean"] = round(per_item, 2)
            per_article_ms.append(per_item)

        log_metric(
            "classifier.inference_per_article_ms",
            ticker=ticker.upper(),
            mean_ms=round(sum(per_article_ms) / len(per_article_ms), 2),
            n=len(articles),
        )
        return results

    def hybrid_sentiment(
        self, articles: list[dict], ticker: str
    ) -> dict[str, Any]:
        """Full hybrid path (MPNet + optional LLM), wrapping get_hybrid_sentiment."""
        if not articles:
            return {
                "mpnet_score": 0.0,
                "llm_score": 0.0,
                "combined_score": 0.0,
                "combined_label": "Neutral",
                "num_articles": 0,
                "article_results": [],
            }

        # Time MPNet path once (do not also call classify_articles — that would
        # double-run the classifier and inflate latency metrics).
        with timed(
            "service.classifier_batch",
            ticker=ticker.upper(),
            article_count=len(articles),
        ) as clf_meta:
            t0 = time.perf_counter()
            label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
            article_results = mpnet_analyzer(
                articles, self.clf, self.embedder, label_map
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            clf_meta["per_article_ms_mean"] = round(
                elapsed_ms / max(len(articles), 1), 2
            )

        log_metric(
            "classifier.inference_per_article_ms",
            ticker=ticker.upper(),
            mean_ms=clf_meta["per_article_ms_mean"],
            n=len(articles),
        )

        with timed(
            "service.hybrid_sentiment",
            ticker=ticker.upper(),
            article_count=len(articles),
        ) as meta:
            # get_hybrid_sentiment re-runs MPNet internally today; acceptable for
            # Phase 1 wrap. Phase 2 LangGraph Classify node should call MPNet once
            # and pass scores forward to avoid duplicate work.
            hybrid = get_hybrid_sentiment(
                articles,
                ticker.upper(),
                clf=self.clf,
                embedder=self.embedder,
                llm_instance=self.llm,
            )
            meta["mpnet_score"] = float(hybrid["mpnet_score"])
            meta["llm_score"] = float(hybrid["llm_score"])
            meta["combined_score"] = float(hybrid["combined_score"])

        hybrid["num_articles"] = len(articles)
        hybrid["article_results"] = article_results
        return hybrid
