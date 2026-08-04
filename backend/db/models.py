"""
SQLAlchemy models for SignalWeaver.

Embedding dim is 768 to match all-mpnet-base-v2 / trained_financial_clf.pkl
(n_features_in_=768). Do not assume 384 — that is MiniLM territory.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, ForeignKey, Integer, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from backend.core.config import get_settings


class Base(DeclarativeBase):
    pass


class Ticker(Base):
    __tablename__ = "tickers"

    ticker: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sector: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    scores: Mapped[List["Score"]] = relationship(back_populates="ticker_row")
    news_embeddings: Mapped[List["NewsEmbedding"]] = relationship(
        back_populates="ticker_row"
    )


class Score(Base):
    __tablename__ = "scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(Text, ForeignKey("tickers.ticker"), index=True)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    fundamental_score: Mapped[Optional[float]] = mapped_column(Float)
    sentiment_score: Mapped[Optional[float]] = mapped_column(Float)
    # MPNet channel alone (deterministic classifier path)
    mpnet_score: Mapped[Optional[float]] = mapped_column(Float)
    # LLM article-sentiment channel (not a buy/sell recommendation)
    llm_score: Mapped[Optional[float]] = mapped_column(Float)
    macro_score: Mapped[Optional[float]] = mapped_column(Float)
    composite_score: Mapped[Optional[float]] = mapped_column(Float)
    rationale: Mapped[Optional[str]] = mapped_column(Text)

    ticker_row: Mapped["Ticker"] = relationship(back_populates="scores")


class NewsEmbedding(Base):
    __tablename__ = "news_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(Text, ForeignKey("tickers.ticker"), index=True)
    source_text: Mapped[str] = mapped_column(Text)
    # Dimension bound at table-create time via settings; keep in sync with migration SQL.
    embedding = mapped_column(Vector(get_settings().embedding_dim))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    ticker_row: Mapped["Ticker"] = relationship(back_populates="news_embeddings")


class MetricEvent(Base):
    """Optional DB mirror of JSONL metrics for querying later; JSONL remains source of truth for resume drafting."""

    __tablename__ = "metric_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event: Mapped[str] = mapped_column(Text, index=True)
    payload: Mapped[str] = mapped_column(Text)  # JSON string
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
