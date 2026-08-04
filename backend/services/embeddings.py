"""
Embedding storage + semantic search via pgvector.

Uses the same MPNet embedder as the sentiment classifier path so stored
vectors are comparable to classifier inputs (768-d).
"""

from __future__ import annotations

from typing import Any, Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.core.metrics import timed
from backend.db.models import NewsEmbedding, Ticker


class EmbeddingService:
    def __init__(self, embedder: Any):
        self.embedder = embedder
        self.dim = get_settings().embedding_dim

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        with timed("service.embed_batch", n=len(texts)) as meta:
            vectors = self.embedder.encode(list(texts), show_progress_bar=False)
            meta["embedding_dim"] = int(len(vectors[0])) if len(vectors) else self.dim
            # Guard: refuse to store wrong-dim vectors into VECTOR(768) column.
            if len(vectors) and len(vectors[0]) != self.dim:
                raise ValueError(
                    f"Embedder returned dim {len(vectors[0])}, expected {self.dim}"
                )
            return [v.tolist() for v in vectors]

    async def ensure_ticker(
        self,
        session: AsyncSession,
        ticker: str,
        name: str | None = None,
        sector: str | None = None,
    ) -> None:
        existing = await session.get(Ticker, ticker.upper())
        if existing is None:
            session.add(Ticker(ticker=ticker.upper(), name=name, sector=sector))
        else:
            if name:
                existing.name = name
            if sector:
                existing.sector = sector

    async def store_news_embeddings(
        self,
        session: AsyncSession,
        ticker: str,
        articles: list[dict],
    ) -> int:
        texts = [
            f"{a.get('title', '')}. {a.get('description', '')}".strip()
            for a in articles
        ]
        texts = [t for t in texts if t and t != "."]
        if not texts:
            return 0

        vectors = self.embed_texts(texts)
        rows = [
            NewsEmbedding(ticker=ticker.upper(), source_text=t, embedding=v)
            for t, v in zip(texts, vectors)
        ]
        session.add_all(rows)
        return len(rows)

    async def semantic_search(
        self,
        session: AsyncSession,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Cosine-distance search over news_embeddings.
        pgvector's <=> is cosine distance when using vector_cosine_ops.
        """
        with timed("pgvector.search", query_len=len(query), limit=limit) as meta:
            qvec = self.embed_texts([query])[0]
            # Bind vector as string literal pgvector accepts: '[0.1,0.2,...]'
            vec_literal = "[" + ",".join(str(float(x)) for x in qvec) + "]"
            stmt = text(
                """
                SELECT id, ticker, source_text, created_at,
                       (embedding <=> CAST(:qvec AS vector)) AS distance
                FROM news_embeddings
                ORDER BY embedding <=> CAST(:qvec AS vector)
                LIMIT :lim
                """
            )
            result = await session.execute(
                stmt, {"qvec": vec_literal, "lim": limit}
            )
            rows = result.mappings().all()
            meta["result_count"] = len(rows)
            return [
                {
                    "id": r["id"],
                    "ticker": r["ticker"],
                    "source_text": r["source_text"],
                    "created_at": r["created_at"].isoformat()
                    if r["created_at"]
                    else None,
                    "distance": float(r["distance"]),
                }
                for r in rows
            ]
