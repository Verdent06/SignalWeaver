"""
Embedding storage + semantic search via pgvector.

Uses the same MPNet embedder as the sentiment classifier path so stored
vectors are comparable to classifier inputs (768-d).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from sqlalchemy import select, text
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
        """
        Upsert ticker row.

        Why upsert (not get-then-insert): React StrictMode and double-clicks can
        fire two /analyze calls in parallel; both race on INSERT and hit
        tickers_pkey UniqueViolationError. ON CONFLICT makes that safe.
        """
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        ticker_u = ticker.upper()
        stmt = pg_insert(Ticker).values(
            ticker=ticker_u, name=name, sector=sector
        )
        updates = {}
        if name:
            updates["name"] = name
        if sector:
            updates["sector"] = sector
        if updates:
            stmt = stmt.on_conflict_do_update(
                index_elements=[Ticker.ticker],
                set_=updates,
            )
        else:
            stmt = stmt.on_conflict_do_nothing(index_elements=[Ticker.ticker])
        await session.execute(stmt)

    async def store_news_embeddings(
        self,
        session: AsyncSession,
        ticker: str,
        articles: list[dict],
    ) -> int:
        """
        Store embeddings for new article texts only.
        Exact-text dedupe per ticker avoids bloating the IVFFlat/HNSW index
        when the same Finnhub articles are re-analyzed.
        """
        texts = [
            f"{a.get('title', '')}. {a.get('description', '')}".strip()
            for a in articles
        ]
        texts = [t for t in texts if t and t != "."]
        if not texts:
            return 0

        ticker_u = ticker.upper()
        existing = await session.execute(
            select(NewsEmbedding.source_text).where(NewsEmbedding.ticker == ticker_u)
        )
        already = {row[0] for row in existing.all()}
        new_texts = [t for t in texts if t not in already]
        if not new_texts:
            return 0

        vectors = self.embed_texts(new_texts)
        rows = [
            NewsEmbedding(ticker=ticker_u, source_text=t, embedding=v)
            for t, v in zip(new_texts, vectors)
        ]
        session.add_all(rows)
        return len(rows)

    async def semantic_search(
        self,
        session: AsyncSession,
        query: str,
        limit: int = 10,
        ticker: Optional[str] = None,
        max_distance: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """
        Cosine-distance search over news_embeddings.
        pgvector <=> is cosine distance under vector_cosine_ops;
        similarity = 1 - distance (1 = identical direction).
        """
        with timed(
            "pgvector.search",
            query_len=len(query),
            limit=limit,
            ticker_filter=ticker.upper() if ticker else None,
        ) as meta:
            qvec = self.embed_texts([query])[0]
            vec_literal = "[" + ",".join(str(float(x)) for x in qvec) + "]"

            # Fetch a buffer when filtering by distance so LIMIT still fills.
            fetch_n = limit * 3 if max_distance is not None else limit
            params: dict[str, Any] = {"qvec": vec_literal, "lim": fetch_n}

            ticker_clause = ""
            if ticker:
                ticker_clause = "AND ticker = :ticker"
                params["ticker"] = ticker.upper()

            stmt = text(
                f"""
                SELECT id, ticker, source_text, created_at,
                       (embedding <=> CAST(:qvec AS vector)) AS distance
                FROM news_embeddings
                WHERE 1=1 {ticker_clause}
                ORDER BY embedding <=> CAST(:qvec AS vector)
                LIMIT :lim
                """
            )
            result = await session.execute(stmt, params)
            rows = result.mappings().all()

            hits: list[dict[str, Any]] = []
            for r in rows:
                distance = float(r["distance"])
                if max_distance is not None and distance > max_distance:
                    continue
                hits.append(
                    {
                        "id": r["id"],
                        "ticker": r["ticker"],
                        "source_text": r["source_text"],
                        "created_at": r["created_at"].isoformat()
                        if r["created_at"]
                        else None,
                        "distance": distance,
                        # Cosine similarity on unit vectors ≈ 1 - cosine distance
                        "similarity": round(1.0 - distance, 4),
                    }
                )
                if len(hits) >= limit:
                    break

            meta["result_count"] = len(hits)
            if hits:
                meta["top_similarity"] = hits[0]["similarity"]
            return hits

    async def recent_tickers(
        self, session: AsyncSession, limit: int = 12
    ) -> list[dict[str, Any]]:
        """Tickers with the most recent score rows — for landing 'recent' chips."""
        with timed("pgvector.recent_tickers", limit=limit) as meta:
            stmt = text(
                """
                SELECT DISTINCT ON (s.ticker)
                    s.ticker,
                    t.name,
                    t.sector,
                    s.composite_score,
                    s.computed_at
                FROM scores s
                LEFT JOIN tickers t ON t.ticker = s.ticker
                ORDER BY s.ticker, s.computed_at DESC
                """
            )
            # DISTINCT ON requires ORDER BY ticker first; re-sort in Python by time.
            result = await session.execute(stmt)
            rows = list(result.mappings().all())
            rows.sort(
                key=lambda r: r["computed_at"] or "",
                reverse=True,
            )
            out = [
                {
                    "ticker": r["ticker"],
                    "name": r["name"],
                    "sector": r["sector"],
                    "composite_score": float(r["composite_score"])
                    if r["composite_score"] is not None
                    else None,
                    "computed_at": r["computed_at"].isoformat()
                    if r["computed_at"]
                    else None,
                }
                for r in rows[:limit]
            ]
            meta["result_count"] = len(out)
            return out
