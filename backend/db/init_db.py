"""Apply SQL migrations. Prefer running via docker entrypoint or `python -m backend.db.init_db`."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from backend.db.models import Base
from backend.db.session import engine

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


async def init_db(async_engine: AsyncEngine | None = None) -> None:
    """
    Create extension + tables.

    Uses SQLAlchemy metadata create_all for ORM parity, then runs the SQL
    migration for indexes/extension that ORM alone may not cover cleanly.
    """
    eng = async_engine or engine
    async with eng.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    # Apply raw SQL migration for IVFFlat index (idempotent IF NOT EXISTS).
    sql_path = MIGRATIONS_DIR / "001_init.sql"
    if sql_path.exists():
        raw = sql_path.read_text(encoding="utf-8")
        # Skip statements already handled; run index creates that may no-op.
        async with eng.begin() as conn:
            for stmt in _split_statements(raw):
                if not stmt.strip():
                    continue
                try:
                    await conn.execute(text(stmt))
                except Exception as exc:
                    # Empty-table IVFFlat create can fail on some pgvector versions;
                    # log and continue — cosine search still works via sequential scan.
                    logger.warning("Migration statement skipped/failed: %s (%s)", stmt[:80], exc)

    logger.info("Database schema ready")


def _split_statements(sql: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        buf.append(line)
        if stripped.endswith(";"):
            parts.append("\n".join(buf))
            buf = []
    if buf:
        parts.append("\n".join(buf))
    return parts


if __name__ == "__main__":
    import asyncio

    from backend.core.logging import setup_logging

    setup_logging()
    asyncio.run(init_db())
