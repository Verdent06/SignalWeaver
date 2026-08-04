"""SignalWeaver settings.

DATABASE_URL is required for persistence/search; analysis can still run
without it so local ML iteration is not blocked on Postgres.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root (FinGPT Research assistant/) — existing analysis/data/models live here.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SignalWeaver"
    app_version: str = "0.1.0"
    debug: bool = False

    # asyncpg DSN; default matches docker-compose.yml
    database_url: str = "postgresql+asyncpg://signalweaver:signalweaver@localhost:5433/signalweaver"

    # Must match sentence-transformers/all-mpnet-base-v2 (verified via clf n_features_in_=768).
    # Spec draft mentioned 384; that would be MiniLM — do not change without re-verifying.
    embedding_dim: int = 768
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"

    metrics_log_dir: Path = PROJECT_ROOT / "logs" / "metrics"
    fred_api_key: str | None = None
    finnhub_api_key: str | None = None
    llama_model_path: str | None = None
    use_llm: bool = True

    # IVFFlat needs enough rows to build; lists=100 is fine once we have data.
    pgvector_ivfflat_lists: int = 100


@lru_cache
def get_settings() -> Settings:
    return Settings()
