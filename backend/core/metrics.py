"""
Instrumentation — log every resume-relevant metric as the system runs.

MatchStream failure mode: reconstructing numbers from memory weeks later.
If a number is not written here (or to the metrics DB table), it does not
exist yet. Never invent p50/p99 from a single local run for resume use.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.core.config import get_settings

logger = logging.getLogger(__name__)


def _metrics_path() -> Path:
    settings = get_settings()
    settings.metrics_log_dir.mkdir(parents=True, exist_ok=True)
    # One file per day keeps rotation trivial without extra deps.
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return settings.metrics_log_dir / f"metrics_{day}.jsonl"


def log_metric(event: str, **fields: Any) -> None:
    """Append one structured metric event to the daily JSONL log."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    path = _metrics_path()
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError as exc:
        logger.error("Failed to write metric %s: %s", event, exc)


@contextmanager
def timed(event: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """
    Context manager that records duration_ms for an event.

    Extra keys can be mutated on the returned dict before exit so callers
    can attach result_count, error, ticker, etc. after the work completes.
    """
    payload: dict[str, Any] = dict(fields)
    start = time.perf_counter()
    try:
        yield payload
        payload.setdefault("ok", True)
    except Exception as exc:
        payload["ok"] = False
        payload["error_type"] = type(exc).__name__
        payload["error"] = str(exc)
        raise
    finally:
        payload["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
        log_metric(event, **payload)
