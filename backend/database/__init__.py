"""Prediction-store access for the backend.

One :class:`shipsafe.store.PredictionStore` per process, created at startup from
``SHIPSAFE_DATABASE_URL`` (SQLite file by default, PostgreSQL in Compose and on Azure).
"""

from __future__ import annotations

from shipsafe.store import PredictionStore

_store: PredictionStore | None = None


def init_store(url: str | None = None) -> PredictionStore:
    global _store
    _store = PredictionStore(url)
    return _store


def get_store() -> PredictionStore:
    """The process-wide store; created lazily if the lifespan hook has not run (tests)."""
    global _store
    if _store is None:
        _store = PredictionStore()
    return _store
