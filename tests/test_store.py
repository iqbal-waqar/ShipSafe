"""Prediction store on SQLite and, when a URL is provided, on PostgreSQL.

SHIPSAFE_TEST_DATABASE_URL=postgresql+psycopg://user:pass@host:5432/db pytest tests/test_store.py
"""

from __future__ import annotations

import os
import uuid

import pytest
import sqlalchemy as sa

from shipsafe.store import PredictionStore

PG_URL = os.environ.get("SHIPSAFE_TEST_DATABASE_URL")


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        yield PredictionStore(tmp_path / "store.db")
        return
    if not PG_URL:
        pytest.skip("set SHIPSAFE_TEST_DATABASE_URL to test against PostgreSQL")
    s = PredictionStore(PG_URL)
    # isolate: wipe the four tables before and after
    with s.engine.begin() as c:
        for t in ("notifications", "alerts", "outcomes", "predictions"):
            c.execute(sa.text(f"DELETE FROM {t}"))
    yield s
    with s.engine.begin() as c:
        for t in ("notifications", "alerts", "outcomes", "predictions"):
            c.execute(sa.text(f"DELETE FROM {t}"))


def _pred(**over) -> dict:
    return {
        "request_id": uuid.uuid4().hex,
        "delivery_id": "P1",
        "model_version": "2",
        "driver_id": "D001",
        "pickup_time_utc": "2026-11-03T04:30:00Z",
        "distance_km": 6.2,
        "parcel_weight_kg": 2.0,
        "raining": 0,
        "p_late": 0.31,
        "risk_band": "medium",
        "features": {"hour": 9},
        "latency_ms": 1.2,
        **over,
    }


def test_round_trip_and_join(store):
    p = _pred()
    store.log_predictions([p, _pred(delivery_id="P2", risk_band="high", p_late=0.6)])
    store.log_outcomes([{"delivery_id": "P1", "late": 1}])
    assert store.counts() == {"predictions": 2, "outcomes": 1, "alerts": 0, "notifications": 0}
    got = store.prediction(p["request_id"])
    assert got["driver_id"] == "D001" and got["features"] == '{"hour": 9}'
    joined = store.predictions_with_outcomes()
    assert len(joined) == 1 and int(joined.iloc[0]["late"]) == 1
    assert store.predictions().iloc[0]["risk_band"] in {"medium", "high"}


def test_upsert_replaces_on_conflict(store):
    p = _pred()
    store.log_predictions([p])
    store.log_predictions([{**p, "p_late": 0.9, "risk_band": "high"}])
    store.log_outcomes([{"delivery_id": "P1", "late": 0}, {"delivery_id": "P1", "late": 1}])
    assert store.counts()["predictions"] == 1
    assert store.prediction(p["request_id"])["p_late"] == pytest.approx(0.9)
    assert int(store.predictions_with_outcomes().iloc[0]["late"]) == 1


def test_alerts_and_notifications(store):
    store.log_alert("input_drift", "alert", "hour shifted", {"psi": 0.86})
    store.log_notification(
        {"to_email": "c@example.com", "risk_band": "high", "subject": "Delay", "status": "sent"}
    )
    a, n = store.alerts(), store.notifications()
    assert a.iloc[0]["signal"] == "input_drift" and '"psi": 0.86' in a.iloc[0]["details"]
    assert n.iloc[0]["status"] == "sent"
    assert store.info()["dialect"] in {"sqlite", "postgresql"}


def test_bare_path_is_treated_as_sqlite(tmp_path):
    s = PredictionStore(str(tmp_path / "x.db"))
    assert s.dialect == "sqlite" and s.counts()["predictions"] == 0
