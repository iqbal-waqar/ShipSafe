"""The whole MLOps cycle in one response, for the pipeline page. Every number is read live."""

from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import HTTPException

from backend import database
from backend.interactors import monitoring
from backend.interactors.predict import model_state
from backend.services import registry
from shipsafe.config import settings
from shipsafe.dataset import finished_deliveries
from shipsafe.validation import DataValidationError, DeliveriesSchema, validate_deliveries


def next_retraining(now: datetime) -> datetime:
    """The next weekly slot after ``now``, in the project's timezone."""
    r = settings.retraining
    local = now.astimezone(ZoneInfo(settings.timezone))
    slot = local.replace(hour=r.run_hour, minute=0, second=0, microsecond=0)
    slot += timedelta(days=(r.run_weekday - slot.isoweekday()) % 7)
    return slot if slot > local else slot + timedelta(days=7)


@lru_cache(maxsize=2)
def _data_check(modified: float) -> dict:
    """Run the real data contract on the training file. Cached until the file changes."""
    df = pd.read_csv(settings.paths.raw_data, dtype={"driver_id": str, "delivery_id": str})
    try:
        validate_deliveries(df)
        passed = True
    except DataValidationError:
        passed = False
    return {
        "passed": passed,
        "rows": len(df),
        "columns": len(DeliveriesSchema.columns),
        "first_day": df["pickup_time"].min()[:10],
        "last_day": df["pickup_time"].max()[:10],
        "drivers": int(df["driver_id"].nunique()),
    }


def _monitoring() -> dict | None:
    try:
        report = monitoring.latest_report()
    except HTTPException:
        return None
    drift = report.get("feature_drift") or []
    return {
        "healthy": report["status"] == "OK",
        "model_version": report["model_version"],
        "alerts": len(report.get("alerts") or []),
        "created_at": report["generated_at"],
        "inputs": len(drift),
        "stable_inputs": sum(d["status"] == "stable" for d in drift),
        "live_auc": (report.get("live_performance") or {}).get("auc"),
    }


def overview() -> dict:
    versions = registry.versions()
    judged = [v for v in versions if v["gate_decision"] in ("promoted", "refused")]
    live = next((v for v in versions if v["alias"] == "production"), None)
    previous = next((v for v in versions if v["alias"] == "previous"), None)
    store = database.get_store()
    r = settings.retraining
    return {
        "data": _data_check(settings.paths.raw_data.stat().st_mtime),
        "features": settings.features.columns,
        "training": {"versions": len(versions), "latest": versions[0] if versions else None},
        "gate": {
            "promoted": sum(v["gate_decision"] == "promoted" for v in judged),
            "refused": sum(v["gate_decision"] == "refused" for v in judged),
            "latest": judged[0] if judged else None,
            "min_gain": settings.promotion.min_auc_gain_over_production,
        },
        "live": live and {**live, "loaded": model_state.version == live["version"]},
        "previous_version": previous and previous["version"],
        "database": {"postgresql": "PostgreSQL", "sqlite": "SQLite"}.get(
            store.dialect, store.dialect
        ),
        "predictions": store.counts()["predictions"],
        "monitoring": _monitoring(),
        "results": {"recorded": len(finished_deliveries(store)), "needed": r.min_new_deliveries},
        "retraining": {
            "next_run": next_retraining(datetime.now(ZoneInfo(settings.timezone))).isoformat(),
            "timezone": settings.timezone,
        },
    }
