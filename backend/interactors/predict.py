"""Score deliveries with the production model and record every prediction."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime
from functools import lru_cache

import pandas as pd
from fastapi import HTTPException, status

from backend import database
from backend.schemas import DeliveryRequest, Prediction
from backend.services import registry
from shipsafe.config import settings
from shipsafe.evaluate import risk_band
from shipsafe.explain import shapley_values
from shipsafe.features import RAW_REQUEST_COLUMNS
from shipsafe.monitor import scored_test_window

log = logging.getLogger("shipsafe.api")


class ModelState:
    """The loaded production model. One per process; reloaded on /reload and after rollback."""

    def __init__(self) -> None:
        self.model = None
        self.version: str | None = None
        self.metadata: dict = {}
        self.loaded_at: str | None = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        model, version = registry.load_production()
        if version == self.version:
            return
        self.model, self.version = model, version
        self.metadata = model.unwrap_python_model().metadata
        self.loaded_at = datetime.now(UTC).isoformat()
        log.info(json.dumps({"event": "model_loaded", "version": self.version}))

    def info(self) -> dict:
        m = self.metadata
        return {
            "model_name": settings.mlflow.model_name,
            "version": self.version,
            "loaded_at": self.loaded_at,
            "trained_at": m.get("trained_at"),
            "date_ranges": m.get("date_ranges"),
            "data_sha256": m.get("data_sha256"),
            "git_commit": m.get("git_commit"),
            "features": m.get("features"),
            "test_auc": m.get("metrics", {}).get("test", {}).get("auc"),
            "baseline_test_auc": m.get("metrics", {}).get("baseline_test", {}).get("auc"),
            "risk_bands": settings.serving.risk_bands,
        }

    def test_auc(self) -> float | None:
        return self.metadata.get("metrics", {}).get("test", {}).get("auc")

    def score(self, rows: list[DeliveryRequest]) -> list[Prediction]:
        if self.model is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "model not loaded")
        raw = pd.DataFrame([r.model_dump() for r in rows])
        py = self.model.unwrap_python_model()
        X = py.features(raw[RAW_REQUEST_COLUMNS])
        p = py.estimator.predict_proba(X)[:, 1]
        return [
            Prediction(
                request_id=uuid.uuid4().hex,
                delivery_id=r.delivery_id,
                p_late=float(p[i]),
                risk_band=risk_band(float(p[i])),
                model_version=self.version,
                features=X.iloc[i].to_dict(),
            )
            for i, r in enumerate(rows)
        ]


model_state = ModelState()


def predict(rows: list[DeliveryRequest]) -> list[Prediction]:
    """Score and persist. Logging failures never fail the prediction."""
    t0 = time.perf_counter()
    preds = model_state.score(rows)
    latency_ms = (time.perf_counter() - t0) * 1000 / max(len(preds), 1)
    try:
        database.get_store().log_predictions(
            [
                {**r.model_dump(), **p.model_dump(), "latency_ms": latency_ms}
                for r, p in zip(rows, preds, strict=False)
            ]
        )
    except Exception as exc:  # noqa: BLE001
        log.error(json.dumps({"event": "store_write_failed", "error": str(exc)}))
    return preds


def by_hour(row: DeliveryRequest) -> list[dict]:
    """The same delivery at each hour of its Karachi day. Only a preview, so nothing is stored."""
    local = pd.Timestamp(row.pickup_time_utc).tz_convert(settings.timezone)
    hours = [local.replace(hour=h).tz_convert("UTC") for h in range(24)]
    rows = [row.model_copy(update={"pickup_time_utc": f"{t:%Y-%m-%dT%H:%M:%SZ}"}) for t in hours]
    return [
        {"hour": p.features["hour"], "p_late": p.p_late, "risk_band": p.risk_band}
        for p in model_state.score(rows)
    ]


@lru_cache(maxsize=2)
def _typical_deliveries(version: str) -> pd.DataFrame:
    """What "average" means in an explanation: a fixed sample of the model's test window."""
    X, _, _ = scored_test_window(model_state.model)
    return X.sample(min(300, len(X)), random_state=0)


def explain(row: DeliveryRequest) -> dict:
    """Why this delivery got its percentage, biggest reason first. Nothing is stored."""
    pred = model_state.score([row])[0]
    average, effects = shapley_values(
        model_state.model.unwrap_python_model().estimator,
        pd.DataFrame([pred.features]),
        _typical_deliveries(model_state.version),
    )
    return {
        "average": average,
        "p_late": pred.p_late,
        "model_version": pred.model_version,
        "reasons": [
            {"reason": name, "effect": effect}
            for name, effect in sorted(effects.items(), key=lambda kv: -abs(kv[1]))
        ],
    }


def record_outcomes(rows: list[dict]) -> int:
    database.get_store().log_outcomes(rows)
    return len(rows)


def remove(request_id: str) -> int:
    removed = database.get_store().delete_predictions(request_id)
    if not removed:
        raise HTTPException(404, "unknown request_id")
    log.info(json.dumps({"event": "prediction_removed", "request_id": request_id}))
    return removed


def remove_all() -> int:
    removed = database.get_store().delete_predictions()
    log.info(json.dumps({"event": "predictions_cleared", "removed": removed}))
    return removed
