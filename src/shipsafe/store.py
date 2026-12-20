"""Prediction store: every prediction, outcome, alert and customer notification.

Backed by SQLAlchemy so the same code runs on SQLite (local development, tests) and PostgreSQL
(Docker Compose, Azure Database for PostgreSQL). The database is chosen by one URL:

    SHIPSAFE_DATABASE_URL=sqlite:////abs/path/predictions.db          (default: config path)
    SHIPSAFE_DATABASE_URL=postgresql+psycopg://user:pass@host:5432/shipsafe?sslmode=require
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine

from shipsafe.config import settings

metadata = sa.MetaData()

predictions = sa.Table(
    "predictions",
    metadata,
    sa.Column("request_id", sa.String(64), primary_key=True),
    sa.Column("delivery_id", sa.String(64), index=True),
    sa.Column("predicted_at", sa.String(40), nullable=False, index=True),
    sa.Column("model_version", sa.String(16), nullable=False),
    sa.Column("driver_id", sa.String(32), nullable=False),
    sa.Column("pickup_time_utc", sa.String(40), nullable=False),
    sa.Column("distance_km", sa.Float, nullable=False),
    sa.Column("parcel_weight_kg", sa.Float, nullable=False),
    sa.Column("raining", sa.Integer, nullable=False),
    sa.Column("p_late", sa.Float, nullable=False),
    sa.Column("risk_band", sa.String(8), nullable=False),
    sa.Column("features", sa.Text, nullable=False),
    sa.Column("latency_ms", sa.Float),
)

outcomes = sa.Table(
    "outcomes",
    metadata,
    sa.Column("delivery_id", sa.String(64), primary_key=True),
    sa.Column("late", sa.Integer, nullable=False),
    sa.Column("recorded_at", sa.String(40), nullable=False),
)

alerts = sa.Table(
    "alerts",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("raised_at", sa.String(40), nullable=False),
    sa.Column("signal", sa.String(64), nullable=False),
    sa.Column("severity", sa.String(16), nullable=False),
    sa.Column("message", sa.Text, nullable=False),
    sa.Column("details", sa.Text),
)

notifications = sa.Table(
    "notifications",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("sent_at", sa.String(40), nullable=False),
    sa.Column("request_id", sa.String(64)),
    sa.Column("delivery_id", sa.String(64)),
    sa.Column("to_email", sa.String(254), nullable=False),
    sa.Column("risk_band", sa.String(8), nullable=False),
    sa.Column("p_late", sa.Float),
    sa.Column("subject", sa.Text, nullable=False),
    sa.Column("status", sa.String(16), nullable=False),
    sa.Column("detail", sa.Text),
)

TABLES = ("predictions", "outcomes", "alerts", "notifications")


def default_url() -> str:
    """Env override first, otherwise the SQLite file from config."""
    url = os.environ.get("SHIPSAFE_DATABASE_URL")
    if url:
        return url
    return f"sqlite:///{settings.paths.prediction_store}"


def _now() -> str:
    return datetime.now(UTC).isoformat()


class PredictionStore:
    def __init__(self, url: str | Path | None = None):
        if isinstance(url, Path) or (url and "://" not in str(url)):
            url = f"sqlite:///{Path(url)}"  # backwards compatible: a bare file path
        self.url = str(url or default_url())
        if self.url.startswith("sqlite:///"):
            Path(self.url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
            self.engine: Engine = sa.create_engine(
                self.url, connect_args={"timeout": 30}, future=True
            )
        else:
            self.engine = sa.create_engine(self.url, pool_pre_ping=True, pool_size=5, future=True)
        metadata.create_all(self.engine)

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name

    def _upsert(self, table: sa.Table, rows: list[dict], key: str):
        """INSERT ... ON CONFLICT (key) DO UPDATE, for both dialects."""
        if not rows:
            return
        # One statement may not touch the same key twice (PostgreSQL rejects it): last one wins.
        rows = list({r[key]: r for r in rows}.values())
        insert = postgresql.insert if self.dialect == "postgresql" else sqlite.insert
        stmt = insert(table).values(rows)
        update_cols = {c.name: stmt.excluded[c.name] for c in table.columns if c.name != key}
        stmt = stmt.on_conflict_do_update(index_elements=[key], set_=update_cols)
        with self.engine.begin() as conn:
            conn.execute(stmt)

    # -- writes ---------------------------------------------------------------------------
    def log_predictions(self, rows: list[dict]) -> None:
        now = _now()
        self._upsert(
            predictions,
            [
                {
                    "request_id": r["request_id"],
                    "delivery_id": r.get("delivery_id"),
                    "predicted_at": r.get("predicted_at", now),
                    "model_version": str(r["model_version"]),
                    "driver_id": r["driver_id"],
                    "pickup_time_utc": r["pickup_time_utc"],
                    "distance_km": float(r["distance_km"]),
                    "parcel_weight_kg": float(r["parcel_weight_kg"]),
                    "raining": int(r["raining"]),
                    "p_late": float(r["p_late"]),
                    "risk_band": r["risk_band"],
                    "features": json.dumps(r.get("features", {})),
                    "latency_ms": r.get("latency_ms"),
                }
                for r in rows
            ],
            key="request_id",
        )

    def log_outcomes(self, rows: list[dict]) -> None:
        now = _now()
        self._upsert(
            outcomes,
            [
                {
                    "delivery_id": r["delivery_id"],
                    "late": int(r["late"]),
                    "recorded_at": r.get("recorded_at", now),
                }
                for r in rows
            ],
            key="delivery_id",
        )

    def log_alert(
        self, signal: str, severity: str, message: str, details: dict | None = None
    ) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                alerts.insert().values(
                    raised_at=_now(),
                    signal=signal,
                    severity=severity,
                    message=message,
                    details=json.dumps(details or {}, default=str),
                )
            )

    def log_notification(self, row: dict) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                notifications.insert().values(
                    sent_at=row.get("sent_at", _now()),
                    request_id=row.get("request_id"),
                    delivery_id=row.get("delivery_id"),
                    to_email=row["to_email"],
                    risk_band=row["risk_band"],
                    p_late=row.get("p_late"),
                    subject=row["subject"],
                    status=row["status"],
                    detail=row.get("detail"),
                )
            )

    def delete_predictions(self, request_id: str | None = None) -> int:
        """Delete one prediction, or all of them when no id is given. Returns the number removed.
        Outcomes and notifications are kept: they record what really happened."""
        stmt = predictions.delete()
        if request_id is not None:
            stmt = stmt.where(predictions.c.request_id == request_id)
        with self.engine.begin() as conn:
            return conn.execute(stmt).rowcount

    # -- reads ----------------------------------------------------------------------------
    def _frame(self, stmt) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(stmt, conn)

    def prediction(self, request_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = (
                conn.execute(sa.select(predictions).where(predictions.c.request_id == request_id))
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def notifications(self, limit: int = 50) -> pd.DataFrame:
        return self._frame(
            sa.select(notifications).order_by(notifications.c.sent_at.desc()).limit(limit)
        )

    def predictions(self, since: str | None = None) -> pd.DataFrame:
        stmt = sa.select(predictions)
        if since:
            stmt = stmt.where(predictions.c.predicted_at >= since)
        return self._frame(stmt.order_by(predictions.c.predicted_at))

    def predictions_with_outcomes(self) -> pd.DataFrame:
        stmt = (
            sa.select(predictions, outcomes.c.late, outcomes.c.recorded_at)
            .join(outcomes, predictions.c.delivery_id == outcomes.c.delivery_id)
            .order_by(predictions.c.predicted_at)
        )
        return self._frame(stmt)

    def predictions_and_results(self) -> pd.DataFrame:
        """Every prediction, with ``late`` empty where the result has not been recorded."""
        stmt = (
            sa.select(predictions, outcomes.c.late)
            .outerjoin(outcomes, predictions.c.delivery_id == outcomes.c.delivery_id)
            .order_by(predictions.c.predicted_at)
        )
        return self._frame(stmt)

    def alerts(self, limit: int = 100) -> pd.DataFrame:
        return self._frame(sa.select(alerts).order_by(alerts.c.raised_at.desc()).limit(limit))

    def counts(self) -> dict[str, int]:
        with self.engine.connect() as conn:
            return {
                t.name: conn.execute(sa.select(sa.func.count()).select_from(t)).scalar_one()
                for t in (predictions, outcomes, alerts, notifications)
            }

    def info(self) -> dict:
        """Safe-to-display connection summary (no password)."""
        u = sa.engine.make_url(self.url)
        return {
            "dialect": self.dialect,
            "host": u.host,
            "database": u.database if self.dialect != "sqlite" else str(u.database),
        }
