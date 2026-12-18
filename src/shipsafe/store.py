"""Prediction store: every prediction and every known outcome, so live accuracy can be measured.

SQLite here; the schema is plain SQL so Postgres is a connection-string change.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from shipsafe.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id    TEXT PRIMARY KEY,
    delivery_id   TEXT,
    predicted_at  TEXT NOT NULL,
    model_version TEXT NOT NULL,
    driver_id     TEXT NOT NULL,
    pickup_time_utc TEXT NOT NULL,
    distance_km   REAL NOT NULL,
    parcel_weight_kg REAL NOT NULL,
    raining       INTEGER NOT NULL,
    p_late        REAL NOT NULL,
    risk_band     TEXT NOT NULL,
    features      TEXT NOT NULL,
    latency_ms    REAL
);
CREATE INDEX IF NOT EXISTS ix_predictions_delivery ON predictions(delivery_id);
CREATE INDEX IF NOT EXISTS ix_predictions_time ON predictions(predicted_at);

CREATE TABLE IF NOT EXISTS outcomes (
    delivery_id  TEXT PRIMARY KEY,
    late         INTEGER NOT NULL,
    recorded_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    raised_at  TEXT NOT NULL,
    signal     TEXT NOT NULL,
    severity   TEXT NOT NULL,
    message    TEXT NOT NULL,
    details    TEXT
);

CREATE TABLE IF NOT EXISTS notifications (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sent_at     TEXT NOT NULL,
    request_id  TEXT,
    delivery_id TEXT,
    to_email    TEXT NOT NULL,
    risk_band   TEXT NOT NULL,
    p_late      REAL,
    subject     TEXT NOT NULL,
    status      TEXT NOT NULL,
    detail      TEXT
);
"""


class PredictionStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or settings.paths.prediction_store)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- writes ---------------------------------------------------------------------------
    def log_predictions(self, rows: list[dict]) -> None:
        now = datetime.now(UTC).isoformat()
        with self._conn() as c:
            c.executemany(
                """INSERT OR REPLACE INTO predictions
                   (request_id, delivery_id, predicted_at, model_version, driver_id,
                    pickup_time_utc, distance_km, parcel_weight_kg, raining, p_late, risk_band,
                    features, latency_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                [
                    (
                        r["request_id"],
                        r.get("delivery_id"),
                        r.get("predicted_at", now),
                        str(r["model_version"]),
                        r["driver_id"],
                        r["pickup_time_utc"],
                        float(r["distance_km"]),
                        float(r["parcel_weight_kg"]),
                        int(r["raining"]),
                        float(r["p_late"]),
                        r["risk_band"],
                        json.dumps(r.get("features", {})),
                        r.get("latency_ms"),
                    )
                    for r in rows
                ],
            )

    def log_outcomes(self, rows: list[dict]) -> None:
        now = datetime.now(UTC).isoformat()
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO outcomes (delivery_id, late, recorded_at) VALUES (?,?,?)",
                [(r["delivery_id"], int(r["late"]), r.get("recorded_at", now)) for r in rows],
            )

    def log_alert(
        self, signal: str, severity: str, message: str, details: dict | None = None
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO alerts (raised_at, signal, severity, message, details) "
                "VALUES (?,?,?,?,?)",
                (
                    datetime.now(UTC).isoformat(),
                    signal,
                    severity,
                    message,
                    json.dumps(details or {}),
                ),
            )

    def log_notification(self, row: dict) -> None:
        with self._conn() as c:
            c.execute(
                """INSERT INTO notifications
                   (sent_at, request_id, delivery_id, to_email, risk_band, p_late, subject, status,
                    detail) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    row.get("sent_at", datetime.now(UTC).isoformat()),
                    row.get("request_id"),
                    row.get("delivery_id"),
                    row["to_email"],
                    row["risk_band"],
                    row.get("p_late"),
                    row["subject"],
                    row["status"],
                    row.get("detail"),
                ),
            )

    # -- reads ----------------------------------------------------------------------------
    def prediction(self, request_id: str) -> dict | None:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            row = c.execute(
                "SELECT * FROM predictions WHERE request_id = ?", (request_id,)
            ).fetchone()
            return dict(row) if row else None

    def notifications(self, limit: int = 50) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql(
                "SELECT * FROM notifications ORDER BY sent_at DESC LIMIT ?", c, params=(limit,)
            )

    def predictions(self, since: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM predictions"
        params: tuple = ()
        if since:
            q += " WHERE predicted_at >= ?"
            params = (since,)
        with self._conn() as c:
            return pd.read_sql(q + " ORDER BY predicted_at", c, params=params)

    def predictions_with_outcomes(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql(
                """SELECT p.*, o.late, o.recorded_at
                   FROM predictions p JOIN outcomes o ON p.delivery_id = o.delivery_id
                   ORDER BY p.predicted_at""",
                c,
            )

    def alerts(self, limit: int = 100) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql(
                "SELECT * FROM alerts ORDER BY raised_at DESC LIMIT ?", c, params=(limit,)
            )

    def counts(self) -> dict[str, int]:
        with self._conn() as c:
            return {
                t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("predictions", "outcomes", "alerts", "notifications")
            }
