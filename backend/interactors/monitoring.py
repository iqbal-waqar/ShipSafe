"""Monitoring data for the web UI: latest drift report, live summary, per-bug diagnosis."""

from __future__ import annotations

import json

import pandas as pd
from fastapi import HTTPException

from backend import database
from backend.interactors.notify import records
from backend.interactors.predict import model_state
from shipsafe.config import PROJECT_ROOT, settings
from shipsafe.evaluate import band_table, classification_metrics


def latest_report() -> dict:
    """The most recent monitoring report (written by `python -m shipsafe.monitor`)."""
    path = settings.paths.reports_dir / "monitoring_latest.json"
    if not path.exists():
        raise HTTPException(404, "no monitoring report yet; run `make monitor`")
    return json.loads(path.read_text())


def summary() -> dict:
    """Volume per day, band shares, latency and live AUC from the prediction store."""
    store = database.get_store()
    preds = store.predictions()
    if preds.empty:
        return {"total": 0, "per_day": [], "bands": {}, "live": None, "recent": [], "alerts": []}
    preds["day"] = pd.to_datetime(preds["predicted_at"]).dt.strftime("%Y-%m-%d")
    per_day = (
        preds.groupby("day")
        .agg(volume=("p_late", "size"), mean_p=("p_late", "mean"))
        .reset_index()
        .to_dict("records")
    )
    live = None
    joined = store.predictions_with_outcomes().drop_duplicates("delivery_id", keep="last")
    if len(joined) >= 50 and joined["late"].nunique() > 1:
        m = classification_metrics(joined["late"], joined["p_late"])
        bt = band_table(joined["late"], joined["p_late"]).reset_index()
        live = {
            **m,
            "rows": int(len(joined)),
            "bands": bt.fillna(0).to_dict("records"),
            "test_auc": model_state.test_auc(),
        }
    recent = preds.sort_values("predicted_at", ascending=False).head(20)[
        [
            "request_id",
            "predicted_at",
            "delivery_id",
            "driver_id",
            "p_late",
            "risk_band",
            "model_version",
        ]
    ]
    known = joined.set_index("delivery_id")["late"]
    recent = recent.assign(late=recent["delivery_id"].map(known))  # null until it is recorded
    return {
        "total": int(len(preds)),
        "per_day": per_day,
        "bands": preds["risk_band"].value_counts().to_dict(),
        "mean_latency_ms": (
            float(preds["latency_ms"].dropna().mean())
            if preds["latency_ms"].notna().any()
            else None
        ),
        "live": live,
        "recent": records(recent),
        "alerts": records(store.alerts(20)),
    }


def diagnosis() -> list[dict]:
    """The per-bug numbers table from docs/diagnosis_numbers.md (Performance page)."""
    path = PROJECT_ROOT / "docs" / "diagnosis_numbers.md"
    if not path.exists():
        raise HTTPException(404, "run `make diagnose` first")
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Variant" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows.append(
            {
                "variant": cells[0],
                "offline_auc": float(cells[1]),
                "live_auc": float(cells[2]),
                "gap": float(cells[3]),
                "low_risk_count": int(cells[4]),
                "low_risk_late_rate": float(cells[5].rstrip("%")) / 100,
            }
        )
    return rows


def stats() -> dict:
    store = database.get_store()
    return {**store.counts(), "database": store.info()}
