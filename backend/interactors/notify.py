"""Turn a stored prediction into a customer email: build context, render, send, log."""

from __future__ import annotations

import json
import logging

import pandas as pd
from fastapi import HTTPException

from backend import database
from backend.schemas import NotifyPreview
from backend.services import email
from shipsafe import notify as templates
from shipsafe.config import settings

log = logging.getLogger("shipsafe.api")


def _prediction_or_404(request_id: str) -> dict:
    pred = database.get_store().prediction(request_id)
    if pred is None:
        raise HTTPException(404, "unknown request_id")
    return pred


def _context(pred: dict) -> tuple[str, str, dict]:
    features = json.loads(pred.get("features") or "{}")
    local = pd.Timestamp(pred["pickup_time_utc"]).tz_convert(settings.timezone)
    ctx = {
        "delivery_id": pred.get("delivery_id") or pred["request_id"][:8].upper(),
        "pickup_local": local.strftime("%d %b %Y, %H:%M"),
        "distance_km": pred["distance_km"],
        "p_late": f"{pred['p_late']:.0%}",
        "reasons": templates.reasons_for(features, pred["raining"]),
    }
    subject, body = templates.render(pred["risk_band"], ctx)
    return subject, body, ctx


def preview(request_id: str) -> NotifyPreview:
    pred = _prediction_or_404(request_id)
    subject, body, ctx = _context(pred)
    return NotifyPreview(
        subject=subject,
        body=body,
        html=templates.render_html(pred["risk_band"], ctx, body),
        risk_band=pred["risk_band"],
        dry_run=not email.configured(),
    )


def preview_html(request_id: str, body: str | None = None) -> str:
    pred = _prediction_or_404(request_id)
    _, default_body, ctx = _context(pred)
    return templates.render_html(pred["risk_band"], ctx, body or default_body)


def send(request_id: str, to_email: str, message: str | None = None) -> dict:
    pred = _prediction_or_404(request_id)
    subject, body, ctx = _context(pred)
    if message:
        body = message
    html = templates.render_html(pred["risk_band"], ctx, body)
    result = email.send(to_email, subject, body, html)
    database.get_store().log_notification(
        {
            "request_id": request_id,
            "delivery_id": pred.get("delivery_id"),
            "to_email": to_email,
            "risk_band": pred["risk_band"],
            "p_late": pred["p_late"],
            "subject": subject,
            **result,
        }
    )
    log.info(
        json.dumps({"event": "notification", "to": to_email, "band": pred["risk_band"], **result})
    )
    if result["status"] == "failed":
        raise HTTPException(502, result["detail"])
    return {**result, "subject": subject, "risk_band": pred["risk_band"]}


def history(limit: int = 50) -> list[dict]:
    return records(database.get_store().notifications(limit))


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame rows as JSON-safe dicts: NaN becomes null, never the invalid token NaN."""
    return json.loads(df.to_json(orient="records", date_format="iso"))
