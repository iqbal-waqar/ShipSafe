from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from backend.auth import PROTECTED
from backend.interactors import notify as use_case
from backend.schemas import NotifyPreview, NotifyRequest

router = APIRouter(tags=["notify"], dependencies=PROTECTED)


@router.get("/notify/preview/{request_id}", response_model=NotifyPreview)
def notify_preview(request_id: str):
    """The email that /notify would send for this prediction, for the operator to review."""
    return use_case.preview(request_id)


@router.get("/notify/preview/{request_id}/html", include_in_schema=False)
def notify_preview_html(request_id: str, body: str | None = None):
    """The rendered HTML email, for the preview frame in the web UI."""
    return HTMLResponse(use_case.preview_html(request_id, body))


@router.post("/notify")
def notify_customer(req: NotifyRequest):
    """Email the customer a message chosen by the prediction's risk band, and log it."""
    return use_case.send(req.request_id, req.to_email, req.message)


@router.get("/notifications")
def notifications(limit: int = 50):
    return use_case.history(limit)
