from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from backend.auth import PROTECTED
from backend.interactors import monitoring
from backend.interactors.predict import model_state
from shipsafe import __version__

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Public liveness/readiness probe (Docker HEALTHCHECK, load balancers)."""
    ok = model_state.loaded
    body = {
        "status": "ok" if ok else "degraded",
        "model_loaded": ok,
        "model_version": model_state.version,
        "api_version": __version__,
    }
    return JSONResponse(body, status_code=200 if ok else 503)


@router.get("/stats", dependencies=PROTECTED)
def stats():
    return monitoring.stats()
