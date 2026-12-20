from __future__ import annotations

import json
import logging
import os

from fastapi import APIRouter, HTTPException, status

from backend.auth import AUTH, Admin, auth_enabled
from backend.schemas import LoginRequest, LoginResponse
from shipsafe import auth as core_auth

router = APIRouter(prefix="/auth", tags=["auth"])
log = logging.getLogger("shipsafe.api")


@router.get("/status")
def auth_status():
    """Whether the UI must show a login screen."""
    return {"auth_enabled": auth_enabled(), "username": AUTH.username, "tools": tool_links()}


def tool_links() -> dict:
    """Developer tool links shown in the UI sidebar. Only those explicitly configured appear,
    so a production deployment shows none unless the operator opts in."""
    links = {
        "docs": (
            "/docs" if os.environ.get("SHIPSAFE_SHOW_DOCS", "").lower() in ("1", "true") else None
        ),
        "mlflow": os.environ.get("MLFLOW_UI_URL") or None,
        "prefect": os.environ.get("PREFECT_UI_URL") or None,
    }
    return {k: v for k, v in links.items() if v}


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest):
    if not AUTH.enabled:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "no admin password configured; see .env.example"
        )
    if not core_auth.authenticate(body.username, body.password, AUTH):
        log.warning(json.dumps({"event": "login_failed", "username": body.username}))
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid username or password")
    token, expires = core_auth.create_token(body.username, AUTH)
    log.info(json.dumps({"event": "login", "username": body.username}))
    return LoginResponse(access_token=token, expires_at=expires.isoformat(), username=body.username)


@router.get("/me")
def me(claims: Admin):
    return {"username": claims.get("sub"), "role": claims.get("role")}
