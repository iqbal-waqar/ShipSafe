"""Authentication dependency for the routes.

Two credentials are accepted on protected endpoints:

* a Bearer JWT issued by ``POST /auth/login`` to the single admin account (humans, the web UI)
* the ``X-API-Key`` service key (scripts, the Prefect flow, the dispatch app)

With neither configured the API runs in open mode so a fresh clone still works.
Password hashing and token signing live in :mod:`shipsafe.auth`.
"""

from __future__ import annotations

import os
import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from shipsafe import auth as core_auth

AUTH = core_auth.AuthSettings.from_env()
API_KEY = os.environ.get("SHIPSAFE_API_KEY") or None


def auth_enabled() -> bool:
    return AUTH.enabled or bool(API_KEY)


def require_admin(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> dict:
    """Claims of the caller, or 401."""
    if not auth_enabled():
        return {"sub": "anonymous", "role": "open"}
    if API_KEY and x_api_key and secrets.compare_digest(x_api_key, API_KEY):
        return {"sub": "service", "role": "service"}
    if authorization and authorization.lower().startswith("bearer "):
        claims = core_auth.decode_token(authorization.split(" ", 1)[1].strip(), AUTH)
        if claims:
            return claims
    raise HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "sign in required",
        headers={"WWW-Authenticate": "Bearer"},
    )


Admin = Annotated[dict, Depends(require_admin)]
PROTECTED = [Depends(require_admin)]
