"""Admin authentication: password check, token issue and expiry, endpoint protection."""

from __future__ import annotations

from datetime import timedelta

import pytest

from shipsafe import auth
from tests.conftest import TEST_ADMIN

pytestmark = pytest.mark.slow


def _cfg(**over) -> auth.AuthSettings:
    base = dict(
        username="admin",
        password_hash=auth.hash_password("s3cret-pw"),
        secret="unit-test-secret",
        ttl=timedelta(hours=1),
    )
    return auth.AuthSettings(**{**base, **over})


# ------------------------------------------------------------------------------- unit
def test_password_hash_verifies_and_rejects():
    h = auth.hash_password("correct horse")
    assert auth.verify_password("correct horse", h)
    assert not auth.verify_password("wrong", h)
    assert not auth.verify_password("correct horse", b"not-a-hash")


def test_authenticate_checks_username_and_password():
    cfg = _cfg()
    assert auth.authenticate("admin", "s3cret-pw", cfg)
    assert not auth.authenticate("admin", "nope", cfg)
    assert not auth.authenticate("root", "s3cret-pw", cfg)
    assert not auth.authenticate("admin", "s3cret-pw", _cfg(password_hash=None))


def test_token_round_trip_and_expiry():
    cfg = _cfg()
    token, _ = auth.create_token("admin", cfg)
    claims = auth.decode_token(token, cfg)
    assert claims and claims["sub"] == "admin" and claims["role"] == "admin"
    expired, _ = auth.create_token("admin", _cfg(ttl=timedelta(seconds=-1)))
    assert auth.decode_token(expired, cfg) is None
    assert auth.decode_token(token, _cfg(secret="other")) is None  # wrong signing key
    assert auth.decode_token("garbage", cfg) is None


def test_settings_from_env_ignores_placeholder_hash(monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "PASTE_HASH_HERE")
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    assert not auth.AuthSettings.from_env().enabled
    monkeypatch.setenv("ADMIN_PASSWORD", "dev-pw")
    assert auth.AuthSettings.from_env().enabled


# ------------------------------------------------------------------------------- API
def test_status_reports_auth_enabled(anon_client):
    r = anon_client.get("/auth/status")
    assert r.status_code == 200 and r.json()["auth_enabled"] is True


def test_login_issues_token_and_rejects_bad_password(anon_client):
    ok = anon_client.post("/auth/login", json=TEST_ADMIN)
    assert ok.status_code == 200 and ok.json()["token_type"] == "bearer"
    bad = anon_client.post("/auth/login", json={**TEST_ADMIN, "password": "wrong"})
    assert bad.status_code == 401


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/model-info"),
        ("get", "/models"),
        ("get", "/stats"),
        ("get", "/predictions/summary"),
        ("post", "/predict"),
        ("post", "/rollback"),
        ("post", "/reload"),
        ("get", "/notifications"),
    ],
)
def test_protected_endpoints_require_a_token(anon_client, method, path):
    r = anon_client.post(path, json={}) if method == "post" else anon_client.get(path)
    assert r.status_code == 401
    assert r.headers.get("www-authenticate") == "Bearer"


def test_health_stays_public(anon_client):
    assert anon_client.get("/health").status_code == 200


def test_valid_token_grants_access_and_me_reports_user(api_client):
    assert api_client.get("/model-info").status_code == 200
    me = api_client.get("/auth/me").json()
    assert me == {"username": "admin", "role": "admin"}


def test_tampered_token_is_rejected(anon_client):
    token = anon_client.post("/auth/login", json=TEST_ADMIN).json()["access_token"]
    tampered = token[:-4] + "abcd"
    r = anon_client.get("/model-info", headers={"Authorization": f"Bearer {tampered}"})
    assert r.status_code == 401


def test_scripts_sign_in_with_the_key_or_an_admin_token(monkeypatch):
    from shipsafe.auth import AuthSettings, decode_token, service_headers

    monkeypatch.setenv("SHIPSAFE_API_KEY", "service-key")
    assert service_headers() == {"X-API-Key": "service-key"}

    monkeypatch.setenv("SHIPSAFE_API_KEY", "")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "")
    monkeypatch.setenv("ADMIN_PASSWORD", "long-enough-password")
    monkeypatch.setenv("JWT_SECRET", "a-shared-secret-that-is-long-enough-for-hs256")
    token = service_headers()["Authorization"].removeprefix("Bearer ")
    assert decode_token(token, AuthSettings.from_env())

    monkeypatch.setenv("ADMIN_PASSWORD", "")
    assert service_headers() == {}
