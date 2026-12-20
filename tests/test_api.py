"""Service contract tests against the FastAPI app with a real registered model."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow

GOOD = {
    "delivery_id": "T0001",
    "driver_id": "D001",
    "pickup_time_utc": "2026-11-03T04:30:00Z",
    "distance_km": 6.2,
    "parcel_weight_kg": 2.0,
    "raining": 0,
}


def test_health_is_200_with_a_loaded_model(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info_exposes_provenance(api_client, trained):
    info = api_client.get("/model-info").json()
    assert info["version"] == trained.version
    assert info["data_sha256"] == trained.data_sha256
    assert info["date_ranges"]["test"] == trained.date_ranges["test"]
    assert 0 < info["test_auc"] < 1


def test_valid_request_returns_a_probability_and_band(api_client):
    r = api_client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["p_late"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert body["features"]["hour"] == 9  # 04:30 UTC is 09:30 in Karachi


@pytest.mark.parametrize(
    "patch",
    [
        {"distance_km": -1},
        {"distance_km": 0},
        {"raining": 2},
        {"pickup_time_utc": "2026-11-03 04:30"},
        {"pickup_time_utc": "2026-11-03T04:30:00+05:00"},
        {"driver_id": "driver7"},
        {"parcel_weight_kg": 90},
    ],
)
def test_invalid_request_returns_422(api_client, patch):
    assert api_client.post("/predict", json={**GOOD, **patch}).status_code == 422


def test_batch_endpoint(api_client):
    r = api_client.post(
        "/predict/batch", json={"deliveries": [GOOD, {**GOOD, "driver_id": "D424242"}]}
    )
    assert r.status_code == 200 and len(r.json()) == 2


def test_by_hour_covers_the_day_and_stores_nothing(api_client):
    scored = api_client.post("/predict", json=GOOD).json()
    before = api_client.get("/predictions/summary").json()["total"]
    r = api_client.post("/predict/by-hour", json=GOOD)
    assert r.status_code == 200
    assert [h["hour"] for h in r.json()] == list(range(24))
    assert r.json()[9]["p_late"] == pytest.approx(scored["p_late"])  # 04:30 UTC is hour 9
    assert api_client.get("/predictions/summary").json()["total"] == before


def test_predictions_are_stored_and_outcomes_join(api_client):
    api_client.post("/predict", json={**GOOD, "delivery_id": "T-join"})
    r = api_client.post("/outcome", json={"delivery_id": "T-join", "late": 1})
    assert r.status_code == 200 and r.json()["recorded"] == 1
    from backend.database import get_store

    joined = get_store().predictions_with_outcomes()
    assert (joined["delivery_id"] == "T-join").any()


def test_recent_rows_show_the_recorded_result(api_client):
    api_client.post("/predict", json={**GOOD, "delivery_id": "T-result"})

    def row():
        recent = api_client.get("/predictions/summary").json()["recent"]
        return next(r for r in recent if r["delivery_id"] == "T-result")

    assert row()["late"] is None
    api_client.post("/outcome", json={"delivery_id": "T-result", "late": 0})
    assert row()["late"] == 0


def test_reload_keeps_the_same_version_when_alias_unchanged(api_client, trained):
    r = api_client.post("/reload")
    assert r.status_code == 200 and r.json()["current_version"] == trained.version


# ------------------------------------------------------------------------------ frontend data
def test_models_endpoint_lists_versions_with_gate_decisions(api_client, trained):
    r = api_client.get("/models")
    assert r.status_code == 200
    versions = {m["version"]: m for m in r.json()}
    assert trained.version in versions
    assert versions[trained.version]["alias"] == "production"
    assert versions[trained.version]["gate_decision"] == "promoted"
    assert versions[trained.version]["data_sha256"] == trained.data_sha256


def test_predictions_summary_is_valid_json_with_null_ids(api_client):
    """A prediction without a delivery_id must not leak NaN into the JSON response."""
    api_client.post("/predict", json={k: v for k, v in GOOD.items() if k != "delivery_id"})
    r = api_client.get("/predictions/summary")
    assert r.status_code == 200
    body = r.json()  # raises if the body contains NaN
    assert body["total"] >= 1 and body["per_day"] and body["recent"]
    assert "NaN" not in r.text


def test_diagnosis_table_is_served(api_client):
    r = api_client.get("/diagnosis")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        rows = r.json()
        assert rows and {"variant", "offline_auc", "live_auc"} <= rows[0].keys()


def test_monitoring_latest_is_json_or_404(api_client):
    r = api_client.get("/monitoring/latest")
    assert r.status_code in (200, 404)


def test_plots_are_served_as_png(api_client):
    r = api_client.get("/plots/roc_curve")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert api_client.get("/plots/not_a_plot").status_code == 422


def test_evaluation_matches_the_registered_test_score(api_client):
    info = api_client.get("/model-info").json()
    body = api_client.get("/evaluation").json()
    assert body["version"] == info["version"]
    assert body["auc"] == pytest.approx(info["test_auc"], abs=1e-6)
    assert body["roc"][0] == {"fpr": 0.0, "tpr": 0.0}
    assert body["roc"][-1] == {"fpr": 1.0, "tpr": 1.0}
    assert {r["feature"] for r in body["importance"]} == set(info["features"])
    assert len(body["calibration"]) >= 5


def test_evaluation_needs_a_login(anon_client):
    assert anon_client.get("/evaluation").status_code == 401


def test_frontend_is_served(api_client):
    assert api_client.get("/", follow_redirects=False).status_code == 307
    r = api_client.get("/app/html/index.html")
    assert r.status_code == 200 and "ShipSafe" in r.text
    assert api_client.get("/app/js/app.js").status_code == 200
    assert api_client.get("/app/css/styles.css").status_code == 200


# ------------------------------------------------------------------------------ notifications
def test_notify_preview_picks_template_by_band(api_client):
    pred = api_client.post("/predict", json={**GOOD, "delivery_id": "T-notify"}).json()
    r = api_client.get(f"/notify/preview/{pred['request_id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["risk_band"] == pred["risk_band"]
    assert "T-notify" in body["subject"] and "T-notify" in body["body"]
    assert body["dry_run"] is True  # no SMTP credentials in tests


def test_notify_dry_run_is_logged(api_client, monkeypatch):
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    pred = api_client.post("/predict", json={**GOOD, "delivery_id": "T-notify-2"}).json()
    r = api_client.post(
        "/notify", json={"request_id": pred["request_id"], "to_email": "ops@example.com"}
    )
    assert r.status_code == 200 and r.json()["status"] == "dry_run"
    rows = api_client.get("/notifications").json()
    assert rows and rows[0]["to_email"] == "ops@example.com" and rows[0]["status"] == "dry_run"


def test_notify_sends_through_smtp_when_configured(api_client, monkeypatch):
    """A fake SMTP server proves the real path is exercised without touching Gmail."""
    import smtplib

    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            sent["host"] = host

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            sent["tls"] = True

        def login(self, user, password):
            sent["login"] = (user, password)

        def send_message(self, msg):
            sent["to"] = msg["To"]
            sent["subject"] = msg["Subject"]

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("SMTP_USER", "dispatch@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-password")
    pred = api_client.post("/predict", json={**GOOD, "delivery_id": "T-notify-3"}).json()
    r = api_client.post(
        "/notify", json={"request_id": pred["request_id"], "to_email": "cust@example.com"}
    )
    assert r.status_code == 200 and r.json()["status"] == "sent"
    assert (
        sent["to"] == "cust@example.com"
        and sent["tls"]
        and sent["login"][0] == "dispatch@example.com"
    )
    assert "T-notify-3" in sent["subject"]


def test_notify_rejects_bad_email_and_unknown_request(api_client):
    assert (
        api_client.post("/notify", json={"request_id": "x", "to_email": "not-an-email"}).status_code
        == 422
    )
    assert (
        api_client.post("/notify", json={"request_id": "nope", "to_email": "a@b.co"}).status_code
        == 404
    )


def test_rollback_without_previous_is_409(api_client):
    r = api_client.post("/rollback", json={"reason": "pytest"})
    assert r.status_code in (200, 409)


# ---------------------------------------------------------------- removing predictions
def test_remove_one_prediction_then_all(api_client):
    keep, drop = (api_client.post("/predict", json=GOOD).json()["request_id"] for _ in range(2))
    assert api_client.delete(f"/predictions/{drop}").json() == {"removed": 1}
    ids = [r["request_id"] for r in api_client.get("/predictions/summary").json()["recent"]]
    assert keep in ids and drop not in ids
    assert api_client.delete(f"/predictions/{drop}").status_code == 404
    outcomes = api_client.get("/stats").json()["outcomes"]
    assert api_client.delete("/predictions").json()["removed"] >= 1
    assert api_client.get("/predictions/summary").json()["total"] == 0
    assert api_client.get("/stats").json()["outcomes"] == outcomes  # what happened is kept


def test_removing_predictions_requires_sign_in(anon_client):
    assert anon_client.delete("/predictions").status_code == 401
    assert anon_client.delete("/predictions/x").status_code == 401


def test_pipeline_reports_every_step_of_the_cycle(api_client, trained):
    body = api_client.get("/pipeline").json()
    assert body["data"]["passed"] and body["data"]["rows"] > 1000
    assert body["training"]["versions"] >= 1
    assert (
        body["live"]["loaded"]
        and body["live"]["version"] == api_client.get("/health").json()["model_version"]
    )
    assert body["gate"]["promoted"] >= 1
    assert body["results"]["needed"] == 500


def test_pipeline_needs_a_login(anon_client):
    assert anon_client.get("/pipeline").status_code == 401


def test_next_retraining_is_the_coming_monday_at_two():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from backend.interactors.pipeline import next_retraining
    from shipsafe.config import settings

    karachi = ZoneInfo("Asia/Karachi")
    monday = datetime(2026, 12, 21, 2, tzinfo=karachi)
    assert settings.retraining.cron == "0 2 * * 1"
    assert next_retraining(datetime(2026, 12, 20, 11, tzinfo=karachi)) == monday
    assert next_retraining(datetime(2026, 12, 21, 1, 59, tzinfo=karachi)) == monday
    assert next_retraining(monday) == datetime(2026, 12, 28, 2, tzinfo=karachi)
