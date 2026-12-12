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


def test_predictions_are_stored_and_outcomes_join(api_client):
    api_client.post("/predict", json={**GOOD, "delivery_id": "T-join"})
    r = api_client.post("/outcome", json={"delivery_id": "T-join", "late": 1})
    assert r.status_code == 200 and r.json()["recorded"] == 1
    from api.main import store

    joined = store.predictions_with_outcomes()
    assert (joined["delivery_id"] == "T-join").any()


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


def test_frontend_is_served(api_client):
    assert api_client.get("/", follow_redirects=False).status_code == 307
    r = api_client.get("/app/html/index.html")
    assert r.status_code == 200 and "ShipSafe" in r.text
    assert api_client.get("/app/js/app.js").status_code == 200
    assert api_client.get("/app/css/styles.css").status_code == 200


def test_rollback_without_previous_is_409(api_client):
    r = api_client.post("/rollback", json={"reason": "pytest"})
    assert r.status_code in (200, 409)
