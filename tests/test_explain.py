"""Per-delivery explanations: exact, additive, and served without logging a prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shipsafe.explain import REASONS, shapley_values

GOOD = {
    "driver_id": "D001",
    "pickup_time_utc": "2026-11-03T13:00:00Z",  # 18:00 in Karachi
    "distance_km": 14.0,
    "parcel_weight_kg": 2.0,
    "raining": 1,
}


class Formula:
    """A stand-in model whose right answers can be worked out by hand."""

    def __init__(self, fn):
        self.fn = fn

    def predict_proba(self, X):
        p = self.fn(X).to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


def test_effects_match_the_known_answer_for_a_linear_model():
    background = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [0.0, 0.0, 3.0], "unused": [1, 2, 3]})
    row = pd.DataFrame({"a": [4.0], "b": [2.0], "unused": [9]})
    model = Formula(lambda X: 0.1 + 0.05 * X["a"] - 0.02 * X["b"])
    average, effects = shapley_values(model, row, background, {k: [k] for k in background})
    assert average == pytest.approx(0.1 + 0.05 * 1 - 0.02 * 1)
    assert effects["a"] == pytest.approx(0.05 * (4 - 1))
    assert effects["b"] == pytest.approx(-0.02 * (2 - 1))
    assert effects["unused"] == pytest.approx(0)


def test_a_joint_effect_is_shared_equally():
    background = pd.DataFrame({"a": [0.0], "b": [0.0]})
    row = pd.DataFrame({"a": [1.0], "b": [1.0]})
    model = Formula(lambda X: 0.4 * X["a"] * X["b"])
    _, effects = shapley_values(model, row, background, {"a": ["a"], "b": ["b"]})
    assert effects == pytest.approx({"a": 0.2, "b": 0.2})


def test_explanation_adds_up_to_the_prediction_and_stores_nothing(api_client):
    scored = api_client.post("/predict", json=GOOD).json()
    before = api_client.get("/stats").json()["predictions"]
    body = api_client.post("/predict/explain", json=GOOD).json()
    assert {r["reason"] for r in body["reasons"]} == set(REASONS)
    total = body["average"] + sum(r["effect"] for r in body["reasons"])
    assert total == pytest.approx(scored["p_late"], abs=1e-9)
    sizes = [abs(r["effect"]) for r in body["reasons"]]
    assert sizes == sorted(sizes, reverse=True)
    assert next(r for r in body["reasons"] if r["reason"] == "hour")["effect"] > 0  # rush hour
    assert api_client.get("/stats").json()["predictions"] == before


def test_explanation_needs_a_login(anon_client):
    assert anon_client.post("/predict/explain", json=GOOD).status_code == 401
