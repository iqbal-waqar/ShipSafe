"""Feature pipeline tests: parity, timezone, leakage, point-in-time, new drivers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shipsafe.features import FEATURES, DriverHistory, build_features, to_local_pickup


# ------------------------------------------------------------------------------- timezone
def test_utc_pickup_is_converted_to_karachi_hour():
    """03:00 UTC is 08:00 in Karachi. The original service used 3."""
    raw = pd.DataFrame(
        [
            {
                "pickup_time_utc": "2026-11-03T03:00:00Z",
                "driver_id": "D1",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    X = build_features(raw, DriverHistory.empty(global_late_rate=0.2))
    assert X.loc[0, "hour"] == 8


def test_local_and_utc_timestamps_give_the_same_hour():
    local = pd.DataFrame({"pickup_time": ["2026-11-03 08:00"]})
    utc = pd.DataFrame({"pickup_time_utc": ["2026-11-03T03:00:00Z"]})
    assert to_local_pickup(local).iloc[0] == to_local_pickup(utc).iloc[0]


def test_midnight_wraparound_changes_the_date():
    utc = pd.DataFrame({"pickup_time_utc": ["2026-11-03T21:30:00Z"]})
    ts = to_local_pickup(utc).iloc[0]
    assert (ts.day, ts.hour) == (4, 2)


# ------------------------------------------------------------------------------- parity
def test_training_path_and_serving_path_give_identical_features(deliveries, history):
    """The same deliveries, fed as historical rows (training) and as raw dispatch requests
    (serving), produce identical features. There is one pipeline, not two."""
    sample = deliveries.sample(300, random_state=1)
    training_rows = sample.copy()  # has pickup_time (local) and late

    local = pd.to_datetime(sample["pickup_time"])
    utc = local.dt.tz_localize("Asia/Karachi").dt.tz_convert("UTC")
    serving_rows = pd.DataFrame(
        {
            "pickup_time_utc": utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "driver_id": sample["driver_id"],
            "distance_km": sample["distance_km"],
            "parcel_weight_kg": sample["parcel_weight_kg"],
            "raining": sample["raining"],
        }
    )  # no 'late', no 'pickup_time': exactly what the dispatch app sends

    a = build_features(training_rows, history).reset_index(drop=True)
    b = build_features(serving_rows, history).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == FEATURES


def test_registered_model_uses_the_same_pipeline(trained, deliveries):
    """Features computed inside the pyfunc equal features computed by build_features."""
    import mlflow.pyfunc

    from shipsafe.tracking import model_uri

    model = mlflow.pyfunc.load_model(model_uri(version=trained.version))
    py = model.unwrap_python_model()
    sample = deliveries.sample(100, random_state=2).drop(columns=["late"])
    pd.testing.assert_frame_equal(py.features(sample), build_features(sample, py.history))


# ------------------------------------------------------------------------------- leakage
def test_a_deliverys_own_outcome_cannot_leak_into_its_features(deliveries):
    """Flip every delivery's own ``late`` value in turn; its own features must not move.

    We flip the label of a sample of rows one at a time (vectorised: flip all sampled rows and
    compare the sampled rows' features only; each row's own flip is the only one that could
    affect it before its own pickup time, and it must not)."""
    hist_a = DriverHistory.from_deliveries(deliveries, global_late_rate=0.2)
    flipped = deliveries.copy()
    idx = deliveries.sample(400, random_state=3).index
    flipped.loc[idx, "late"] = 1 - flipped.loc[idx, "late"]
    hist_b = DriverHistory.from_deliveries(flipped, global_late_rate=0.2)

    # For each flipped row, only *its own* label changed among its driver's history up to and
    # including itself, so if its features change, the row saw its own outcome.
    rows = deliveries.loc[idx]
    first_flip_per_driver = rows.sort_values("pickup_time").groupby("driver_id").head(1)
    a = build_features(first_flip_per_driver, hist_a)
    b = build_features(first_flip_per_driver, hist_b)
    pd.testing.assert_frame_equal(a, b)


def test_driver_rate_uses_only_earlier_deliveries(small_history):
    """D1: late pattern 1,0,1,0 on four days. On day 3 the rate must come from days 1-2 only."""
    row = pd.DataFrame(
        [
            {
                "pickup_time": "2026-05-03 08:00",
                "driver_id": "D1",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    X = build_features(row, small_history)
    # late_before = 1 (day 1), n_before = 2, k = 5, global 0.2 -> (1 + 1.0) / 7
    assert X.loc[0, "driver_deliveries"] == 2
    assert X.loc[0, "driver_late_rate"] == pytest.approx((1 + 5 * 0.2) / (2 + 5))


def test_future_deliveries_do_not_count(small_history):
    """A request dated before all of D1's history sees no history at all."""
    row = pd.DataFrame(
        [
            {
                "pickup_time": "2026-04-01 08:00",
                "driver_id": "D1",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    X = build_features(row, small_history)
    assert X.loc[0, "driver_deliveries"] == 0
    assert X.loc[0, "driver_late_rate"] == pytest.approx(0.2)


def test_same_minute_delivery_is_not_counted(small_history):
    """Strictly-before semantics: a delivery at exactly the same timestamp as an event is not
    treated as happening after it (so a row never sees itself)."""
    row = pd.DataFrame(
        [
            {
                "pickup_time": "2026-05-01 08:00",
                "driver_id": "D1",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    assert build_features(row, small_history).loc[0, "driver_deliveries"] == 0


# ------------------------------------------------------------------------------- new drivers
def test_unknown_driver_gets_the_global_rate_not_zero(history):
    row = pd.DataFrame(
        [
            {
                "pickup_time_utc": "2026-11-03T04:30:00Z",
                "driver_id": "D999999",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    X = build_features(row, history)
    assert X.loc[0, "driver_late_rate"] == pytest.approx(history.global_late_rate)
    assert X.loc[0, "driver_late_rate"] > 0


def test_smoothing_pulls_small_samples_toward_the_prior(small_history):
    """A driver with 1 late out of 1 is not rated 100% late."""
    row = pd.DataFrame(
        [
            {
                "pickup_time": "2026-05-03 08:00",
                "driver_id": "D2",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    rate = build_features(row, small_history).loc[0, "driver_late_rate"]
    assert 0.2 < rate < 1.0
    assert rate == pytest.approx((1 + 5 * 0.2) / 6)


# ------------------------------------------------------------------------------- persistence
def test_history_round_trips_through_disk(tmp_path, small_history):
    small_history.save(tmp_path / "h")
    loaded = DriverHistory.load(tmp_path / "h")
    row = pd.DataFrame(
        [
            {
                "pickup_time": "2026-05-05 08:00",
                "driver_id": "D1",
                "distance_km": 5.0,
                "parcel_weight_kg": 1.0,
                "raining": 0,
            }
        ]
    )
    pd.testing.assert_frame_equal(build_features(row, small_history), build_features(row, loaded))


def test_feature_frame_has_no_missing_values(deliveries, history):
    X = build_features(deliveries, history)
    assert not X.isna().any().any()
    assert np.isfinite(X.to_numpy(float)).all()
