"""Time split and data-contract tests."""

from __future__ import annotations

import pandas as pd
import pytest

from shipsafe.features import add_pickup_local
from shipsafe.split import time_split
from shipsafe.validation import DataValidationError, validate_deliveries, validate_live_requests


# ------------------------------------------------------------------------------- split
def test_every_test_date_is_after_every_train_date(deliveries):
    split = time_split(add_pickup_local(deliveries))
    assert split.train["pickup_local"].max() < split.valid["pickup_local"].min()
    assert split.valid["pickup_local"].max() < split.test["pickup_local"].min()
    assert len(split.train) + len(split.valid) + len(split.test) == len(deliveries)


def test_split_is_not_shuffled(deliveries):
    """Months do not mix: the test set is October only."""
    split = time_split(add_pickup_local(deliveries))
    assert set(split.test["pickup_local"].dt.month) == {10}
    assert split.train["pickup_local"].dt.month.max() <= 9


def test_split_refuses_overlapping_dates(deliveries):
    df = add_pickup_local(deliveries)
    with pytest.raises(AssertionError):
        time_split(
            df,
            train_end=pd.Timestamp("2026-10-01"),
            valid_end=pd.Timestamp("2026-09-01"),
            test_end=pd.Timestamp("2026-11-01"),
        ).assert_chronological()


# ------------------------------------------------------------------------------- validation
def test_clean_files_pass(deliveries, live_week):
    validate_deliveries(deliveries)
    validate_live_requests(live_week)


def test_negative_distance_is_rejected(deliveries):
    bad = deliveries.head(20).copy()
    bad.loc[bad.index[0], "distance_km"] = -3.0
    with pytest.raises(DataValidationError, match="distance_km"):
        validate_deliveries(bad)


def test_wrong_time_format_is_rejected_for_live_requests(live_week):
    bad = live_week.head(5).copy()
    bad.loc[bad.index[0], "pickup_time_utc"] = "2026-11-03 04:30"  # local format, no Z
    with pytest.raises(DataValidationError, match="pickup_time_utc"):
        validate_live_requests(bad)


def test_duplicate_delivery_ids_are_rejected(deliveries):
    bad = pd.concat([deliveries.head(5), deliveries.head(1)])
    with pytest.raises(DataValidationError, match="delivery_id"):
        validate_deliveries(bad)


def test_late_must_be_binary(deliveries):
    bad = deliveries.head(5).copy()
    bad.loc[bad.index[0], "late"] = 2
    with pytest.raises(DataValidationError, match="late"):
        validate_deliveries(bad)


def test_bad_driver_id_is_rejected(live_week):
    bad = live_week.head(5).copy()
    bad.loc[bad.index[0], "driver_id"] = "driver-7"
    with pytest.raises(DataValidationError, match="driver_id"):
        validate_live_requests(bad)
