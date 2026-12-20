"""Time-based split. The model is always tested on deliveries that happened after the ones it
was trained on, because that is the only situation it will ever face in production."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from shipsafe.config import settings
from shipsafe.features import add_pickup_local


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def date_ranges(self) -> dict[str, str]:
        def rng(df: pd.DataFrame) -> str:
            if df.empty:
                return "empty"
            return f"{df['pickup_local'].min():%Y-%m-%d} to {df['pickup_local'].max():%Y-%m-%d}"

        return {"train": rng(self.train), "valid": rng(self.valid), "test": rng(self.test)}

    def assert_chronological(self) -> None:
        """Every validation date is after every training date, and every test date after both."""
        if not self.train.empty and not self.valid.empty:
            assert self.train["pickup_local"].max() < self.valid["pickup_local"].min()
        if not self.valid.empty and not self.test.empty:
            assert self.valid["pickup_local"].max() < self.test["pickup_local"].min()
        if not self.train.empty and not self.test.empty:
            assert self.train["pickup_local"].max() < self.test["pickup_local"].min()


def rolling_cutoffs(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(train_end, valid_end, test_end) counted back from the newest delivery in ``df``.

    The fixed dates in the config fit the original file. Once new deliveries arrive, the model has
    to be tested on the newest ones, so the windows move forward with the data."""
    cfg = settings.retraining
    day = add_pickup_local(df)["pickup_local"].dt.normalize().sort_values()

    def window_start(end: pd.Timestamp, days: int, min_rows: int) -> pd.Timestamp:
        earlier = day[day < end]
        return min(end - pd.Timedelta(days=days), earlier.iloc[-min(min_rows, len(earlier))])

    test_end = day.iloc[-1] + pd.Timedelta(days=1)
    valid_end = window_start(test_end, cfg.test_days, cfg.min_test_rows)
    train_end = window_start(valid_end, cfg.valid_days, cfg.min_valid_rows)
    return train_end, valid_end, test_end


def time_split(
    df: pd.DataFrame,
    train_end: pd.Timestamp = settings.split.train_end,
    valid_end: pd.Timestamp = settings.split.valid_end,
    test_end: pd.Timestamp = settings.split.test_end,
) -> TimeSplit:
    """Split on ``pickup_local``: train < train_end <= valid < valid_end <= test < test_end."""
    if "pickup_local" not in df.columns:
        df = add_pickup_local(df)
    df = df.sort_values("pickup_local", kind="stable")
    t = df["pickup_local"]
    split = TimeSplit(
        train=df[t < train_end],
        valid=df[(t >= train_end) & (t < valid_end)],
        test=df[(t >= valid_end) & (t < test_end)],
    )
    split.assert_chronological()
    return split
