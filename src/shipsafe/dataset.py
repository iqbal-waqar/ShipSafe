"""Training data = the original deliveries file + finished deliveries from the prediction store.

Every scored delivery whose real result was recorded (``POST /outcome``) becomes a training row.
The weekly pipeline uses this, so each retrain learns from what happened since the last one.
"""

from __future__ import annotations

import pandas as pd

from shipsafe.config import settings
from shipsafe.features import to_local_pickup
from shipsafe.store import PredictionStore

COLUMNS = [
    "delivery_id",
    "pickup_time",
    "driver_id",
    "distance_km",
    "parcel_weight_kg",
    "raining",
    "late",
]


def finished_deliveries(store: PredictionStore) -> pd.DataFrame:
    """Scored deliveries with a known result, one row each, in the training file's format."""
    df = store.predictions_with_outcomes()
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = df.drop_duplicates("delivery_id", keep="last")  # scored twice: the last request counts
    df = df.assign(pickup_time=to_local_pickup(df).dt.strftime("%Y-%m-%d %H:%M:%S"))
    return df[COLUMNS].reset_index(drop=True)


def training_data(
    base: pd.DataFrame, store: PredictionStore | None = None
) -> tuple[pd.DataFrame, int, int]:
    """``base`` plus new finished deliveries. Returns (data, rows added, rows available).

    Nothing is added until ``retraining.min_new_deliveries`` are available: a handful of new rows
    cannot change the model and would only move the test window onto too little data."""
    new = finished_deliveries(store or PredictionStore())
    new = new[~new["delivery_id"].isin(base["delivery_id"])]
    if len(new) < settings.retraining.min_new_deliveries:
        return base, 0, len(new)
    return pd.concat([base[COLUMNS], new], ignore_index=True), len(new), len(new)
