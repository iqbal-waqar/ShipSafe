"""Data contracts. Bad data is rejected before training and before serving.

Two schemas:
- ``DeliveriesSchema``: the historical training file (local Karachi ``pickup_time`` + ``late``).
- ``LiveRequestSchema``: what the dispatch app sends (``pickup_time_utc`` ending in ``Z``).
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

DRIVER_ID_PATTERN = r"^D\d+$"
UTC_ISO_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?Z$"
LOCAL_PATTERN = r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?$"


class DataValidationError(ValueError):
    """Raised when a data file or request batch violates its contract."""


_common = {
    "driver_id": Column(str, Check.str_matches(DRIVER_ID_PATTERN), nullable=False),
    "distance_km": Column(float, Check.in_range(0, 100, include_min=False), coerce=True),
    # weights are rounded to 0.1 kg in the source system, so 0.0 is a legitimate value
    "parcel_weight_kg": Column(float, Check.in_range(0, 50), coerce=True),
    "raining": Column(int, Check.isin([0, 1]), coerce=True),
}

DeliveriesSchema = DataFrameSchema(
    {
        "delivery_id": Column(str, unique=True, nullable=False),
        "pickup_time": Column(str, Check.str_matches(LOCAL_PATTERN), nullable=False),
        **_common,
        "late": Column(int, Check.isin([0, 1]), coerce=True),
    },
    strict=False,
    name="deliveries",
)

LiveRequestSchema = DataFrameSchema(
    {
        "driver_id": _common["driver_id"],
        "pickup_time_utc": Column(str, Check.str_matches(UTC_ISO_PATTERN), nullable=False),
        "distance_km": _common["distance_km"],
        "parcel_weight_kg": _common["parcel_weight_kg"],
        "raining": _common["raining"],
    },
    strict=False,
    name="live_requests",
)


def _run(schema: DataFrameSchema, df: pd.DataFrame) -> pd.DataFrame:
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        failures = exc.failure_cases[["column", "check", "failure_case"]].head(10)
        raise DataValidationError(
            f"{schema.name}: {len(exc.failure_cases)} violation(s)\n{failures.to_string()}"
        ) from exc


def validate_deliveries(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the historical deliveries file. Returns the coerced frame."""
    return _run(DeliveriesSchema, df)


def validate_live_requests(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a batch of raw dispatch requests. Returns the coerced frame."""
    return _run(LiveRequestSchema, df)
