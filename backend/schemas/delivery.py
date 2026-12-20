from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from shipsafe.config import settings

UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?Z$")


class DeliveryRequest(BaseModel):
    """One raw delivery exactly as the dispatch app sends it."""

    delivery_id: str | None = Field(None, examples=["P00042"])
    driver_id: str = Field(..., pattern=r"^D\d+$", examples=["D001"])
    pickup_time_utc: str = Field(
        ..., examples=["2026-11-03T04:30:00Z"], description="ISO-8601 UTC, must end in Z"
    )
    distance_km: float = Field(..., gt=0, le=100)
    parcel_weight_kg: float = Field(..., ge=0, le=50)
    raining: Literal[0, 1]

    @field_validator("pickup_time_utc")
    @classmethod
    def _utc(cls, v: str) -> str:
        if not UTC_RE.match(v):
            raise ValueError("pickup_time_utc must look like 2026-11-03T04:30:00Z (UTC)")
        return v


class Prediction(BaseModel):
    request_id: str
    delivery_id: str | None
    p_late: float
    risk_band: Literal["low", "medium", "high"]
    model_version: str
    features: dict


class BatchRequest(BaseModel):
    deliveries: list[DeliveryRequest] = Field(
        ..., min_length=1, max_length=settings.serving.max_batch_size
    )
