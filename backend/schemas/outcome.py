from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OutcomeRequest(BaseModel):
    delivery_id: str
    late: Literal[0, 1]


class OutcomeBatch(BaseModel):
    outcomes: list[OutcomeRequest] = Field(..., min_length=1, max_length=10000)
