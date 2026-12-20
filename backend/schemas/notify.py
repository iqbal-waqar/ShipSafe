from __future__ import annotations

from pydantic import BaseModel, EmailStr, Field


class NotifyRequest(BaseModel):
    request_id: str = Field(..., description="request_id returned by /predict")
    to_email: EmailStr
    message: str | None = Field(None, max_length=4000, description="override the template body")


class NotifyPreview(BaseModel):
    to_email: EmailStr | None = None
    subject: str
    body: str
    html: str
    risk_band: str
    dry_run: bool
