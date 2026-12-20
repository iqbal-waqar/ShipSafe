from __future__ import annotations

from pydantic import BaseModel


class RollbackRequest(BaseModel):
    reason: str = "rollback from frontend"
    actor: str = "frontend"
