from __future__ import annotations

from fastapi import APIRouter

from backend.auth import PROTECTED
from backend.interactors import pipeline as use_case

router = APIRouter(tags=["pipeline"], dependencies=PROTECTED)


@router.get("/pipeline")
def pipeline():
    """The state of every step of the MLOps cycle (MLOps pipeline page)."""
    return use_case.overview()
