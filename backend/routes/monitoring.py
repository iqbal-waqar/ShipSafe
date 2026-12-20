from __future__ import annotations

from fastapi import APIRouter

from backend.auth import PROTECTED
from backend.interactors import monitoring as use_case

router = APIRouter(tags=["monitoring"], dependencies=PROTECTED)


@router.get("/monitoring/latest")
def monitoring_latest():
    return use_case.latest_report()


@router.get("/predictions/summary")
def predictions_summary():
    return use_case.summary()


@router.get("/diagnosis")
def diagnosis():
    return use_case.diagnosis()
