from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.auth import PROTECTED
from backend.interactors import registry as use_case
from backend.interactors.predict import model_state
from backend.schemas import RollbackRequest

router = APIRouter(tags=["model"], dependencies=PROTECTED)


@router.get("/model-info")
def model_info():
    if not model_state.loaded:
        raise HTTPException(503, "model not loaded")
    return model_state.info()


@router.get("/models")
def models():
    """Every registered version with alias, gate decision and provenance (Model history page)."""
    return use_case.model_history()


@router.post("/reload")
def reload_model():
    """Pick up a new production alias (after promotion or rollback) without a restart."""
    return use_case.reload()


@router.post("/rollback")
def rollback(body: RollbackRequest):
    return use_case.rollback(reason=body.reason, actor=body.actor)


@router.get("/evaluation")
def evaluation():
    """Chart data for the Model performance page: ROC, calibration, feature importance."""
    return use_case.evaluation()


@router.get("/plots/{name}")
def plot(name: Literal["roc_curve", "calibration_curve", "feature_importance"]):
    """Evaluation plots of the production model, straight from its MLflow run."""
    return FileResponse(use_case.plot_path(name), media_type="image/png")
