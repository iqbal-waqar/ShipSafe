from __future__ import annotations

from fastapi import APIRouter
from pydantic import AwareDatetime

from backend.auth import PROTECTED
from backend.interactors import predict as use_case
from backend.interactors import weather as weather_use_case
from backend.schemas import BatchRequest, DeliveryRequest, OutcomeBatch, OutcomeRequest, Prediction

router = APIRouter(tags=["predict"], dependencies=PROTECTED)


@router.post("/predict", response_model=Prediction)
def predict(req: DeliveryRequest):
    return use_case.predict([req])[0]


@router.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: BatchRequest):
    return use_case.predict(batch.deliveries)


@router.post("/predict/by-hour")
def predict_by_hour(req: DeliveryRequest):
    """Chance late for the same delivery at every hour of the day. Not logged."""
    return use_case.by_hour(req)


@router.post("/predict/explain")
def explain(req: DeliveryRequest):
    """How much each detail raised or lowered this delivery's chance (SHAP values). Not logged."""
    return use_case.explain(req)


@router.get("/weather")
def weather(time: AwareDatetime):
    """Live or forecast weather in the pickup hour, to fill in the rain switch."""
    return weather_use_case.at_pickup(time)


@router.post("/outcome")
def outcome(body: OutcomeRequest | OutcomeBatch):
    rows = body.outcomes if isinstance(body, OutcomeBatch) else [body]
    return {"recorded": use_case.record_outcomes([r.model_dump() for r in rows])}


@router.delete("/predictions/{request_id}")
def remove_prediction(request_id: str):
    return {"removed": use_case.remove(request_id)}


@router.delete("/predictions")
def remove_all_predictions():
    """Empty the prediction log. Recorded outcomes and sent emails are kept."""
    return {"removed": use_case.remove_all()}
