"""ShipSafe prediction service.

The API accepts raw dispatch requests and returns a late-risk score. It never builds a feature
itself: the registered pyfunc model does, with the same code training used. Every prediction is
written to the prediction store so live accuracy can be measured once outcomes arrive.

    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Literal

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr, Field, field_validator

from shipsafe import __version__, notify
from shipsafe.config import PROJECT_ROOT, settings
from shipsafe.evaluate import risk_band
from shipsafe.features import RAW_REQUEST_COLUMNS
from shipsafe.store import PredictionStore
from shipsafe.tracking import (
    get_version_by_alias,
    list_versions,
    model_uri,
    production_version,
    setup_mlflow,
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Load .env (SMTP credentials, API key) if present; real environment variables win.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass

log = logging.getLogger("shipsafe.api")
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s",'
    '"logger":"%(name)s","msg":%(message)s}',
)

API_KEY = os.environ.get("SHIPSAFE_API_KEY")  # unset = open (local dev)
UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?Z$")


# ------------------------------------------------------------------------------ schemas
class DeliveryRequest(BaseModel):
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


class OutcomeRequest(BaseModel):
    delivery_id: str
    late: Literal[0, 1]


class OutcomeBatch(BaseModel):
    outcomes: list[OutcomeRequest] = Field(..., min_length=1, max_length=10000)


# ------------------------------------------------------------------------------ model state
class ModelState:
    def __init__(self) -> None:
        self.model = None
        self.version: str | None = None
        self.metadata: dict = {}
        self.loaded_at: str | None = None

    def load(self) -> None:
        setup_mlflow()
        mv = production_version()
        if mv is None:
            raise RuntimeError(
                f"no '{settings.mlflow.production_alias}' alias on "
                f"{settings.mlflow.model_name}; run training first"
            )
        if str(mv.version) == self.version:
            return
        model = mlflow.pyfunc.load_model(model_uri(version=mv.version))
        self.model, self.version = model, str(mv.version)
        self.metadata = model.unwrap_python_model().metadata
        self.loaded_at = datetime.now(UTC).isoformat()
        log.info(json.dumps({"event": "model_loaded", "version": self.version}))

    def predict(self, rows: list[DeliveryRequest]) -> list[Prediction]:
        if self.model is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "model not loaded")
        raw = pd.DataFrame([r.model_dump() for r in rows])
        py = self.model.unwrap_python_model()
        X = py.features(raw[RAW_REQUEST_COLUMNS])
        p = py.estimator.predict_proba(X)[:, 1]
        out = []
        for i, r in enumerate(rows):
            out.append(
                Prediction(
                    request_id=uuid.uuid4().hex,
                    delivery_id=r.delivery_id,
                    p_late=float(p[i]),
                    risk_band=risk_band(float(p[i])),
                    model_version=self.version,
                    features=X.iloc[i].to_dict(),
                )
            )
        return out


state = ModelState()
store: PredictionStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store
    store = PredictionStore()
    try:
        state.load()
    except Exception as exc:  # noqa: BLE001 - keep /health useful even without a model
        log.error(json.dumps({"event": "model_load_failed", "error": str(exc)}))
    yield


app = FastAPI(
    title="ShipSafe late-delivery API",
    version=__version__,
    lifespan=lifespan,
    description="Raw delivery in, late-risk score out. Features are built inside the "
    "registered model, never here.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("SHIPSAFE_CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------ auth + logging
def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")


@app.middleware("http")
async def access_log(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Response-Time-ms"] = f"{ms:.1f}"
    log.info(
        json.dumps(
            {
                "event": "request",
                "path": request.url.path,
                "method": request.method,
                "status": response.status_code,
                "latency_ms": round(ms, 1),
                "model_version": state.version,
            }
        )
    )
    return response


# ------------------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    ok = state.model is not None
    body = {
        "status": "ok" if ok else "degraded",
        "model_loaded": ok,
        "model_version": state.version,
        "api_version": __version__,
    }
    return JSONResponse(body, status_code=200 if ok else 503)


@app.get("/model-info")
def model_info():
    if state.model is None:
        raise HTTPException(503, "model not loaded")
    m = state.metadata
    return {
        "model_name": settings.mlflow.model_name,
        "version": state.version,
        "loaded_at": state.loaded_at,
        "trained_at": m.get("trained_at"),
        "date_ranges": m.get("date_ranges"),
        "data_sha256": m.get("data_sha256"),
        "git_commit": m.get("git_commit"),
        "features": m.get("features"),
        "test_auc": m.get("metrics", {}).get("test", {}).get("auc"),
        "baseline_test_auc": m.get("metrics", {}).get("baseline_test", {}).get("auc"),
        "risk_bands": settings.serving.risk_bands,
    }


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(req: DeliveryRequest):
    t0 = time.perf_counter()
    pred = state.predict([req])[0]
    _record([req], [pred], (time.perf_counter() - t0) * 1000)
    return pred


@app.post(
    "/predict/batch", response_model=list[Prediction], dependencies=[Depends(require_api_key)]
)
def predict_batch(batch: BatchRequest):
    t0 = time.perf_counter()
    preds = state.predict(batch.deliveries)
    _record(batch.deliveries, preds, (time.perf_counter() - t0) * 1000 / len(preds))
    return preds


@app.post("/outcome", dependencies=[Depends(require_api_key)])
def outcome(body: OutcomeRequest | OutcomeBatch):
    rows = body.outcomes if isinstance(body, OutcomeBatch) else [body]
    store.log_outcomes([r.model_dump() for r in rows])
    return {"recorded": len(rows)}


@app.post("/reload", dependencies=[Depends(require_api_key)])
def reload_model():
    """Pick up a new production alias (after promotion or rollback) without a restart."""
    before = state.version
    state.load()
    return {"previous_version": before, "current_version": state.version}


@app.get("/stats")
def stats():
    return store.counts() if store else {}


# ------------------------------------------------------------------------------ frontend data
@app.get("/models")
def models():
    """Every registered version with alias, gate decision and provenance (Model history page)."""
    setup_mlflow()
    prod = production_version()
    prev = get_version_by_alias(settings.mlflow.previous_alias)
    out = []
    for v in list_versions():
        t = v.tags
        ver = str(v.version)
        out.append(
            {
                "version": ver,
                "alias": (
                    "production"
                    if prod and str(prod.version) == ver
                    else "previous" if prev and str(prev.version) == ver else ""
                ),
                "created_at": datetime.fromtimestamp(
                    v.creation_timestamp / 1000, tz=UTC
                ).isoformat(),
                "test_auc": float(t["test_auc"]) if "test_auc" in t else None,
                "baseline_test_auc": (
                    float(t["baseline_test_auc"]) if "baseline_test_auc" in t else None
                ),
                "gate_decision": t.get("gate.decision", ""),
                "gate_reason": t.get("gate.reason", ""),
                "train_date_range": t.get("train.date_range", ""),
                "test_date_range": t.get("test.date_range", ""),
                "data_sha256": t.get("data.sha256", ""),
                "git_commit": t.get("git.commit", ""),
                "run_id": v.run_id,
                "description": v.description or "",
            }
        )
    return out


@app.get("/monitoring/latest")
def monitoring_latest():
    """The most recent monitoring report (written by `python -m shipsafe.monitor`)."""
    path = settings.paths.reports_dir / "monitoring_latest.json"
    if not path.exists():
        raise HTTPException(404, "no monitoring report yet; run `make monitor`")
    return json.loads(path.read_text())


@app.get("/predictions/summary")
def predictions_summary():
    """Volume per day, band shares, latency and live AUC from the prediction store."""
    if store is None:
        return {}
    preds = store.predictions()
    if preds.empty:
        return {"total": 0, "per_day": [], "bands": {}, "live": None, "recent": []}
    preds["day"] = pd.to_datetime(preds["predicted_at"]).dt.strftime("%Y-%m-%d")
    per_day = (
        preds.groupby("day")
        .agg(volume=("p_late", "size"), mean_p=("p_late", "mean"))
        .reset_index()
        .to_dict("records")
    )
    bands = preds["risk_band"].value_counts().to_dict()
    live = None
    joined = store.predictions_with_outcomes()
    if len(joined) >= 50 and joined["late"].nunique() > 1:
        from shipsafe.evaluate import band_table, classification_metrics

        m = classification_metrics(joined["late"], joined["p_late"])
        bt = band_table(joined["late"], joined["p_late"]).reset_index()
        live = {
            **m,
            "rows": int(len(joined)),
            "bands": bt.fillna(0).to_dict("records"),
            "test_auc": state.metadata.get("metrics", {}).get("test", {}).get("auc"),
        }
    recent = preds.sort_values("predicted_at", ascending=False).head(20)[
        ["predicted_at", "delivery_id", "driver_id", "p_late", "risk_band", "model_version"]
    ]
    return {
        "total": int(len(preds)),
        "per_day": per_day,
        "bands": bands,
        "mean_latency_ms": (
            float(preds["latency_ms"].dropna().mean())
            if preds["latency_ms"].notna().any()
            else None
        ),
        "live": live,
        "recent": _records(recent),
        "alerts": _records(store.alerts(20)),
    }


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame rows as JSON-safe dicts: NaN becomes null, never the invalid token NaN."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


@app.get("/diagnosis")
def diagnosis():
    """The per-bug numbers table from docs/diagnosis_numbers.md (Performance page)."""
    path = PROJECT_ROOT / "docs" / "diagnosis_numbers.md"
    if not path.exists():
        raise HTTPException(404, "run `make diagnose` first")
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Variant" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows.append(
            {
                "variant": cells[0],
                "offline_auc": float(cells[1]),
                "live_auc": float(cells[2]),
                "gap": float(cells[3]),
                "low_risk_count": int(cells[4]),
                "low_risk_late_rate": float(cells[5].rstrip("%")) / 100,
            }
        )
    return rows


@app.get("/plots/{name}")
def plot(name: Literal["roc_curve", "calibration_curve", "feature_importance"]):
    """Evaluation plots of the production model, straight from its MLflow run."""
    if state.model is None:
        raise HTTPException(503, "model not loaded")
    mv = production_version()
    local = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path=f"evaluation/{name}.png"
    )
    return FileResponse(local, media_type="image/png")


# ------------------------------------------------------------------------------ notifications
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


def _notification_context(pred: dict) -> tuple[str, str, dict]:
    features = json.loads(pred.get("features") or "{}")
    local = pd.Timestamp(pred["pickup_time_utc"]).tz_convert(settings.timezone)
    ctx = {
        "delivery_id": pred.get("delivery_id") or pred["request_id"][:8].upper(),
        "pickup_local": local.strftime("%d %b %Y, %H:%M"),
        "distance_km": pred["distance_km"],
        "p_late": f"{pred['p_late']:.0%}",
        "reasons": notify.reasons_for(features, pred["raining"]),
    }
    subject, body = notify.render(pred["risk_band"], ctx)
    return subject, body, ctx


@app.get("/notify/preview/{request_id}", response_model=NotifyPreview)
def notify_preview(request_id: str):
    """The email that /notify would send for this prediction, for the operator to review."""
    pred = store.prediction(request_id) if store else None
    if pred is None:
        raise HTTPException(404, "unknown request_id")
    subject, body, ctx = _notification_context(pred)
    return NotifyPreview(
        subject=subject,
        body=body,
        html=notify.render_html(pred["risk_band"], ctx, body),
        risk_band=pred["risk_band"],
        dry_run=not notify.SmtpSettings.from_env().configured,
    )


@app.get("/notify/preview/{request_id}/html", include_in_schema=False)
def notify_preview_html(request_id: str, body: str | None = None):
    """The rendered HTML email, for an <iframe> preview in the web UI."""
    pred = store.prediction(request_id) if store else None
    if pred is None:
        raise HTTPException(404, "unknown request_id")
    _, default_body, ctx = _notification_context(pred)
    return HTMLResponse(notify.render_html(pred["risk_band"], ctx, body or default_body))


@app.post("/notify", dependencies=[Depends(require_api_key)])
def notify_customer(req: NotifyRequest):
    """Email the customer a message chosen by the prediction's risk band, and log it."""
    pred = store.prediction(req.request_id) if store else None
    if pred is None:
        raise HTTPException(404, "unknown request_id")
    subject, body, ctx = _notification_context(pred)
    if req.message:
        body = req.message
    html_body = notify.render_html(pred["risk_band"], ctx, body)
    result = notify.send_email(req.to_email, subject, body, html_body)
    store.log_notification(
        {
            "request_id": req.request_id,
            "delivery_id": pred.get("delivery_id"),
            "to_email": req.to_email,
            "risk_band": pred["risk_band"],
            "p_late": pred["p_late"],
            "subject": subject,
            **result,
        }
    )
    log.info(
        json.dumps(
            {"event": "notification", "to": req.to_email, "band": pred["risk_band"], **result}
        )
    )
    if result["status"] == "failed":
        raise HTTPException(502, result["detail"])
    return {**result, "subject": subject, "risk_band": pred["risk_band"]}


@app.get("/notifications")
def notifications(limit: int = 50):
    return _records(store.notifications(limit)) if store else []


class RollbackRequest(BaseModel):
    reason: str = "rollback from frontend"
    actor: str = "frontend"


@app.post("/rollback", dependencies=[Depends(require_api_key)])
def rollback_endpoint(body: RollbackRequest):
    from shipsafe.promote import rollback

    setup_mlflow()
    try:
        restored, demoted = rollback(reason=body.reason, actor=body.actor)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    state.load()
    return {"production_version": restored, "previous_version": demoted}


# ------------------------------------------------------------------------------ static frontend
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR), name="frontend")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/app/html/index.html")


def _record(reqs: list[DeliveryRequest], preds: list[Prediction], latency_ms: float) -> None:
    if store is None:
        return
    try:
        store.log_predictions(
            [
                {**r.model_dump(), **p.model_dump(), "latency_ms": latency_ms}
                for r, p in zip(reqs, preds, strict=False)
            ]
        )
    except Exception as exc:  # noqa: BLE001 - never fail a prediction because logging failed
        log.error(json.dumps({"event": "store_write_failed", "error": str(exc)}))
