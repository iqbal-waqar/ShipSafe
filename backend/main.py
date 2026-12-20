"""FastAPI application factory.

uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend import database
from backend.interactors.predict import model_state
from backend.routes import ROUTERS
from shipsafe import __version__
from shipsafe.config import PROJECT_ROOT

FRONTEND_DIR = PROJECT_ROOT / "frontend"

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}',
)
log = logging.getLogger("shipsafe.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_store()
    try:
        model_state.load()
    except Exception as exc:  # noqa: BLE001 - keep /health useful even without a model
        log.error(json.dumps({"event": "model_load_failed", "error": str(exc)}))
    yield


def create_app() -> FastAPI:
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
                    "model_version": model_state.version,
                }
            )
        )
        return response

    for router in ROUTERS:
        app.include_router(router)

    if FRONTEND_DIR.exists():
        app.mount("/app", StaticFiles(directory=FRONTEND_DIR), name="frontend")

        @app.get("/", include_in_schema=False)
        def root():
            return RedirectResponse("/app/html/index.html")

    return app


app = create_app()
