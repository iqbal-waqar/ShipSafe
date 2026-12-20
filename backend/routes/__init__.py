"""HTTP routers. Handlers validate input via schemas and delegate to interactors."""

from backend.routes import auth, health, model, monitoring, notify, pipeline, predict

ROUTERS = [
    health.router,
    auth.router,
    predict.router,
    model.router,
    monitoring.router,
    pipeline.router,
    notify.router,
]
