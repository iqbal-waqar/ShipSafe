"""ShipSafe backend (FastAPI).

Layout
------
main.py         application factory: middleware, lifespan, static frontend, routers
auth.py         admin login / service-key dependency used by the routes
schemas/        request and response models (pydantic)
routes/         HTTP endpoints only; each handler delegates to an interactor
interactors/    use cases: predict, notify, registry, monitoring
services/       third-party integrations: MLflow registry, SMTP email
database/       prediction-store access (SQLAlchemy, SQLite or PostgreSQL)

The ML core (features, training, gate, monitoring) lives in ``src/shipsafe`` and is imported,
never duplicated, here.
"""
