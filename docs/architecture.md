# Architecture

Two loops. The training loop can only promote a model that wins. The serving loop logs every
prediction so the monitor can measure live accuracy and feed drift back into retraining.

```
 TRAINING LOOP                                                        
 ┌──────────┐  ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐
 │ Raw data │→ │ Validate  │→ │ Features │→ │  Train   │→ │ Promotion    │
 │ CSV +    │  │ Pandera   │  │ ONE      │  │ time     │  │ gate         │
 │ SHA-256  │  │ schema    │  │ pipeline │  │ split,   │  │ vs baseline  │
 └──────────┘  └───────────┘  └──────────┘  │ MLflow   │  │ vs production│
      ▲                                      └──────────┘  └──────┬───────┘
      │ weekly / on drift / manual                                │ pass
 ┌────┴─────┐  ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌──────▼───────┐
 │ Retrain  │← │ Monitor   │← │ Predict. │← │ FastAPI  │← │ Registry     │
 │ Prefect  │  │ PSI, live │  │ store    │  │ pyfunc   │  │ production   │
 │ flow     │  │ AUC,      │  │ + out-   │  │ in       │  │ alias        │
 └──────────┘  │ alerts    │  │ comes    │  │ Docker   │  │ previous     │
               └───────────┘  └──────────┘  └──────────┘  └──────────────┘
 SERVING LOOP
 ┌────────────────────────────────────────────────────────────────────────┐
 │ Web UI (HTML/CSS/JS, served by the API): Predict · Performance · Monitoring · History │
 └────────────────────────────────────────────────────────────────────────┘
```

## Components

| Component | Code | Runs as |
|---|---|---|
| Config | `config/config.yaml`, `src/shipsafe/config.py` | imported everywhere; env overrides for tracking URI, store, reports |
| Validation | `src/shipsafe/validation.py` | before training (`DeliveriesSchema`) and on live batches (`LiveRequestSchema`); API uses Pydantic for single requests |
| Feature pipeline | `src/shipsafe/features.py` | the only place features are built |
| Split | `src/shipsafe/split.py` | time-based, asserted chronological |
| Training | `src/shipsafe/train.py` | `make train`, Prefect task, CI step |
| Evaluation | `src/shipsafe/evaluate.py` | metrics, bootstrap CI, baseline, plots |
| Packaging | `src/shipsafe/model.py` | MLflow pyfunc = estimator + driver history + metadata |
| Promotion gate | `src/shipsafe/promote.py` | after every training run; rollback |
| Provenance | `src/shipsafe/tracking.py` | data hash, git commit, registry lookups |
| Prediction store | `src/shipsafe/store.py` | SQLAlchemy; SQLite locally, PostgreSQL in Compose and on Azure (`predictions`, `outcomes`, `alerts`, `notifications`) |
| Notifications | `src/shipsafe/notify.py` | risk-band email templates (text + HTML), SMTP with dry-run |
| API | `api/main.py` | `uvicorn`, Docker service `api` |
| Monitoring | `src/shipsafe/monitor.py` | `make monitor`, Prefect task; HTML + JSON reports |
| Orchestration | `pipelines/training_flow.py` | Prefect flow, weekly cron, works without Prefect too |
| Web UI | `frontend/` | plain HTML/CSS/JS served by the API at `/` |
| CI/CD | `.github/workflows/ci.yml` | lint, tests with coverage, end-to-end train, Docker build, GHCR push on main |

## Why the model carries its own feature code

`models:/shipsafe-late-delivery@production` is a pyfunc whose `predict()` takes raw dispatch
requests. It contains the estimator, the full driver history (so the point-in-time rate can be
computed for any request time) and a metadata file (dates, hash, metrics). The API therefore
never builds a feature, and any version can be scored on any set of raw deliveries through the
same path, which is what the promotion gate does when it compares a candidate with production.

## Request flow

1. Dispatch POSTs a raw delivery to `/predict` (Pydantic rejects bad input with 422).
2. The API calls the loaded pyfunc, which converts the UTC timestamp to Karachi, looks up the
   driver's history strictly before pickup, builds the six features and scores them.
3. Response: `p_late`, `risk_band`, `model_version`, the features used.
4. The prediction is written to the store with a request id and latency.
5. When the delivery completes, `/outcome` records `late`; the monitor joins the two.

## Promotion flow

1. Train on the time split, evaluate on October, compute baseline on the same rows.
2. Register the pyfunc as a new version with provenance tags.
3. Load the current production version and score it on the **same October deliveries**, sent as
   raw dispatch requests.
4. Decide: beats baseline, beats production by ≥ 0.005 AUC, Brier not worse.
5. Promoted: old version gets `previous`, new gets `production`, API reloads. Refused: tags only.

## Environments

| | Local dev | Docker Compose | CI |
|---|---|---|---|
| MLflow | `sqlite:///mlflow.db`, artifacts in `mlruns/` | `mlflow` service on :5000 backed by the `postgres` container | temp sqlite per test session |
| Store | `sqlite:///data/predictions.db` | `postgres` container, db `shipsafe` | temp sqlite, plus PostgreSQL 16 service for `test_store.py` |
| Production | | | Azure Database for PostgreSQL for both, Blob Storage for artifacts (see `docs/azure_postgres.md`) |
| API key | unset (open) | `SHIPSAFE_API_KEY` from `.env` | n/a |
