# ShipSafe: late-delivery risk with a production-grade MLOps lifecycle

[![CI](https://github.com/iqbal-waqar/ShipSafe/actions/workflows/ci.yml/badge.svg)](https://github.com/iqbal-waqar/ShipSafe/actions/workflows/ci.yml)

ShipSafe predicts, before dispatch, the chance that a parcel in Karachi will arrive late, and
wraps the model in an MLOps lifecycle built so that **a bad model cannot quietly reach
production**.

It starts from a real failure. A model scored an offline AUC of **0.837**, was auto-promoted by
the rule "AUC ≥ 0.80", and after one week live had an AUC of **0.549**. Nothing crashed, no
error was logged. This repository diagnoses why, fixes it, and builds the system that stops it
happening again.

| | Before | After |
|---|---|---|
| Offline AUC | 0.837 (inflated) | **0.734** (honest) |
| Live AUC (first week, 1,400 deliveries) | 0.549 | **0.739** |
| Offline–live gap | 0.29 | **0.005** |
| Late rate in the "low risk" band | 18.5% | **8.3%** |
| Promotion rule | fixed AUC ≥ 0.80 | beats baseline **and** current production on the same test deliveries |
| Traceability | row count | train/test dates, data SHA-256, git commit, params, CI on every version |
| Failure detection | a week, by hand | daily drift + live-AUC monitor; the hour check catches the original bug on day one |

The three root causes, each with a number, are in [docs/diagnosis.md](docs/diagnosis.md).

## Quick start

```bash
make venv            # python3 -m venv .venv + all dependencies
source .venv/bin/activate

make train           # train, log to MLflow, register, run the promotion gate
make check-live      # score the first live week through the production model
make test            # 103 tests, ~1 min, with coverage
make serve           # FastAPI + web UI on http://localhost:8000  (Swagger at /docs)
make mlflow-ui       # MLflow on http://localhost:5000
```

Or everything in containers:

```bash
cp .env.example .env
docker compose up --build                       # mlflow :5000, api + web UI :8000
docker compose --profile orchestration up       # + Prefect server :4200 and the weekly scheduler
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose --profile https up -d --build   # on a server: HTTPS for SITE_DOMAIN in .env
```

The `trainer` service trains and promotes a first model if the registry is empty, so the API
starts with a production model.

**On a public server**, set `SITE_DOMAIN` in `.env` to the machine's DNS name and open only ports 80
and 443. Caddy gets and renews the certificate. Every other port listens on the machine itself only;
reach MLflow or Prefect from a laptop with `ssh -L 5000:localhost:5000 user@server`.

**The weekly loop.** Every Monday at 02:00 Karachi time the scheduler adds finished deliveries
(scored ones whose real result was recorded, on the Predict page or with `POST /outcome`) to the
training data, retrains, runs the gate, reloads the API if a better model was promoted, and checks
the live model on the newest predictions. New results are used once 500 are available; the test
window then moves forward to the newest month. `make pipeline` runs the same job once, now.

## What "production ready" means here

1. **One feature pipeline.** `build_features()` in `src/shipsafe/features.py` is the only place a
   model input is computed. Training, the promotion gate, the API and the web UI all call it.
   The registered model is an MLflow `pyfunc` that carries the feature code, the driver history and
   the estimator, so serving sends raw requests and nothing else.
2. **No leakage.** A driver's late rate uses only deliveries strictly before the pickup being
   scored, smoothed toward the global rate. A delivery can never see its own outcome. A test flips
   outcomes and proves the features do not move.
3. **Honest evaluation.** Train May–mid September, validate late September, test October. Every
   test date is after every training date. The offline AUC and the live AUC agree to 0.005.
4. **A real promotion gate.** A new version gets the `production` alias only if it beats a logistic
   baseline and, when one exists, beats the current production model by ≥ 0.005 AUC on the same
   October deliveries with calibration (Brier) not worse. Every decision is tagged on the run and
   the version. The displaced version gets the `previous` alias; `make rollback` swaps them.
5. **Provenance.** Each MLflow run and model version records the train/valid/test date ranges, the
   SHA-256 of the data file, row counts, the git commit, parameters, a bootstrap AUC interval and
   evaluation plots.
6. **Data contracts.** Pandera schemas reject bad training data; Pydantic rejects bad requests
   with 422.
7. **Monitoring.** `python -m shipsafe.monitor` computes PSI per feature, prediction drift, live
   AUC against the test AUC, late rate per risk band and the unknown-driver share, writes an HTML
   and JSON report, and raises alerts into the prediction store. A shifted hour distribution raises
   a "check timezone handling" alert.
8. **Automation.** GitHub Actions lints, runs the full suite with coverage, trains end-to-end on a
   fresh registry, builds the Docker image and pushes it to GHCR on `main`. A Prefect flow
   retrains weekly (Monday 02:00 PKT) or on demand and never promotes unless the gate passes.

## Repository layout

```
shipsafe/
├── config/config.yaml           all paths, dates, thresholds
├── data/
│   ├── raw/deliveries.csv       9,000 deliveries, May–Oct 2026 (training)
│   └── live/production_week1.csv  1,400 deliveries, 1–7 Nov 2026 (first live week + outcomes)
├── src/shipsafe/
│   ├── config.py                typed settings with env overrides
│   ├── validation.py            Pandera schemas (training file, live requests)
│   ├── features.py              THE feature pipeline: timezone, point-in-time driver rate
│   ├── split.py                 time-based split, asserted chronological
│   ├── evaluate.py              metrics, bootstrap CI, baseline, plots
│   ├── model.py                 MLflow pyfunc wrapper (features + history + estimator)
│   ├── train.py                 train, log provenance, register, gate
│   ├── promote.py               promotion gate and rollback
│   ├── tracking.py              MLflow setup, data hash, git commit, registry lookups
│   ├── store.py                 prediction / outcome / alert / notification store (SQLAlchemy: SQLite or PostgreSQL)
│   ├── notify.py                risk-band email templates, SMTP delivery with dry-run
│   └── monitor.py               drift, live accuracy, alerts, HTML report
├── backend/                     FastAPI service
│   ├── main.py                  app factory: middleware, lifespan, static frontend, routers
│   ├── auth.py                  admin JWT / service-key dependency
│   ├── routes/                  HTTP endpoints (health, auth, predict, model, monitoring, notify)
│   ├── schemas/                 pydantic request/response models
│   ├── interactors/             use cases: predict, notify, registry, monitoring
│   ├── services/                third-party integrations: MLflow registry, SMTP email
│   └── database/                prediction-store access
├── frontend/                    web UI (plain HTML/CSS/JS, served by the API at /)
│   ├── html/index.html          Predict · Performance · Monitoring · Model history
│   ├── css/styles.css           design tokens, light/dark theme, responsive layout
│   └── js/ api.js · charts.js · app.js   API client, dependency-free canvas charts, views
├── pipelines/training_flow.py   Prefect flow (validate → train → gate → monitor → notify)
├── scripts/
│   ├── check_live.py            offline vs live AUC for any version
│   ├── diagnose.py              reproduce the failure, one number per bug
│   ├── replay_live.py           push the live week through the API + post outcomes
│   └── rollback.py              one-command rollback
├── tests/                       103 tests: parity, leakage, timezone, split, validation,
│                                gate accept/refuse, rollback, API contract, drift, offline-vs-live
├── docs/                        diagnosis, architecture, model card
├── .github/workflows/ci.yml     lint → tests → e2e train → Docker build → GHCR push
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml · requirements.txt
```

## The tests that would have caught it

| Test | Proves | Bug it catches |
|---|---|---|
| `test_training_path_and_serving_path_give_identical_features` | same deliveries as history rows and as raw requests → identical features | training–serving skew |
| `test_utc_pickup_is_converted_to_karachi_hour` | 03:00 UTC → hour 8 | UTC bug |
| `test_a_deliverys_own_outcome_cannot_leak_into_its_features` | flipping a delivery's `late` leaves its features unchanged | target leakage |
| `test_driver_rate_uses_only_earlier_deliveries` | rate on day 3 comes from days 1–2 only | leakage through time |
| `test_every_test_date_is_after_every_train_date` | chronological split | shuffled split |
| `test_unknown_driver_gets_the_global_rate_not_zero` | no history → global rate | wrong default |
| `test_a_deliberately_worse_model_is_refused_production` | weak model trained, gate refuses, alias unchanged | weak promotion rule |
| `test_a_better_model_is_promoted_and_the_old_one_becomes_previous` | alias swap + rollback | gate logic |
| `test_offline_and_live_auc_agree` | gap ≤ 0.03 on the real live week | overall honesty |
| `test_run_records_date_ranges_and_data_hash` | provenance tags on run and version | lost traceability |
| `test_invalid_request_returns_422` (×7) | bad input rejected | bad input data |
| `test_monitoring_catches_the_original_timezone_bug` | shifted hours → ALERT | silent failure |

## Databases

Two relational stores, both selected by a connection URL, so nothing changes in code between
environments:

| Store | Local default | Docker Compose | Production (Azure) |
|---|---|---|---|
| MLflow metadata: runs, metrics, versions, aliases | `sqlite:///mlflow.db` | bundled `postgres` container, db `mlflow` | Azure Database for PostgreSQL, db `mlflow` |
| Prediction store: predictions, outcomes, alerts, notifications | `sqlite:///data/predictions.db` | bundled `postgres` container, db `shipsafe` | Azure Database for PostgreSQL, db `shipsafe` |

Set `SHIPSAFE_DATABASE_URL` and `MLFLOW_TRACKING_URI` in `.env` to point at any PostgreSQL. The store
is tested on both engines (`make test-postgres`), CI runs the store tests against a real PostgreSQL
16 service, and `make db-check` verifies a connection without printing the password. Setup steps
for Azure, including the cheap tier to pick, are in [docs/azure_postgres.md](docs/azure_postgres.md).
Model artifacts (the pyfunc, plots) are files under `mlruns/`; `make move-models`
copies them to Azure Blob Storage so other servers can load them.

## Web frontend

`make serve` and open <http://localhost:8000/>. Plain HTML, CSS and JavaScript, no build step,
no framework. Four pages:

| Page | Shows |
|---|---|
| Predict | Form in Karachi local time (converted to UTC for the API) → gauge with risk band, the six features the model saw, recent predictions. `?demo=1` auto-scores a delivery. |
| Performance | Production version KPIs, the before/after bug table and chart, ROC, calibration and importance plots from the MLflow run, full provenance. |
| Monitoring | Latest report status, feature drift bars with warn/alert thresholds, late rate per risk band, prediction volume, alerts, drift detail. |
| Model history | Every version with alias, gate decision and reason, dates, data hash; reload and one-click rollback. |

Light and dark theme follow the OS, with a toggle. To point the UI at a different API, open it with
`?api=http://host:8000`.

## Demo script (about 5 minutes)

1. `docker compose up --build`, open <http://localhost:8000/>. Predict one delivery, show the band
   and the features the model saw. Try an unknown driver and a rush-hour time.
2. **Performance** page: the before/after table, ROC and calibration, late rate per band.
3. MLflow at :5000: two runs, the refused v1 and the promoted v2, date ranges and data hash as tags.
4. `make train-worse`: a model on two weak features. The gate refuses it; the **Model
   history** page shows "refused" and why.
5. `make replay` then **Monitoring** page: drift bars, live AUC, prediction volume.
6. Show the Prefect flow (`--profile orchestration`) and the green CI run on GitHub.

## Two sentences for the operations manager

The first model was partly shown each driver's real outcome while being tested, and was tested on
dates it had already learned from, so its score was too high. Live, it also got pickup times five
hours off, so its rush-hour patterns pointed at the wrong hours.

## Credits

The starting point, data and the original (broken) code are from exercise
[05-great-offline-wrong-in-production](https://github.com/kashif-se/data-problems-from-the-field/tree/main/05-great-offline-wrong-in-production)
by kashif-se. The diagnosis, feature pipeline, gate, service, monitoring and tests here are new.
