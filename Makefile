.DEFAULT_GOAL := help
PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
export MLFLOW_DISABLE_AGENT_HINT=1

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## create .venv and install everything (runtime + dev)
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt -e ".[dev]"

train:  ## train, log to MLflow, register and run the promotion gate
	$(PY) -m shipsafe.train

train-worse:  ## train a deliberately weak model to watch the gate refuse it
	$(PY) -m shipsafe.train --features raining,parcel_weight_kg --run-name deliberately-worse

check-live:  ## score the first live week through the production model
	$(PY) scripts/check_live.py

diagnose:  ## reproduce the original failure, one number per bug
	$(PY) scripts/diagnose.py

serve:  ## run the API + web frontend on :8000 (UI at /, Swagger at /docs)
	.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

frontend:  ## open the web frontend in the browser (API must be running)
	xdg-open http://localhost:8000/ 2>/dev/null || open http://localhost:8000/

mlflow-ui:  ## open the MLflow UI on :5000 (uses MLFLOW_TRACKING_URI from .env, else local sqlite)
	.venv/bin/mlflow ui --port 5000 --backend-store-uri "$$($(PY) -c 'from dotenv import dotenv_values; import os; print(os.environ.get("MLFLOW_TRACKING_URI") or dotenv_values(".env").get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db")')"

monitor:  ## drift + live accuracy report on the live file
	$(PY) -m shipsafe.monitor

monitor-store:  ## drift + live accuracy from the API prediction store
	$(PY) -m shipsafe.monitor --from-store

replay:  ## replay the live week through the running API (fills the store)
	$(PY) scripts/replay_live.py

rollback:  ## move production back to the previous version
	$(PY) scripts/rollback.py --reason "$(REASON)"

pipeline:  ## run the weekly job once now: learn from new results, gate, monitor
	$(PY) pipelines/training_flow.py

prefect-ui:  ## run a local Prefect server + UI on :4200 (then `make pipeline` or `make schedule` in another terminal)
	.venv/bin/prefect server start --host 127.0.0.1 --port 4200

schedule:  ## register the weekly retraining schedule with the running Prefect server and serve it
	PREFECT_API_URL=http://127.0.0.1:4200/api $(PY) pipelines/training_flow.py --serve

test:  ## run the test suite with coverage
	$(PY) -m pytest --cov=src/shipsafe --cov=backend --cov-report=term-missing

test-fast:  ## unit tests only (no training)
	$(PY) -m pytest -m "not slow"

lint:  ## ruff + black --check
	.venv/bin/ruff check src backend tests scripts pipelines
	.venv/bin/black --check src backend tests scripts pipelines

format:  ## auto-format
	.venv/bin/ruff check --fix src backend tests scripts pipelines
	.venv/bin/black src backend tests scripts pipelines

audit:  ## scan dependencies for known vulnerabilities
	.venv/bin/pip-audit -r requirements.txt

move-models:  ## copy model files to shared storage, e.g. TO=wasbs://models@ACCOUNT.blob.core.windows.net/shipsafe
	$(PY) scripts/move_model_files.py --to "$(TO)"

docker-build:  ## build the service image
	docker build -t shipsafe:latest .

up:  ## start mlflow + api (with web UI)
	docker compose up --build

up-all:  ## also start Prefect server + weekly scheduler
	docker compose --profile orchestration up --build

down:  ## stop everything
	docker compose --profile orchestration down

hash-password:  ## generate ADMIN_PASSWORD_HASH and JWT_SECRET lines for .env
	$(PY) scripts/hash_password.py

db-check:  ## verify the configured prediction-store and MLflow databases (reads .env)
	$(PY) scripts/check_db.py

test-postgres:  ## run the store tests against PostgreSQL (set SHIPSAFE_TEST_DATABASE_URL)
	$(PY) -m pytest -q tests/test_store.py

reset:  ## delete local MLflow store, artifacts, prediction store and reports
	rm -rf mlflow.db mlruns reports data/predictions.db

.PHONY: help venv train train-worse check-live diagnose serve frontend mlflow-ui monitor monitor-store replay rollback pipeline prefect-ui schedule test test-fast test-postgres db-check hash-password lint format audit docker-build up up-all down reset
