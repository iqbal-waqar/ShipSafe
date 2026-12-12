.DEFAULT_GOAL := help
PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
export MLFLOW_DISABLE_AGENT_HINT=1

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## create .venv and install everything (dev + dashboard)
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt -e ".[dev,dashboard]"

train:  ## train, log to MLflow, register and run the promotion gate
	$(PY) -m shipsafe.train

train-worse:  ## train a deliberately weak model to watch the gate refuse it
	$(PY) -m shipsafe.train --features raining,parcel_weight_kg --run-name deliberately-worse

check-live:  ## score the first live week through the production model
	$(PY) scripts/check_live.py

diagnose:  ## reproduce the original failure, one number per bug
	$(PY) scripts/diagnose.py

serve:  ## run the API + web frontend on :8000 (UI at /, Swagger at /docs)
	.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

frontend:  ## open the web frontend in the browser (API must be running)
	xdg-open http://localhost:8000/ 2>/dev/null || open http://localhost:8000/

dashboard:  ## run the Streamlit UI on :8501
	.venv/bin/streamlit run dashboard/app.py

mlflow-ui:  ## open the MLflow UI on :5000
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

monitor:  ## drift + live accuracy report on the live file
	$(PY) -m shipsafe.monitor

monitor-store:  ## drift + live accuracy from the API prediction store
	$(PY) -m shipsafe.monitor --from-store

replay:  ## replay the live week through the running API (fills the store)
	$(PY) scripts/replay_live.py

rollback:  ## move production back to the previous version
	$(PY) scripts/rollback.py --reason "$(REASON)"

pipeline:  ## run the full training flow once (Prefect if installed)
	$(PY) pipelines/training_flow.py

test:  ## run the test suite with coverage
	$(PY) -m pytest --cov=src/shipsafe --cov=api --cov-report=term-missing

test-fast:  ## unit tests only (no training)
	$(PY) -m pytest -m "not slow"

lint:  ## ruff + black --check
	.venv/bin/ruff check src api tests scripts pipelines dashboard
	.venv/bin/black --check src api tests scripts pipelines dashboard

format:  ## auto-format
	.venv/bin/ruff check --fix src api tests scripts pipelines dashboard
	.venv/bin/black src api tests scripts pipelines dashboard

audit:  ## scan dependencies for known vulnerabilities
	.venv/bin/pip-audit -r requirements.txt

docker-build:  ## build the service image
	docker build -t shipsafe:latest .

up:  ## start mlflow + api + dashboard
	docker compose up --build

up-all:  ## also start Prefect server + weekly scheduler
	docker compose --profile orchestration up --build

down:  ## stop everything
	docker compose --profile orchestration down

reset:  ## delete local MLflow store, artifacts, prediction store and reports
	rm -rf mlflow.db mlruns reports data/predictions.db

.PHONY: help venv train train-worse check-live diagnose serve frontend dashboard mlflow-ui monitor monitor-store replay rollback pipeline test test-fast lint format audit docker-build up up-all down reset
