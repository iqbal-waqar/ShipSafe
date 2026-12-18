"""Verify the configured databases: prediction store and MLflow backend.

    python scripts/check_db.py            # uses .env / environment
    make db-check

Prints dialect, host and row counts for the prediction store, and the MLflow tracking URI with
its experiment and registered-model counts. Passwords are never printed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass

import sqlalchemy as sa  # noqa: E402

from shipsafe.store import PredictionStore, default_url  # noqa: E402
from shipsafe.tracking import list_versions, setup_mlflow  # noqa: E402


def redact(url: str) -> str:
    u = sa.engine.make_url(url)
    return str(u.set(password="***")) if u.password else url


def main() -> int:
    ok = True
    print("Prediction store")
    url = default_url()
    print(f"  url      {redact(url)}")
    try:
        store = PredictionStore(url)
        info = store.info()
        print(f"  dialect  {info['dialect']}   host {info['host'] or 'local file'}")
        with store.engine.connect() as c:
            print(f"  server   {c.execute(sa.text('select version()')).scalar_one()[:60]}")
        print(f"  rows     {store.counts()}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  FAILED   {type(exc).__name__}: {str(exc).splitlines()[0][:160]}")

    print("MLflow")
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    try:
        setup_mlflow()
        import mlflow

        print(f"  uri      {redact(mlflow.get_tracking_uri())}")
        exps = mlflow.search_experiments()
        print(f"  experiments {len(exps)}   model versions {len(list_versions())}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  uri      {redact(uri) or '(default)'}")
        print(f"  FAILED   {type(exc).__name__}: {str(exc).splitlines()[0][:160]}")
    print("OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
