"""Prefect training flow: validate -> add new results -> train -> gate -> monitor -> notify.

Runs with or without Prefect installed (plain functions when it is not), so CI and the Makefile
can call it anywhere.

    python pipelines/training_flow.py                 # one run now
    python pipelines/training_flow.py --serve         # schedule: every Monday 02:00 Asia/Karachi
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shipsafe.auth import service_headers  # noqa: E402
from shipsafe.config import settings  # noqa: E402
from shipsafe.monitor import run_monitoring  # noqa: E402
from shipsafe.store import PredictionStore  # noqa: E402
from shipsafe.tracking import production_version  # noqa: E402
from shipsafe.train import TrainingResult, run_training  # noqa: E402
from shipsafe.validation import validate_deliveries  # noqa: E402

try:  # Prefect is optional
    from prefect import flow, get_run_logger, task
    from prefect.schedules import Cron

    HAVE_PREFECT = True
except ImportError:  # pragma: no cover

    def task(fn=None, **_):  # type: ignore[misc]
        return fn if fn else (lambda f: f)

    def flow(fn=None, **_):  # type: ignore[misc]
        return fn if fn else (lambda f: f)

    HAVE_PREFECT = False


def _log(msg: str) -> None:
    if HAVE_PREFECT:
        try:
            get_run_logger().info(msg)
            return
        except Exception:  # noqa: BLE001 - outside a flow run
            pass
    print(msg)


@task(name="validate-data", retries=0)
def validate_task(path: Path) -> int:
    df = pd.read_csv(path, dtype={"driver_id": str, "delivery_id": str})
    validate_deliveries(df)
    _log(f"validated {len(df)} rows in {path}")
    return len(df)


@task(name="train-and-gate")
def train_task(promote: bool) -> TrainingResult:
    result = run_training(promote=promote, run_name="scheduled-retrain", new_data=True)
    _log(result.summary())
    return result


@task(name="monitor")
def monitor_task(trained_version: str) -> dict:
    """Check the model that is live after the gate, not a candidate it refused, on the newest
    predictions. Until the store has enough of them, check the first live week instead."""
    version = None if production_version() else trained_version
    stored = PredictionStore().counts()["predictions"]
    from_store = stored >= settings.monitoring.min_store_rows
    _log(f"monitoring {'the prediction store' if from_store else 'the first live week file'}")
    report = run_monitoring(version=version, from_store=from_store, record_alerts=True)
    _log(report.summary())
    return report.to_dict()


def reload_api(api: str) -> None:
    """Tell the running API to serve the new model, signed in as the admin account."""
    httpx.post(f"{api}/reload", headers=service_headers(), timeout=60).raise_for_status()


@task(name="notify")
def notify_task(result: TrainingResult, monitoring: dict) -> None:
    decision = result.decision.reason if result.decision else "gate skipped"
    text = (
        f"ShipSafe retrain: version {result.version}, test AUC {result.metrics['auc']:.3f} "
        f"(baseline {result.baseline_metrics['auc']:.3f}), {result.new_rows} new deliveries. "
        f"{decision}. "
        f"Monitoring: {monitoring['status']}."
    )
    _log(text)
    webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if webhook:
        try:
            httpx.post(webhook, json={"text": text}, timeout=10)
        except Exception as exc:  # noqa: BLE001
            _log(f"slack notification failed: {exc}")
    api = os.environ.get("SHIPSAFE_API_URL")
    if api and result.decision and result.decision.promoted:
        try:
            reload_api(api)
            _log("API reloaded the new production model")
        except Exception as exc:  # noqa: BLE001
            _log(f"API reload failed: {exc}")


@flow(name="shipsafe-training", log_prints=True)
def training_flow(promote: bool = True) -> dict:
    validate_task(settings.paths.raw_data)
    result = train_task(promote)
    monitoring = monitor_task(result.version)
    notify_task(result, monitoring)
    return {
        "version": result.version,
        "new_rows": result.new_rows,
        "test_auc": result.metrics["auc"],
        "promoted": bool(result.decision and result.decision.promoted),
        "monitoring_status": monitoring["status"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--serve", action="store_true", help="run on the weekly schedule (Prefect)")
    args = ap.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    if args.serve:
        if not HAVE_PREFECT:
            raise SystemExit("prefect is not installed: pip install 'shipsafe[orchestration]'")
        training_flow.serve(
            name="weekly-retrain",
            schedule=Cron(settings.retraining.cron, timezone=settings.timezone),
            parameters={"promote": True},
        )
        return 0
    out = training_flow(promote=not args.no_promote)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
