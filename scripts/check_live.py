"""Score the first live week through the production model and compare with what happened.

python scripts/check_live.py                 # production alias
python scripts/check_live.py --version 3     # a specific version
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd

from shipsafe.config import settings
from shipsafe.evaluate import band_table, bootstrap_auc_ci, classification_metrics
from shipsafe.tracking import model_uri, production_version, setup_mlflow
from shipsafe.validation import validate_live_requests


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None, help="model version (default: production alias)")
    ap.add_argument("--data", type=Path, default=settings.paths.live_data)
    args = ap.parse_args(argv)

    setup_mlflow()
    uri = model_uri(version=args.version) if args.version else model_uri()
    model = mlflow.pyfunc.load_model(uri)
    meta = model.unwrap_python_model().metadata
    version = str(args.version or (production_version().version if production_version() else "?"))

    df = pd.read_csv(args.data, dtype={"driver_id": str, "delivery_id": str})
    df = validate_live_requests(df)
    df["p_late"] = model.predict(df.drop(columns=["late"]))

    live = classification_metrics(df["late"], df["p_late"])
    lo, hi = bootstrap_auc_ci(df["late"], df["p_late"])
    offline = meta["metrics"]["test"]["auc"]
    bands = band_table(df["late"], df["p_late"])
    gap = abs(offline - live["auc"])

    print(
        f"model version {version}   trained {meta['date_ranges']['train']}   "
        f"tested {meta['date_ranges']['test']}"
    )
    print(f"live deliveries: {len(df)}   actually late: {df['late'].mean():.1%}")
    print(f"offline test AUC: {offline:.3f}")
    print(
        f"live AUC:         {live['auc']:.3f}   (95% CI {lo:.3f}-{hi:.3f})   "
        f"Brier {live['brier']:.4f}"
    )
    print(
        f"offline-live gap: {gap:.3f}   {'OK (<= 0.03)' if gap <= 0.03 else 'TOO LARGE (> 0.03)'}"
    )
    print("\nlate rate by risk band (live):")
    print(bands.to_string())
    return {
        "version": version,
        "offline_auc": offline,
        "live_auc": live["auc"],
        "gap": gap,
        "ci": (lo, hi),
        "bands": bands,
    }


if __name__ == "__main__":
    sys.exit(0 if main()["gap"] <= 0.03 else 1)
