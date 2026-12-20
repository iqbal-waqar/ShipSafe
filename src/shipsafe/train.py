"""Train the late-delivery model, log full provenance to MLflow, register it and run the gate.

python -m shipsafe.train                      # train + gate
python -m shipsafe.train --new-data           # also learn from finished deliveries in the store
python -m shipsafe.train --no-promote         # train only
python -m shipsafe.train --features hour,raining   # deliberately weak model (gate demo)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from shipsafe import __version__
from shipsafe.config import settings
from shipsafe.dataset import COLUMNS, training_data
from shipsafe.evaluate import (
    band_table,
    baseline_model,
    bootstrap_auc_ci,
    classification_metrics,
    save_evaluation_plots,
    save_feature_importance,
)
from shipsafe.features import (
    FEATURES,
    RAW_REQUEST_COLUMNS,
    DriverHistory,
    add_pickup_local,
    as_dispatch_requests,
    build_features,
)
from shipsafe.model import LateDeliveryModel, example_request, save_bundle
from shipsafe.promote import GateDecision, gate
from shipsafe.split import rolling_cutoffs, time_split
from shipsafe.store import PredictionStore
from shipsafe.tracking import file_sha256, git_commit, setup_mlflow
from shipsafe.validation import validate_deliveries

PIP_REQUIREMENTS = [
    "mlflow==3.18.0",
    "pandas==3.1.2",
    "scikit-learn==1.9.1",
    "pyyaml>=6.0",
    "pandera>=0.20",
]


@dataclass
class TrainingResult:
    run_id: str
    version: str
    metrics: dict
    baseline_metrics: dict
    decision: GateDecision | None
    date_ranges: dict
    data_sha256: str
    new_rows: int = 0

    def summary(self) -> str:
        lines = [
            f"run {self.run_id}  model version {self.version}",
            f"train {self.date_ranges['train']} | test {self.date_ranges['test']}",
            f"test AUC {self.metrics['auc']:.3f}  (baseline {self.baseline_metrics['auc']:.3f})"
            f"  Brier {self.metrics['brier']:.4f}",
        ]
        if self.decision is not None:
            lines.append(f"gate: {self.decision.reason}")
        return "\n".join(lines)


def _estimator(feature_subset: list[str] | None, overrides: dict | None):
    """HistGradientBoosting over all FEATURES, or over ``feature_subset`` (weak-model demo).

    The estimator always *accepts* the full feature frame, so the pyfunc wrapper is identical
    for every version; a subset is selected inside the sklearn pipeline.
    """
    params = {**settings.model.as_dict(), **(overrides or {})}
    categorical = [c for c in params.pop("categorical_features", []) if c in FEATURES]
    if not feature_subset:
        return HistGradientBoostingClassifier(categorical_features=categorical or None, **params)
    # after ColumnTransformer the frame is positional, so map categorical names to positions
    cat_idx = [feature_subset.index(c) for c in categorical if c in feature_subset] or None
    select = ColumnTransformer([("keep", "passthrough", feature_subset)], remainder="drop")
    hgb = HistGradientBoostingClassifier(categorical_features=cat_idx, **params)
    return Pipeline([("select", select), ("hgb", hgb)])


def run_training(
    data_path: Path | None = None,
    promote: bool = True,
    feature_subset: list[str] | None = None,
    model_overrides: dict | None = None,
    run_name: str | None = None,
    new_data: bool = False,
    store: PredictionStore | None = None,
) -> TrainingResult:
    data_path = Path(data_path or settings.paths.raw_data)
    setup_mlflow()

    # 1. data ------------------------------------------------------------------------
    df = pd.read_csv(data_path, dtype={"driver_id": str, "delivery_id": str})
    data_hash, new_rows = file_sha256(data_path), 0
    cutoffs = (settings.split.train_end, settings.split.valid_end, settings.split.test_end)
    if new_data:
        df, new_rows, available = training_data(df, store)
        print(
            f"new finished deliveries: {available} available, {new_rows} used "
            f"(minimum {settings.retraining.min_new_deliveries})"
        )
    df = validate_deliveries(df)
    if new_rows:
        data_hash = hashlib.sha256(df[COLUMNS].to_csv(index=False).encode()).hexdigest()
        cutoffs = rolling_cutoffs(df)
    df = add_pickup_local(df)
    split = time_split(df, *cutoffs)
    ranges = split.date_ranges()

    # 2. features: one pipeline, point-in-time, prior fixed from the training window --------
    global_rate = float(split.train["late"].mean())
    history = DriverHistory.from_deliveries(df, global_late_rate=global_rate)
    X = build_features(df, history)
    y = df["late"].astype(int)
    X_tr, y_tr = X.loc[split.train.index], y.loc[split.train.index]
    X_va, y_va = X.loc[split.valid.index], y.loc[split.valid.index]
    X_te, y_te = X.loc[split.test.index], y.loc[split.test.index]

    # 3. models ----------------------------------------------------------------------
    baseline = baseline_model().fit(X_tr, y_tr)
    estimator = _estimator(feature_subset, model_overrides).fit(X_tr, y_tr)

    p_te = estimator.predict_proba(X_te)[:, 1]
    p_va = estimator.predict_proba(X_va)[:, 1]
    pb_te = baseline.predict_proba(X_te)[:, 1]
    metrics = classification_metrics(y_te, p_te)
    valid_metrics = classification_metrics(y_va, p_va)
    baseline_metrics = classification_metrics(y_te, pb_te)
    ci_low, ci_high = bootstrap_auc_ci(y_te, p_te)
    bands = band_table(y_te, p_te)

    metadata = {
        "model_name": settings.mlflow.model_name,
        "code_version": __version__,
        "git_commit": git_commit(),
        "trained_at": datetime.now(UTC).isoformat(),
        "data_path": (
            str(data_path.relative_to(settings.paths.raw_data.parents[1]))
            if data_path.is_relative_to(settings.paths.raw_data.parents[1])
            else str(data_path)
        ),
        "data_sha256": data_hash,
        "new_rows": new_rows,
        "rows": {"total": len(df), "train": len(X_tr), "valid": len(X_va), "test": len(X_te)},
        "date_ranges": ranges,
        "features": FEATURES,
        "estimator_features": feature_subset or FEATURES,
        "smoothing_k": history.smoothing_k,
        "global_late_rate": global_rate,
        "model_params": {**settings.model.as_dict(), **(model_overrides or {})},
        "metrics": {
            "test": metrics,
            "valid": valid_metrics,
            "baseline_test": baseline_metrics,
            "test_auc_ci95": [ci_low, ci_high],
        },
        "timezone": settings.timezone,
    }

    # 4. log everything ----------------------------------------------------------------
    with mlflow.start_run(run_name=run_name) as run, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        mlflow.log_params(
            {
                **{f"model.{k}": v for k, v in metadata["model_params"].items()},
                "features": ",".join(metadata["estimator_features"]),
                "smoothing_k": history.smoothing_k,
                "split.train_end": cutoffs[0].date(),
                "split.valid_end": cutoffs[1].date(),
                "split.test_end": cutoffs[2].date(),
                "rows.train": len(X_tr),
                "rows.valid": len(X_va),
                "rows.test": len(X_te),
            }
        )
        mlflow.set_tags(
            {
                "data.path": metadata["data_path"],
                "data.sha256": data_hash,
                "data.rows": len(df),
                "data.new_rows": new_rows,
                "train.date_range": ranges["train"],
                "valid.date_range": ranges["valid"],
                "test.date_range": ranges["test"],
                "git.commit": metadata["git_commit"],
                "code.version": __version__,
                "split.strategy": "time: train < valid < test",
                "features.driver_rate": "point-in-time, strictly before pickup, smoothed",
            }
        )
        mlflow.log_metrics(
            {
                **{f"test_{k}": v for k, v in metrics.items()},
                **{f"valid_{k}": v for k, v in valid_metrics.items()},
                **{f"baseline_test_{k}": v for k, v in baseline_metrics.items()},
                "test_auc_ci_low": ci_low,
                "test_auc_ci_high": ci_high,
                "test_low_band_late_rate": (
                    float(bands.loc["low", "late_rate"])
                    if bands.loc["low", "deliveries"]
                    else float("nan")
                ),
                "global_late_rate": global_rate,
            }
        )

        plots = save_evaluation_plots(y_te, p_te, tmp / "plots", title=f"(test, {ranges['test']})")
        plots.append(save_feature_importance(estimator, X_te, y_te, tmp / "plots"))
        for p in plots:
            mlflow.log_artifact(str(p), artifact_path="evaluation")
        bands.to_csv(tmp / "risk_bands_test.csv")
        mlflow.log_artifact(str(tmp / "risk_bands_test.csv"), artifact_path="evaluation")
        pd.DataFrame(
            {
                "delivery_id": df.loc[split.test.index, "delivery_id"].values,
                "pickup_local": split.test["pickup_local"].values,
                "late": y_te.values,
                "p_late": p_te,
                "p_baseline": pb_te,
            }
        ).to_csv(tmp / "test_predictions.csv", index=False)
        mlflow.log_artifact(str(tmp / "test_predictions.csv"), artifact_path="evaluation")
        history.snapshot().to_csv(tmp / "driver_stats_snapshot.csv")
        mlflow.log_artifact(str(tmp / "driver_stats_snapshot.csv"), artifact_path="evaluation")
        X_tr.describe().T.to_csv(tmp / "training_feature_profile.csv")
        mlflow.log_artifact(str(tmp / "training_feature_profile.csv"), artifact_path="evaluation")

        if new_rows:  # the original file is in git; a merged one exists only here, so keep a copy
            df[COLUMNS].to_csv(tmp / "deliveries.csv", index=False)
            mlflow.log_artifact(str(tmp / "deliveries.csv"), artifact_path="data")

        test_window = df.loc[split.test.index, COLUMNS]
        bundle = save_bundle(tmp / "bundle", estimator, history, metadata, test_window)
        example = example_request()
        signature = infer_signature(example, np.array([0.21]))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=LateDeliveryModel(),
            artifacts=bundle,
            registered_model_name=settings.mlflow.model_name,
            signature=signature,
            input_example=example,
            pip_requirements=PIP_REQUIREMENTS,
        )
        version = str(info.registered_model_version)

        client = MlflowClient()
        for k, v in {
            "data.sha256": data_hash,
            "data.new_rows": new_rows,
            "train.date_range": ranges["train"],
            "test.date_range": ranges["test"],
            "test_auc": f"{metrics['auc']:.4f}",
            "baseline_test_auc": f"{baseline_metrics['auc']:.4f}",
            "git.commit": metadata["git_commit"],
        }.items():
            client.set_model_version_tag(settings.mlflow.model_name, version, k, str(v))
        client.update_model_version(
            settings.mlflow.model_name,
            version,
            description=f"Trained {ranges['train']}, tested {ranges['test']}; "
            f"test AUC {metrics['auc']:.3f}; data sha256 {data_hash[:12]}",
        )

        # 5. gate --------------------------------------------------------------------
        decision = None
        if promote:
            # The production model is scored on the same test deliveries, sent exactly as the
            # dispatch app would send them, through its own serving path.
            raw_test = as_dispatch_requests(df.loc[split.test.index])[RAW_REQUEST_COLUMNS]
            decision = gate(version, raw_test, y_te, metrics, baseline_metrics, client)
            (tmp / "gate_decision.json").write_text(decision.to_json())
            mlflow.log_artifact(str(tmp / "gate_decision.json"), artifact_path="gate")
        else:
            mlflow.set_tag("gate.decision", "skipped")

        result = TrainingResult(
            run.info.run_id,
            version,
            metrics,
            baseline_metrics,
            decision,
            ranges,
            data_hash,
            new_rows,
        )
    print(result.summary())
    return result


def main(argv: list[str] | None = None) -> TrainingResult:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", type=Path, default=None, help="deliveries CSV (default: config)")
    ap.add_argument(
        "--new-data",
        action="store_true",
        help="add finished deliveries from the prediction store (what the weekly run does)",
    )
    ap.add_argument("--no-promote", action="store_true", help="train and log only; skip the gate")
    ap.add_argument(
        "--features",
        type=str,
        default=None,
        help="comma-separated subset of features for the estimator (weak-model demo)",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a model hyper-parameter, e.g. --set max_iter=5",
    )
    ap.add_argument("--run-name", type=str, default=None)
    args = ap.parse_args(argv)

    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)
    subset = [f.strip() for f in args.features.split(",")] if args.features else None
    return run_training(
        args.data,
        promote=not args.no_promote,
        feature_subset=subset,
        model_overrides=overrides,
        run_name=args.run_name,
        new_data=args.new_data,
    )


if __name__ == "__main__":
    main()
