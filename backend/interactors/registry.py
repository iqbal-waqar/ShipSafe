"""Model registry use cases: history, reload, rollback, evaluation plots."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve

from backend.interactors.predict import model_state
from backend.services import registry
from shipsafe.monitor import scored_test_window


def model_history() -> list[dict]:
    return registry.versions()


def reload() -> dict:
    """Pick up a new production alias (after promotion or rollback) without a restart."""
    before = model_state.version
    model_state.load()
    return {"previous_version": before, "current_version": model_state.version}


def rollback(reason: str, actor: str) -> dict:
    try:
        restored, demoted = registry.rollback(reason=reason, actor=actor)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    model_state.load()
    return {"production_version": restored, "previous_version": demoted}


def plot_path(name: str) -> Path:
    if not model_state.loaded:
        raise HTTPException(503, "model not loaded")
    return registry.production_artifact(f"evaluation/{name}.png")


def evaluation() -> dict:
    """ROC, calibration and feature importance of the production model, as chart data."""
    if not model_state.loaded:
        raise HTTPException(503, "model not loaded")
    return _evaluation(model_state.version)


@lru_cache(maxsize=2)
def _evaluation(version: str) -> dict:
    """Same settings as shipsafe.evaluate's plots. Cached: a registered version never changes."""
    model = model_state.model
    X, p, y = scored_test_window(model)
    fpr, tpr, _ = roc_curve(y, p)
    keep = sorted({round(i * (len(fpr) - 1) / 100) for i in range(101)})  # enough for a smooth line
    observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    imp = permutation_importance(
        model.unwrap_python_model().estimator,
        X,
        y,
        scoring="roc_auc",
        n_repeats=5,
        random_state=0,
    ).importances_mean
    return {
        "version": version,
        "rows": len(y),
        "auc": float(roc_auc_score(y, p)),
        "roc": [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in keep],
        "calibration": [
            {"predicted": float(a), "observed": float(b)}
            for a, b in zip(predicted, observed, strict=True)
        ],
        "importance": sorted(
            ({"feature": f, "auc_drop": float(v)} for f, v in zip(X.columns, imp, strict=True)),
            key=lambda r: -r["auc_drop"],
        ),
    }
