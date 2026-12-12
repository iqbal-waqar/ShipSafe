"""Metrics, baseline model, bootstrap confidence intervals and evaluation plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from shipsafe.config import settings


def classification_metrics(y_true, p) -> dict[str, float]:
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)
    return {
        "auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6))),
    }


def bootstrap_auc_ci(y_true, p, n_samples: int | None = None, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for AUC. Tells you whether a 0.005 gain is signal or noise."""
    n_samples = n_samples or settings.promotion.bootstrap_samples
    rng = np.random.default_rng(seed)
    y_true, p = np.asarray(y_true), np.asarray(p)
    aucs = []
    n = len(y_true)
    for _ in range(n_samples):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        aucs.append(roc_auc_score(y_true[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def risk_band(p: pd.Series | np.ndarray | float) -> pd.Series | str:
    bands = settings.serving.risk_bands
    if np.isscalar(p):
        return "low" if p < bands["low"] else "medium" if p < bands["medium"] else "high"
    p = pd.Series(np.asarray(p, dtype=float))
    return pd.cut(
        p,
        [-np.inf, bands["low"], bands["medium"], np.inf],
        labels=["low", "medium", "high"],
        right=False,
    ).astype(str)


def band_table(y_true, p) -> pd.DataFrame:
    """Actual late rate inside each risk band. The 'low' row is what operations cares about."""
    df = pd.DataFrame({"late": np.asarray(y_true), "band": risk_band(p).values})
    out = df.groupby("band", observed=True)["late"].agg(deliveries="size", late_rate="mean")
    return out.reindex(["low", "medium", "high"]).fillna({"deliveries": 0})


def baseline_model() -> Pipeline:
    """Logistic regression on hour (one-hot) and driver rate. Simple, honest, hard to beat by
    accident. A candidate must beat this to be worth deploying."""
    pre = ColumnTransformer(
        [
            ("hour", OneHotEncoder(handle_unknown="ignore"), ["hour"]),
            ("num", StandardScaler(), ["driver_late_rate", "distance_km", "raining"]),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


# ----------------------------------------------------------------------------- plots
def save_evaluation_plots(y_true, p, out_dir: Path, title: str = "") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fpr, tpr, _ = roc_curve(y_true, p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, p):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC {title}".strip())
    ax.legend()
    fig.tight_layout()
    roc_path = out_dir / "roc_curve.png"
    fig.savefig(roc_path, dpi=120)
    plt.close(fig)
    paths.append(roc_path)

    frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(mean_pred, frac_pos, marker="o", label="model")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.set(
        xlabel="Predicted late probability",
        ylabel="Actual late rate",
        title=f"Calibration {title}".strip(),
    )
    ax.legend()
    fig.tight_layout()
    cal_path = out_dir / "calibration_curve.png"
    fig.savefig(cal_path, dpi=120)
    plt.close(fig)
    paths.append(cal_path)
    return paths


def save_feature_importance(estimator, X: pd.DataFrame, y, out_dir: Path) -> Path | None:
    """Permutation importance on the test set (model-agnostic, works for the HGB estimator)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = permutation_importance(
        estimator, X, y, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=1
    )
    imp = pd.Series(result.importances_mean, index=X.columns).sort_values()
    imp.to_csv(out_dir / "feature_importance.csv", header=["auc_drop"])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    imp.plot.barh(ax=ax)
    ax.set(xlabel="AUC drop when permuted", title="Permutation importance (test set)")
    fig.tight_layout()
    path = out_dir / "feature_importance.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
