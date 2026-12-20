"""Monitoring: input drift, prediction drift, live accuracy, calibration, unknown drivers.

The first model failed silently for a week. The hour-distribution check alone would have raised
an alert on day one, because every live hour was shifted by five.

    python -m shipsafe.monitor                  # live file vs production model's training profile
    python -m shipsafe.monitor --from-store     # predictions + outcomes logged by the API
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from scipy import stats as sstats

from shipsafe.config import settings
from shipsafe.evaluate import band_table, classification_metrics, risk_band
from shipsafe.features import FEATURES, build_features
from shipsafe.store import PredictionStore
from shipsafe.tracking import model_uri, production_version, setup_mlflow


# ------------------------------------------------------------------------------ statistics
def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. < 0.1 stable, 0.1-0.25 drifting, > 0.25 drifted."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    if np.unique(reference).size <= bins:  # categorical / low-cardinality: one bin per value
        values = np.union1d(np.unique(reference), np.unique(current))
        r = pd.Series(reference).value_counts(normalize=True).reindex(values, fill_value=0).values
        c = pd.Series(current).value_counts(normalize=True).reindex(values, fill_value=0).values
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(reference, edges)[0] / len(reference)
        c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_pvalue(reference: np.ndarray, current: np.ndarray) -> float:
    return float(sstats.ks_2samp(reference, current).pvalue)


# ------------------------------------------------------------------------------ report
@dataclass
class Alert:
    signal: str
    severity: str  # warn | alert
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class MonitoringReport:
    generated_at: str
    model_version: str
    reference_rows: int
    current_rows: int
    feature_drift: pd.DataFrame
    prediction_drift: dict
    live_performance: dict | None
    bands: pd.DataFrame | None
    unknown_driver_share: float
    alerts: list[Alert]

    @property
    def status(self) -> str:
        if any(a.severity == "alert" for a in self.alerts):
            return "ALERT"
        return "WARN" if self.alerts else "OK"

    def to_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "model_version": self.model_version,
            "status": self.status,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "feature_drift": self.feature_drift.reset_index().to_dict("records"),
            "prediction_drift": self.prediction_drift,
            "live_performance": self.live_performance,
            "bands": (
                self.bands.reset_index().to_dict("records") if self.bands is not None else None
            ),
            "unknown_driver_share": self.unknown_driver_share,
            "alerts": [asdict(a) for a in self.alerts],
        }

    def summary(self) -> str:
        lines = [
            f"[{self.status}] model v{self.model_version}  reference {self.reference_rows} rows, "
            f"current {self.current_rows} rows"
        ]
        lines.append(self.feature_drift.round(4).to_string())
        pdft = self.prediction_drift
        lines.append(
            f"mean p_late: reference {pdft['reference_mean']:.3f}  current "
            f"{pdft['current_mean']:.3f}  (shift {pdft['relative_shift']:+.1%})"
        )
        if self.live_performance:
            lp = self.live_performance
            lines.append(
                f"live AUC {lp['auc']:.3f} vs test AUC {lp['test_auc']:.3f} "
                f"(drop {lp['drop']:+.3f}) on {lp['rows']} deliveries with outcomes"
            )
        lines.append(f"unknown-driver share {self.unknown_driver_share:.1%}")
        lines.append(
            "alerts: "
            + (
                ", ".join(f"{a.severity.upper()} {a.signal}: {a.message}" for a in self.alerts)
                or "none"
            )
        )
        return "\n".join(lines)


def build_report(
    current_raw: pd.DataFrame,
    reference_features: pd.DataFrame,
    reference_p: np.ndarray,
    model,
    model_version: str,
    outcomes: pd.Series | None = None,
) -> MonitoringReport:
    cfg = settings.monitoring
    py = model.unwrap_python_model()
    cur_X = build_features(current_raw, py.history)
    cur_p = np.asarray(py.estimator.predict_proba(cur_X)[:, 1])

    # -- feature drift
    rows = []
    for f in FEATURES:
        if f not in reference_features.columns:
            continue
        r, c = reference_features[f].to_numpy(float), cur_X[f].to_numpy(float)
        value = psi(r, c)
        rows.append(
            {
                "feature": f,
                "psi": value,
                "ks_p": ks_pvalue(r, c),
                "reference_mean": float(r.mean()),
                "current_mean": float(c.mean()),
                "status": (
                    "drifted"
                    if value >= cfg.psi_alert
                    else "drifting" if value >= cfg.psi_warn else "stable"
                ),
            }
        )
    drift = pd.DataFrame(rows).set_index("feature")

    # -- prediction drift
    ref_mean, cur_mean = float(np.mean(reference_p)), float(cur_p.mean())
    pred_drift = {
        "reference_mean": ref_mean,
        "current_mean": cur_mean,
        "relative_shift": (cur_mean - ref_mean) / max(ref_mean, 1e-9),
        "psi": psi(reference_p, cur_p),
        "band_share": risk_band(cur_p).value_counts(normalize=True).to_dict(),
    }

    # -- live performance
    live_perf, bands = None, None
    if outcomes is not None and outcomes.notna().sum() >= 50 and outcomes.nunique() > 1:
        m = outcomes.notna().to_numpy()
        perf = classification_metrics(outcomes[m].astype(int), cur_p[m])
        test_auc = py.metadata["metrics"]["test"]["auc"]
        live_perf = {
            **perf,
            "test_auc": test_auc,
            "drop": test_auc - perf["auc"],
            "rows": int(m.sum()),
        }
        bands = band_table(outcomes[m].astype(int), cur_p[m])

    unknown_share = float((cur_X["driver_deliveries"] == 0).mean())

    # -- alerts
    alerts: list[Alert] = []
    drifted = drift[drift["psi"] >= cfg.psi_alert]
    drifting = drift[(drift["psi"] >= cfg.psi_warn) & (drift["psi"] < cfg.psi_alert)]
    if "hour" in drifted.index:
        alerts.append(
            Alert(
                "input_drift",
                "alert",
                "hour distribution shifted: check timezone " "handling",
                {"psi": drifted.loc["hour", "psi"]},
            )
        )
    if len(drifted) >= cfg.min_drifted_features_for_alert:
        alerts.append(
            Alert(
                "input_drift",
                "alert",
                f"{len(drifted)} features drifted: " f"{', '.join(drifted.index)}",
                drifted["psi"].to_dict(),
            )
        )
    elif len(drifted) or len(drifting):
        names = list(drifted.index) + list(drifting.index)
        alerts.append(
            Alert(
                "input_drift",
                "warn",
                f"drifting: {', '.join(names)}",
                drift.loc[names, "psi"].to_dict(),
            )
        )
    if abs(pred_drift["relative_shift"]) > cfg.prediction_mean_shift_alert:
        alerts.append(
            Alert(
                "prediction_drift",
                "alert",
                f"mean p_late moved {pred_drift['relative_shift']:+.0%} from training",
                pred_drift,
            )
        )
    if live_perf and live_perf["drop"] > cfg.live_auc_drop_alert:
        alerts.append(
            Alert(
                "live_accuracy",
                "alert",
                f"live AUC {live_perf['auc']:.3f} is {live_perf['drop']:.3f} below "
                f"test AUC {test_auc:.3f}",
                live_perf,
            )
        )
    if (
        bands is not None
        and bands.loc["low", "deliveries"] > 0
        and bands.loc["low", "late_rate"] > cfg.low_band_late_rate_alert
    ):
        alerts.append(
            Alert(
                "calibration",
                "alert",
                f"low-risk band late rate {bands.loc['low', 'late_rate']:.1%} exceeds "
                f"{cfg.low_band_late_rate_alert:.0%}",
                bands.to_dict(),
            )
        )
    if unknown_share > cfg.unknown_driver_share_alert:
        alerts.append(
            Alert(
                "unknown_drivers",
                "warn",
                f"{unknown_share:.1%} of requests from drivers with no history",
                {},
            )
        )

    return MonitoringReport(
        generated_at=datetime.now(UTC).isoformat(),
        model_version=str(model_version),
        reference_rows=len(reference_features),
        current_rows=len(cur_X),
        feature_drift=drift,
        prediction_drift=pred_drift,
        live_performance=live_perf,
        bands=bands,
        unknown_driver_share=unknown_share,
        alerts=alerts,
    )


def training_reference(model) -> tuple[pd.DataFrame, np.ndarray]:
    """Reference distribution (features + predictions) for drift checks.

    The reference window is the model's **test** window (the most recent held-out
    month): its driver histories are as deep as production's, whereas rows from the first
    training weeks have almost no driver history and would always look "drifted" on the
    driver features."""
    X, p, _ = scored_test_window(model)
    return X, p


def scored_test_window(model) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The model's held-out test window: features, predictions and the real outcomes."""
    py = model.unwrap_python_model()
    df = getattr(py, "test_window", None)
    if df is None:  # an older version: cut the window out of the original file again
        df = pd.read_csv(settings.paths.raw_data, dtype={"driver_id": str, "delivery_id": str})
        local = pd.to_datetime(df["pickup_time"], format="ISO8601")
        start, end = (pd.Timestamp(s) for s in py.metadata["date_ranges"]["test"].split(" to "))
        df = df[(local >= start) & (local < end + pd.Timedelta(days=1))]
    X = build_features(df, py.history)
    return X, py.estimator.predict_proba(X)[:, 1], df["late"].to_numpy()


def recent_from_store(store: PredictionStore) -> pd.DataFrame:
    """The predictions worth checking: the last ``window_days``, or the newest
    ``min_window_rows`` if that period was quiet. ``late`` is empty where no result is known."""
    df = store.predictions_and_results()
    has_id = df["delivery_id"].notna()
    df = pd.concat([df[has_id].drop_duplicates("delivery_id", keep="last"), df[~has_id]])
    df = df.sort_values("predicted_at", kind="stable")
    since = datetime.now(UTC) - timedelta(days=settings.monitoring.window_days)
    in_window = int((pd.to_datetime(df["predicted_at"], utc=True, format="ISO8601") >= since).sum())
    return df.tail(max(in_window, settings.monitoring.min_window_rows)).reset_index(drop=True)


def write_html(report: MonitoringReport, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    colour = {"OK": "#2e7d32", "WARN": "#ef6c00", "ALERT": "#c62828"}[report.status]
    alerts_html = (
        "".join(
            f"<li><b>{a.severity.upper()}</b> {a.signal}: {a.message}</li>" for a in report.alerts
        )
        or "<li>none</li>"
    )
    perf = ""
    if report.live_performance:
        lp = report.live_performance
        perf = (
            f"<h2>Live performance</h2><p>Live AUC <b>{lp['auc']:.3f}</b> vs test AUC "
            f"{lp['test_auc']:.3f} on {lp['rows']} deliveries with outcomes. Brier "
            f"{lp['brier']:.4f}.</p>{report.bands.round(3).to_html()}"
        )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>ShipSafe monitoring</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ddd;padding:4px 8px;text-align:right}}
th{{background:#f5f5f5}}
.status{{color:white;background:{colour};padding:4px 10px;border-radius:4px}}</style>
</head><body><h1>ShipSafe monitoring <span class="status">{report.status}</span></h1>
<p>Generated {report.generated_at} · model version {report.model_version} · reference
{report.reference_rows} rows · current {report.current_rows} rows</p>
<h2>Alerts</h2><ul>{alerts_html}</ul>
<h2>Feature drift (PSI)</h2>{report.feature_drift.round(4).to_html()}
<h2>Prediction drift</h2><p>Mean p_late reference {report.prediction_drift['reference_mean']:.3f},
current {report.prediction_drift['current_mean']:.3f} (shift
{report.prediction_drift['relative_shift']:+.1%}). Unknown-driver share
{report.unknown_driver_share:.1%}.</p>{perf}</body></html>"""
    path.write_text(html)
    return path


def run_monitoring(
    current: pd.DataFrame | None = None,
    from_store: bool = False,
    version: str | None = None,
    out_dir: Path | None = None,
    record_alerts: bool = True,
) -> MonitoringReport:
    setup_mlflow()
    uri = model_uri(version=version) if version else model_uri()
    model = mlflow.pyfunc.load_model(uri)
    mv = production_version() if not version else None
    model_version = version or (mv.version if mv else "?")

    outcomes = None
    if from_store:
        store = PredictionStore()
        current = recent_from_store(store)
        if current.empty:
            raise SystemExit("the prediction store is empty; score some deliveries first")
        outcomes = current["late"]
    elif current is None:
        current = pd.read_csv(
            settings.paths.live_data, dtype={"driver_id": str, "delivery_id": str}
        )
        if "late" in current.columns:
            outcomes = current["late"]

    ref_X, ref_p = training_reference(model)
    report = build_report(current, ref_X, ref_p, model, model_version, outcomes)

    out_dir = Path(out_dir or settings.paths.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    write_html(report, out_dir / f"monitoring_{stamp}.html")
    write_html(report, out_dir / "monitoring_latest.html")
    (out_dir / "monitoring_latest.json").write_text(
        json.dumps(report.to_dict(), indent=2, default=str)
    )

    if record_alerts and report.alerts:
        store = PredictionStore()
        for a in report.alerts:
            store.log_alert(a.signal, a.severity, a.message, a.details)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--from-store", action="store_true", help="use the API prediction store")
    ap.add_argument(
        "--data", type=Path, default=None, help="raw live CSV to check (default: config)"
    )
    ap.add_argument("--version", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    current = None
    if args.data:
        current = pd.read_csv(args.data, dtype={"driver_id": str, "delivery_id": str})
    report = run_monitoring(
        current=current, from_store=args.from_store, version=args.version, out_dir=args.out
    )
    print(report.summary())
    return 2 if report.status == "ALERT" else 0


if __name__ == "__main__":
    raise SystemExit(main())
