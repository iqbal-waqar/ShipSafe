"""ShipSafe Streamlit dashboard: Predict, Model performance, Monitoring, Model history.

streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from shipsafe.config import settings  # noqa: E402
from shipsafe.store import PredictionStore  # noqa: E402
from shipsafe.tracking import get_version_by_alias, list_versions, setup_mlflow  # noqa: E402

API_URL = os.environ.get("SHIPSAFE_API_URL", "http://localhost:8000")
API_HEADERS = (
    {"X-API-Key": os.environ["SHIPSAFE_API_KEY"]} if os.environ.get("SHIPSAFE_API_KEY") else {}
)
BAND_COLOUR = {"low": "#2e7d32", "medium": "#ef6c00", "high": "#c62828"}

st.set_page_config(page_title="ShipSafe", page_icon="📦", layout="wide")
setup_mlflow()


# ----------------------------------------------------------------------------- helpers
@st.cache_data(ttl=30)
def api_get(path: str) -> dict | None:
    try:
        r = httpx.get(f"{API_URL}{path}", headers=API_HEADERS, timeout=10)
        return r.json() if r.status_code < 500 else None
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=30)
def registry() -> pd.DataFrame:
    rows = []
    prod = get_version_by_alias(settings.mlflow.production_alias)
    prev = get_version_by_alias(settings.mlflow.previous_alias)
    for v in list_versions():
        t = v.tags
        rows.append(
            {
                "version": str(v.version),
                "alias": (
                    "production"
                    if prod and str(prod.version) == str(v.version)
                    else "previous" if prev and str(prev.version) == str(v.version) else ""
                ),
                "created": datetime.fromtimestamp(
                    v.creation_timestamp / 1000, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M"),
                "test AUC": float(t.get("test_auc", "nan")),
                "baseline AUC": float(t.get("baseline_test_auc", "nan")),
                "gate": t.get("gate.decision", ""),
                "why": t.get("gate.reason", ""),
                "trained on": t.get("train.date_range", ""),
                "tested on": t.get("test.date_range", ""),
                "data sha256": t.get("data.sha256", "")[:12],
                "git": t.get("git.commit", ""),
                "run_id": v.run_id,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(ttl=60)
def run_artifact_df(run_id: str, path: str) -> pd.DataFrame | None:
    try:
        local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=path)
        return pd.read_csv(local)
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=60)
def run_artifact_path(run_id: str, path: str) -> str | None:
    try:
        return mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=path)
    except Exception:  # noqa: BLE001
        return None


def latest_monitoring() -> dict | None:
    p = settings.paths.reports_dir / "monitoring_latest.json"
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("📦 ShipSafe")
st.sidebar.caption("Late-delivery risk · MLOps lifecycle")
health = api_get("/health")
if health and health.get("model_loaded"):
    st.sidebar.success(f"API up · model v{health['model_version']}")
else:
    st.sidebar.error(f"API not reachable at {API_URL}")
page = st.sidebar.radio("Page", ["Predict", "Model performance", "Monitoring", "Model history"])
st.sidebar.markdown("---")
st.sidebar.markdown(f"MLflow: `{settings.mlflow.tracking_uri}`")
mlflow_ui = os.environ.get("MLFLOW_UI_URL", "http://localhost:5000")
st.sidebar.markdown(f"[MLflow UI]({mlflow_ui}) · [API docs]({API_URL}/docs)")


# ============================================================================= Predict
if page == "Predict":
    st.header("Predict a delivery")
    st.caption("Raw request in, risk out. The API builds features inside the registered model.")
    col1, col2 = st.columns([1, 1])
    with col1:
        with st.form("predict"):
            driver = st.text_input("Driver ID", "D001")
            now_local = datetime.now(timezone(timedelta(hours=5))).replace(second=0, microsecond=0)
            d = st.date_input("Pickup date (Karachi)", now_local.date())
            t = st.time_input("Pickup time (Karachi)", now_local.time())
            distance = st.number_input("Distance (km)", 0.1, 100.0, 6.2, 0.1)
            weight = st.number_input("Parcel weight (kg)", 0.0, 50.0, 2.0, 0.1)
            raining = st.toggle("Raining", False)
            submitted = st.form_submit_button("Score", type="primary")
    with col2:
        if submitted:
            local_dt = datetime.combine(d, t).replace(tzinfo=timezone(timedelta(hours=5)))
            utc = local_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            req = {
                "driver_id": driver,
                "pickup_time_utc": utc,
                "distance_km": distance,
                "parcel_weight_kg": weight,
                "raining": int(raining),
            }
            try:
                r = httpx.post(f"{API_URL}/predict", json=req, headers=API_HEADERS, timeout=15)
            except Exception as exc:  # noqa: BLE001
                st.error(f"API error: {exc}")
                r = None
            if r is not None and r.status_code == 200:
                body = r.json()
                band = body["risk_band"]
                st.markdown(
                    f"<div style='padding:1.2rem;border-radius:10px;background:{BAND_COLOUR[band]};"
                    f"color:white;font-size:1.6rem;text-align:center'>"
                    f"<b>{body['p_late']:.0%}</b> chance of being late · {band.upper()} risk</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"model version {body['model_version']} · sent as `{utc}`")
                feats = pd.DataFrame([body["features"]]).T.rename(columns={0: "value"})
                st.markdown("**Features the model saw**")
                st.dataframe(feats, use_container_width=True)
                if body["features"].get("driver_deliveries", 1) == 0:
                    st.info("Unknown driver: rated at the global late rate, not 0.")
            elif r is not None:
                st.error(f"{r.status_code}: {r.text}")


# ============================================================================= Performance
elif page == "Model performance":
    st.header("Model performance")
    info = api_get("/model-info")
    reg = registry()
    prod = reg[reg["alias"] == "production"]
    if info:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Production version", info["version"])
        c2.metric("Honest test AUC", f"{info['test_auc']:.3f}")
        c3.metric("Baseline AUC", f"{info['baseline_test_auc']:.3f}")
        c4.metric("Tested on", info["date_ranges"]["test"])
        st.caption(
            f"Trained on {info['date_ranges']['train']} · data sha256 "
            f"`{info['data_sha256'][:12]}…` · git `{info['git_commit']}`"
        )

    st.subheader("Before and after")
    numbers = ROOT / "docs" / "diagnosis_numbers.md"
    if numbers.exists():
        st.markdown(numbers.read_text().split("\n", 4)[-1])
    else:
        st.info("Run `python scripts/diagnose.py` to generate the before/after table.")

    if not prod.empty:
        run_id = prod.iloc[0]["run_id"]
        st.subheader("Test-window evaluation (October)")
        colA, colB = st.columns(2)
        roc = run_artifact_path(run_id, "evaluation/roc_curve.png")
        cal = run_artifact_path(run_id, "evaluation/calibration_curve.png")
        if roc:
            colA.image(roc, caption="ROC curve")
        if cal:
            colB.image(cal, caption="Calibration")
        bands = run_artifact_df(run_id, "evaluation/risk_bands_test.csv")
        if bands is not None:
            bands = bands.set_index("band")
            fig = px.bar(
                bands.reset_index(),
                x="band",
                y="late_rate",
                color="band",
                color_discrete_map=BAND_COLOUR,
                text=bands["deliveries"].astype(int),
                title="Actual late rate per risk band (test window)",
            )
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)
        imp = run_artifact_path(run_id, "evaluation/feature_importance.png")
        if imp:
            st.image(imp, caption="Permutation importance")


# ============================================================================= Monitoring
elif page == "Monitoring":
    st.header("Monitoring")
    rep = latest_monitoring()
    if rep is None:
        st.info("No report yet. Run `python -m shipsafe.monitor` (or `make monitor`).")
    else:
        colour = {"OK": "green", "WARN": "orange", "ALERT": "red"}[rep["status"]]
        st.markdown(
            f"**Status:** :{colour}[{rep['status']}] · generated {rep['generated_at'][:19]} · "
            f"model v{rep['model_version']} · {rep['current_rows']} live rows vs "
            f"{rep['reference_rows']} reference rows"
        )
        if rep["alerts"]:
            for a in rep["alerts"]:
                (st.error if a["severity"] == "alert" else st.warning)(
                    f"{a['signal']}: {a['message']}"
                )
        else:
            st.success("No alerts")

        drift = pd.DataFrame(rep["feature_drift"]).set_index("feature")
        fig = go.Figure(
            go.Bar(
                x=drift.index,
                y=drift["psi"],
                marker_color=[
                    {"stable": "#2e7d32", "drifting": "#ef6c00", "drifted": "#c62828"}[s]
                    for s in drift["status"]
                ],
            )
        )
        fig.add_hline(y=settings.monitoring.psi_warn, line_dash="dot", annotation_text="warn")
        fig.add_hline(y=settings.monitoring.psi_alert, line_dash="dot", annotation_text="alert")
        fig.update_layout(title="Feature drift (PSI, live vs reference)", yaxis_title="PSI")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(drift.round(4), use_container_width=True)

        c1, c2 = st.columns(2)
        pdft = rep["prediction_drift"]
        c1.metric(
            "Mean p_late (live)",
            f"{pdft['current_mean']:.3f}",
            f"{pdft['relative_shift']:+.1%} vs reference",
        )
        if rep["live_performance"]:
            lp = rep["live_performance"]
            c2.metric("Live AUC", f"{lp['auc']:.3f}", f"{-lp['drop']:+.3f} vs test AUC")
        if rep.get("bands"):
            b = pd.DataFrame(rep["bands"]).set_index("band")
            st.dataframe(b.round(3), use_container_width=True)

    st.subheader("Prediction store")
    store = PredictionStore()
    counts = store.counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("Predictions logged", counts["predictions"])
    c2.metric("Outcomes recorded", counts["outcomes"])
    c3.metric("Alerts raised", counts["alerts"])
    preds = store.predictions()
    if not preds.empty:
        preds["predicted_at"] = pd.to_datetime(preds["predicted_at"])
        by_day = (
            preds.set_index("predicted_at")
            .resample("D")
            .agg(volume=("p_late", "size"), mean_p=("p_late", "mean"))
        )
        fig = px.bar(
            by_day.reset_index(), x="predicted_at", y="volume", title="Prediction volume per day"
        )
        st.plotly_chart(fig, use_container_width=True)
        joined = store.predictions_with_outcomes()
        if len(joined) >= 50 and joined["late"].nunique() > 1:
            from sklearn.metrics import roc_auc_score

            st.metric(
                "Live AUC from store",
                f"{roc_auc_score(joined['late'], joined['p_late']):.3f}",
                f"{len(joined)} deliveries with outcomes",
            )
    alerts = store.alerts()
    if not alerts.empty:
        st.dataframe(
            alerts[["raised_at", "severity", "signal", "message"]], use_container_width=True
        )


# ============================================================================= History
elif page == "Model history":
    st.header("Model history")
    reg = registry()
    if reg.empty:
        st.info("No versions yet. Run `make train`.")
    else:
        st.dataframe(reg.drop(columns=["run_id"]), use_container_width=True, hide_index=True)
        st.subheader("Rollback")
        prev = reg[reg["alias"] == "previous"]
        prod = reg[reg["alias"] == "production"]
        if prev.empty:
            st.caption("No 'previous' version to roll back to.")
        else:
            st.write(
                f"Production is v{prod.iloc[0]['version']}; previous is v{prev.iloc[0]['version']}."
            )
            reason = st.text_input("Reason", "manual rollback from dashboard")
            if st.button("Roll back production to previous", type="primary"):
                from shipsafe.promote import rollback

                restored, demoted = rollback(reason=reason, actor="dashboard")
                try:
                    httpx.post(f"{API_URL}/reload", headers=API_HEADERS, timeout=30)
                except Exception:  # noqa: BLE001
                    pass
                st.success(f"production -> v{restored}; v{demoted} is now previous")
                registry.clear()
                api_get.clear()
                st.rerun()
