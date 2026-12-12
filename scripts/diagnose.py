"""Reproduce the original failure and put a number on each root cause.

Trains four variants of the *original* approach and scores each one offline (its own test
split) and on the real first live week, so the slide can say "leakage alone did X".

    python scripts/diagnose.py            # prints a table and writes docs/diagnosis_numbers.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from shipsafe.config import PROJECT_ROOT, settings
from shipsafe.features import DriverHistory, add_pickup_local

LEGACY_FEATURES = ["hour", "distance_km", "parcel_weight_kg", "raining", "driver_late_rate"]


def legacy_features(df: pd.DataFrame, leaky: bool, global_rate: float, k: int) -> pd.DataFrame:
    """Original feature code, with the leak switchable."""
    out = df.copy()
    out["hour"] = out["pickup_local"].dt.hour
    if leaky:  # the original: mean over ALL of the driver's deliveries, including this one
        out["driver_late_rate"] = out.groupby("driver_id")["late"].transform("mean")
    else:  # point-in-time, smoothed
        hist = DriverHistory.from_deliveries(df, global_late_rate=global_rate, smoothing_k=k)
        pc = hist.prior_counts(out[["driver_id", "pickup_local"]])
        out["driver_late_rate"] = hist.smoothed_rate(pc["late_prior"], pc["n_prior"])
    return out[LEGACY_FEATURES]


def serve_features(
    live: pd.DataFrame,
    train_df: pd.DataFrame,
    leaky: bool,
    utc_bug: bool,
    global_rate: float,
    k: int,
) -> pd.DataFrame:
    """What the service computed for live rows, with each bug switchable."""
    out = pd.DataFrame(index=live.index)
    utc = pd.to_datetime(live["pickup_time_utc"], utc=True)
    out["hour"] = utc.dt.hour if utc_bug else utc.dt.tz_convert(settings.timezone).dt.hour
    out["distance_km"] = live["distance_km"].astype(float)
    out["parcel_weight_kg"] = live["parcel_weight_kg"].astype(float)
    out["raining"] = live["raining"].astype(int)
    if leaky:  # driver_stats.csv: full-history mean, unknown driver -> 0.0
        stats = train_df.groupby("driver_id")["late"].mean()
        out["driver_late_rate"] = live["driver_id"].map(stats).fillna(0.0)
    else:
        hist = DriverHistory.from_deliveries(train_df, global_late_rate=global_rate, smoothing_k=k)
        pc = hist.prior_counts(
            pd.DataFrame(
                {
                    "driver_id": live["driver_id"],
                    "pickup_local": utc.dt.tz_convert(settings.timezone).dt.tz_localize(None),
                }
            )
        )
        out["driver_late_rate"] = hist.smoothed_rate(pc["late_prior"], pc["n_prior"])
    return out[LEGACY_FEATURES]


def run_variant(df, live, *, leaky: bool, shuffled: bool, utc_bug: bool) -> dict:
    k = settings.features.driver_rate_smoothing_k
    if shuffled:
        global_rate = float(df["late"].mean())
        X = legacy_features(df, leaky, global_rate, k)
        X_tr, X_te, y_tr, y_te = train_test_split(X, df["late"], test_size=0.2, random_state=42)
    else:
        train_mask = df["pickup_local"] < settings.split.valid_end
        test_mask = df["pickup_local"] >= settings.split.valid_end
        global_rate = float(df.loc[train_mask, "late"].mean())
        X = legacy_features(df, leaky, global_rate, k)
        X_tr, y_tr = X[train_mask], df.loc[train_mask, "late"]
        X_te, y_te = X[test_mask], df.loc[test_mask, "late"]
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    model.fit(X_tr, y_tr)
    offline = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    X_live = serve_features(live, df, leaky, utc_bug, global_rate, k)
    p_live = model.predict_proba(X_live)[:, 1]
    live_auc = roc_auc_score(live["late"], p_live)
    low = live[p_live < settings.serving.risk_bands["low"]]
    return {
        "offline_auc": offline,
        "live_auc": live_auc,
        "gap": offline - live_auc,
        "low_risk_n": len(low),
        "low_risk_late_rate": float(low["late"].mean()) if len(low) else np.nan,
    }


def main() -> pd.DataFrame:
    df = add_pickup_local(pd.read_csv(settings.paths.raw_data, dtype={"driver_id": str}))
    live = pd.read_csv(settings.paths.live_data, dtype={"driver_id": str})
    variants = {
        "original (leak + shuffle + UTC bug)": dict(leaky=True, shuffled=True, utc_bug=True),
        "fix UTC only": dict(leaky=True, shuffled=True, utc_bug=False),
        "fix leak only": dict(leaky=False, shuffled=True, utc_bug=True),
        "fix shuffle only (time split)": dict(leaky=True, shuffled=False, utc_bug=True),
        "fix leak + shuffle (UTC bug remains)": dict(leaky=False, shuffled=False, utc_bug=True),
        "all fixed": dict(leaky=False, shuffled=False, utc_bug=False),
    }
    rows = {name: run_variant(df, live, **flags) for name, flags in variants.items()}
    table = pd.DataFrame(rows).T
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(table)

    out = PROJECT_ROOT / "docs" / "diagnosis_numbers.md"
    md = [
        "# Diagnosis: each bug with a number",
        "",
        "Generated by `python scripts/diagnose.py`. Offline = the variant's own test split; "
        "live = the first production week (1,400 deliveries) scored through the matching "
        "serving path.",
        "",
        "| Variant | Offline AUC | Live AUC | Gap | Low-risk count | Late rate in low-risk |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in table.iterrows():
        md.append(
            f"| {name} | {r.offline_auc:.3f} | {r.live_auc:.3f} | {r.gap:+.3f} | "
            f"{int(r.low_risk_n)} | {r.low_risk_late_rate:.1%} |"
        )
    out.write_text("\n".join(md) + "\n")
    print(f"\nwrote {out.relative_to(PROJECT_ROOT)}")
    return table


if __name__ == "__main__":
    main()
