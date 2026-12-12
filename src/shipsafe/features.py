"""The ONE feature pipeline. Training, the promotion gate, the API and the dashboard all call
:func:`build_features`; nothing else may compute a model input.

Design rules that fix the original failure:

* **Time** is always converted to Karachi local time before taking the hour, whether the input
  carries a naive local ``pickup_time`` (historical file) or a UTC ``pickup_time_utc`` (dispatch
  app). The 5-hour training/serving skew cannot recur.
* **Driver late rate is point-in-time.** For a delivery picked up at time *t* it uses only that
  driver's deliveries strictly before *t*. The delivery's own outcome, and anything after it,
  cannot leak into its features. The same ``merge_asof`` is used for training rows and live
  requests, so there is no second implementation to drift.
* **Smoothing.** ``rate = (late_before + k * global_rate) / (n_before + k)``. A driver with no
  history gets the global rate, never 0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from shipsafe.config import settings

FEATURES: list[str] = list(settings.features.columns)
LOCAL_TZ: str = settings.timezone
RAW_REQUEST_COLUMNS = ["pickup_time_utc", "driver_id", "distance_km", "parcel_weight_kg", "raining"]


# --------------------------------------------------------------------------- time handling
def to_local_pickup(df: pd.DataFrame) -> pd.Series:
    """Pickup time as a tz-naive Karachi-local timestamp, from either timestamp column.

    ``pickup_time_utc`` (dispatch app, ISO-8601 with ``Z``) takes precedence over ``pickup_time``
    (historical file, naive local time).
    """
    if "pickup_time_utc" in df.columns and df["pickup_time_utc"].notna().any():
        ts = pd.to_datetime(df["pickup_time_utc"], utc=True, format="ISO8601")
        return ts.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).rename("pickup_local")
    if "pickup_time" in df.columns:
        ts = pd.to_datetime(df["pickup_time"], format="ISO8601")
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
        return ts.rename("pickup_local")
    raise KeyError("need a 'pickup_time' (local) or 'pickup_time_utc' column")


def add_pickup_local(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a ``pickup_local`` column."""
    out = df.copy()
    out["pickup_local"] = to_local_pickup(df)
    return out


def as_dispatch_requests(df: pd.DataFrame) -> pd.DataFrame:
    """Historical rows re-expressed exactly as the dispatch app sends them (UTC, no outcome).

    Used to score any model version on past deliveries through its real serving path."""
    local = to_local_pickup(df)
    utc = local.dt.tz_localize(LOCAL_TZ).dt.tz_convert("UTC")
    out = pd.DataFrame(
        {
            "pickup_time_utc": utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "driver_id": df["driver_id"].astype(str),
            "distance_km": df["distance_km"].astype(float),
            "parcel_weight_kg": df["parcel_weight_kg"].astype(float),
            "raining": df["raining"].astype(int),
        },
        index=df.index,
    )
    if "delivery_id" in df.columns:
        out.insert(0, "delivery_id", df["delivery_id"].astype(str))
    return out


# --------------------------------------------------------------------------- driver history
@dataclass
class DriverHistory:
    """Everything needed to compute a driver's late rate as of any point in time.

    ``events`` holds one row per known outcome (``driver_id``, ``pickup_local``, ``late``).
    ``global_late_rate`` is the prior the rate is smoothed toward and is fixed at training time.
    """

    events: pd.DataFrame
    global_late_rate: float
    smoothing_k: int = settings.features.driver_rate_smoothing_k

    EVENT_COLUMNS = ("driver_id", "pickup_local", "late")

    def __post_init__(self) -> None:
        ev = self.events[list(self.EVENT_COLUMNS)].copy()
        ev["pickup_local"] = pd.to_datetime(ev["pickup_local"]).astype("datetime64[ns]")
        ev["driver_id"] = ev["driver_id"].astype(str)
        ev["late"] = ev["late"].astype(int)
        ev = ev.sort_values(["pickup_local", "driver_id"], kind="stable").reset_index(drop=True)
        # Running totals *including* each event. prior_counts() takes the last event strictly
        # before the target time, so a delivery never sees itself.
        ev["n_after"] = ev.groupby("driver_id").cumcount() + 1
        ev["late_after"] = ev.groupby("driver_id")["late"].cumsum()
        self.events = ev

    # -- constructors ------------------------------------------------------------------------
    @classmethod
    def from_deliveries(
        cls,
        df: pd.DataFrame,
        global_late_rate: float | None = None,
        smoothing_k: int | None = None,
    ) -> DriverHistory:
        """Build from a deliveries frame that has ``late`` and either timestamp column."""
        ev = pd.DataFrame(
            {
                "driver_id": df["driver_id"].astype(str).values,
                "pickup_local": to_local_pickup(df).values,
                "late": df["late"].astype(int).values,
            }
        )
        rate = float(ev["late"].mean()) if global_late_rate is None else float(global_late_rate)
        k = settings.features.driver_rate_smoothing_k if smoothing_k is None else smoothing_k
        return cls(events=ev, global_late_rate=rate, smoothing_k=k)

    @classmethod
    def empty(cls, global_late_rate: float, smoothing_k: int | None = None) -> DriverHistory:
        ev = pd.DataFrame(
            {
                "driver_id": pd.Series([], dtype=str),
                "pickup_local": pd.Series([], dtype="datetime64[ns]"),
                "late": pd.Series([], dtype=int),
            }
        )
        k = settings.features.driver_rate_smoothing_k if smoothing_k is None else smoothing_k
        return cls(events=ev, global_late_rate=global_late_rate, smoothing_k=k)

    # -- persistence (shipped inside the MLflow model) ----------------------------------------
    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.events[list(self.EVENT_COLUMNS)].to_csv(directory / "events.csv", index=False)
        (directory / "meta.json").write_text(
            json.dumps({"global_late_rate": self.global_late_rate, "smoothing_k": self.smoothing_k})
        )
        return directory

    @classmethod
    def load(cls, directory: Path) -> DriverHistory:
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        events = pd.read_csv(directory / "events.csv", dtype={"driver_id": str})
        return cls(events=events, **meta)

    # -- the point-in-time lookup ------------------------------------------------------------
    def prior_counts(self, targets: pd.DataFrame) -> pd.DataFrame:
        """For each target row return ``n_prior`` and ``late_prior``: the driver's deliveries
        strictly before the target's ``pickup_local``. Index and order match ``targets``."""
        t = pd.DataFrame(
            {
                "driver_id": targets["driver_id"].astype(str).values,
                "pickup_local": pd.to_datetime(targets["pickup_local"])
                .astype("datetime64[ns]")
                .values,
            },
            index=targets.index,
        )
        t["_order"] = range(len(t))
        t = t.sort_values("pickup_local", kind="stable")
        merged = pd.merge_asof(
            t,
            self.events[["pickup_local", "driver_id", "n_after", "late_after"]],
            on="pickup_local",
            by="driver_id",
            direction="backward",
            allow_exact_matches=False,  # strictly before: a delivery never sees itself
        )
        merged.index = t.index
        merged = merged.sort_values("_order")
        return pd.DataFrame(
            {
                "n_prior": merged["n_after"].fillna(0).astype(int).values,
                "late_prior": merged["late_after"].fillna(0).astype(int).values,
            },
            index=targets.index,
        )

    def smoothed_rate(self, late_prior: pd.Series, n_prior: pd.Series) -> pd.Series:
        k = self.smoothing_k
        return (late_prior + k * self.global_late_rate) / (n_prior + k)

    def snapshot(self) -> pd.DataFrame:
        """Latest per-driver totals, for dashboards and drift checks (not used for prediction)."""
        last = self.events.groupby("driver_id").tail(1).set_index("driver_id")
        out = last[["n_after", "late_after"]].rename(
            columns={"n_after": "deliveries", "late_after": "late"}
        )
        out["driver_late_rate"] = self.smoothed_rate(out["late"], out["deliveries"])
        return out


# --------------------------------------------------------------------------- the pipeline
def build_features(df: pd.DataFrame, history: DriverHistory) -> pd.DataFrame:
    """Model inputs for ``df`` (historical rows or raw dispatch requests), in ``FEATURES`` order.

    ``df`` needs ``driver_id``, ``distance_km``, ``parcel_weight_kg``, ``raining`` and one of
    ``pickup_time`` / ``pickup_time_utc``. A ``late`` column, if present, is ignored.
    """
    local = to_local_pickup(df)
    prior = history.prior_counts(
        pd.DataFrame({"driver_id": df["driver_id"], "pickup_local": local})
    )
    out = pd.DataFrame(index=df.index)
    out["hour"] = local.dt.hour.astype(int)
    out["distance_km"] = df["distance_km"].astype(float)
    out["parcel_weight_kg"] = df["parcel_weight_kg"].astype(float)
    out["raining"] = df["raining"].astype(int)
    out["driver_late_rate"] = history.smoothed_rate(prior["late_prior"], prior["n_prior"]).astype(
        float
    )
    out["driver_deliveries"] = prior["n_prior"].astype(int)
    return out[FEATURES]
