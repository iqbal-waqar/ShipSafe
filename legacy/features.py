import pandas as pd

FEATURES = ["hour", "distance_km", "parcel_weight_kg", "raining", "driver_late_rate"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the deliveries history into model features."""
    out = df.copy()
    out["hour"] = pd.to_datetime(out["pickup_time"]).dt.hour
    # How often this driver is late. Good drivers stay good.
    out["driver_late_rate"] = out.groupby("driver_id")["late"].transform("mean")
    return out[FEATURES]
