"""What the dispatch app calls for each new delivery."""
from datetime import datetime
from functools import lru_cache

import mlflow
import pandas as pd
from mlflow import MlflowClient

from features import FEATURES
from settings import MODEL_NAME


@lru_cache
def load():
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@production")
    stats_path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="driver_stats.csv")
    stats = pd.read_csv(stats_path, index_col="driver_id")["driver_late_rate"].to_dict()
    return model, stats


def features_for(request: dict) -> pd.DataFrame:
    _, stats = load()
    pickup = datetime.fromisoformat(request["pickup_time_utc"].replace("Z", "+00:00"))
    row = {
        "hour": pickup.hour,
        "distance_km": request["distance_km"],
        "parcel_weight_kg": request["parcel_weight_kg"],
        "raining": request["raining"],
        "driver_late_rate": stats.get(request["driver_id"], 0.0),
    }
    return pd.DataFrame([row])[FEATURES]


def predict(request: dict) -> float:
    """Probability that this delivery will be late."""
    model, _ = load()
    return float(model.predict_proba(features_for(request))[0, 1])
