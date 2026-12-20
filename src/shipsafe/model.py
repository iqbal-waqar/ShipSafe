"""MLflow ``pyfunc`` wrapper: feature pipeline + driver history + estimator shipped as one unit.

``models:/<name>@production`` is therefore everything serving needs. The API hands this object
raw dispatch requests and never builds a feature itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import pandas as pd

from shipsafe.features import RAW_REQUEST_COLUMNS, DriverHistory, build_features

ARTIFACT_ESTIMATOR = "estimator"
ARTIFACT_HISTORY = "driver_history"
ARTIFACT_METADATA = "metadata"
ARTIFACT_TEST_WINDOW = "test_window"


class LateDeliveryModel(mlflow.pyfunc.PythonModel):
    """Takes raw delivery rows and returns the probability each one is late."""

    def load_context(self, context) -> None:  # noqa: D401 - MLflow hook
        self.estimator = joblib.load(context.artifacts[ARTIFACT_ESTIMATOR])
        self.history = DriverHistory.load(context.artifacts[ARTIFACT_HISTORY])
        self.metadata = json.loads(Path(context.artifacts[ARTIFACT_METADATA]).read_text())
        # Versions registered before this artifact existed do not have it.
        window = context.artifacts.get(ARTIFACT_TEST_WINDOW)
        self.test_window = (
            pd.read_csv(window, dtype={"driver_id": str, "delivery_id": str}) if window else None
        )

    # Exposed so the gate, tests and the API can reuse the exact serving path.
    def features(self, raw: pd.DataFrame) -> pd.DataFrame:
        return build_features(raw, self.history)

    def predict(self, context, model_input: pd.DataFrame, params=None):  # noqa: D401
        if isinstance(model_input, dict):
            model_input = pd.DataFrame([model_input])
        elif isinstance(model_input, list):
            model_input = pd.DataFrame(model_input)
        X = self.features(model_input)
        return self.estimator.predict_proba(X)[:, 1]


def save_bundle(
    directory: Path, estimator, history: DriverHistory, metadata: dict, test_window: pd.DataFrame
) -> dict[str, str]:
    """Write the artifacts the pyfunc needs and return the ``artifacts`` mapping."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    est_path = directory / "estimator.joblib"
    joblib.dump(estimator, est_path)
    hist_dir = history.save(directory / "driver_history")
    meta_path = directory / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))
    window_path = directory / "test_window.csv"
    test_window.to_csv(window_path, index=False)
    return {
        ARTIFACT_ESTIMATOR: str(est_path),
        ARTIFACT_HISTORY: str(hist_dir),
        ARTIFACT_METADATA: str(meta_path),
        ARTIFACT_TEST_WINDOW: str(window_path),
    }


def example_request() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pickup_time_utc": "2026-11-03T04:30:00Z",
                "driver_id": "D001",
                "distance_km": 6.2,
                "parcel_weight_kg": 2.0,
                "raining": 0,
            }
        ]
    )[RAW_REQUEST_COLUMNS]
