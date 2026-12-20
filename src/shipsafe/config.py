"""Typed access to config/config.yaml with environment overrides.

Usage:
    from shipsafe.config import settings
    settings.paths.raw_data            -> absolute Path
    settings.split.train_end           -> pd.Timestamp
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(os.environ.get("SHIPSAFE_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_PATH = Path(os.environ.get("SHIPSAFE_CONFIG", PROJECT_ROOT / "config" / "config.yaml"))

# Load <project>/.env before anything reads the environment, so the API, training, monitoring
# and scripts all see the same database URLs and secrets. Real environment variables win.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Paths:
    raw_data: Path
    live_data: Path
    prediction_store: Path
    reports_dir: Path


@dataclass(frozen=True)
class MLflowSettings:
    tracking_uri: str
    experiment: str
    model_name: str
    production_alias: str
    previous_alias: str


@dataclass(frozen=True)
class WeatherSettings:
    latitude: float
    longitude: float
    rain_mm: float
    past_days: int
    forecast_days: int


@dataclass(frozen=True)
class FeatureSettings:
    columns: list[str]
    driver_rate_smoothing_k: int


@dataclass(frozen=True)
class SplitSettings:
    train_end: pd.Timestamp
    valid_end: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True)
class RetrainingSettings:
    run_weekday: int
    run_hour: int
    min_new_deliveries: int
    test_days: int
    min_test_rows: int
    valid_days: int
    min_valid_rows: int

    @property
    def cron(self) -> str:
        return f"0 {self.run_hour} * * {self.run_weekday % 7}"  # cron counts Sunday as 0


@dataclass(frozen=True)
class ModelSettings:
    max_iter: int
    learning_rate: float
    max_depth: int
    min_samples_leaf: int
    l2_regularization: float
    random_state: int
    categorical_features: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class PromotionSettings:
    min_auc_gain_over_production: float
    min_auc_gain_over_baseline: float
    max_brier_regression: float
    bootstrap_samples: int


@dataclass(frozen=True)
class ServingSettings:
    risk_bands: dict[str, float]
    max_batch_size: int


@dataclass(frozen=True)
class MonitoringSettings:
    psi_warn: float
    psi_alert: float
    min_drifted_features_for_alert: int
    prediction_mean_shift_alert: float
    live_auc_drop_alert: float
    low_band_late_rate_alert: float
    unknown_driver_share_alert: float
    window_days: int
    min_window_rows: int
    min_store_rows: int


@dataclass(frozen=True)
class Settings:
    project_name: str
    timezone: str
    paths: Paths
    mlflow: MLflowSettings
    features: FeatureSettings
    split: SplitSettings
    retraining: RetrainingSettings
    model: ModelSettings
    promotion: PromotionSettings
    serving: ServingSettings
    monitoring: MonitoringSettings
    weather: WeatherSettings


def _abs(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    with open(path) as fh:
        raw = yaml.safe_load(fh)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", raw["mlflow"]["tracking_uri"])
    # A relative sqlite path is resolved against the project root so that every
    # entry point (tests, API, web UI, Prefect) talks to the same registry.
    if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
        tracking_uri = f"sqlite:///{_abs(tracking_uri.removeprefix('sqlite:///'))}"

    paths = {k: _abs(v) for k, v in raw["paths"].items()}
    for key, env in (
        ("prediction_store", "SHIPSAFE_PREDICTION_STORE"),
        ("reports_dir", "SHIPSAFE_REPORTS_DIR"),
    ):
        if os.environ.get(env):
            paths[key] = _abs(os.environ[env])

    return Settings(
        project_name=raw["project"]["name"],
        timezone=raw["project"]["timezone"],
        paths=Paths(**paths),
        mlflow=MLflowSettings(**{**raw["mlflow"], "tracking_uri": tracking_uri}),
        features=FeatureSettings(**raw["features"]),
        split=SplitSettings(**{k: pd.Timestamp(v) for k, v in raw["split"].items()}),
        retraining=RetrainingSettings(**raw["retraining"]),
        model=ModelSettings(**raw["model"]),
        promotion=PromotionSettings(**raw["promotion"]),
        serving=ServingSettings(**raw["serving"]),
        monitoring=MonitoringSettings(**raw["monitoring"]),
        weather=WeatherSettings(**raw["weather"]),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


settings = get_settings()
