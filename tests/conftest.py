"""Shared fixtures.

Every test session gets its own MLflow tracking store under a temporary directory, so tests
never touch the project's real ``mlflow.db`` or registry. The expensive real-data training run
is session-scoped and shared by the tests that need a registered model.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Must be set before shipsafe.config is imported anywhere.
_TMP = Path(os.environ.get("PYTEST_TMPDIR", "/tmp")) / f"shipsafe-tests-{os.getpid()}"
_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{_TMP / 'mlflow.db'}")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("SHIPSAFE_PREDICTION_STORE", str(_TMP / "predictions.db"))
os.environ.setdefault("SHIPSAFE_DATABASE_URL", f"sqlite:///{_TMP / 'predictions.db'}")
os.environ.setdefault("SHIPSAFE_REPORTS_DIR", str(_TMP / "reports"))
os.environ.setdefault("MLFLOW_ARTIFACT_ROOT", (_TMP / "mlruns").as_uri())
# Tests never send real email: blank SMTP vars so a developer's .env cannot leak in
# (load_dotenv uses override=False, so these empty values win).
os.environ["SMTP_USER"] = ""
os.environ["SMTP_PASSWORD"] = ""
# A known admin account for the API tests, independent of the developer's .env.
TEST_ADMIN = {"username": "admin", "password": "pytest-admin-pw"}
os.environ["ADMIN_USERNAME"] = TEST_ADMIN["username"]
os.environ["ADMIN_PASSWORD"] = TEST_ADMIN["password"]
os.environ["ADMIN_PASSWORD_HASH"] = ""
os.environ["JWT_SECRET"] = "pytest-secret-not-for-production"
os.environ["SHIPSAFE_API_KEY"] = ""

from shipsafe.config import settings  # noqa: E402
from shipsafe.features import DriverHistory  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def deliveries() -> pd.DataFrame:
    return pd.read_csv(settings.paths.raw_data, dtype={"driver_id": str, "delivery_id": str})


@pytest.fixture(scope="session")
def live_week() -> pd.DataFrame:
    return pd.read_csv(settings.paths.live_data, dtype={"driver_id": str, "delivery_id": str})


@pytest.fixture(scope="session")
def history(deliveries) -> DriverHistory:
    return DriverHistory.from_deliveries(deliveries)


@pytest.fixture
def small_history() -> DriverHistory:
    """Four deliveries for one driver plus one for another, in a known order."""
    df = pd.DataFrame(
        {
            "delivery_id": ["a", "b", "c", "d", "e"],
            "pickup_time": [
                "2026-05-01 08:00",
                "2026-05-02 08:00",
                "2026-05-03 08:00",
                "2026-05-04 08:00",
                "2026-05-02 09:00",
            ],
            "driver_id": ["D1", "D1", "D1", "D1", "D2"],
            "distance_km": [5.0] * 5,
            "parcel_weight_kg": [1.0] * 5,
            "raining": [0] * 5,
            "late": [1, 0, 1, 0, 1],
        }
    )
    return DriverHistory.from_deliveries(df, global_late_rate=0.2, smoothing_k=5)


@pytest.fixture(scope="session")
def trained(tmp_root):
    """One real training run against the temporary registry. Slow; shared across tests."""
    from shipsafe.train import run_training

    return run_training(run_name="pytest-session-model")


@pytest.fixture(scope="session")
def api_client(trained):
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as client:
        token = client.post("/auth/login", json=TEST_ADMIN).json()["access_token"]
        client.headers["Authorization"] = f"Bearer {token}"
        yield client


@pytest.fixture(scope="session")
def anon_client(trained):
    """Same app, no credentials."""
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as client:
        yield client
