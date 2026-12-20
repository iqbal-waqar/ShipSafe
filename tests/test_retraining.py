"""The weekly loop: new results become training data, the test window follows them, the report
reads the prediction store, and model files can be moved off the machine that trained them."""

from __future__ import annotations

import shutil
import sqlite3

import mlflow
import pandas as pd
import pytest

from shipsafe.config import settings
from shipsafe.dataset import finished_deliveries, training_data
from shipsafe.features import add_pickup_local
from shipsafe.split import rolling_cutoffs, time_split
from shipsafe.store import PredictionStore


def fill(store: PredictionStore, live: pd.DataFrame, results: bool = True, tag: str = "a") -> None:
    rows = live.drop(columns="late").to_dict("records")
    extra = {"model_version": "1", "p_late": 0.2, "risk_band": "medium"}
    store.log_predictions([{**r, **extra, "request_id": f"{tag}{i}"} for i, r in enumerate(rows)])
    if results:
        store.log_outcomes(live[["delivery_id", "late"]].to_dict("records"))


@pytest.fixture
def store(tmp_path) -> PredictionStore:
    return PredictionStore(f"sqlite:///{tmp_path / 'store.db'}")


def test_finished_deliveries_are_local_time_and_one_row_each(store, live_week):
    fill(store, live_week.head(20), tag="a")
    fill(store, live_week.head(20), tag="b")  # every delivery scored twice
    fill(store, live_week.iloc[20:30], results=False, tag="c")  # still on the road
    out = finished_deliveries(store)
    assert out["delivery_id"].tolist() == live_week["delivery_id"].head(20).tolist()
    assert out["late"].tolist() == live_week["late"].head(20).tolist()
    expected = pd.Timestamp(live_week["pickup_time_utc"][0]).tz_convert("Asia/Karachi")
    assert out["pickup_time"][0] == f"{expected:%Y-%m-%d %H:%M:%S}"


def test_too_few_results_leave_the_training_data_alone(store, deliveries, live_week):
    fill(store, live_week.head(50))
    data, used, available = training_data(deliveries, store)
    assert (len(data), used, available) == (len(deliveries), 0, 50)


def test_windows_follow_the_newest_deliveries(store, deliveries, live_week):
    fill(store, live_week)
    data, used, _ = training_data(deliveries, store)
    assert used == len(live_week) and data["delivery_id"].is_unique
    split = time_split(data, *rolling_cutoffs(data))
    assert len(split.train) + len(split.valid) + len(split.test) == len(data)
    newest = add_pickup_local(data)["pickup_local"].max()
    assert split.test["pickup_local"].max() == newest
    assert len(split.test) >= settings.retraining.min_test_rows


def test_one_delivery_far_ahead_does_not_empty_the_test_window(deliveries):
    late_one = deliveries.tail(1).assign(delivery_id="X1", pickup_time="2027-03-01 10:00")
    split = time_split(data := pd.concat([deliveries, late_one]), *rolling_cutoffs(data))
    assert len(split.test) >= settings.retraining.min_test_rows
    assert len(split.valid) >= settings.retraining.min_valid_rows


@pytest.mark.slow
def test_retraining_uses_new_results_and_keeps_its_test_window(trained, store, live_week):
    from shipsafe.monitor import scored_test_window
    from shipsafe.train import run_training

    fill(store, live_week)
    result = run_training(run_name="pytest-new-data", new_data=True, store=store)
    assert result.new_rows == len(live_week)
    assert result.data_sha256 != trained.data_sha256
    assert result.date_ranges["test"] > trained.date_ranges["test"]
    model = mlflow.pyfunc.load_model(f"models:/{settings.mlflow.model_name}/{result.version}")
    X, p, y = scored_test_window(model)  # comes from the model, not from a file on this machine
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, p) == pytest.approx(result.metrics["auc"])
    assert set(live_week["delivery_id"]) <= set(
        model.unwrap_python_model().test_window["delivery_id"]
    )
    if result.decision.promoted:  # other tests expect the session model in production
        from shipsafe.promote import rollback

        rollback(reason="test", actor="pytest")


@pytest.mark.slow
def test_store_monitoring_counts_each_delivery_once(trained, live_week, tmp_path, monkeypatch):
    from shipsafe.monitor import run_monitoring

    url = f"sqlite:///{tmp_path / 'store.db'}"
    monkeypatch.setenv("SHIPSAFE_DATABASE_URL", url)
    store = PredictionStore(url)
    fill(store, live_week, tag="a")
    fill(store, live_week, tag="b")
    extra = live_week.head(10).assign(delivery_id=[f"NEW{i}" for i in range(10)])
    fill(store, extra, results=False, tag="c")
    report = run_monitoring(
        version=trained.version, from_store=True, out_dir=tmp_path, record_alerts=False
    )
    assert report.current_rows == len(live_week) + 10
    assert report.live_performance["rows"] == len(live_week)


@pytest.mark.slow
def test_scheduler_can_reload_an_api_that_needs_a_login(api_client, anon_client, monkeypatch):
    import httpx

    from pipelines.training_flow import reload_api

    def post(url, headers, timeout):
        r = anon_client.post(url.removeprefix("http://api"), headers=headers)
        return httpx.Response(r.status_code, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    reload_api("http://api")  # raises if the API answers 401
    monkeypatch.setenv("JWT_SECRET", "another-secret-the-api-does-not-know")
    with pytest.raises(httpx.HTTPStatusError):
        reload_api("http://api")


@pytest.mark.slow
def test_moved_model_files_load_without_the_originals(tmp_path, live_week):
    """Run in its own process and registry: train, move the files, delete the originals, predict."""
    import os
    import subprocess
    import sys

    db, old, new = tmp_path / "m.db", tmp_path / "old", tmp_path / "shared"
    env = {
        **os.environ,
        "MLFLOW_TRACKING_URI": f"sqlite:///{db}",
        "MLFLOW_ARTIFACT_ROOT": (old / "1").as_uri(),
    }

    def run(*args: str) -> None:
        done = subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr

    run("-m", "shipsafe.train")
    run("scripts/move_model_files.py", "--to", new.as_uri())
    shutil.rmtree(old)
    with sqlite3.connect(db) as conn:
        assert str(old) not in "\n".join(conn.iterdump())
    run(
        "-c",
        "from backend.services.registry import load_production, production_artifact as a;"
        "from shipsafe.monitor import scored_test_window as w;"
        "m, v = load_production(); assert len(w(m)[1]) > 1000; a('evaluation/roc_curve.png')",
    )


def test_docker_image_reports_the_commit_it_was_built_from(monkeypatch):
    from shipsafe.tracking import git_commit

    monkeypatch.setenv("SHIPSAFE_GIT_COMMIT", "abc1234")
    assert git_commit() == "abc1234"
