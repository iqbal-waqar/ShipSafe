"""Drift statistics and the monitoring report, including the UTC-bug detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shipsafe.monitor import psi, run_monitoring


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.02


def test_psi_detects_a_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(loc=1.0, size=5000)) > 0.25


def test_psi_on_categorical_hours():
    hours = np.repeat(np.arange(24), 100)
    assert psi(hours, hours) == pytest.approx(0.0, abs=1e-6)
    assert psi(hours, (hours + 5) % 24) < 0.05  # uniform stays uniform
    peaked = np.concatenate([np.repeat(8, 1200), np.repeat(18, 1200)])
    assert psi(hours, peaked) > 0.25


@pytest.mark.slow
def test_monitoring_is_quiet_on_the_real_live_week(trained, tmp_path):
    report = run_monitoring(version=trained.version, out_dir=tmp_path, record_alerts=False)
    assert report.feature_drift.loc["hour", "status"] == "stable"
    assert report.live_performance is not None and report.live_performance["drop"] <= 0.03
    assert not any(a.signal == "live_accuracy" for a in report.alerts)
    assert (tmp_path / "monitoring_latest.html").exists()


@pytest.mark.slow
def test_monitoring_catches_the_original_timezone_bug(trained, live_week, tmp_path):
    """Replay the original failure: UTC timestamps interpreted as local. Day-one alert."""
    shifted = live_week.copy()
    ts = pd.to_datetime(shifted["pickup_time_utc"], utc=True) - pd.Timedelta(hours=5)
    shifted["pickup_time_utc"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    report = run_monitoring(
        current=shifted, version=trained.version, out_dir=tmp_path, record_alerts=False
    )
    assert report.feature_drift.loc["hour", "status"] == "drifted"
    assert any("timezone" in a.message for a in report.alerts)
    assert report.status == "ALERT"
