"""Training provenance, honest evaluation, the promotion gate and rollback."""

from __future__ import annotations

import pandas as pd
import pytest
from mlflow import MlflowClient

from shipsafe.config import settings
from shipsafe.promote import GateDecision, decide, rollback
from shipsafe.tracking import get_version_by_alias, production_version

pytestmark = pytest.mark.slow


# ------------------------------------------------------------------------------- provenance
def test_run_records_date_ranges_and_data_hash(trained):
    run = MlflowClient().get_run(trained.run_id)
    tags, params = run.data.tags, run.data.params
    assert tags["data.sha256"] == trained.data_sha256 and len(tags["data.sha256"]) == 64
    assert tags["train.date_range"] == trained.date_ranges["train"]
    assert tags["test.date_range"] == trained.date_ranges["test"]
    assert "split.train_end" in params and "features" in params
    assert "test_auc" in run.data.metrics and "baseline_test_auc" in run.data.metrics


def test_model_version_carries_provenance(trained):
    mv = MlflowClient().get_model_version(settings.mlflow.model_name, trained.version)
    assert mv.tags["data.sha256"] == trained.data_sha256
    assert mv.tags["train.date_range"] == trained.date_ranges["train"]
    assert "gate.decision" in mv.tags


def test_offline_score_is_from_later_deliveries(trained):
    train_end = trained.date_ranges["train"].split(" to ")[1]
    test_start = trained.date_ranges["test"].split(" to ")[0]
    assert pd.Timestamp(train_end) < pd.Timestamp(test_start)


def test_honest_auc_is_in_the_plausible_range(trained):
    """The leaky model scored 0.837. An honest one scores far lower, but beats a coin toss."""
    assert 0.65 <= trained.metrics["auc"] <= 0.80


def _prod() -> str:
    return str(production_version().version)


def _prev() -> str:
    return str(get_version_by_alias(settings.mlflow.previous_alias).version)


def test_first_model_is_promoted_against_the_baseline(trained):
    assert trained.decision is not None and trained.decision.promoted
    assert _prod() == trained.version


# ------------------------------------------------------------------------------- offline vs live
def test_offline_and_live_auc_agree(trained):
    """Honest offline AUC and the live AUC from the first production week are within 0.03."""
    import sys

    sys.path.insert(0, str(settings.paths.raw_data.parents[2] / "scripts"))
    from check_live import main

    result = main(["--version", trained.version])
    assert (
        result["gap"] <= 0.03
    ), f"offline {result['offline_auc']:.3f} vs live {result['live_auc']:.3f}"


# ------------------------------------------------------------------------------- gate logic
def _m(auc: float, brier: float = 0.16) -> dict:
    return {"auc": auc, "brier": brier, "pr_auc": 0.4, "log_loss": 0.5}


def test_gate_refuses_a_model_that_loses_to_the_baseline():
    d = decide(candidate=_m(0.70), baseline=_m(0.72), production=None, production_version=None)
    assert not d.promoted and "beats_baseline" in [c.name for c in d.checks if not c.passed]


def test_gate_refuses_a_model_that_does_not_beat_production_by_the_margin():
    d = decide(candidate=_m(0.731), baseline=_m(0.70), production=_m(0.730), production_version="1")
    assert not d.promoted
    assert [c.name for c in d.checks if not c.passed] == ["beats_production_auc"]


def test_gate_refuses_worse_calibration_even_with_better_auc():
    d = decide(
        candidate=_m(0.75, brier=0.20),
        baseline=_m(0.70),
        production=_m(0.73, brier=0.16),
        production_version="1",
    )
    assert not d.promoted
    assert [c.name for c in d.checks if not c.passed] == ["calibration_not_worse"]


def test_gate_accepts_a_clearly_better_model():
    d = decide(
        candidate=_m(0.76, brier=0.15),
        baseline=_m(0.70),
        production=_m(0.73, brier=0.16),
        production_version="1",
    )
    assert d.promoted and d.reason.startswith("promoted")


def test_gate_without_production_uses_the_baseline_as_the_bar():
    d = decide(candidate=_m(0.71), baseline=_m(0.70), production=None, production_version=None)
    assert d.promoted
    assert isinstance(d, GateDecision) and "no_production_model" in [c.name for c in d.checks]


# ------------------------------------------------------------------------------- end to end
def test_a_deliberately_worse_model_is_refused_production(trained):
    """Train on two weak features. The gate must keep the current production version."""
    from shipsafe.train import run_training

    before = _prod()
    worse = run_training(feature_subset=["raining", "parcel_weight_kg"], run_name="pytest-worse")
    assert worse.decision is not None and not worse.decision.promoted
    assert _prod() == before
    mv = MlflowClient().get_model_version(settings.mlflow.model_name, worse.version)
    assert mv.tags["gate.decision"] == "refused"


def test_a_better_model_is_promoted_and_the_old_one_becomes_previous(trained):
    """Retrain the same model with a bigger margin granted by config to exercise the swap, then
    roll back and check both aliases move."""
    from shipsafe.promote import apply_decision
    from shipsafe.train import run_training

    old = _prod()
    # Retraining on the same data gives the same AUC, which cannot clear the +0.005 margin, so
    # exercise the alias swap by applying an explicitly "promoted" decision to a fresh version.
    candidate = run_training(promote=False, run_name="pytest-candidate")
    decision = decide(
        candidate=_m(0.80, 0.14), baseline=_m(0.70), production=_m(0.73), production_version=old
    )
    assert decision.promoted
    apply_decision(decision, candidate.version)
    assert _prod() == candidate.version
    assert _prev() == old
    tags = MlflowClient().get_model_version(settings.mlflow.model_name, old).tags
    assert tags["gate.displaced_by"] == candidate.version

    restored, demoted = rollback(reason="pytest", actor="pytest")
    assert (restored, demoted) == (old, candidate.version)
    assert _prod() == old and _prev() == candidate.version
