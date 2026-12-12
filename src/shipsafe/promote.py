"""Promotion gate and rollback.

Replaces the original ``AUC >= 0.80`` rule. A candidate version gets the ``production`` alias
only if, **on the same test deliveries**:

1. it beats the simple baseline model, and
2. if a production model exists, it beats that model's AUC by at least a margin and its
   calibration (Brier score) is not worse.

Every decision, accepted or refused, is written as tags on the run and the model version.
The displaced version is given the ``previous`` alias so :func:`rollback` is one call.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

from shipsafe.config import settings
from shipsafe.evaluate import classification_metrics
from shipsafe.tracking import get_version_by_alias, model_uri, production_version


@dataclass
class GateCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class GateDecision:
    promoted: bool
    checks: list[GateCheck]
    candidate: dict
    baseline: dict
    production: dict | None
    production_version: str | None
    decided_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def reason(self) -> str:
        failed = [c.detail for c in self.checks if not c.passed]
        return (
            "promoted: " + "; ".join(c.detail for c in self.checks)
            if self.promoted
            else "refused: " + "; ".join(failed)
        )

    def as_tags(self) -> dict[str, str]:
        tags = {
            "gate.decision": "promoted" if self.promoted else "refused",
            "gate.reason": self.reason[:5000],
            "gate.decided_at": self.decided_at,
            "gate.candidate_auc": f"{self.candidate['auc']:.4f}",
            "gate.baseline_auc": f"{self.baseline['auc']:.4f}",
        }
        if self.production is not None:
            tags["gate.production_auc"] = f"{self.production['auc']:.4f}"
            tags["gate.production_version"] = str(self.production_version)
        return tags

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


# ------------------------------------------------------------------------------ scoring
def score_model_uri(uri: str, raw_test: pd.DataFrame, y_test) -> dict[str, float]:
    """Score any registered version on raw test rows through its own serving path."""
    model = mlflow.pyfunc.load_model(uri)
    p = model.predict(raw_test)
    return classification_metrics(y_test, p)


# ------------------------------------------------------------------------------ decision
def decide(
    candidate: dict, baseline: dict, production: dict | None, production_version: str | None
) -> GateDecision:
    cfg = settings.promotion
    checks: list[GateCheck] = []

    gain_b = candidate["auc"] - baseline["auc"]
    checks.append(
        GateCheck(
            "beats_baseline",
            gain_b >= cfg.min_auc_gain_over_baseline,
            f"candidate AUC {candidate['auc']:.4f} vs baseline {baseline['auc']:.4f} "
            f"(gain {gain_b:+.4f}, need >= {cfg.min_auc_gain_over_baseline:+.4f})",
        )
    )

    if production is None:
        checks.append(
            GateCheck("no_production_model", True, "no production model yet; baseline is the bar")
        )
    else:
        gain_p = candidate["auc"] - production["auc"]
        checks.append(
            GateCheck(
                "beats_production_auc",
                gain_p >= cfg.min_auc_gain_over_production,
                f"candidate AUC {candidate['auc']:.4f} vs production v{production_version} "
                f"{production['auc']:.4f} (gain {gain_p:+.4f}, need >= "
                f"{cfg.min_auc_gain_over_production:+.4f})",
            )
        )
        brier_delta = candidate["brier"] - production["brier"]
        checks.append(
            GateCheck(
                "calibration_not_worse",
                brier_delta <= cfg.max_brier_regression,
                f"candidate Brier {candidate['brier']:.4f} vs production {production['brier']:.4f} "
                f"(delta {brier_delta:+.4f}, allowed <= {cfg.max_brier_regression:+.4f})",
            )
        )

    return GateDecision(
        promoted=all(c.passed for c in checks),
        checks=checks,
        candidate=candidate,
        baseline=baseline,
        production=production,
        production_version=production_version,
    )


def apply_decision(
    decision: GateDecision, candidate_version: str | int, client: MlflowClient | None = None
) -> None:
    """Move aliases and write tags according to ``decision``."""
    client = client or MlflowClient()
    name = settings.mlflow.model_name
    candidate_version = str(candidate_version)

    for k, v in decision.as_tags().items():
        client.set_model_version_tag(name, candidate_version, k, v)
    if mlflow.active_run():
        mlflow.set_tags(decision.as_tags())

    if not decision.promoted:
        return

    current = production_version(client)
    if current is not None and str(current.version) != candidate_version:
        old = str(current.version)
        client.set_registered_model_alias(name, settings.mlflow.previous_alias, old)
        client.set_model_version_tag(name, old, "gate.displaced_by", candidate_version)
        client.set_model_version_tag(name, old, "gate.displaced_at", decision.decided_at)
    client.set_registered_model_alias(name, settings.mlflow.production_alias, candidate_version)


def gate(
    candidate_version: str | int,
    raw_test: pd.DataFrame,
    y_test,
    candidate_metrics: dict,
    baseline_metrics: dict,
    client: MlflowClient | None = None,
) -> GateDecision:
    """Full gate: score the current production model on the candidate's test rows, decide, apply."""
    client = client or MlflowClient()
    current = production_version(client)
    prod_metrics = None
    if current is not None:
        prod_metrics = score_model_uri(model_uri(version=current.version), raw_test, y_test)
    decision = decide(
        candidate_metrics, baseline_metrics, prod_metrics, str(current.version) if current else None
    )
    apply_decision(decision, candidate_version, client)
    return decision


# ------------------------------------------------------------------------------ rollback
def rollback(
    reason: str = "manual rollback", actor: str = "operator", client: MlflowClient | None = None
) -> tuple[str, str]:
    """Swap ``production`` and ``previous``. Returns (new_production_version, demoted_version)."""
    client = client or MlflowClient()
    name = settings.mlflow.model_name
    current = production_version(client)
    previous = get_version_by_alias(settings.mlflow.previous_alias, client)
    if previous is None:
        raise RuntimeError("no 'previous' version to roll back to")
    if current is None:
        raise RuntimeError("no production version to roll back from")

    now = datetime.now(UTC).isoformat()
    prev_v, cur_v = str(previous.version), str(current.version)
    client.set_registered_model_alias(name, settings.mlflow.production_alias, prev_v)
    client.set_registered_model_alias(name, settings.mlflow.previous_alias, cur_v)
    for ver, role in ((prev_v, "restored"), (cur_v, "rolled_back")):
        client.set_model_version_tag(name, ver, "rollback.event", role)
        client.set_model_version_tag(name, ver, "rollback.at", now)
        client.set_model_version_tag(name, ver, "rollback.by", actor)
        client.set_model_version_tag(name, ver, "rollback.reason", reason)
    return prev_v, cur_v
