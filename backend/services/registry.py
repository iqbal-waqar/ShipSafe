"""MLflow model registry: load the production model, list versions, fetch artifacts, rollback."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import mlflow
import mlflow.pyfunc

from shipsafe.config import settings
from shipsafe.promote import rollback as _rollback
from shipsafe.tracking import (
    get_version_by_alias,
    list_versions,
    model_uri,
    production_version,
    setup_mlflow,
)


def load_production():
    """(pyfunc model, version) for the current production alias, or raise."""
    setup_mlflow()
    mv = production_version()
    if mv is None:
        raise RuntimeError(
            f"no '{settings.mlflow.production_alias}' alias on "
            f"{settings.mlflow.model_name}; run training first"
        )
    return mlflow.pyfunc.load_model(model_uri(version=mv.version)), str(mv.version)


def production_version_number() -> str | None:
    setup_mlflow()
    mv = production_version()
    return str(mv.version) if mv else None


def versions() -> list[dict]:
    """Every registered version with alias, gate decision and provenance tags."""
    setup_mlflow()
    prod = production_version()
    prev = get_version_by_alias(settings.mlflow.previous_alias)
    out = []
    for v in list_versions():
        t = v.tags
        ver = str(v.version)
        alias = ""
        if prod and str(prod.version) == ver:
            alias = "production"
        elif prev and str(prev.version) == ver:
            alias = "previous"
        out.append(
            {
                "version": ver,
                "alias": alias,
                "created_at": datetime.fromtimestamp(
                    v.creation_timestamp / 1000, tz=UTC
                ).isoformat(),
                "test_auc": float(t["test_auc"]) if "test_auc" in t else None,
                "baseline_test_auc": (
                    float(t["baseline_test_auc"]) if "baseline_test_auc" in t else None
                ),
                "gate_decision": t.get("gate.decision", ""),
                "gate_reason": t.get("gate.reason", ""),
                "train_date_range": t.get("train.date_range", ""),
                "test_date_range": t.get("test.date_range", ""),
                "data_sha256": t.get("data.sha256", ""),
                "git_commit": t.get("git.commit", ""),
                "run_id": v.run_id,
                "description": v.description or "",
            }
        )
    return out


def production_artifact(artifact_path: str) -> Path:
    """Download one artifact of the production model's run and return its local path."""
    setup_mlflow()
    mv = production_version()
    if mv is None:
        raise RuntimeError("no production model")
    return Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=artifact_path))


def rollback(reason: str, actor: str) -> tuple[str, str]:
    """Swap production/previous aliases. Returns (restored, demoted)."""
    setup_mlflow()
    return _rollback(reason=reason, actor=actor)
