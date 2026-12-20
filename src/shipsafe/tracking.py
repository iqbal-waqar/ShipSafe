"""MLflow setup and provenance helpers: data hash, git commit, registry lookups."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from shipsafe.config import PROJECT_ROOT, settings


def setup_mlflow() -> str:
    """Point MLflow at the configured store and make sure the experiment exists.

    With a local sqlite backend, artifacts go to ``MLFLOW_ARTIFACT_ROOT`` (default
    ``<project>/mlruns``) so every entry point writes to the same place regardless of cwd."""
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    if mlflow.get_experiment_by_name(settings.mlflow.experiment) is None:
        artifact_root = os.environ.get("MLFLOW_ARTIFACT_ROOT")
        # Direct database URIs (sqlite, postgresql, mysql) have no artifact server, so pin the
        # artifact folder to the project instead of whatever the current directory happens to be.
        # An http(s) tracking *server* manages artifacts itself.
        if artifact_root is None and not settings.mlflow.tracking_uri.startswith("http"):
            artifact_root = (PROJECT_ROOT / "mlruns").as_uri()
        try:
            mlflow.create_experiment(settings.mlflow.experiment, artifact_location=artifact_root)
        except MlflowException:
            pass  # created concurrently by another process
    mlflow.set_experiment(settings.mlflow.experiment)
    return settings.mlflow.tracking_uri


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    """The commit the running code was built from. A Docker image gets it at build time."""
    if os.environ.get("SHIPSAFE_GIT_COMMIT"):
        return os.environ["SHIPSAFE_GIT_COMMIT"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout, or git missing
        return "unknown"


def model_uri(alias: str | None = None, version: str | int | None = None) -> str:
    name = settings.mlflow.model_name
    if version is not None:
        return f"models:/{name}/{version}"
    return f"models:/{name}@{alias or settings.mlflow.production_alias}"


def get_version_by_alias(alias: str, client: MlflowClient | None = None) -> ModelVersion | None:
    client = client or MlflowClient()
    try:
        return client.get_model_version_by_alias(settings.mlflow.model_name, alias)
    except MlflowException:
        return None


def production_version(client: MlflowClient | None = None) -> ModelVersion | None:
    return get_version_by_alias(settings.mlflow.production_alias, client)


def list_versions(client: MlflowClient | None = None) -> list[ModelVersion]:
    client = client or MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{settings.mlflow.model_name}'")
    except MlflowException:
        return []
    return sorted(versions, key=lambda v: int(v.version), reverse=True)
