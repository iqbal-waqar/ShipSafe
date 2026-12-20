"""Copy every model file to shared storage, so any server can load the models.

With a database registry the model *files* stay in ``mlruns/`` on the machine that trained them,
and the database only remembers their path. This copies the files to ``--to`` and then points the
database at the new place. The local files are not deleted.

    python scripts/move_model_files.py --to wasbs://models@ACCOUNT.blob.core.windows.net/shipsafe

For Azure set AZURE_STORAGE_CONNECTION_STRING in .env first. ``--dry-run`` only shows the plan.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import unquote, urlparse

import sqlalchemy as sa
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository

from shipsafe.config import settings

# Every place MLflow's database stores the path of a file.
PATH_COLUMNS = [
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "storage_location"),
    ("model_versions", "source"),
]


def local_path(uri: str) -> Path:
    return Path(unquote(urlparse(uri).path) if uri.startswith("file:") else uri)


def move(to: str, dry_run: bool = False) -> int:
    """Returns the number of files copied. Safe to run again: copied files are overwritten."""
    url = settings.mlflow.tracking_uri
    if url.startswith("http"):
        raise SystemExit("set MLFLOW_TRACKING_URI to the database itself, not an MLflow server")
    to = to.rstrip("/")
    engine = sa.create_engine(url)
    with engine.connect() as conn:
        old = conn.execute(
            sa.text("SELECT artifact_location FROM experiments WHERE name = :n"),
            {"n": settings.mlflow.experiment},
        ).scalar_one()
    if "://" in old and not old.startswith("file:"):
        raise SystemExit(f"nothing to do: model files are already at {old}")
    source = local_path(old)
    files = [p for p in source.rglob("*") if p.is_file()]
    if not files:
        raise SystemExit(
            f"no model files under {source}; run this on the machine that trained them"
        )
    target = f"{to}/{source.name}"
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"{len(files)} files ({size:.1f} MB)\n  from {source}\n  to   {target}")
    if dry_run:
        return 0

    repo = get_artifact_repository(target)
    repo.log_artifacts(str(source))
    for folder in {
        p.parent.relative_to(source) for p in files
    }:  # check before touching the database
        remote = {Path(f.path).name for f in repo.list_artifacts(folder.as_posix().lstrip("."))}
        missing = {p.name for p in (source / folder).iterdir() if p.is_file()} - remote
        if missing:
            raise SystemExit(
                f"upload incomplete in {folder}: {sorted(missing)}; database unchanged"
            )

    with engine.begin() as conn:  # all or nothing
        for table, column in PATH_COLUMNS:
            for prefix in {old, str(source), source.as_uri()}:
                conn.execute(
                    sa.text(
                        f"UPDATE {table} SET {column} = :new || substr({column}, :skip) "
                        f"WHERE {column} = :old OR substr({column}, 1, :n) = :slash"
                    ),
                    {
                        "new": target,
                        "old": prefix,
                        "slash": prefix + "/",
                        "n": len(prefix) + 1,
                        "skip": len(prefix) + 1,
                    },
                )
    print("database updated; every server that uses it now loads models from there")
    return len(files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--to", required=True, help="wasbs://container@account... or a shared folder")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    move(args.to, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
