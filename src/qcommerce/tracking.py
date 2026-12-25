"""Experiment tracking with MLflow (decision D13).

Every run records the git commit, the dataset revision, the seed, the fold and the
settings, so each result can be traced to the code and data that produced it. Runs
are stored locally under mlruns/ (gitignored). Browse them with:

    uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Set MLFLOW_TRACKING_URI to use another store, such as a tracking server.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # keep command output clean

import mlflow  # noqa: E402

from qcommerce.data.load import DATASET_REVISION  # noqa: E402
from qcommerce.data.splits import Fold  # noqa: E402
from qcommerce.settings import PROJECT_ROOT  # noqa: E402

STORE_DIR = PROJECT_ROOT / "mlruns"
UNKNOWN = "unknown"


def tracking_uri() -> str:
    """MLFLOW_TRACKING_URI if set, otherwise the project's local store."""
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{STORE_DIR / 'mlflow.db'}"


def git_state(root=PROJECT_ROOT) -> tuple[str, bool]:
    """(commit hash, whether the working tree has uncommitted changes).

    Returns ("unknown", False) outside a git checkout, e.g. in the Docker image.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN, False
    return commit, bool(status.strip())


def _experiment_id(name: str) -> str:
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    artifacts = None
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        artifacts = (STORE_DIR / "artifacts" / name).as_uri()
    return mlflow.create_experiment(name, artifact_location=artifacts)


@contextmanager
def tracked_run(
    experiment: str,
    run_name: str,
    params: Mapping[str, object] | None = None,
    fold: Fold | None = None,
    seed: int | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """An MLflow run with the D13 record: commit, dataset revision, fold, seed, settings.

    Warns if the working tree has uncommitted changes, since the recorded commit would
    then not match the code that ran.
    """
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        STORE_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri())
    commit, dirty = git_state()
    if dirty:
        warnings.warn(
            "uncommitted changes: the run records the last commit, not the code that ran",
            stacklevel=3,
        )
    record: dict[str, object] = dict(params or {})
    if fold is not None:
        record |= {
            "fold": fold.label,
            "fit_end": fold.fit_end.date(),
            "val_start": fold.val_start.date(),
            "val_end": fold.val_end.date(),
        }
    if seed is not None:
        record["seed"] = seed
    with mlflow.start_run(experiment_id=_experiment_id(experiment), run_name=run_name) as run:
        mlflow.set_tags(
            {
                "git_commit": commit,
                "git_dirty": str(dirty).lower(),
                "dataset_revision": DATASET_REVISION,
            }
        )
        if record:
            mlflow.log_params({k: str(v) for k, v in record.items()})
        yield run
