import warnings

import mlflow
import pandas as pd
import pytest

from qcommerce import tracking
from qcommerce.data.load import DATASET_REVISION
from qcommerce.data.splits import Fold

FOLD = Fold(pd.Timestamp("2024-05-14"), pd.Timestamp("2024-05-15"), pd.Timestamp("2024-05-21"))


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A throwaway local store, so tests never touch the project's mlruns/."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(tracking, "STORE_DIR", tmp_path / "mlruns")
    return tmp_path / "mlruns"


def test_tracked_run_records_commit_dataset_fold_seed_and_settings(store, monkeypatch):
    monkeypatch.setattr(tracking, "git_state", lambda: ("abc123", False))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a clean tree must not warn
        with tracking.tracked_run(
            "test", "seasonal_naive", params={"model": "seasonal_naive"}, fold=FOLD, seed=7
        ) as run:
            mlflow.log_metric("cost", 1.5)

    stored = mlflow.get_run(run.info.run_id)
    assert stored.data.tags["git_commit"] == "abc123"
    assert stored.data.tags["git_dirty"] == "false"
    assert stored.data.tags["dataset_revision"] == DATASET_REVISION
    assert stored.data.params == {
        "model": "seasonal_naive",
        "fold": "2024-05-14",
        "fit_end": "2024-05-14",
        "val_start": "2024-05-15",
        "val_end": "2024-05-21",
        "seed": "7",
    }
    assert stored.data.metrics == {"cost": 1.5}
    assert (store / "mlflow.db").exists()


def test_tracked_run_warns_on_uncommitted_changes(store, monkeypatch):
    monkeypatch.setattr(tracking, "git_state", lambda: ("abc123", True))
    with pytest.warns(UserWarning, match="uncommitted"):
        with tracking.tracked_run("test", "dirty") as run:
            pass
    assert mlflow.get_run(run.info.run_id).data.tags["git_dirty"] == "true"


def test_git_state_outside_a_checkout(tmp_path):
    assert tracking.git_state(tmp_path) == ("unknown", False)
