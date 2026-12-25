"""Run a model over a fold set and write its forecast tables.

    uv run python -m qcommerce.run seasonal_naive --folds final
    uv run python -m qcommerce.run lightgbm --folds final

Forecasts go to artifacts/forecasts/<model>/<fold>.parquet, with one MLflow run per fold
(experiment "forecasts"). Only the training split is read: the test week is scored once,
at the final comparison (Milestone 3).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import mlflow
import pandas as pd

from qcommerce.data.load import load_split
from qcommerce.data.panel import Panel
from qcommerce.data.splits import FOLD_SETS, Fold, fold_set
from qcommerce.settings import ARTIFACTS_DIR, SEED
from qcommerce.tracking import tracked_run

FORECAST_DIR = ARTIFACTS_DIR / "forecasts"
DAILY_COLUMNS = [
    "sale_amount",
    "stock_hour6_22_cnt",
    "discount",
    "activity_flag",
    "holiday_flag",
    "precpt",
]
STATIC_COLUMNS = [
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]

# A model takes the panel and a fold and returns (forecast table, settings to record).
ModelFn = Callable[[Panel, Fold], tuple[pd.DataFrame, dict]]


def _seasonal_naive(panel: Panel, fold: Fold) -> tuple[pd.DataFrame, dict]:
    from qcommerce.baselines.seasonal_naive import SEASON, seasonal_naive

    return seasonal_naive(panel, fold), {"season": SEASON}


def _lightgbm(panel: Panel, fold: Fold) -> tuple[pd.DataFrame, dict]:
    from qcommerce.baselines.lightgbm import forecast_with_chosen_settings

    return forecast_with_chosen_settings(panel, fold)


MODELS: dict[str, ModelFn] = {"seasonal_naive": _seasonal_naive, "lightgbm": _lightgbm}


def load_panel() -> Panel:
    """The training split as a panel of the daily columns models may use."""
    df = load_split("train", columns=[*DAILY_COLUMNS, *STATIC_COLUMNS])
    return Panel.from_frame(df, DAILY_COLUMNS, static=STATIC_COLUMNS)


def forecast_path(model: str, fold: Fold) -> Path:
    return FORECAST_DIR / model / f"{fold.label}.parquet"


def run(model: str, folds_name: str, panel: Panel | None = None) -> list[Path]:
    """Forecast every fold of the set with one model; returns the files written."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    panel = panel if panel is not None else load_panel()
    written = []
    for fold in fold_set(panel.dates, folds_name):
        with tracked_run(
            "forecasts",
            f"{model}-{fold.label}",
            params={"model": model, "treatment": "raw", "fold_set": folds_name},
            fold=fold,
            seed=SEED,
        ):
            start = time.perf_counter()
            table, settings = MODELS[model](panel, fold)
            seconds = time.perf_counter() - start
            path = forecast_path(model, fold)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
            # Tables a model returns (e.g. feature importance) are saved beside its forecasts.
            for name, extra in [(k, v) for k, v in settings.items() if isinstance(v, pd.DataFrame)]:
                extra_path = path.with_name(f"{fold.label}_{name}.parquet")
                extra.to_parquet(extra_path, index=False)
                mlflow.log_artifact(str(extra_path))
                del settings[name]
            if settings:
                mlflow.log_params({k: str(v) for k, v in settings.items()})
            mlflow.log_metrics({"seconds": seconds, "rows": len(table)})
            mlflow.set_tag("forecast_path", str(path.relative_to(ARTIFACTS_DIR.parent)))
        print(f"{model} {fold.label}: {len(table):,} rows in {seconds:.1f}s -> {path.name}")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--folds", choices=sorted(FOLD_SETS), default="final")
    args = parser.parse_args(argv)
    run(args.model, args.folds)


if __name__ == "__main__":
    main()
