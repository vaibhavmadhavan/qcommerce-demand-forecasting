"""Tune LightGBM on the tuning folds (decision D9) and choose settings per quantile level.

    uv run python -m qcommerce.baselines.tune_lightgbm time    # one timed fit
    uv run python -m qcommerce.baselines.tune_lightgbm search  # 20 configs x 3 folds x 7 levels
    uv run python -m qcommerce.baselines.tune_lightgbm select  # choose; weather check; config

`search` saves every model's predictions under artifacts/tuning/lightgbm/ and skips those
already saved, so it resumes after an interruption. `select` picks, for each quantile
level, the config with the lowest pinball loss at that level, averaged over the two D6
views and the three tuning weeks (agreed 2026-12-24). For the 0.25, 0.5 and 0.75 models
this is the same as choosing by newsvendor cost: cost = (cu + co) x pinball loss at the
critical ratio. It then refits the chosen configs without the weather features (D12) and
keeps weather only if it lowers the loss. The choice goes to configs/lightgbm.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from qcommerce.baselines.lightgbm import (
    CONFIG_PATH,
    MAX_ROUNDS,
    N_THREADS,
    FoldData,
    fit_predict,
    sample_configs,
)
from qcommerce.data.features import FEATURES, WEATHER, example_keys, prediction_examples
from qcommerce.data.load import DATE_COL, SERIES_KEYS
from qcommerce.data.panel import Panel
from qcommerce.data.splits import Fold, fold_set
from qcommerce.decision.metrics import pinball_loss
from qcommerce.decision.newsvendor import QUANTILES
from qcommerce.latent_demand.reference import load_scoring_demand
from qcommerce.run import load_panel
from qcommerce.settings import ARTIFACTS_DIR, SEED
from qcommerce.tracking import tracked_run

TUNING_DIR = ARTIFACTS_DIR / "tuning" / "lightgbm"
N_CONFIGS = 20  # D9
NO_WEATHER = [f for f in FEATURES if f not in WEATHER]


def prediction_path(config_id: str, fold: Fold, level: float, variant: str = "all") -> Path:
    return TUNING_DIR / variant / config_id / fold.label / f"q{level}.parquet"


def _log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def _run_models(
    panel: Panel,
    folds: list[Fold],
    plan: list[tuple[dict, float]],
    features: list[str],
    variant: str,
) -> None:
    """Fit and save every (config, level) of the plan on every fold, skipping saved ones."""
    # Configs with the same target transform share LightGBM Datasets, so run them together.
    plan = sorted(plan, key=lambda p: (p[0]["target_transform"], p[0]["config_id"], p[1]))
    for fold in folds:
        todo = [
            (c, q)
            for c, q in plan
            if not prediction_path(c["config_id"], fold, q, variant).exists()
        ]
        _log(f"fold {fold.label}: {len(plan) - len(todo)} of {len(plan)} models already saved")
        if not todo:
            continue
        data = FoldData(panel, fold, features=features)
        _log(f"fold {fold.label}: {len(data.X):,} training rows")
        by_config: dict[str, list[tuple[dict, float]]] = {}
        for config, level in todo:
            by_config.setdefault(config["config_id"], []).append((config, level))
        for config_id, items in by_config.items():
            config = items[0][0]
            params = {k: v for k, v in config.items()} | {
                "variant": variant,
                "max_rounds": MAX_ROUNDS,
                "num_threads": N_THREADS,
            }
            with tracked_run(
                "lightgbm-tuning",
                f"{variant}-{config_id}-{fold.label}",
                params,
                fold=fold,
                seed=SEED,
            ):
                for _, level in items:
                    start = time.perf_counter()
                    prediction, info = fit_predict(data, config, level)
                    seconds = time.perf_counter() - start
                    path = prediction_path(config_id, fold, level, variant)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    partial = path.with_suffix(".partial")  # renamed when complete
                    pd.DataFrame({"prediction": prediction.astype(np.float32)}).to_parquet(partial)
                    partial.replace(path)
                    mlflow.log_metrics(
                        {
                            f"q{level}_rounds": info["rounds"],
                            f"q{level}_holdout_loss": info["holdout_loss"],
                            f"q{level}_seconds": seconds,
                        }
                    )
                    _log(
                        f"{variant} {config_id} {fold.label} q{level}: {info['rounds']} rounds, "
                        f"{seconds:.0f}s"
                    )


def search(n_configs: int = N_CONFIGS) -> None:
    panel = load_panel()
    folds = fold_set(panel.dates, "tuning")
    plan = [(config, level) for config in sample_configs(n_configs) for level in QUANTILES]
    _run_models(panel, folds, plan, FEATURES, variant="all")


def _scoring_targets(panel: Panel, folds: list[Fold]) -> dict[str, dict[str, np.ndarray]]:
    """For each fold, the demand of each view aligned with the prediction rows."""
    demand = load_scoring_demand(folds)
    out = {}
    for fold in folds:
        keys = example_keys(panel, prediction_examples(panel, fold.fit_end))
        week = demand[demand["fold"] == fold.label]
        aligned = keys.merge(week, on=[*SERIES_KEYS, DATE_COL], how="left", validate="one_to_one")
        if aligned["sales"].isna().any():
            raise ValueError(f"fold {fold.label}: prediction rows without scoring demand")
        out[fold.label] = {
            "in_stock_mask": aligned["in_stock"].to_numpy(),
            "in_stock_demand": aligned["sales"].to_numpy(),
            "all_days_mask": ~aligned["long_outage"].to_numpy(),
            "all_days_demand": aligned["demand_all_days"].to_numpy(),
        }
    return out


def score_predictions(
    configs: list[dict],
    folds: list[Fold],
    targets: dict,
    variant: str = "all",
    levels: tuple[float, ...] = QUANTILES,
) -> pd.DataFrame:
    """Pinball loss per config, level, fold and view for saved predictions."""
    rows = []
    for config in configs:
        for level in levels:
            for fold in folds:
                path = prediction_path(config["config_id"], fold, level, variant)
                if not path.exists():
                    raise FileNotFoundError(f"missing {path}; run `search` to finish tuning")
                prediction = pd.read_parquet(path)["prediction"].to_numpy(dtype=float)
                t = targets[fold.label]
                for view in ("in_stock", "all_days"):
                    mask = t[f"{view}_mask"]
                    loss = pinball_loss(prediction[mask], t[f"{view}_demand"][mask], level)
                    rows.append(
                        {
                            "config_id": config["config_id"],
                            "level": level,
                            "fold": fold.label,
                            "view": view,
                            "pinball_loss": float(loss.mean()),
                        }
                    )
    return pd.DataFrame(rows)


def select(n_configs: int = N_CONFIGS) -> dict:
    """Choose a config per level, run the weather check, write configs/lightgbm.json."""
    panel = load_panel()
    folds = fold_set(panel.dates, "tuning")
    configs = sample_configs(n_configs)
    targets = _scoring_targets(panel, folds)

    scores = score_predictions(configs, folds, targets)
    scores.to_parquet(TUNING_DIR / "scores.parquet", index=False)
    # Mean over the two views and three folds, per config and level.
    summary = scores.groupby(["level", "config_id"])["pinball_loss"].mean().unstack("config_id")
    chosen_ids = summary.idxmin(axis=1)
    by_id = {c["config_id"]: c for c in configs}
    chosen = {level: by_id[chosen_ids[level]] for level in QUANTILES}
    _log("chosen per level: " + ", ".join(f"q{q}={chosen_ids[q]}" for q in QUANTILES))

    # Weather check (D12): the chosen configs again, without the weather features.
    plan = [(chosen[level], level) for level in QUANTILES]
    _run_models(panel, folds, plan, NO_WEATHER, variant="no_weather")
    # Each chosen config was rerun only at its own level, so score just that level.
    with_weather = without_weather = 0.0
    for level in QUANTILES:
        without = score_predictions(
            [chosen[level]], folds, targets, variant="no_weather", levels=(level,)
        )
        with_weather += summary.loc[level, chosen_ids[level]] / len(QUANTILES)
        without_weather += without["pinball_loss"].mean() / len(QUANTILES)
    with_weather = float(with_weather)
    keep_weather = with_weather < without_weather
    _log(f"weather check: loss {with_weather:.6f} with, {without_weather:.6f} without")

    ranked = summary.rank(axis=1)
    result = {
        "chosen_on": f"tuning folds {[f.label for f in folds]}, {date.today().isoformat()}",
        "selection": (
            "per quantile level, lowest pinball loss at that level, averaged over the "
            "in-stock and all-days views and the three tuning weeks"
        ),
        "features": FEATURES if keep_weather else NO_WEATHER,
        "weather_check": {
            "mean_pinball_with_weather": round(with_weather, 6),
            "mean_pinball_without_weather": round(without_weather, 6),
            "kept": bool(keep_weather),
        },
        "quantiles": {str(level): chosen[level] for level in QUANTILES},
        "scores": {
            str(level): {
                "best": round(float(summary.loc[level].min()), 6),
                "runner_up": round(float(summary.loc[level].nsmallest(2).iloc[-1]), 6),
                "median_config": round(float(summary.loc[level].median()), 6),
                "rank_of_each_config": {k: int(v) for k, v in ranked.loc[level].items()},
            }
            for level in QUANTILES
        },
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(result, indent=2) + "\n")
    _log(f"wrote {CONFIG_PATH}")
    return result


def time_one_fit() -> None:
    """Time one model on the largest tuning fold, to size the search."""
    panel = load_panel()
    fold = fold_set(panel.dates, "tuning")[-1]
    start = time.perf_counter()
    data = FoldData(panel, fold)
    _log(f"features: {len(data.X):,} rows in {time.perf_counter() - start:.0f}s")
    config = sample_configs()[0]
    start = time.perf_counter()
    data.datasets(config["target_transform"])
    _, info = fit_predict(data, config, 0.5)
    _log(f"one model ({config}): {info['rounds']} rounds in {time.perf_counter() - start:.0f}s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["time", "search", "select"])
    args = parser.parse_args(argv)
    {"time": time_one_fit, "search": search, "select": select}[args.step]()


if __name__ == "__main__":
    main()
