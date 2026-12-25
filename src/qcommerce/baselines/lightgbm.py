"""LightGBM baseline: one global model per quantile level (decision D12).

Each model is trained with the quantile (pinball) loss at its level, on every series at
once, with the D12 features (`qcommerce.data.features`).

Training on one fold:
1. Build examples for every origin in the fit window (targets on or before `fit_end`).
2. Early stopping: hold out the examples whose target falls in the last 7 days of the fit
   window, and find the number of rounds that does best on them.
3. Refit on all examples with that number of rounds, so the most recent week is learned.
4. Predict the 7 days after `fit_end`.

Settings are chosen per quantile level on the tuning folds (`tune_lightgbm`) and stored in
configs/lightgbm.json, which `forecast_with_chosen_settings` reads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from qcommerce.baselines.forecasts import forecast_table
from qcommerce.data.features import (
    CATEGORICAL,
    FEATURES,
    WEATHER,
    Examples,
    build_features,
    prediction_examples,
    target_values,
    training_examples,
)
from qcommerce.data.panel import Panel
from qcommerce.data.splits import Fold
from qcommerce.decision.newsvendor import QUANTILES
from qcommerce.settings import CONFIG_DIR, SEED

NAME = "lightgbm"
CONFIG_PATH = CONFIG_DIR / "lightgbm.json"
MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 50
HOLDOUT_DAYS = 7
N_THREADS = 10  # all cores (agreed 2026-12-24)
FIXED_PARAMS = {
    "objective": "quantile",
    "max_bin": 255,
    "bagging_freq": 1,
    "feature_pre_filter": False,  # lets one Dataset serve every min_data_in_leaf
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": N_THREADS,
    "seed": SEED,
    "verbose": -1,
}


def sample_configs(n: int = 20, seed: int = SEED) -> list[dict]:
    """Random search configurations (D9: at most 20 per model family), fixed by the seed."""
    rng = np.random.default_rng(seed)
    configs = []
    for i in range(n):
        configs.append(
            {
                "config_id": f"c{i:02d}",
                "learning_rate": round(float(np.exp(rng.uniform(np.log(0.03), np.log(0.15)))), 4),
                "num_leaves": int(rng.choice([31, 63, 127, 255])),
                "min_data_in_leaf": int(rng.choice([50, 200, 1000, 5000])),
                "feature_fraction": round(float(rng.uniform(0.6, 1.0)), 3),
                "bagging_fraction": round(float(rng.uniform(0.5, 1.0)), 3),
                "lambda_l2": round(float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))), 4),
                # Quantiles survive a monotone transform: the q-quantile of log1p(y) is
                # log1p of the q-quantile of y, so a log1p model's output maps straight back.
                "target_transform": str(rng.choice(["raw", "log1p"])),
            }
        )
    return configs


def _forward(y: np.ndarray, transform: str) -> np.ndarray:
    return np.log1p(y) if transform == "log1p" else y


def _inverse(y: np.ndarray, transform: str) -> np.ndarray:
    return np.expm1(y) if transform == "log1p" else y


def booster_params(config: dict, level: float) -> dict:
    tree = {k: v for k, v in config.items() if k not in ("config_id", "target_transform")}
    return {**FIXED_PARAMS, **tree, "alpha": level}


@dataclass
class FoldData:
    """Training and prediction examples for one fold, with LightGBM Datasets built once
    per feature set and target transform and reused across quantile levels and configs."""

    panel: Panel
    fold: Fold
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    target: str = "sale_amount"

    def __post_init__(self) -> None:
        self.train_ex: Examples = training_examples(self.panel, self.fold.fit_end)
        self.X = build_features(self.panel, self.train_ex)[self.features]
        self.y = target_values(self.panel, self.train_ex, self.target)
        end = self.panel.day(self.fold.fit_end)
        self.holdout = self.train_ex.t > end - HOLDOUT_DAYS
        self.pred_ex: Examples = prediction_examples(self.panel, self.fold.fit_end)
        self.X_pred = build_features(self.panel, self.pred_ex)[self.features]
        self._datasets: dict[str, tuple[lgb.Dataset, lgb.Dataset, lgb.Dataset]] = {}

    def datasets(self, transform: str) -> tuple[lgb.Dataset, lgb.Dataset, lgb.Dataset]:
        """(early-stopping train, holdout, full) Datasets for a target transform."""
        if transform not in self._datasets:
            label = _forward(self.y, transform)
            cats = [c for c in CATEGORICAL if c in self.features]
            common = {
                "categorical_feature": cats,
                "free_raw_data": False,
                "params": {
                    "max_bin": FIXED_PARAMS["max_bin"],
                    "feature_pre_filter": False,
                    "verbose": -1,
                },
            }
            keep = ~self.holdout
            train = lgb.Dataset(self.X[keep], label=label[keep], **common)
            valid = lgb.Dataset(
                self.X[self.holdout], label=label[self.holdout], reference=train, **common
            )
            full = lgb.Dataset(self.X, label=label, **common)
            self._datasets = {transform: (train, valid, full)}  # keep one transform in memory
        return self._datasets[transform]


def fit_predict(data: FoldData, config: dict, level: float) -> tuple[np.ndarray, dict]:
    """Train one quantile model on a fold and predict its forecast week.

    Returns (predictions aligned with data.pred_ex, info with rounds and losses).
    """
    transform = config["target_transform"]
    train, valid, full = data.datasets(transform)
    params = booster_params(config, level)
    probe = lgb.train(
        params,
        train,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[valid],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    rounds = max(int(probe.best_iteration), 1)
    model = lgb.train(params, full, num_boost_round=rounds)
    prediction = _inverse(model.predict(data.X_pred, num_threads=N_THREADS), transform)
    info = {
        "rounds": rounds,
        "holdout_loss": float(probe.best_score["valid_0"]["quantile"]),
        "gain": dict(zip(model.feature_name(), model.feature_importance("gain"), strict=True)),
    }
    return np.maximum(prediction, 0.0), info


def load_chosen_settings() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"{CONFIG_PATH} not found; run the tuning first: "
            "`uv run python -m qcommerce.baselines.tune_lightgbm search`, then `select`"
        )
    return json.loads(CONFIG_PATH.read_text())


def forecast_with_chosen_settings(panel: Panel, fold: Fold) -> tuple[pd.DataFrame, dict]:
    """Forecast table for one fold with the settings chosen on the tuning folds."""
    chosen = load_chosen_settings()
    data = FoldData(panel, fold, features=chosen["features"])
    predictions, record, gains = [], {"config_file": CONFIG_PATH.name}, {}
    for level in QUANTILES:
        config = chosen["quantiles"][str(level)]
        prediction, info = fit_predict(data, config, level)
        predictions.append(prediction)
        record[f"q{level}_config"] = config["config_id"]
        record[f"q{level}_rounds"] = info["rounds"]
        gains[f"q{level}"] = info["gain"]
    # (n_levels, n_rows) -> (n_horizons, n_series, n_levels), rows ordered horizon-major.
    stacked = np.stack(predictions, axis=-1).reshape(-1, panel.n_series, len(QUANTILES))
    record["weather_features"] = all(f in chosen["features"] for f in WEATHER)
    # Share of each level's total split gain, per feature: which features the models use.
    importance = pd.DataFrame(gains)
    record["importance"] = (importance / importance.sum()).rename_axis("feature").reset_index()
    return forecast_table(panel.series, fold, stacked, model=NAME), record
