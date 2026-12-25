"""Features for global forecasting models (decision D12).

One example is a series, a forecast origin o and a horizon h; the target day is o + h.
Everything learned from history uses only days on or before the origin, so the same
features are available for every horizon at forecast time. Columns known in advance for
the target day (calendar, planned discount and promotion) come from the target day itself.

Training examples use every origin in the fit window with 28 days of history and a target
on or before `fit_end`; prediction uses the single origin `fit_end`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcommerce.data.calendar import calendar_features
from qcommerce.data.load import SELLING_HOURS, SERIES_KEYS
from qcommerce.data.panel import Panel

HORIZONS = tuple(range(1, 8))
HISTORY_DAYS = 28  # the longest window a feature looks back over
N_SELLING_HOURS = len(SELLING_HOURS)

CATEGORICAL = [
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]
CALENDAR = ["day_of_week", "is_day_off", "is_public_holiday", "is_makeup_workday", "horizon"]
PROMOTION = ["discount", "discount_missing", "activity_flag"]
HISTORY = ["lag_7", "lag_14", "mean_7d", "mean_28d"]
STOCKOUT = ["stockout_rate_7d", "product_stockout_rate_7d"]
WEATHER = ["precip_origin", "precip_mean_7d"]
FEATURES = [*CALENDAR, *PROMOTION, *HISTORY, *STOCKOUT, *WEATHER, *CATEGORICAL]


@dataclass(frozen=True)
class Examples:
    """Row indices of examples: series s, origin day o and horizon h (target day o + h)."""

    s: np.ndarray
    o: np.ndarray
    h: np.ndarray

    @property
    def t(self) -> np.ndarray:
        return self.o + self.h

    def __len__(self) -> int:
        return len(self.s)


def _examples(panel: Panel, origins: np.ndarray, last_target: int) -> Examples:
    s, o, h = [], [], []
    for origin in origins:
        for horizon in HORIZONS:
            if origin + horizon > last_target:
                continue
            s.append(np.arange(panel.n_series, dtype=np.int32))
            o.append(np.full(panel.n_series, origin, dtype=np.int32))
            h.append(np.full(panel.n_series, horizon, dtype=np.int32))
    if not s:
        raise ValueError("no examples: the fit window is too short")
    return Examples(np.concatenate(s), np.concatenate(o), np.concatenate(h))


def training_examples(panel: Panel, fit_end: pd.Timestamp) -> Examples:
    """Every origin with 28 days of history whose target falls on or before `fit_end`."""
    end = panel.day(fit_end)
    return _examples(panel, np.arange(HISTORY_DAYS - 1, end), last_target=end)


def prediction_examples(panel: Panel, fit_end: pd.Timestamp) -> Examples:
    """The origin `fit_end`, horizons 1-7. The panel must hold the target days' known columns."""
    end = panel.day(fit_end)
    if end + max(HORIZONS) >= len(panel.dates):
        raise ValueError("the panel must include the 7 days after fit_end (calendar, discount)")
    if end < HISTORY_DAYS - 1:
        raise ValueError("fit_end leaves less than 28 days of history")
    return _examples(panel, np.array([end]), last_target=end + max(HORIZONS))


def _window_mean(matrix: np.ndarray, rows: np.ndarray, end: np.ndarray, days: int) -> np.ndarray:
    """Mean of matrix[rows, end - days + 1 .. end], row by row, via cumulative sums."""
    cum = np.concatenate([np.zeros((len(matrix), 1)), np.cumsum(matrix, axis=1)], axis=1)
    return (cum[rows, end + 1] - cum[rows, end + 1 - days]) / days


def build_features(panel: Panel, ex: Examples) -> pd.DataFrame:
    """The D12 feature matrix for the examples, one row each, in the order of FEATURES."""
    v = panel.values
    s, o, t = ex.s, ex.o, ex.t
    sales = v["sale_amount"]
    stockout = v["stock_hour6_22_cnt"] / N_SELLING_HOURS

    # Product stockout rate: the mean over the product's stores, day by day.
    product_codes, product_of = np.unique(panel.series["product_id"], return_inverse=True)
    by_product = np.zeros((len(product_codes), stockout.shape[1]))
    np.add.at(by_product, product_of, stockout)
    by_product /= np.bincount(product_of)[:, None]

    discount = v["discount"][s, t]
    missing = discount == 0.0  # a missing price ratio, not a free product (data.md)
    calendar = calendar_features(panel.dates)  # one row per day, indexed by t below

    out = {
        "day_of_week": calendar["day_of_week"].to_numpy()[t],
        "is_day_off": calendar["is_day_off"].to_numpy()[t],
        "is_public_holiday": calendar["is_public_holiday"].to_numpy()[t],
        "is_makeup_workday": calendar["is_makeup_workday"].to_numpy()[t],
        "horizon": ex.h,
        "discount": np.where(missing, 1.0, np.minimum(discount, 1.0)),
        "discount_missing": missing,
        "activity_flag": v["activity_flag"][s, t],
        "lag_7": sales[s, t - 7],
        "lag_14": sales[s, t - 14],
        "mean_7d": _window_mean(sales, s, o, 7),
        "mean_28d": _window_mean(sales, s, o, 28),
        "stockout_rate_7d": _window_mean(stockout, s, o, 7),
        "product_stockout_rate_7d": _window_mean(by_product, product_of[s], o, 7),
        "precip_origin": v["precpt"][s, o],
        "precip_mean_7d": _window_mean(v["precpt"], s, o, 7),
    }
    frame = pd.DataFrame({k: np.asarray(x, dtype=np.float32) for k, x in out.items()})
    for col in CATEGORICAL:
        frame[col] = panel.series[col].to_numpy()[s].astype(np.int32)
    return frame[FEATURES]


def target_values(panel: Panel, ex: Examples, column: str = "sale_amount") -> np.ndarray:
    """The target for each example: `column` on the target day. Milestone 2 swaps the column."""
    return panel.values[column][ex.s, ex.t]


def example_keys(panel: Panel, ex: Examples) -> pd.DataFrame:
    """Series keys, target date and horizon for each example."""
    keys = panel.series[SERIES_KEYS].iloc[ex.s].reset_index(drop=True)
    keys["dt"] = panel.dates[ex.t]
    keys["horizon"] = ex.h
    return keys
