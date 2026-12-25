"""Seasonal-naive baseline with residual quantiles (decision D12).

The forecast for a day is the series' sales on the same weekday one week earlier. For
horizons 1-7 from `fit_end` that day is always on or before `fit_end`. Quantiles add the
series' own quantiles of weekly changes (y_t - y_{t-7}) over the fit window, so a series
whose sales swing a lot gets a wide band.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.baselines.forecasts import HORIZONS, forecast_table
from qcommerce.data.panel import Panel
from qcommerce.data.splits import Fold
from qcommerce.decision.newsvendor import QUANTILES

NAME = "seasonal_naive"
SEASON = 7


def seasonal_naive(panel: Panel, fold: Fold, target: str = "sale_amount") -> pd.DataFrame:
    """Forecast table for one fold, using only days up to `fit_end`."""
    end = panel.day(fold.fit_end)
    y = panel.values[target][:, : end + 1]
    if y.shape[1] < 2 * SEASON:
        raise ValueError("need at least two weeks of history")
    changes = y[:, SEASON:] - y[:, :-SEASON]
    spread = np.quantile(changes, QUANTILES, axis=1).T  # (n_series, n_levels)
    # Day fit_end + h is one week after column end + h - 7.
    points = np.stack([y[:, end + h - SEASON] for h in HORIZONS])  # (n_horizons, n_series)
    quantiles = points[:, :, None] + spread[None, :, :]
    return forecast_table(panel.series, fold, quantiles, model=NAME)
