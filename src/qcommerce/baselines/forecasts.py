"""The forecast table every model writes (docs/pipeline.md, section 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.data.load import DATE_COL, SERIES_KEYS
from qcommerce.data.splits import Fold
from qcommerce.decision.newsvendor import QUANTILE_COLS, sort_quantiles

HORIZONS = tuple(range(1, 8))  # D2
FORECAST_COLUMNS = [*SERIES_KEYS, DATE_COL, "horizon", "model", "fold", "treatment", *QUANTILE_COLS]


def forecast_table(
    series: pd.DataFrame,
    fold: Fold,
    quantiles: np.ndarray,
    model: str,
    treatment: str = "raw",
) -> pd.DataFrame:
    """Forecast table from quantiles of shape (n_horizons, n_series, n_levels).

    Quantiles are clipped at zero and sorted so they never cross (D3).
    """
    n_h, n_s, n_q = quantiles.shape
    if n_h != len(HORIZONS) or n_s != len(series) or n_q != len(QUANTILE_COLS):
        raise ValueError(f"quantiles have shape {quantiles.shape}")
    flat = sort_quantiles(np.maximum(quantiles.reshape(n_h * n_s, n_q), 0.0))
    horizon = np.repeat(np.array(HORIZONS), n_s)
    out = pd.concat([series[SERIES_KEYS]] * n_h, ignore_index=True)
    out[DATE_COL] = fold.fit_end + pd.to_timedelta(horizon, unit="D")
    out["horizon"] = horizon
    out["model"] = model
    out["fold"] = fold.label
    out["treatment"] = treatment
    out[QUANTILE_COLS] = flat
    return out[FORECAST_COLUMNS]
