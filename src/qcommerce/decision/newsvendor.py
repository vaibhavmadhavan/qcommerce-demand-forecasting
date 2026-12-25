"""Newsvendor orders from quantile forecasts (decisions D3 and D4).

With a one-day shelf life, a wasted unit costs `co` and a lost sale costs `cu`. The order
that minimises expected cost is the forecast quantile at the critical ratio
cu / (cu + co). Costs are relative (co = 1), so the three scenarios of D4 need only the
0.75, 0.5 and 0.25 quantiles, which every model outputs (D3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
QUANTILE_COLS = [f"q{q}" for q in QUANTILES]
WASTE_COST = 1.0
HEADLINE_COST_RATIO = 3.0
COST_RATIOS = (3.0, 1.0, 1 / 3)  # lost-sale cost : waste cost; 3 is the headline (D4)


def cost_ratio_label(cost_ratio: float) -> str:
    """'3:1', '1:1' or '1:3'."""
    if cost_ratio >= 1:
        return f"{cost_ratio:g}:1"
    return f"1:{1 / cost_ratio:g}"


def critical_ratio(cost_ratio: float, waste_cost: float = WASTE_COST) -> float:
    """cu / (cu + co), with cu = cost_ratio x co."""
    lost_cost = cost_ratio * waste_cost
    return lost_cost / (lost_cost + waste_cost)


def quantile_column(level: float) -> str:
    """The forecast column for a quantile level; the level must be one of QUANTILES."""
    for q, col in zip(QUANTILES, QUANTILE_COLS, strict=True):
        if np.isclose(q, level):
            return col
    raise ValueError(f"no forecast quantile at {level}; models output {QUANTILES}")


def sort_quantiles(values: np.ndarray) -> np.ndarray:
    """Sort each row's quantiles so a lower level is never above a higher one (D3)."""
    return np.sort(np.asarray(values, dtype=float), axis=1)


def order_quantity(forecasts: pd.DataFrame, cost_ratio: float) -> np.ndarray:
    """The newsvendor order for each row: the quantile at the critical ratio, at least 0."""
    column = quantile_column(critical_ratio(cost_ratio))
    return np.maximum(forecasts[column].to_numpy(dtype=float), 0.0)
