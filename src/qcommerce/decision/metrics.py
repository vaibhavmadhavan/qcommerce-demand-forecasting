"""Cost and accuracy metrics for scored forecasts (decision D5).

For each store-SKU-day with order q and demand d:

- waste = max(q - d, 0)
- lost = max(d - q, 0)
- cost = co x waste + cu x lost

Scoring happens in two steps: `score_rows` computes per-row quantities, then
`summarise` adds them up for any grouping (model, fold, view, segment, ...), so totals
and rates are always computed from sums, never by averaging rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.decision.newsvendor import (
    QUANTILE_COLS,
    QUANTILES,
    WASTE_COST,
    order_quantity,
)

BELOW_COLS = [f"below_{c}" for c in QUANTILE_COLS]
INTERVAL = ("q0.05", "q0.95")  # the 90% interval checked for coverage


def pinball_loss(prediction: np.ndarray, demand: np.ndarray, level: float) -> np.ndarray:
    """Quantile (pinball) loss per row at one level."""
    diff = np.asarray(demand, dtype=float) - np.asarray(prediction, dtype=float)
    return np.maximum(level * diff, (level - 1) * diff)


def score_rows(forecasts: pd.DataFrame, demand: np.ndarray, cost_ratio: float) -> pd.DataFrame:
    """Per-row quantities for one cost ratio: order, waste, lost sales, cost, and accuracy.

    forecasts: rows with the quantile columns. demand: the demand to score against.
    """
    demand = np.asarray(demand, dtype=float)
    q = forecasts[QUANTILE_COLS].to_numpy(dtype=float)
    order = order_quantity(forecasts, cost_ratio)
    waste = np.maximum(order - demand, 0.0)
    lost = np.maximum(demand - order, 0.0)
    rows = {
        "demand": demand,
        "order": order,
        "waste": waste,
        "lost": lost,
        "cost": WASTE_COST * waste + cost_ratio * WASTE_COST * lost,
        "pinball": np.mean(
            [pinball_loss(q[:, i], demand, level) for i, level in enumerate(QUANTILES)], axis=0
        ),
        "abs_error": np.abs(demand - forecasts["q0.5"].to_numpy(dtype=float)),
        "covered": (forecasts[INTERVAL[0]].to_numpy() <= demand)
        & (demand <= forecasts[INTERVAL[1]].to_numpy()),
    }
    for i, col in enumerate(BELOW_COLS):
        rows[col] = demand <= q[:, i]
    return pd.DataFrame(rows, index=forecasts.index)


def summarise(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """D5 metrics per group of `by`, from the output of `score_rows` plus the key columns.

    Rates are ratios of totals: waste rate = total waste / total ordered; lost-sales rate
    = total lost / total demand; WAPE = total |error of q0.5| / total demand.
    """
    sums = ["demand", "order", "waste", "lost", "cost", "pinball", "abs_error"]
    means = ["covered", *BELOW_COLS]
    grouped = rows.groupby(by, observed=True, sort=True)
    totals = grouped[sums].sum()
    shares = grouped[means].mean()
    n = grouped.size().rename("n_days")
    out = pd.DataFrame({"n_days": n})
    out["cost_per_store_sku_day"] = totals["cost"] / n
    out["waste_rate"] = totals["waste"] / totals["order"].where(totals["order"] > 0)
    out["lost_sales_rate"] = totals["lost"] / totals["demand"].where(totals["demand"] > 0)
    out["fill_rate"] = 1.0 - out["lost_sales_rate"]
    out["pinball_loss"] = totals["pinball"] / n
    out["wape"] = totals["abs_error"] / totals["demand"].where(totals["demand"] > 0)
    out["coverage"] = shares["covered"]
    out[BELOW_COLS] = shares[BELOW_COLS]
    return out.reset_index()
