"""Comparing two models on cost: weekly differences, bootstrap intervals, the D11 rule.

Input is a table of paired costs per series, fold, view and cost ratio, with columns
`view`, `cost_ratio`, `fold`, `store_id`, `product_id`, `n_days`, `cost_challenger`
and `cost_baseline` (cost summed over the series' scored days). Both models are scored
on the same store-SKU-days, so the comparison is paired.

A relative difference is total challenger cost / total baseline cost - 1 over the same
days: -0.03 means the challenger is 3% cheaper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.data.load import SERIES_KEYS
from qcommerce.decision.newsvendor import COST_RATIOS, HEADLINE_COST_RATIO, cost_ratio_label

VIEWS = ("in_stock", "all_days")
OVERALL_MARGIN = 0.03  # D11
SEGMENT_MARGIN = 0.05  # D11
MIN_WEEKS_SHARE = 4 / 6  # D11: lower in at least 4 of the 6 weeks
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20241216


def weekly_differences(costs: pd.DataFrame) -> pd.DataFrame:
    """Relative difference per view, cost ratio and fold, plus the pooled 'all' weeks."""
    keys = ["view", "cost_ratio"]
    weekly = costs.groupby([*keys, "fold"])[["cost_challenger", "cost_baseline"]].sum()
    weekly = (weekly["cost_challenger"] / weekly["cost_baseline"] - 1).rename("difference")
    pooled = costs.groupby(keys)[["cost_challenger", "cost_baseline"]].sum()
    pooled = (pooled["cost_challenger"] / pooled["cost_baseline"] - 1).rename("difference")
    pooled = pooled.to_frame().assign(fold="all").set_index("fold", append=True)
    return pd.concat([weekly.to_frame(), pooled]).sort_index().reset_index()


def bootstrap_interval(
    costs: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the pooled relative difference, resampling series (D9).

    costs: one view and cost ratio. Each series keeps all its weeks when drawn, so the
    interval reflects how much the result depends on which series happen to be in the data.
    """
    per_series = costs.groupby(SERIES_KEYS)[["cost_challenger", "cost_baseline"]].sum()
    a = per_series["cost_challenger"].to_numpy()
    b = per_series["cost_baseline"].to_numpy()
    n = len(a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)
        diffs[i] = weights @ a / (weights @ b) - 1.0
    tail = (1 - level) / 2
    lo, hi = np.quantile(diffs, [tail, 1 - tail])
    return float(lo), float(hi)


def d11_verdict(
    costs: pd.DataFrame,
    margin: float = OVERALL_MARGIN,
    min_weeks_share: float = MIN_WEEKS_SHARE,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """The D11 success rule, condition by condition, for one challenger against one baseline.

    Conditions, at the headline cost ratio unless stated:
      1. pooled cost at least `margin` lower, in each view;
      2. lower in at least `min_weeks_share` of the weeks, in each view;
      3. conditions 1 and 2 in both views;
      4. the 95% bootstrap interval of the difference lies below zero, in each view;
      5. not worse (difference <= 0) at the other two cost ratios, in each view;
      6. same direction in the test week: checked once, at the final comparison.

    Returns one row per check with its value and whether it passed; `passed` on the
    'verdict' row is True only if conditions 1-5 all pass. Condition 6 is reported as
    pending (None) and must be checked separately.
    """
    diffs = weekly_differences(costs)
    rows = []

    def add(condition, view, value, passed):
        rows.append({"condition": condition, "view": view, "result": value, "passed": passed})

    headline = diffs[np.isclose(diffs["cost_ratio"], HEADLINE_COST_RATIO)]
    for view in VIEWS:
        d = headline[headline["view"] == view]
        pooled = d.loc[d["fold"] == "all", "difference"].iloc[0]
        weeks = d.loc[d["fold"] != "all", "difference"]
        n_lower, n_weeks = int((weeks < 0).sum()), len(weeks)
        add(f"1. cost at least {margin:.0%} lower", view, pooled, pooled <= -margin)
        add(
            "2. lower in enough weeks",
            view,
            f"{n_lower} of {n_weeks}",
            n_lower >= np.ceil(min_weeks_share * n_weeks - 1e-9),
        )
    first_two = [r["passed"] for r in rows]
    add("3. conditions 1-2 in both views", "both", None, all(first_two))
    for view in VIEWS:
        sub = costs[(costs["view"] == view) & np.isclose(costs["cost_ratio"], HEADLINE_COST_RATIO)]
        lo, hi = bootstrap_interval(sub, n_boot=n_boot, seed=seed)
        add("4. 95% interval below zero", view, (lo, hi), hi < 0)
    for ratio in COST_RATIOS:
        if np.isclose(ratio, HEADLINE_COST_RATIO):
            continue
        for view in VIEWS:
            d = diffs[np.isclose(diffs["cost_ratio"], ratio) & (diffs["view"] == view)]
            pooled = d.loc[d["fold"] == "all", "difference"].iloc[0]
            add(f"5. not worse at {cost_ratio_label(ratio)}", view, pooled, pooled <= 0)
    add("6. same direction in the test week", "both", None, None)
    checked = [r["passed"] for r in rows if r["passed"] is not None]
    add("verdict (conditions 1-5)", "both", None, all(checked))
    return pd.DataFrame(rows)
