import numpy as np
import pandas as pd
import pytest

from qcommerce.baselines.forecasts import forecast_table
from qcommerce.data.splits import Fold
from qcommerce.evaluate import compare, metrics_table, paired_costs, scored_views

SERIES = pd.DataFrame({"store_id": [1, 2], "product_id": [10, 10]})
FOLDS = [
    Fold(
        pd.Timestamp(d),
        pd.Timestamp(d) + pd.Timedelta(days=1),
        pd.Timestamp(d) + pd.Timedelta(days=7),
    )
    for d in ("2024-05-14", "2024-05-21")
]


def forecasts(level, model):
    """Every quantile at `level`, so the order is `level` in every cost scenario."""
    q = np.full((7, 2, 7), float(level))
    return pd.concat([forecast_table(SERIES, f, q, model=model) for f in FOLDS], ignore_index=True)


def demand(sales=2.0, recovered=3.0):
    rows = []
    for f in FOLDS:
        for h in range(1, 8):
            for store in (1, 2):
                stockout = store == 2 and h == 1  # series 2 sells out on day 1
                rows.append(
                    {
                        "store_id": store,
                        "product_id": 10,
                        "dt": f.fit_end + pd.Timedelta(days=h),
                        "fold": f.label,
                        "sales": sales,
                        "in_stock": not stockout,
                        "demand_all_days": recovered if stockout else sales,
                        "long_outage": store == 2 and h == 7,
                        "is_promotion_day": h % 2 == 0,
                        "day_type": "working",
                    }
                )
    return pd.DataFrame(rows)


def segments():
    rows = []
    for f in FOLDS:
        for store, tier in ((1, "low"), (2, "high")):
            rows.append(
                {
                    "store_id": store,
                    "product_id": 10,
                    "fold": f.label,
                    "volume_tier": tier,
                    "stockout_exposure": "rest",
                    "management_group_id": "1",
                }
            )
    return pd.DataFrame(rows)


def test_views_use_recorded_sales_in_stock_and_recovered_demand_on_all_days():
    scored = scored_views(forecasts(2.0, "m"), demand(), segments())
    in_stock = scored[scored["view"] == "in_stock"]
    all_days = scored[scored["view"] == "all_days"]
    assert len(in_stock) == 2 * 14 - 2  # series 2's day-1 sell-out is left out
    assert len(all_days) == 2 * 14 - 2  # series 2's long-outage day 7 is left out
    assert (in_stock["demand"] == 2.0).all()
    day1 = all_days[(all_days["store_id"] == 2) & (all_days["horizon"] == 1)]
    assert (day1["demand"] == 3.0).all()


def test_forecasts_without_scoring_demand_are_rejected():
    with pytest.raises(ValueError, match="no scoring demand"):
        scored_views(forecasts(2.0, "m"), demand().iloc[1:], segments())


def test_metrics_table_rows_and_pooled_costs():
    table = metrics_table(scored_views(forecasts(2.0, "m"), demand(), segments()))
    assert set(table["fold"]) == {"2024-05-14", "2024-05-21", "all"}
    assert set(table["horizons"]) == {"all", "h1"}
    assert set(table["segment"]) == {
        "all",
        "volume_tier",
        "stockout_exposure",
        "category",
        "promotion",
        "day_type",
    }
    head = table[
        (table["fold"] == "all")
        & (table["segment"] == "all")
        & (table["horizons"] == "all")
        & (table["cost_ratio"] == 3.0)
    ].set_index("view")
    # In stock: the order (2) always equals demand (2): no cost.
    assert head.loc["in_stock", "cost_per_store_sku_day"] == pytest.approx(0.0)
    assert head.loc["in_stock", "n_days"] == 26
    # All days: one sell-out day per fold (demand 3, order 2), so 1 lost unit at cost 3 each.
    assert head.loc["all_days", "cost_per_store_sku_day"] == pytest.approx(2 * 3.0 / 26)
    assert head.loc["all_days", "fill_rate"] == pytest.approx(1 - 2 / (24 * 2.0 + 2 * 3.0))
    h1 = table[
        (table["fold"] == "all")
        & (table["segment"] == "all")
        & (table["horizons"] == "h1")
        & (table["view"] == "all_days")
        & (table["cost_ratio"] == 3.0)
    ]
    assert h1["n_days"].tolist() == [4]
    tiers = table[(table["segment"] == "volume_tier") & (table["fold"] == "all")]
    assert set(tiers["value"]) == {"low", "high"}


def test_paired_costs_and_compare():
    a = scored_views(forecasts(2.0, "a"), demand(), segments())
    b = scored_views(forecasts(1.0, "b"), demand(), segments())
    costs = paired_costs(a, b)
    assert set(costs["view"]) == {"in_stock", "all_days"}
    assert (costs["cost_challenger"] <= costs["cost_baseline"]).all()
    verdict = compare(a, b, segment_values=False)
    first = verdict[verdict["condition"].str.startswith("1.")]
    assert (first["result"] < -0.03).all()
    with pytest.raises(ValueError, match="same store-SKU-days"):
        paired_costs(a, b.iloc[1:])
