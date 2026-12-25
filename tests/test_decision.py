import numpy as np
import pandas as pd
import pytest

from qcommerce.decision.metrics import BELOW_COLS, pinball_loss, score_rows, summarise
from qcommerce.decision.newsvendor import (
    COST_RATIOS,
    QUANTILE_COLS,
    QUANTILES,
    cost_ratio_label,
    critical_ratio,
    order_quantity,
    quantile_column,
    sort_quantiles,
)


def forecasts(rows):
    """rows: list of 7-value quantile lists -> forecast frame."""
    return pd.DataFrame(rows, columns=QUANTILE_COLS)


def test_cost_scenarios_order_at_the_d4_quantiles():
    assert [critical_ratio(r) for r in COST_RATIOS] == pytest.approx([0.75, 0.5, 0.25])
    assert [quantile_column(critical_ratio(r)) for r in COST_RATIOS] == ["q0.75", "q0.5", "q0.25"]
    assert [cost_ratio_label(r) for r in COST_RATIOS] == ["3:1", "1:1", "1:3"]


def test_order_is_the_critical_quantile_and_never_negative():
    f = forecasts([[0, 1, 2, 3, 4, 5, 6], [-3, -2, -1, -0.5, -0.2, 0, 1]])
    assert order_quantity(f, 3.0).tolist() == [4.0, 0.0]
    assert order_quantity(f, 1.0).tolist() == [3.0, 0.0]
    assert order_quantity(f, 1 / 3).tolist() == [2.0, 0.0]


def test_unknown_quantile_level_is_rejected():
    with pytest.raises(ValueError, match="no forecast quantile"):
        quantile_column(0.6)


def test_crossing_quantiles_are_sorted():
    crossed = np.array([[1, 3, 2, 4, 6, 5, 7.0]])
    assert sort_quantiles(crossed).tolist() == [[1, 2, 3, 4, 5, 6, 7.0]]


def test_costs_by_hand():
    f = forecasts([[0, 0, 1, 1.5, 2, 3, 4]] * 2)  # order at 3:1 is q0.75 = 2
    rows = score_rows(f, np.array([1.0, 4.0]), cost_ratio=3.0)
    assert rows["order"].tolist() == [2.0, 2.0]
    assert rows["waste"].tolist() == [1.0, 0.0]
    assert rows["lost"].tolist() == [0.0, 2.0]
    assert rows["cost"].tolist() == [1.0, 6.0]  # waste x 1, lost x 3
    assert rows["covered"].tolist() == [True, True]
    assert rows["abs_error"].tolist() == [0.5, 2.5]


def test_newsvendor_cost_is_scaled_pinball_loss_at_the_critical_ratio():
    rng = np.random.default_rng(0)
    q = sort_quantiles(rng.gamma(2.0, size=(500, 7)))
    demand = rng.gamma(2.0, size=500)
    f = forecasts(q)
    for ratio in COST_RATIOS:
        tau = critical_ratio(ratio)
        rows = score_rows(f, demand, ratio)
        expected = (ratio + 1) * pinball_loss(rows["order"], demand, tau)
        np.testing.assert_allclose(rows["cost"], expected)


def test_pinball_loss_by_hand():
    # Under-forecast by 2 at the 0.75 quantile costs 0.75 x 2; over-forecast costs 0.25 x 2.
    assert pinball_loss(np.array([1.0, 5.0]), np.array([3.0, 3.0]), 0.75).tolist() == [1.5, 0.5]


def test_summarise_uses_totals_not_averaged_rates():
    f = forecasts([[0, 0, 1, 1, 2, 3, 4], [0, 0, 1, 1, 2, 3, 4], [0, 0, 5, 5, 10, 10, 10]])
    demand = np.array([1.0, 4.0, 10.0])
    rows = score_rows(f, demand, 3.0).assign(group=["a", "a", "b"])
    out = summarise(rows, ["group"]).set_index("group")
    a = out.loc["a"]
    assert a["n_days"] == 2
    assert a["cost_per_store_sku_day"] == pytest.approx((1 + 6) / 2)
    assert a["waste_rate"] == pytest.approx(1 / 4)  # waste 1 of 4 ordered
    assert a["lost_sales_rate"] == pytest.approx(2 / 5)  # lost 2 of demand 5
    assert a["fill_rate"] == pytest.approx(3 / 5)
    assert a["wape"] == pytest.approx((0 + 3) / 5)
    assert a["coverage"] == pytest.approx(1.0)
    b = out.loc["b"]
    assert b["waste_rate"] == pytest.approx(0.0) and b["fill_rate"] == pytest.approx(1.0)
    assert list(out.columns[-len(BELOW_COLS) :]) == BELOW_COLS
    # Demand 1 is at or below q0.25..q0.95 (1, 1, 2, 3, 4); demand 4 only below q0.95.
    assert a["below_q0.25"] == pytest.approx(0.5)
    assert a["below_q0.95"] == pytest.approx(1.0)


def test_quantile_levels_match_columns():
    assert QUANTILE_COLS == ["q0.05", "q0.1", "q0.25", "q0.5", "q0.75", "q0.9", "q0.95"]
    assert len(QUANTILES) == 7
