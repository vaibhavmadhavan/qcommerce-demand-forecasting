import numpy as np
import pandas as pd
import pytest

from qcommerce.latent_demand.recovery import hidden_demand, profile_rows, usual_levels

DATES = pd.date_range("2024-06-17", periods=4, freq="D")  # Monday to Thursday: working days


def frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Two series of one product; 1 unit in every selling hour when in stock.

    Series 0 is in stock on days 0-2 and sells out at 14:00 on day 3.
    Series 1 is out of stock all day on every day.
    """
    rows, sales, status = [], [], []
    for store in (0, 1):
        for i, d in enumerate(DATES):
            rows.append({"store_id": store, "product_id": 7, "management_group_id": 2, "dt": d})
            s, st = np.zeros(24), np.zeros(24, dtype=int)
            if store == 0:
                s[6:22] = 1.0
                if i == 3:
                    st[14:22] = 1
                    s[14:22] = 0.0
                    s[14] = 0.3  # a little recorded in the first stockout hour
            else:
                st[6:22] = 1
            sales.append(s)
            status.append(st)
    return pd.DataFrame(rows), np.array(sales), np.array(status)


def test_profiles_and_levels_cover_every_row():
    df, sales, status = frame()
    fit = status[:, 6:22].sum(axis=1) == 0
    shares = profile_rows(df, sales, fit)
    assert shares.shape == (8, 16)
    assert np.allclose(shares.sum(axis=1), 1.0)
    mu = usual_levels(df, sales, fit)
    # Series 0 sells 16 a clean day; series 1 has no clean day, so its level comes
    # from all fit-period days, where it sold nothing.
    assert mu[:4].tolist() == pytest.approx([16.0] * 4)
    assert mu[4:].tolist() == pytest.approx([0.0] * 4)


def test_hidden_demand_fills_stockout_hours_only():
    df, sales, status = frame()
    extra = hidden_demand(df, sales, status)
    assert extra[:3].tolist() == [0.0, 0.0, 0.0]  # in-stock days: nothing hidden
    # Day 3: 8 hidden hours at 1 an hour, less the 0.3 already recorded at 14:00.
    assert extra[3] == pytest.approx(8.0 - 0.3)
    assert np.isfinite(extra).all()


def test_recorded_sales_are_never_reduced():
    df, sales, status = frame()
    sales = sales.copy()
    sales[3, 15] = 5.0  # far more recorded in a stockout hour than the fill
    extra = hidden_demand(df, sales, status)
    assert extra[3] >= 0
    assert extra[3] == pytest.approx(8.0 - 0.3 - 1.0)  # hour 15 adds nothing
