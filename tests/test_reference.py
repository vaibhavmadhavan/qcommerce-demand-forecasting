import numpy as np
import pandas as pd
import pytest

from qcommerce.data.splits import Fold
from qcommerce.latent_demand import reference
from qcommerce.latent_demand.reference import COLUMNS, scoring_demand

START = pd.Timestamp("2024-05-01")
N_DAYS = 21
FOLD = Fold(
    START + pd.Timedelta(days=13), START + pd.Timedelta(days=14), START + pd.Timedelta(days=20)
)
SELLING = range(6, 22)


def in_stock_day(level=0.1):
    sales = np.zeros(24)
    sales[6:22] = level
    return sales, np.zeros(24, dtype=int)


def sell_out_day(from_hour=16, level=0.1):
    sales, status = in_stock_day(level)
    sales[from_hour:22] = 0.0
    status[from_hour:22] = 1
    return sales, status


def full_day():
    status = np.zeros(24, dtype=int)
    status[6:22] = 1
    return np.zeros(24), status


def toy(series_days):
    """series_days: {(store, product): [day pattern, ...]} -> (df, sales, status)."""
    rows, sales, status = [], [], []
    for (store, product), days in series_days.items():
        for i, (s, st) in enumerate(days):
            rows.append(
                {
                    "store_id": store,
                    "product_id": product,
                    "dt": START + pd.Timedelta(days=i),
                    "sale_amount": s.sum(),
                    "discount": 1.0,
                    "activity_flag": 0,
                    "holiday_flag": 0,
                    "management_group_id": 1,
                }
            )
            sales.append(s)
            status.append(st)
    return pd.DataFrame(rows), np.array(sales), np.array(status)


@pytest.fixture
def data():
    normal = [in_stock_day() for _ in range(N_DAYS)]
    normal[16] = sell_out_day()  # a sell-out in the validation week
    outage = [in_stock_day() for _ in range(9)] + [full_day() for _ in range(10)]
    outage += [in_stock_day() for _ in range(2)]
    return toy({(1, 10): normal, (2, 10): outage})


def test_one_row_per_series_and_validation_day(data):
    out = scoring_demand(*data, FOLD)
    assert list(out.columns) == COLUMNS
    assert len(out) == 2 * 7
    assert out["dt"].min() == FOLD.val_start and out["dt"].max() == FOLD.val_end
    assert (out["fold"] == "2024-05-14").all()


def test_in_stock_days_score_recorded_sales_in_both_views(data):
    out = scoring_demand(*data, FOLD)
    clean = out[out["in_stock"]]
    assert len(clean) > 0
    np.testing.assert_allclose(clean["demand_all_days"], clean["sales"])


def test_recovery_never_lowers_recorded_sales_and_fills_sell_outs(data):
    out = scoring_demand(*data, FOLD)
    scored = out[~out["long_outage"]]
    assert (scored["demand_all_days"] >= scored["sales"] - 1e-12).all()
    sell_out = out[(out["store_id"] == 1) & ~out["in_stock"]]
    assert len(sell_out) == 1
    # Sold 10 of 16 hours at 0.1; the 6 hidden hours are filled at the series' usual rate.
    assert sell_out["demand_all_days"].iloc[0] == pytest.approx(1.6, rel=0.05)


def test_long_outages_are_flagged_and_left_out_of_the_all_days_view(data):
    out = scoring_demand(*data, FOLD)
    outage = out[out["store_id"] == 2].set_index("dt")
    # Full-day run from day 9 to day 18 (10 days): days 14-18 of the run fall in the week.
    in_run = outage.index <= START + pd.Timedelta(days=18)
    assert outage["long_outage"].to_numpy().tolist() == in_run.tolist()
    assert outage.loc[in_run, "demand_all_days"].isna().all()
    assert outage.loc[~in_run, "demand_all_days"].notna().all()


def test_recovery_learns_only_from_the_fit_window(data):
    df, sales, status = data
    base = scoring_demand(df, sales, status, FOLD)
    # Change an in-stock validation day: only that row may move.
    row = df.index[(df["store_id"] == 1) & (df["dt"] == FOLD.val_start)][0]
    sales2 = sales.copy()
    sales2[row, 6:22] *= 10
    df2 = df.copy()
    df2.loc[row, "sale_amount"] = sales2[row].sum()
    changed = scoring_demand(df2, sales2, status, FOLD)
    other = ~((changed["store_id"] == 1) & (changed["dt"] == FOLD.val_start))
    pd.testing.assert_frame_equal(base[other], changed[other])


def test_cache_round_trip_and_code_check(data, tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "SCORING_DIR", tmp_path)
    out = scoring_demand(*data, FOLD)
    reference.write_cached(out, FOLD)
    pd.testing.assert_frame_equal(reference.read_cached(FOLD), out)
    monkeypatch.setattr(reference, "code_version", lambda: "other code")
    assert reference.read_cached(FOLD) is None
