import pandas as pd
import pytest

from qcommerce.data.segments import (
    cold_start_series,
    day_type,
    is_promotion_day,
    stockout_exposure,
    stockout_rate,
    volume_tier,
)

FIT_END = pd.Timestamp("2024-04-03")


def frame(n_series: int = 8, days: int = 10) -> pd.DataFrame:
    """Series s sells s units a day and is out of stock s hours a day, every day."""
    dates = pd.date_range("2024-03-28", periods=days, freq="D")
    rows = [
        {
            "store_id": s,
            "product_id": 100 + s,
            "dt": d,
            "sale_amount": float(s),
            "stock_hour6_22_cnt": s,
        }
        for s in range(n_series)
        for d in dates
    ]
    return pd.DataFrame(rows)


def after_fit_end_scrambled(df: pd.DataFrame) -> pd.DataFrame:
    """Reverse every series' ranking, but only on rows after the fit window.

    The late values are large enough to reverse the ranking over the full window too.
    """
    out = df.copy()
    late = out.dt > FIT_END
    out.loc[late, "sale_amount"] = 1000.0 - 100.0 * out.loc[late, "sale_amount"]
    out.loc[late, "stock_hour6_22_cnt"] = 16 - out.loc[late, "stock_hour6_22_cnt"]
    return out


def test_volume_tier_terciles():
    tiers = volume_tier(frame(n_series=9), FIT_END)
    assert tiers.tolist() == ["low"] * 3 + ["mid"] * 3 + ["high"] * 3
    assert tiers.index.names == ["store_id", "product_id"]


def test_stockout_rate_is_share_of_selling_hours():
    rate = stockout_rate(frame(n_series=3), FIT_END)
    assert rate.tolist() == pytest.approx([0.0, 1 / 16, 2 / 16])


def test_stockout_exposure_marks_top_quarter():
    high = stockout_exposure(frame(n_series=8), FIT_END)
    assert high.tolist() == [False] * 6 + [True] * 2


def test_membership_ignores_rows_after_fit_end():
    df = frame(n_series=9)
    scrambled = after_fit_end_scrambled(df)
    pd.testing.assert_series_equal(volume_tier(df, FIT_END), volume_tier(scrambled, FIT_END))
    pd.testing.assert_series_equal(
        stockout_exposure(df, FIT_END), stockout_exposure(scrambled, FIT_END)
    )
    # Sanity check: the scramble does change membership when the window includes it.
    last_day = df.dt.max()
    assert not volume_tier(df, last_day).equals(volume_tier(scrambled, last_day))


def test_is_promotion_day():
    # discount = 0 is a missing price ratio, not a promotion (D10, revised 2026-12-23)
    df = pd.DataFrame(
        {"discount": [1.0, 0.9, 1.0, 0.0, 1.05, 0.0], "activity_flag": [0, 0, 1, 0, 0, 1]}
    )
    assert is_promotion_day(df).tolist() == [False, True, True, False, False, True]


def test_day_type_uses_holiday_flag():
    df = pd.DataFrame({"holiday_flag": [0, 1]}, index=[5, 6])
    out = day_type(df)
    assert out.tolist() == ["working", "day_off"]
    assert out.index.tolist() == [5, 6]


def test_cold_start_sample_size_and_determinism():
    df = frame(n_series=50, days=2)
    flags = cold_start_series(df)
    assert flags.sum() == 5
    assert flags.equals(cold_start_series(df))
    assert not flags.equals(cold_start_series(df, seed=1))


def test_cold_start_ignores_row_order():
    df = frame(n_series=50, days=2)
    shuffled = df.sample(frac=1.0, random_state=0)
    assert cold_start_series(df).equals(cold_start_series(shuffled))


def test_cold_start_samples_whole_products():
    # 20 products sold in 3 stores each: a chosen product is new in every store (D10).
    df = pd.DataFrame(
        [{"store_id": s, "product_id": p, "dt": FIT_END} for p in range(20) for s in range(3)]
    )
    flags = cold_start_series(df)
    by_product = flags.groupby(level="product_id").agg(["min", "max"])
    assert (by_product["min"] == by_product["max"]).all()
    assert by_product["max"].sum() == 2
