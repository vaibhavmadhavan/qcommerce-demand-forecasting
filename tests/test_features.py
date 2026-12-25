import numpy as np
import pandas as pd
import pytest

from qcommerce.data.features import (
    FEATURES,
    HISTORY_DAYS,
    build_features,
    example_keys,
    prediction_examples,
    target_values,
    training_examples,
)
from qcommerce.data.panel import Panel

START = pd.Timestamp("2024-04-01")
N_DAYS = 40
FIT_END = START + pd.Timedelta(days=32)  # day index 32; days 33-39 are the forecast week
COLUMNS = ["sale_amount", "stock_hour6_22_cnt", "discount", "activity_flag", "precpt"]
STATIC = [
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]


def panel(seed=0, modify=None):
    rng = np.random.default_rng(seed)
    series = [(1, 10), (2, 10), (3, 20)]  # stores 1 and 2 share product 10
    rows = []
    for store, product in series:
        for i in range(N_DAYS):
            rows.append(
                {
                    "store_id": store,
                    "product_id": product,
                    "dt": START + pd.Timedelta(days=i),
                    "sale_amount": rng.gamma(2.0),
                    "stock_hour6_22_cnt": rng.integers(0, 17),
                    "discount": rng.choice([0.0, 0.8, 1.0, 1.2]),
                    "activity_flag": rng.integers(0, 2),
                    "precpt": rng.gamma(1.0),
                    "city_id": 5,
                    "management_group_id": 1,
                    "first_category_id": 2,
                    "second_category_id": 3,
                    "third_category_id": product + 1,
                }
            )
    df = pd.DataFrame(rows)
    if modify:
        modify(df)
    return Panel.from_frame(df, COLUMNS, static=STATIC)


def test_training_examples_cover_every_origin_with_full_history():
    p = panel()
    ex = training_examples(p, FIT_END)
    end = p.day(FIT_END)
    assert ex.o.min() == HISTORY_DAYS - 1
    assert ex.t.max() == end  # no target after fit_end
    expected = sum(min(7, end - o) for o in range(HISTORY_DAYS - 1, end)) * p.n_series
    assert len(ex) == expected


def test_prediction_examples_are_the_week_after_fit_end():
    p = panel()
    ex = prediction_examples(p, FIT_END)
    keys = example_keys(p, ex)
    assert len(ex) == 7 * 3
    assert (keys["dt"] == FIT_END + pd.to_timedelta(keys["horizon"], unit="D")).all()
    with pytest.raises(ValueError, match="7 days after"):
        prediction_examples(p, START + pd.Timedelta(days=35))


def test_feature_values_by_hand():
    p = panel()
    ex = prediction_examples(p, FIT_END)
    f = build_features(p, ex)
    assert list(f.columns) == FEATURES
    sales = p.values["sale_amount"]
    o = p.day(FIT_END)
    for i in range(len(ex)):
        s, h = ex.s[i], ex.h[i]
        t = o + h
        assert f["lag_7"][i] == pytest.approx(sales[s, t - 7], rel=1e-6)
        assert f["lag_14"][i] == pytest.approx(sales[s, t - 14], rel=1e-6)
        assert f["mean_7d"][i] == pytest.approx(sales[s, o - 6 : o + 1].mean(), rel=1e-5)
        assert f["mean_28d"][i] == pytest.approx(sales[s, o - 27 : o + 1].mean(), rel=1e-5)
        raw = p.values["discount"][s, t]
        assert f["discount_missing"][i] == (raw == 0.0)
        assert f["discount"][i] == pytest.approx(1.0 if raw in (0.0, 1.2) else raw)
        assert f["day_of_week"][i] == p.dates[t].day_of_week
        assert f["horizon"][i] == h
    # Product 10 is sold in stores 1 and 2: its stockout rate is their mean.
    rates = p.values["stock_hour6_22_cnt"][:, o - 6 : o + 1].mean(axis=1) / 16
    product = f[f["product_id"] == 10]["product_stockout_rate_7d"].unique()
    assert product == pytest.approx([rates[:2].mean()], rel=1e-5)


def test_targets_are_sales_on_the_target_day():
    p = panel()
    ex = training_examples(p, FIT_END)
    np.testing.assert_allclose(target_values(p, ex), p.values["sale_amount"][ex.s, ex.t])


def test_no_feature_uses_history_after_the_origin():
    base = build_features(panel(), prediction_examples(panel(), FIT_END))

    def scramble_after_origin(df):
        later = df["dt"] > FIT_END
        rng = np.random.default_rng(99)
        for col in ["sale_amount", "precpt"]:
            df.loc[later, col] = rng.gamma(5.0, size=later.sum())
        df.loc[later, "stock_hour6_22_cnt"] = rng.integers(0, 17, size=later.sum())

    changed = panel(modify=scramble_after_origin)
    pd.testing.assert_frame_equal(
        base, build_features(changed, prediction_examples(changed, FIT_END))
    )


def test_training_features_ignore_days_after_each_origin():
    p = panel()
    ex = training_examples(p, FIT_END)
    base = build_features(p, ex)
    # Scramble everything after the earliest origin: only rows whose features may see
    # those days could change, and no history feature may.
    first = START + pd.Timedelta(days=HISTORY_DAYS - 1)

    def scramble(df):
        later = df["dt"] > first
        df.loc[later, ["sale_amount", "precpt"]] = 7.0
        df.loc[later, "stock_hour6_22_cnt"] = 16

    changed = build_features(panel(modify=scramble), ex)
    rows = ex.o == HISTORY_DAYS - 1
    history = [
        "mean_7d",
        "mean_28d",
        "stockout_rate_7d",
        "product_stockout_rate_7d",
        "precip_origin",
        "precip_mean_7d",
        "lag_7",
        "lag_14",
    ]
    pd.testing.assert_frame_equal(base.loc[rows, history], changed.loc[rows, history])


def test_known_in_advance_columns_come_from_the_target_day_only():
    target = FIT_END + pd.Timedelta(days=3)

    def change_discount(df):
        df.loc[df["dt"] == target, ["discount", "activity_flag"]] = [0.5, 1]

    base = build_features(panel(), prediction_examples(panel(), FIT_END))
    p = panel(modify=change_discount)
    ex = prediction_examples(p, FIT_END)
    changed = build_features(p, ex)
    moved = (base != changed).any(axis=1).to_numpy()
    assert set(ex.h[moved]) <= {3}
    assert (changed.loc[ex.h == 3, "discount"] == 0.5).all()
