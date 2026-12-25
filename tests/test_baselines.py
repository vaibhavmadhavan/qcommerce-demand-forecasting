import numpy as np
import pandas as pd
import pytest

from qcommerce.baselines.forecasts import FORECAST_COLUMNS, forecast_table
from qcommerce.baselines.seasonal_naive import seasonal_naive
from qcommerce.data.panel import Panel
from qcommerce.data.splits import Fold
from qcommerce.decision.newsvendor import QUANTILE_COLS

START = pd.Timestamp("2024-04-01")  # a Monday


def daily(n_days=35, series=((1, 10), (2, 10)), value=None):
    dates = pd.date_range(START, periods=n_days, freq="D")
    rows = []
    for k, (store, product) in enumerate(series):
        for i, d in enumerate(dates):
            sales = value(k, i) if value else float(i % 7 + k)
            rows.append({"store_id": store, "product_id": product, "dt": d, "sale_amount": sales})
    return pd.DataFrame(rows)


def fold_after(days):
    end = START + pd.Timedelta(days=days - 1)
    return Fold(end, end + pd.Timedelta(days=1), end + pd.Timedelta(days=7))


def test_panel_reshapes_and_rejects_missing_days():
    df = daily()
    panel = Panel.from_frame(df, ["sale_amount"])
    assert panel.values["sale_amount"].shape == (2, 35)
    assert panel.series[["store_id", "product_id"]].values.tolist() == [[1, 10], [2, 10]]
    assert panel.day(START + pd.Timedelta(days=3)) == 3
    with pytest.raises(ValueError):
        Panel.from_frame(df.drop(index=5), ["sale_amount"])


def test_forecast_table_shape_sorting_and_clipping():
    panel = Panel.from_frame(daily(), ["sale_amount"])
    fold = fold_after(28)
    q = np.tile(np.array([3, 1, 2, -1, 5, 4, 6.0]), (7, 2, 1))
    out = forecast_table(panel.series, fold, q, model="m")
    assert list(out.columns) == FORECAST_COLUMNS
    assert len(out) == 7 * 2
    assert out[QUANTILE_COLS].iloc[0].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert out["horizon"].tolist() == [h for h in range(1, 8) for _ in range(2)]
    assert (out["dt"] == fold.fit_end + pd.to_timedelta(out["horizon"], unit="D")).all()
    assert (out["fold"] == fold.label).all() and (out["treatment"] == "raw").all()


def test_seasonal_naive_repeats_last_week_when_the_pattern_is_exact():
    # Sales follow the weekday exactly, so every weekly change is 0 and all quantiles agree.
    panel = Panel.from_frame(daily(), ["sale_amount"])
    fold = fold_after(28)
    out = seasonal_naive(panel, fold)
    # Series k sells weekday index + k (Monday = 0), so last week's value is exactly that.
    expected = out["dt"].dt.day_of_week + (out["store_id"] - 1)
    np.testing.assert_allclose(out["q0.5"], expected)
    for col in QUANTILE_COLS:
        np.testing.assert_allclose(out[col], out["q0.5"])


def test_seasonal_naive_band_comes_from_weekly_changes():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, size=(2, 35))
    panel = Panel.from_frame(daily(value=lambda k, i: 10 + 3 * k * noise[k, i]), ["sale_amount"])
    out = seasonal_naive(panel, fold_after(28))
    width = (out["q0.95"] - out["q0.05"]).to_numpy().reshape(7, 2)
    assert (width[:, 0] == 0).all()  # series 0 never changes
    assert (width[:, 1] > 0).all()  # series 1 is noisy


def test_seasonal_naive_uses_nothing_after_fit_end():
    df = daily()
    fold = fold_after(28)
    base = seasonal_naive(Panel.from_frame(df, ["sale_amount"]), fold)
    later = df["dt"] > fold.fit_end
    df.loc[later, "sale_amount"] = 1000.0
    changed = seasonal_naive(Panel.from_frame(df, ["sale_amount"]), fold)
    pd.testing.assert_frame_equal(base, changed)
