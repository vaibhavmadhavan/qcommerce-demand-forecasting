import json

import numpy as np
import pandas as pd
import pytest

from qcommerce.baselines import lightgbm as lgbm
from qcommerce.baselines.lightgbm import FoldData, fit_predict, sample_configs
from qcommerce.data.features import FEATURES, WEATHER
from qcommerce.data.panel import Panel
from qcommerce.data.splits import Fold
from qcommerce.decision.newsvendor import QUANTILE_COLS, QUANTILES

START = pd.Timestamp("2024-04-01")
N_DAYS, N_SERIES = 80, 30
END = START + pd.Timedelta(days=72)
FOLD = Fold(END, END + pd.Timedelta(days=1), END + pd.Timedelta(days=7))
STATIC = [
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]
COLUMNS = ["sale_amount", "stock_hour6_22_cnt", "discount", "activity_flag", "precpt"]
SMALL = {
    "config_id": "t0",
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_data_in_leaf": 20,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "lambda_l2": 0.0,
    "target_transform": "raw",
}


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(N_SERIES):
        level = rng.gamma(2.0)
        for i in range(N_DAYS):
            day = START + pd.Timedelta(days=i)
            weekend = day.day_of_week >= 5
            rows.append(
                {
                    "store_id": s,
                    "product_id": s % 5,
                    "dt": day,
                    "sale_amount": rng.gamma(2.0, level * (1.5 if weekend else 1.0) / 2),
                    "stock_hour6_22_cnt": int(rng.integers(0, 6)),
                    "discount": float(rng.choice([0.8, 1.0])),
                    "activity_flag": int(rng.integers(0, 2)),
                    "precpt": float(rng.gamma(1.0)),
                    "city_id": s % 3,
                    "management_group_id": s % 2,
                    "first_category_id": s % 4,
                    "second_category_id": s % 6,
                    "third_category_id": s % 5,
                }
            )
    return Panel.from_frame(pd.DataFrame(rows), COLUMNS, static=STATIC)


def test_search_space_is_fixed_by_the_seed():
    a, b = sample_configs(), sample_configs()
    assert a == b
    assert len({c["config_id"] for c in a}) == 20
    assert {c["target_transform"] for c in a} <= {"raw", "log1p"}


def test_holdout_is_the_last_week_of_the_fit_window(panel):
    data = FoldData(panel, FOLD)
    end = panel.day(FOLD.fit_end)
    assert data.train_ex.t.max() == end
    assert (data.train_ex.t[data.holdout] > end - 7).all()
    assert (data.train_ex.t[~data.holdout] <= end - 7).all()
    assert len(data.X_pred) == N_SERIES * 7


def test_fit_predict_is_reproducible_and_ordered_by_level(panel):
    data = FoldData(panel, FOLD)
    low, info = fit_predict(data, SMALL, 0.1)
    high, _ = fit_predict(data, SMALL, 0.9)
    again, _ = fit_predict(data, SMALL, 0.1)
    np.testing.assert_array_equal(low, again)
    assert info["rounds"] >= 1
    assert (low >= 0).all() and len(low) == N_SERIES * 7
    assert high.mean() > low.mean()


def test_log1p_target_maps_back_to_sales_units(panel):
    data = FoldData(panel, FOLD)
    raw, _ = fit_predict(data, SMALL, 0.5)
    logged, _ = fit_predict(data, SMALL | {"target_transform": "log1p"}, 0.5)
    assert np.isfinite(logged).all() and (logged >= 0).all()
    assert logged.mean() == pytest.approx(raw.mean(), rel=0.5)


def test_forecast_with_chosen_settings(panel, tmp_path, monkeypatch):
    config = {
        "features": [f for f in FEATURES if f not in WEATHER],
        "quantiles": {str(q): SMALL for q in QUANTILES},
    }
    path = tmp_path / "lightgbm.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(lgbm, "CONFIG_PATH", path)
    table, record = lgbm.forecast_with_chosen_settings(panel, FOLD)
    assert len(table) == N_SERIES * 7
    q = table[QUANTILE_COLS].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all()  # sorted, never crossing
    assert record["weather_features"] is False
    importance = record["importance"].set_index("feature")
    assert set(importance.index) == set(config["features"])
    np.testing.assert_allclose(importance.sum(), 1.0)  # shares of each level's total gain
    assert (table["dt"] == FOLD.fit_end + pd.to_timedelta(table["horizon"], unit="D")).all()
