import pandas as pd
import pytest

from qcommerce.data.splits import Fold, backtest_folds, fold_set, split_frame


def daily_frame(start="2024-03-28", days=90, series=3) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    return pd.DataFrame(
        {
            "store_id": [s for s in range(series) for _ in dates],
            "product_id": 1,
            "dt": list(dates) * series,
            "sale_amount": 1.0,
        }
    )


def test_last_fold_ends_on_last_day():
    df = daily_frame()
    folds = backtest_folds(df["dt"], horizon=7, n_folds=3)
    assert folds[-1].val_end == df["dt"].max()
    assert (folds[-1].val_end - folds[-1].val_start).days + 1 == 7


def test_folds_are_ordered_and_non_overlapping():
    folds = backtest_folds(daily_frame()["dt"], horizon=7, n_folds=3)
    assert [f.val_start for f in folds] == sorted(f.val_start for f in folds)
    for earlier, later in zip(folds, folds[1:], strict=False):
        assert earlier.val_end < later.val_start


def test_split_frame_has_no_leakage():
    df = daily_frame()
    for fold in backtest_folds(df["dt"], horizon=7, n_folds=3):
        fit, val = split_frame(df, fold)
        assert fit["dt"].max() == fold.fit_end
        assert fit["dt"].max() < val["dt"].min()
        assert val["dt"].nunique() == 7
        assert len(val) == 7 * 3


def test_too_many_folds_raises():
    with pytest.raises(ValueError, match="fit days"):
        backtest_folds(daily_frame(days=40)["dt"], horizon=7, n_folds=3, min_fit_days=28)


def test_gaps_in_dates_raise():
    df = daily_frame()
    df = df[df["dt"] != df["dt"].iloc[10]]
    with pytest.raises(ValueError, match="gaps"):
        backtest_folds(df["dt"])


def test_invalid_fold_rejected():
    day = pd.Timestamp("2024-06-01")
    with pytest.raises(ValueError):
        Fold(fit_end=day, val_start=day, val_end=day)


def test_fold_label_is_last_fit_day():
    fold = Fold(pd.Timestamp("2024-05-14"), pd.Timestamp("2024-05-15"), pd.Timestamp("2024-05-21"))
    assert fold.label == "2024-05-14"


def test_tuning_folds_are_the_last_final_folds():
    dates = daily_frame()["dt"]
    tuning, final = fold_set(dates, "tuning"), fold_set(dates, "final")
    assert len(tuning) == 3 and len(final) == 6
    assert tuning == final[3:]
    with pytest.raises(ValueError, match="unknown fold set"):
        fold_set(dates, "test")
