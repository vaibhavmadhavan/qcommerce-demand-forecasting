import pandas as pd
import pytest

from qcommerce.data.calendar import MAKEUP_WORKDAYS, PUBLIC_HOLIDAYS, calendar_features


def features_on(*dates: str) -> pd.DataFrame:
    return calendar_features(pd.DatetimeIndex(dates))


def test_public_holidays_in_the_data_span():
    breaks = [
        *pd.date_range("2024-04-04", "2024-04-06"),
        *pd.date_range("2024-05-01", "2024-05-05"),
        *pd.date_range("2024-06-08", "2024-06-10"),
    ]
    f = calendar_features(pd.DatetimeIndex(breaks))
    assert f.is_public_holiday.all()
    assert f.is_day_off.all()


def test_makeup_workdays_are_working_days():
    f = features_on("2024-04-07", "2024-04-28", "2024-05-11")
    assert f.is_weekend.all()  # Sunday, Sunday, Saturday
    assert f.is_makeup_workday.all()
    assert not f.is_day_off.any()


def test_ordinary_days():
    f = features_on("2024-06-15", "2024-06-12")  # a Saturday, a Wednesday
    assert f.day_of_week.tolist() == [5, 2]
    assert f.is_day_off.tolist() == [True, False]
    assert not f.is_public_holiday.any()
    assert not f.is_makeup_workday.any()


def test_test_week_has_no_special_days():
    f = calendar_features(pd.date_range("2024-06-26", "2024-07-02"))
    assert not f.is_public_holiday.any()
    assert not f.is_makeup_workday.any()
    assert f.is_day_off.sum() == 2  # just the weekend


def test_holidays_and_makeup_days_never_overlap():
    assert PUBLIC_HOLIDAYS.intersection(MAKEUP_WORKDAYS).empty
    assert (MAKEUP_WORKDAYS.day_of_week >= 5).all()


def test_series_input_keeps_its_index():
    dates = pd.Series(pd.to_datetime(["2024-05-01", "2024-05-06"]), index=[10, 20])
    f = calendar_features(dates)
    assert f.index.tolist() == [10, 20]
    assert f.is_public_holiday.tolist() == [True, False]


def test_time_of_day_is_ignored():
    f = calendar_features(pd.DatetimeIndex(["2024-05-01 15:30"]))
    assert f.is_public_holiday.iloc[0]


def test_dates_outside_2024_raise():
    with pytest.raises(ValueError, match="2024"):
        features_on("2025-01-01")
