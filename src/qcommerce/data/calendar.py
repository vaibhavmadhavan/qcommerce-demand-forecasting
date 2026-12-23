"""Calendar features from the date and China's official 2024 holiday schedule.

The raw `holiday_flag` marks weekends and public holidays but is wrong on makeup
working days (weekend days worked under the holiday schedule), so model features are
derived here instead (see docs/data.md, handling rules). `holiday_flag` itself stays
the D10 day-type segment, because its errors fall outside every scored week.

The schedule is the State Council notice for 2024. Dates outside 2024 raise an error
rather than silently returning ordinary-day features.
"""

from __future__ import annotations

import pandas as pd

YEAR = 2024


def _days(*ranges: tuple[str, str]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        sorted(d for start, end in ranges for d in pd.date_range(start, end, freq="D"))
    )


# Official days off in each holiday break, including weekend days inside the break.
PUBLIC_HOLIDAYS = _days(
    ("2024-01-01", "2024-01-01"),  # New Year
    ("2024-02-10", "2024-02-17"),  # Spring Festival
    ("2024-04-04", "2024-04-06"),  # Qingming
    ("2024-05-01", "2024-05-05"),  # Labour Day
    ("2024-06-08", "2024-06-10"),  # Dragon Boat (10 Jun, joined to the weekend)
    ("2024-09-15", "2024-09-17"),  # Mid-Autumn
    ("2024-10-01", "2024-10-07"),  # National Day
)

# Weekend days that were official working days.
MAKEUP_WORKDAYS = pd.DatetimeIndex(
    [
        "2024-02-04",
        "2024-02-18",
        "2024-04-07",
        "2024-04-28",
        "2024-05-11",
        "2024-09-14",
        "2024-09-29",
        "2024-10-12",
    ]
)


def calendar_features(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features for each date, aligned with the input.

    Columns:
    - `day_of_week`: 0 = Monday ... 6 = Sunday
    - `is_weekend`: Saturday or Sunday
    - `is_public_holiday`: an official day off in a holiday break
    - `is_makeup_workday`: a weekend day worked under the holiday schedule
    - `is_day_off`: a weekend or public holiday that is not a makeup working day
    """
    index = dates.index if isinstance(dates, pd.Series) else None
    days = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if (days.year != YEAR).any():
        raise ValueError(f"calendar_features only covers {YEAR}")

    day_of_week = days.day_of_week
    is_weekend = day_of_week >= 5
    is_public_holiday = days.isin(PUBLIC_HOLIDAYS)
    is_makeup_workday = days.isin(MAKEUP_WORKDAYS)
    return pd.DataFrame(
        {
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_public_holiday": is_public_holiday,
            "is_makeup_workday": is_makeup_workday,
            "is_day_off": (is_weekend | is_public_holiday) & ~is_makeup_workday,
        },
        index=index,
    )
