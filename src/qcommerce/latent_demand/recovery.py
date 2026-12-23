"""Hourly-profile recovery of demand hidden by stockouts, with the settings from EDA §3.

Settings (D7, accepted 2026-12-23, docs/decisions.md):

- Profile: each series x day type profile, shrunk towards its product x day type
  profile with weight n / (n + SHRINK_STRENGTH) on its own (n = clean days).
  Fallbacks: product x day type, management group x day type, global.
- Day level: blend of the day's visible-hour estimate and the series' usual level
  (mean clean-day selling-hour sales), with strength BLEND_STRENGTH (see
  `profiles.fill_hidden_hours`). Fallbacks for the usual level: the series on any
  clean day, then the series over every day of the fit period.
- Recovered demand in a stockout hour is the larger of the recorded sales and the fill,
  so recorded sales are never reduced. Only selling hours (06:00-22:00) are recovered.

`fit` selects the days to learn from (clean days in a fit window). Day type comes from
the corrected calendar (`qcommerce.data.calendar`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.data.calendar import calendar_features
from qcommerce.data.hourly import fully_in_stock
from qcommerce.data.load import DATE_COL, OUT_OF_STOCK, SERIES_KEYS
from qcommerce.latent_demand.profiles import (
    HOURS,
    SELLING,
    fill_hidden_hours,
    first_available,
    hourly_profile,
    lookup_rows,
    selling_sales,
    shrink_profile,
    usual_level,
)

SHRINK_STRENGTH = 10.0
BLEND_STRENGTH = 2.0
GROUP_COL = "management_group_id"


def _with_day_type(df: pd.DataFrame) -> pd.DataFrame:
    if "day_off" in df.columns:
        return df
    return df.assign(day_off=calendar_features(df[DATE_COL]).is_day_off.to_numpy())


def profile_rows(
    df: pd.DataFrame,
    sales: np.ndarray,
    fit: np.ndarray,
    shrink_strength: float = SHRINK_STRENGTH,
) -> np.ndarray:
    """The recovery profile for every row of `df`, shape (n_rows, 16)."""
    df = _with_day_type(df)
    series_cols = [*SERIES_KEYS, "day_off"]
    product_cols = ["product_id", "day_off"]
    group_cols = [GROUP_COL, "day_off"]

    own = hourly_profile(sales, fit, df[series_cols])
    product = hourly_profile(sales, fit, df[product_cols])
    group = hourly_profile(sales, fit, df[group_cols])
    overall = hourly_profile(sales, fit).shares.to_numpy()

    keys = own.shares.index.to_frame(index=False).join(
        df.groupby(SERIES_KEYS)[GROUP_COL].first(), on=SERIES_KEYS
    )
    prior = first_available(
        lookup_rows(product.shares, keys[product_cols]),
        lookup_rows(group.shares, keys[group_cols]),
        np.repeat(overall, len(keys), axis=0),
    )
    prior = pd.DataFrame(prior, index=own.shares.index, columns=HOURS)
    shrunk = shrink_profile(own.shares, own.n_days, prior, shrink_strength)
    return first_available(
        lookup_rows(shrunk, df[series_cols]),
        lookup_rows(product.shares, df[product_cols]),
        lookup_rows(group.shares, df[group_cols]),
        np.repeat(overall, len(df), axis=0),
    )


def usual_levels(
    df: pd.DataFrame,
    sales: np.ndarray,
    fit: np.ndarray,
    period: str | None = None,
) -> np.ndarray:
    """The series' usual daily selling-hour sales for every row of `df`.

    period: optional column of `df` (e.g. a 30-day block) to learn a separate level
    per period, for describing data with a trend. Leave None for forecasting folds.
    """
    df = _with_day_type(df)
    extra = [period] if period else []
    fit = np.asarray(fit, dtype=bool)
    dates = df[DATE_COL]
    fit_period = ((dates >= dates[fit].min()) & (dates <= dates[fit].max())).to_numpy()
    candidates = [
        lookup_rows(usual_level(sales, fit, df[cols]), df[cols])
        for cols in (
            [*SERIES_KEYS, "day_off", *extra],
            [*SERIES_KEYS, *extra],
            [*SERIES_KEYS, "day_off"],
        )
    ]
    candidates.append(lookup_rows(usual_level(sales, fit_period, df[SERIES_KEYS]), df[SERIES_KEYS]))
    return first_available(*candidates)


def hidden_demand(
    df: pd.DataFrame,
    sales: np.ndarray,
    status: np.ndarray,
    fit: np.ndarray | None = None,
    strength: float = BLEND_STRENGTH,
    period: str | None = None,
) -> np.ndarray:
    """Demand hidden by stockouts in each row's selling hours: recovered minus recorded.

    fit: days to learn from; default all fully in-stock rows of `df`.
    """
    df = _with_day_type(df)
    if fit is None:
        fit = fully_in_stock(status)
    shares = profile_rows(df, sales, fit)
    mu = usual_levels(df, sales, fit, period=period)
    observed = selling_sales(sales)
    hidden = np.asarray(status)[:, SELLING] == OUT_OF_STOCK
    fill = fill_hidden_hours(observed, hidden, shares, prior_level=mu, strength=strength)
    return np.where(hidden, np.maximum(fill - observed, 0.0), 0.0).sum(axis=1)
