"""Segment membership for reporting results (decision D10 in docs/decisions.md).

Series-level segments (volume tier, stockout exposure, cold start) are computed from
the fit window only: rows dated after `fit_end` never change membership. Day-level
segments (promotion, day type) describe each store-SKU-day from its own row.

Series-level functions return a Series indexed by (store_id, product_id).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.data.load import DATE_COL, SELLING_HOURS, SERIES_KEYS

N_SELLING_HOURS = len(SELLING_HOURS)
VOLUME_TIERS = ["low", "mid", "high"]
HIGH_EXPOSURE_QUANTILE = 0.75
COLD_START_FRACTION = 0.1
COLD_START_SEED = 20241216  # fixed and recorded (D13)


def _fit_rows(df: pd.DataFrame, fit_end: pd.Timestamp) -> pd.DataFrame:
    return df[df[DATE_COL] <= pd.Timestamp(fit_end)]


def volume_tier(df: pd.DataFrame, fit_end: pd.Timestamp) -> pd.Series:
    """Terciles of mean daily `sale_amount` over the fit window: low, mid or high."""
    mean_sales = _fit_rows(df, fit_end).groupby(SERIES_KEYS)["sale_amount"].mean()
    return pd.qcut(mean_sales, 3, labels=VOLUME_TIERS).rename("volume_tier")


def stockout_rate(df: pd.DataFrame, fit_end: pd.Timestamp) -> pd.Series:
    """Share of selling hours (06:00-22:00) out of stock over the fit window."""
    hours = _fit_rows(df, fit_end).groupby(SERIES_KEYS)["stock_hour6_22_cnt"].mean()
    return (hours / N_SELLING_HOURS).rename("stockout_rate")


def stockout_exposure(df: pd.DataFrame, fit_end: pd.Timestamp) -> pd.Series:
    """True for the top quarter of series by stockout rate over the fit window."""
    rate = stockout_rate(df, fit_end)
    return (rate > rate.quantile(HIGH_EXPOSURE_QUANTILE)).rename("high_stockout_exposure")


def is_promotion_day(df: pd.DataFrame) -> pd.Series:
    """True where the row has a discount below full price or a promotion running.

    A discount of 0 is a missing price ratio (EDA §7), not a promotion.
    """
    discounted = (df["discount"] > 0.0) & (df["discount"] < 1.0)
    return (discounted | (df["activity_flag"] == 1)).rename("is_promotion_day")


def day_type(df: pd.DataFrame) -> pd.Series:
    """'day_off' where `holiday_flag` = 1 (weekends and public holidays), else 'working'.

    D10 keeps the raw flag: its known errors (28 April, 11 May) fall before the first
    scored week. Model features use `qcommerce.data.calendar` instead.
    """
    labels = np.where(df["holiday_flag"] == 1, "day_off", "working")
    return pd.Series(labels, index=df.index, name="day_type")


def cold_start_series(
    df: pd.DataFrame,
    fraction: float = COLD_START_FRACTION,
    seed: int = COLD_START_SEED,
) -> pd.Series:
    """True for every series of a fixed random sample of products, used to simulate cold start.

    Whole products are sampled (D10), so a "new" product has no history in any store and a
    model cannot borrow it from the same product elsewhere. The sample depends only on the
    set of products and the seed, not on row order.
    """
    series = pd.MultiIndex.from_frame(df[SERIES_KEYS].drop_duplicates().sort_values(SERIES_KEYS))
    products = np.sort(series.get_level_values("product_id").unique())
    n_chosen = round(fraction * len(products))
    chosen = np.random.default_rng(seed).choice(products, size=n_chosen, replace=False)
    flags = series.get_level_values("product_id").isin(chosen)
    return pd.Series(flags, index=series, name="cold_start")
