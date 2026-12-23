"""Hourly demand profiles and profile-based filling of hidden hours (decision D7).

A profile is the share of selling-hour sales (06:00-22:00, clock hours 6..21) that
falls in each hour, learned from fully in-stock days. Shares are a ratio of sums: all
clean-day sales in a group, per hour, divided by their total. That weights busy days
more than quiet ones and never divides by a single zero-sales day.

Filling hidden hours (the D7 core): each hidden hour gets the day's estimated level
times the profile's share of that hour. The level blends two estimates:

- the day's own: sales in the visible hours / the profile's share of those hours
- the series' usual level (`prior_level`), e.g. its mean on clean days

with weight w = s*mu / (s*mu + strength) on the day's own estimate, where s is the
visible share and mu the prior level. That is the gamma-Poisson posterior mean
(visible sales + strength) / (s + strength / mu): the more of the day is visible, the
more the day speaks for itself. strength = 0 gives pure day scaling; a large strength
gives the series' usual level.

Masking checks hide hours of fully in-stock days, so the fill can be compared with sales
that really happened. `mask_last_hours` hides the last k hours (the EDA §3 comparison);
the D7 check hides real stockout masks taken from partial-stockout days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcommerce.data.load import SELLING_HOURS

HOURS = list(SELLING_HOURS)  # clock hours 6..21, the profile columns
N_HOURS = len(HOURS)  # 16
SELLING = slice(SELLING_HOURS.start, SELLING_HOURS.stop)
MIN_VISIBLE_SHARE = 0.05


@dataclass(frozen=True)
class Profiles:
    """Hourly profiles for a set of groups.

    shares: one row per group, columns = clock hours 6..21, rows sum to 1.
        A group with no clean-day sales has NaN shares.
    n_days: clean days per group.
    total: clean-day selling-hour sales per group.
    """

    shares: pd.DataFrame
    n_days: pd.Series
    total: pd.Series


def selling_sales(sales: np.ndarray) -> np.ndarray:
    """The 16 selling-hour columns of an (n_rows, 24) hourly sales array."""
    return np.asarray(sales)[:, SELLING]


def hourly_profile(
    sales: np.ndarray,
    clean: np.ndarray,
    keys: pd.DataFrame | None = None,
) -> Profiles:
    """Profiles from the rows where `clean` is True, one per group of `keys`.

    sales: (n_rows, 24) hourly sales. clean: (n_rows,) bool, usually fully in stock.
    keys: (n_rows, k) group columns; None gives a single profile indexed "all".
    """
    clean = np.asarray(clean, dtype=bool)
    sums = pd.DataFrame(selling_sales(sales)[clean], columns=HOURS)
    if keys is None:
        grouped = sums.groupby(np.zeros(len(sums), dtype=int))
    else:
        key_frame = keys.loc[clean]
        grouped = sums.groupby([key_frame[c].to_numpy() for c in key_frame.columns])
    by_group = grouped.sum()
    n_days = grouped.size()
    if keys is None:
        by_group.index = n_days.index = pd.Index(["all"])
    else:
        by_group.index = by_group.index.set_names(list(keys.columns))
        n_days.index = by_group.index
    total = by_group.sum(axis=1)
    shares = by_group.div(total.where(total > 0), axis=0)
    return Profiles(shares=shares, n_days=n_days.rename("n_days"), total=total.rename("total"))


def usual_level(sales: np.ndarray, clean: np.ndarray, keys: pd.DataFrame) -> pd.Series:
    """Mean selling-hour sales per clean day, by group: a series' usual daily level."""
    clean = np.asarray(clean, dtype=bool)
    totals = pd.Series(selling_sales(sales)[clean].sum(axis=1))
    key_frame = keys.loc[clean]
    level = totals.groupby([key_frame[c].to_numpy() for c in key_frame.columns]).mean()
    level.index = level.index.set_names(list(keys.columns))
    return level.rename("usual_level")


def lookup_rows(table: pd.DataFrame | pd.Series, keys: pd.DataFrame) -> np.ndarray:
    """Values of `table` (indexed by the key columns) for each row of `keys`; NaN if absent."""
    cols = list(keys.columns)
    index = pd.MultiIndex.from_frame(keys) if len(cols) > 1 else pd.Index(keys[cols[0]])
    return table.reindex(index).to_numpy()


def first_available(*candidates: np.ndarray) -> np.ndarray:
    """Row by row, the first candidate with no NaN: a fallback chain for profiles or levels."""
    out = np.array(candidates[0], dtype=float, copy=True)
    for fallback in candidates[1:]:
        fallback = np.asarray(fallback, dtype=float)
        missing = np.isnan(out).any(axis=1) if out.ndim == 2 else np.isnan(out)
        out[missing] = fallback[missing]
    return out


def tv_distance(p: np.ndarray | pd.DataFrame, q: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Total variation distance between profiles, row by row: half the L1 distance.

    0 means identical shapes; 0.1 means 10% of sales fall in different hours.
    """
    return 0.5 * np.abs(np.asarray(p, dtype=float) - np.asarray(q, dtype=float)).sum(axis=-1)


def shrink_profile(
    own: pd.DataFrame,
    n: pd.Series,
    prior: pd.DataFrame,
    strength: float,
) -> pd.DataFrame:
    """Blend each group's own profile with its prior: w x own + (1 - w) x prior.

    w = n / (n + strength), where n measures how much data the own profile rests on
    (clean days or clean-day sales). A group with no own profile (NaN) gets the prior.
    `prior` must have the same index and columns as `own`.
    """
    if strength < 0:
        raise ValueError("strength must be non-negative")
    n = n.reindex(own.index).fillna(0).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(n > 0, n / (n + strength), 0.0)
    has_own = own.notna().all(axis=1).to_numpy()
    w = np.where(has_own, w, 0.0)[:, None]
    blended = w * own.fillna(0).to_numpy() + (1 - w) * prior.to_numpy()
    return pd.DataFrame(blended, index=own.index, columns=own.columns)


def mask_last_hours(k: np.ndarray) -> np.ndarray:
    """(n_rows, 16) bool: True in the last k selling hours of each row."""
    k = np.asarray(k)
    if ((k < 0) | (k > N_HOURS)).any():
        raise ValueError(f"k must be between 0 and {N_HOURS}")
    position = np.arange(N_HOURS)
    return position[None, :] >= (N_HOURS - k)[:, None]


def fill_hidden_hours(
    observed: np.ndarray,
    hidden: np.ndarray,
    shares: np.ndarray,
    prior_level: np.ndarray | None = None,
    strength: float = 0.0,
    min_visible_share: float = MIN_VISIBLE_SHARE,
) -> np.ndarray:
    """Estimated sales in the hidden hours of each row; 0 in visible hours.

    observed: (n_rows, 16) selling-hour sales. hidden: (n_rows, 16) bool.
    shares: (n_rows, 16) the profile to use for each row (rows sum to 1).
    prior_level: (n_rows,) the series' usual daily selling-hour sales (non-negative).
    strength: how strongly the level leans on `prior_level` (see the module docstring).

    Where the visible share is below `min_visible_share` (a full-day or near-full-day
    stockout), the day's own estimate rests on almost nothing: the level is
    `prior_level`, or NaN if none is given.
    """
    if strength < 0:
        raise ValueError("strength must be non-negative")
    observed = np.asarray(observed, dtype=float)
    hidden = np.asarray(hidden, dtype=bool)
    shares = np.asarray(shares, dtype=float)
    visible_share = np.where(hidden, 0.0, shares).sum(axis=1)
    visible_sales = np.where(hidden, 0.0, observed).sum(axis=1)
    reliable = visible_share >= min_visible_share
    with np.errstate(invalid="ignore", divide="ignore"):
        own_level = np.where(reliable, visible_sales / visible_share, np.nan)
    if prior_level is None:
        level = own_level
    else:
        mu = np.asarray(prior_level, dtype=float)
        expected_visible = visible_share * mu
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(reliable, expected_visible / (expected_visible + strength), 0.0)
        w = np.where(reliable & (strength == 0), 1.0, w)
        # Where w = 1 the prior is irrelevant, even if it is missing (0 x NaN is NaN).
        level = np.where(w == 1.0, own_level, w * np.nan_to_num(own_level) + (1 - w) * mu)
    return np.where(hidden, level[:, None] * shares, 0.0)


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Weighted absolute percentage error: total |error| / total actual."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float(np.abs(predicted - actual).sum() / actual.sum())


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Relative bias: (total predicted - total actual) / total actual. Positive = over-fill."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float((predicted.sum() - actual.sum()) / actual.sum())
