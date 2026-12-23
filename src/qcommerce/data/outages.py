"""Runs of consecutive full-day stockouts per series.

A full-day stockout is a store-SKU-day out of stock in all 16 selling hours. Several in
a row may mean the product was not supplied at all, or was delisted, rather than sold
out; those days need their own handling rule (docs/data.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.data.load import DATE_COL, SERIES_KEYS

ONE_DAY = pd.Timedelta(days=1)


def _run_ids(df: pd.DataFrame, full_day: np.ndarray) -> np.ndarray:
    """A run id for each full-day row (consecutive days of one series), -1 elsewhere."""
    keys = df[SERIES_KEYS].to_numpy()
    dates = df[DATE_COL].to_numpy()
    full_day = np.asarray(full_day, dtype=bool)
    same_series = np.r_[False, (keys[1:] == keys[:-1]).all(axis=1)]
    next_day = np.r_[False, (dates[1:] - dates[:-1]) == np.timedelta64(1, "D")]
    continues = full_day & np.r_[False, full_day[:-1]] & same_series & next_day
    starts = full_day & ~continues
    ids = np.cumsum(starts) - 1
    return np.where(full_day, ids, -1)


def full_day_runs(df: pd.DataFrame, full_day: np.ndarray) -> pd.DataFrame:
    """One row per run of consecutive full-day stockouts.

    df: rows sorted by series and date (as `load_split` returns them), with the series
    keys and `dt`. full_day: bool per row. Returns the series keys, `start`, `end`,
    `length` in days, and whether the run touches the first or last date in `df`.
    """
    ids = _run_ids(df, full_day)
    rows = ids >= 0
    runs = (
        df.loc[rows, [*SERIES_KEYS, DATE_COL]]
        .assign(run=ids[rows])
        .groupby("run")
        .agg(
            store_id=("store_id", "first"),
            product_id=("product_id", "first"),
            start=(DATE_COL, "min"),
            end=(DATE_COL, "max"),
            length=(DATE_COL, "size"),
        )
        .reset_index(drop=True)
    )
    runs["at_first_day"] = runs["start"] == df[DATE_COL].min()
    runs["at_last_day"] = runs["end"] == df[DATE_COL].max()
    return runs


def run_length(df: pd.DataFrame, full_day: np.ndarray) -> np.ndarray:
    """For each row, the length of the full-day run it belongs to (0 if not full day)."""
    ids = _run_ids(df, full_day)
    in_run = ids >= 0
    lengths = np.bincount(ids[in_run], minlength=1)
    return np.where(in_run, lengths[np.where(in_run, ids, 0)], 0)
