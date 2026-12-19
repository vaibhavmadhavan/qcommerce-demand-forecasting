"""Helpers for the 24-hour arrays: `hours_sale` and `hours_stock_status`.

Each row of the dataset holds one store-SKU-day with 24 hourly values (index 0 is
00:00-01:00). These helpers turn those lists into NumPy matrices of shape (n_rows, 24)
and answer the stockout questions used across the project, looking only at selling
hours 06:00-22:00 (indices 6..21), where the dataset's stockout count applies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.data.load import OUT_OF_STOCK, SELLING_HOURS

SELLING = slice(SELLING_HOURS.start, SELLING_HOURS.stop)
N_SELLING = SELLING_HOURS.stop - SELLING_HOURS.start  # 16 hours
NO_STOCKOUT = -1


def hourly_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """Stack a column of 24-value lists into an (n_rows, 24) array."""
    return np.stack(df[col].to_numpy())


def _out(status: np.ndarray) -> np.ndarray:
    """Boolean (n_rows, 16): out of stock in each selling hour."""
    return np.asarray(status)[:, SELLING] == OUT_OF_STOCK


def stockout_hours(status: np.ndarray) -> np.ndarray:
    """Number of out-of-stock selling hours per row (0-16)."""
    return _out(status).sum(axis=1)


def fully_in_stock(status: np.ndarray) -> np.ndarray:
    """True where the product never ran out between 06:00 and 22:00."""
    return stockout_hours(status) == 0


def stockout_start_hour(status: np.ndarray) -> np.ndarray:
    """Clock hour (6-21) of the first out-of-stock selling hour, or -1 if none."""
    out = _out(status)
    first = out.argmax(axis=1) + SELLING_HOURS.start
    return np.where(out.any(axis=1), first, NO_STOCKOUT)


def runs_to_close(status: np.ndarray) -> np.ndarray:
    """True where the product is out of stock in the last selling hour (21:00-22:00)."""
    return _out(status)[:, -1]


def is_contiguous(status: np.ndarray) -> np.ndarray:
    """True where the stockout hours form one unbroken block. False if no stockout."""
    out = _out(status)
    count = out.sum(axis=1)
    first = out.argmax(axis=1)
    last = N_SELLING - 1 - out[:, ::-1].argmax(axis=1)
    return (count > 0) & (last - first + 1 == count)
