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


def stockout_end_hour(status: np.ndarray) -> np.ndarray:
    """Clock hour (6-21) of the last out-of-stock selling hour, or -1 if none."""
    out = _out(status)
    last = SELLING_HOURS.stop - 1 - out[:, ::-1].argmax(axis=1)
    return np.where(out.any(axis=1), last, NO_STOCKOUT)


def stockout_blocks(status: np.ndarray) -> np.ndarray:
    """Number of separate out-of-stock blocks within selling hours (0 if none)."""
    out = _out(status)
    starts = out & ~np.pad(out, ((0, 0), (1, 0)))[:, :-1]
    return starts.sum(axis=1)


# Day patterns, by the shape of the stockout within selling hours (06:00-22:00).
IN_STOCK = "in_stock"
SELL_OUT = "sell_out"  # one block from after 06:00 to 22:00: sold out, not restocked
MORNING_OUT = "morning_out"  # one block from 06:00, restocked before 22:00
MIDDAY_OUT = "midday_out"  # one block inside the day, restocked before 22:00
SEVERAL_BLOCKS = "several_blocks"
FULL_DAY = "full_day"
PATTERNS = [IN_STOCK, SELL_OUT, MORNING_OUT, MIDDAY_OUT, SEVERAL_BLOCKS, FULL_DAY]


def stockout_pattern(status: np.ndarray) -> np.ndarray:
    """The pattern of each day, one of PATTERNS."""
    hours = stockout_hours(status)
    blocks = stockout_blocks(status)
    start = stockout_start_hour(status)
    to_close = runs_to_close(status)
    first_hour = SELLING_HOURS.start
    return np.select(
        [
            hours == 0,
            hours == N_SELLING,
            blocks > 1,
            to_close,
            start == first_hour,
        ],
        [IN_STOCK, FULL_DAY, SEVERAL_BLOCKS, SELL_OUT, MORNING_OUT],
        default=MIDDAY_OUT,
    )


def stockout_sales_position(sales: np.ndarray, status: np.ndarray) -> pd.DataFrame:
    """Sales recorded in out-of-stock hours, split by where the hour sits.

    - `first`: the first hour of a stockout block, entered from an in-stock hour (the
      hour before, including 05:00 for a block starting at 06:00). A product that sells
      out partway through an hour records sales in it.
    - `before_restock`: the last hour of a block that is followed by an in-stock
      selling hour (a restock partway through the hour). A one-hour block counts as
      `first`.
    - `interior`: any other out-of-stock selling hour.
    - `night`: out-of-stock hours outside 06:00-22:00.

    Returns one row per input row with the sales in each position.
    """
    sales = np.asarray(sales, dtype=float)
    out24 = np.asarray(status) == OUT_OF_STOCK
    lo, hi = SELLING_HOURS.start, SELLING_HOURS.stop
    out = out24[:, lo:hi]
    prev_out = out24[:, lo - 1 : hi - 1]
    next_out = np.concatenate([out24[:, lo + 1 : hi], np.ones((len(out24), 1), bool)], axis=1)
    first = out & ~prev_out
    before_restock = out & ~next_out & ~first
    interior = out & ~first & ~before_restock
    sel = sales[:, lo:hi]
    night = out24.copy()
    night[:, lo:hi] = False
    return pd.DataFrame(
        {
            "first": np.where(first, sel, 0).sum(axis=1),
            "before_restock": np.where(before_restock, sel, 0).sum(axis=1),
            "interior": np.where(interior, sel, 0).sum(axis=1),
            "night": np.where(night, sales, 0).sum(axis=1),
        }
    )


def sales_before(sales: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Selling-hour sales from 06:00 up to (not including) clock hour `hour`, per row."""
    hour = np.asarray(hour)
    sel = np.asarray(sales, dtype=float)[:, SELLING]
    cum = np.concatenate([np.zeros((len(sel), 1)), sel.cumsum(axis=1)], axis=1)
    position = np.clip(hour - SELLING_HOURS.start, 0, N_SELLING)
    return cum[np.arange(len(sel)), position]
