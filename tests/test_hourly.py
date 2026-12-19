import numpy as np
import pandas as pd

from qcommerce.data.hourly import (
    NO_STOCKOUT,
    fully_in_stock,
    hourly_matrix,
    is_contiguous,
    runs_to_close,
    stockout_hours,
    stockout_start_hour,
)


def day(out_hours: list[int]) -> list[int]:
    """A 24-hour status array with 1 (out of stock) in the given clock hours."""
    status = [0] * 24
    for h in out_hours:
        status[h] = 1
    return status


# One row per case, in this order:
CASES = np.array(
    [
        day([]),  # 0: always in stock
        day(list(range(24))),  # 1: out of stock all day
        day(list(range(15, 22))),  # 2: sells out at 15:00, stays out to close
        day([10, 11, 18, 19, 20, 21]),  # 3: short gap mid-morning, then sells out at 18:00
        day([0, 1, 2, 3, 4, 5, 22, 23]),  # 4: only night hours flagged
        day([9, 10]),  # 5: brief stockout, restocked before close
    ]
)


def test_stockout_hours_counts_selling_hours_only():
    assert stockout_hours(CASES).tolist() == [0, 16, 7, 6, 0, 2]


def test_fully_in_stock_ignores_night_flags():
    assert fully_in_stock(CASES).tolist() == [True, False, False, False, True, False]


def test_stockout_start_hour():
    expected = [NO_STOCKOUT, 6, 15, 10, NO_STOCKOUT, 9]
    assert stockout_start_hour(CASES).tolist() == expected


def test_runs_to_close():
    assert runs_to_close(CASES).tolist() == [False, True, True, True, False, False]


def test_is_contiguous():
    assert is_contiguous(CASES).tolist() == [False, True, True, False, False, True]


def test_hourly_matrix_stacks_list_column():
    df = pd.DataFrame({"hours_stock_status": [day([]), day([15])]})
    m = hourly_matrix(df, "hours_stock_status")
    assert m.shape == (2, 24)
    assert m[1, 15] == 1
