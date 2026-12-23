import numpy as np
import pandas as pd
import pytest

from qcommerce.data.hourly import (
    NO_STOCKOUT,
    fully_in_stock,
    hourly_matrix,
    is_contiguous,
    runs_to_close,
    sales_before,
    stockout_blocks,
    stockout_end_hour,
    stockout_hours,
    stockout_pattern,
    stockout_sales_position,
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


def test_stockout_end_hour():
    assert stockout_end_hour(CASES).tolist() == [NO_STOCKOUT, 21, 21, 21, NO_STOCKOUT, 10]


def test_stockout_blocks():
    assert stockout_blocks(CASES).tolist() == [0, 1, 1, 2, 0, 1]


def test_stockout_pattern():
    extra = np.array(
        [
            day([0, 1, 2, 3, 4, 5, 6, 7, 8]),  # 6: out overnight and at opening, restocked 09:00
            day([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),  # 7: back at 21:00
        ]
    )
    patterns = stockout_pattern(np.vstack([CASES, extra])).tolist()
    assert patterns == [
        "in_stock",
        "full_day",
        "sell_out",
        "several_blocks",
        "in_stock",
        "midday_out",
        "morning_out",
        "morning_out",
    ]


def sales_day(hour_sales: dict[int, float]) -> list[float]:
    s = [0.0] * 24
    for h, v in hour_sales.items():
        s[h] = v
    return s


def test_stockout_sales_position():
    status = np.array(
        [
            day(list(range(15, 22))),  # sell-out at 15:00
            day([9, 10, 11]),  # out 09:00-12:00, restocked at 12:00
            day([0, 1, 2, 3, 4, 5, 6, 7]),  # out overnight, restocked at 08:00
            day([13]),  # one-hour block
        ]
    )
    sales = np.array(
        [
            sales_day({15: 0.4, 18: 0.1, 22: 0.5}),  # 22:00 is not a stockout hour here
            sales_day({9: 0.2, 10: 0.3, 11: 0.6}),
            sales_day({3: 0.1, 6: 0.2, 7: 0.3}),
            sales_day({13: 0.7}),
        ]
    )
    pos = stockout_sales_position(sales, status)
    assert pos["first"].tolist() == pytest.approx([0.4, 0.2, 0.0, 0.7])
    assert pos["before_restock"].tolist() == pytest.approx([0.0, 0.6, 0.3, 0.0])
    # 06:00 continues a night stockout, so it is interior, not a fresh sell-out.
    assert pos["interior"].tolist() == pytest.approx([0.1, 0.3, 0.2, 0.0])
    assert pos["night"].tolist() == pytest.approx([0.0, 0.0, 0.1, 0.0])


def test_sales_before():
    sales = np.array([sales_day({5: 9.0, 6: 1.0, 7: 2.0, 8: 4.0, 21: 8.0})] * 4)
    hours = np.array([6, 8, 9, 22])
    # Night sales (05:00) never count; hour 22 means all selling hours.
    assert sales_before(sales, hours).tolist() == [0.0, 3.0, 7.0, 15.0]
