import numpy as np
import pandas as pd

from qcommerce.data.outages import full_day_runs, run_length


def frame(flags_by_series: dict[int, str]) -> tuple[pd.DataFrame, np.ndarray]:
    """One series per entry; each character is a day: 'X' = full-day stockout."""
    rows, flags = [], []
    for store, pattern in flags_by_series.items():
        for i, ch in enumerate(pattern):
            rows.append(
                {
                    "store_id": store,
                    "product_id": 1,
                    "dt": pd.Timestamp("2024-04-01") + pd.Timedelta(days=i),
                }
            )
            flags.append(ch == "X")
    return pd.DataFrame(rows), np.array(flags)


def test_runs_are_found_per_series():
    df, full = frame({0: ".XX.XXX", 1: "X......"})
    runs = full_day_runs(df, full)
    assert runs[["store_id", "length"]].values.tolist() == [[0, 2], [0, 3], [1, 1]]
    assert runs.start.tolist() == [
        pd.Timestamp("2024-04-02"),
        pd.Timestamp("2024-04-05"),
        pd.Timestamp("2024-04-01"),
    ]


def test_runs_do_not_merge_across_series():
    df, full = frame({0: "....XX", 1: "XX...."})
    runs = full_day_runs(df, full)
    assert runs.length.tolist() == [2, 2]
    assert runs.at_last_day.tolist() == [True, False]
    assert runs.at_first_day.tolist() == [False, True]


def test_run_length_per_row():
    df, full = frame({0: ".XX.XXX", 1: "X......"})
    assert run_length(df, full).tolist() == [0, 2, 2, 0, 3, 3, 3, 1, 0, 0, 0, 0, 0, 0]


def test_no_full_days():
    df, full = frame({0: "....", 1: "...."})
    assert full_day_runs(df, full).empty
    assert run_length(df, full).tolist() == [0] * 8
