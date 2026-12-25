"""Time-based splits. Nothing here ever shuffles rows across time.

Protocol:
- **Test:** the official `eval` split (7 days after the training period). Used only
  for final results.
- **Validation:** rolling-origin backtest folds inside the `train` split. Each fold
  fits on every day up to `fit_end` and scores the next `horizon` days.

Features for a fold must be built only from data dated on or before `fit_end`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from qcommerce.data.load import DATE_COL

ONE_DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Fold:
    fit_end: pd.Timestamp  # last day the model may see
    val_start: pd.Timestamp
    val_end: pd.Timestamp  # inclusive

    def __post_init__(self) -> None:
        if not self.fit_end < self.val_start <= self.val_end:
            raise ValueError(f"invalid fold: {self}")

    @property
    def label(self) -> str:
        """The fold's name: its last fit day, e.g. '2024-05-14'. A fold that is in both
        the tuning and the final set (D9) has one name."""
        return self.fit_end.strftime("%Y-%m-%d")


def backtest_folds(
    dates: pd.Series | pd.DatetimeIndex,
    horizon: int = 7,
    n_folds: int = 3,
    step: int | None = None,
    min_fit_days: int = 28,
) -> list[Fold]:
    """Rolling-origin folds ending at the last date, returned oldest first.

    The last fold validates on the final `horizon` days; each earlier fold moves back
    by `step` days (default: `horizon`, so validation windows do not overlap).
    """
    if horizon < 1 or n_folds < 1:
        raise ValueError("horizon and n_folds must be at least 1")
    step = horizon if step is None else step
    if step < 1:
        raise ValueError("step must be at least 1")

    unique = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).unique())).sort_values()
    first, last = unique[0], unique[-1]
    expected = pd.date_range(first, last, freq="D")
    if len(unique) != len(expected):
        raise ValueError("dates have gaps; backtest_folds expects one row per calendar day")

    folds = []
    for i in range(n_folds):
        val_end = last - i * step * ONE_DAY
        val_start = val_end - (horizon - 1) * ONE_DAY
        fit_end = val_start - ONE_DAY
        if (fit_end - first).days + 1 < min_fit_days:
            raise ValueError(
                f"fold {i} would leave fewer than {min_fit_days} fit days; "
                "reduce n_folds, horizon or step"
            )
        folds.append(Fold(fit_end, val_start, val_end))
    return folds[::-1]


# Fold sets (D9): the last 3 weeks for tuning, the last 6 for the final comparison.
FOLD_SETS = {"tuning": 3, "final": 6}


def fold_set(dates: pd.Series | pd.DatetimeIndex, name: str) -> list[Fold]:
    """The named fold set ('tuning' or 'final') over the training dates."""
    if name not in FOLD_SETS:
        raise ValueError(f"unknown fold set {name!r}; choose from {sorted(FOLD_SETS)}")
    return backtest_folds(dates, n_folds=FOLD_SETS[name])


def split_frame(
    df: pd.DataFrame, fold: Fold, date_col: str = DATE_COL
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (fit, validation) rows for a fold."""
    dates = df[date_col]
    fit = df[dates <= fold.fit_end]
    val = df[(dates >= fold.val_start) & (dates <= fold.val_end)]
    return fit, val
