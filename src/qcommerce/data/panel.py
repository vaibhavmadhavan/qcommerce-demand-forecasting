"""Daily data as dense series x day matrices.

Every series has every day (data.md), so daily columns reshape into (n_series, n_days)
matrices. Lags and rolling means then become array slices instead of group-bys.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcommerce.data.load import DATE_COL, SERIES_KEYS


@dataclass(frozen=True)
class Panel:
    series: pd.DataFrame  # one row per series, in matrix row order: keys + static columns
    dates: pd.DatetimeIndex  # matrix column order, consecutive days
    values: dict[str, np.ndarray]  # column -> (n_series, n_days)

    @classmethod
    def from_frame(
        cls, df: pd.DataFrame, columns: list[str], static: list[str] | tuple[str, ...] = ()
    ) -> Panel:
        """Build from rows sorted by series and date (as `load_split` returns them).

        Raises if any series is missing a day, since the reshape would then misalign.
        """
        dates = pd.DatetimeIndex(np.sort(df[DATE_COL].unique()))
        n_days = len(dates)
        if len(df) % n_days:
            raise ValueError("series do not all have every day")
        n_series = len(df) // n_days
        grid = df[DATE_COL].to_numpy().reshape(n_series, n_days)
        if not (grid == dates.to_numpy()).all():
            raise ValueError("rows must be sorted by series and date, with every day present")
        if (dates[1:] - dates[:-1] != pd.Timedelta(days=1)).any():
            raise ValueError("dates have gaps")
        first = df.iloc[::n_days]
        series = first[[*SERIES_KEYS, *static]].reset_index(drop=True)
        if series.duplicated(SERIES_KEYS).any():
            raise ValueError("rows must be sorted by series and date")
        values = {c: df[c].to_numpy(dtype=float).reshape(n_series, n_days) for c in columns}
        return cls(series, dates, values)

    @property
    def n_series(self) -> int:
        return len(self.series)

    def day(self, date: pd.Timestamp) -> int:
        """Column index of a date."""
        position = self.dates.get_indexer([pd.Timestamp(date)])[0]
        if position < 0:
            raise KeyError(f"{date} is not in the panel")
        return int(position)
