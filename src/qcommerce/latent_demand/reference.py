"""Demand used to score forecasts, in the two views of decision D6.

- **In-stock view:** days with no stockout hour from 06:00 to 22:00. Recorded sales are
  the demand; no assumptions are needed.
- **All-days view:** every day, with demand on stockout days estimated by the reference
  recovery (the D7 method, fitted only on the fold's fit window and never tuned).
  Full-day stockouts in runs of 7+ days are left out: the product was not being
  supplied, so there is no demand to estimate (D8).

The yardstick is not a model input, so it may look at the whole validation week and,
for outage runs, at the whole split.
"""

from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qcommerce.data import calendar, hourly, outages, segments
from qcommerce.data.hourly import N_SELLING, fully_in_stock, stockout_hours
from qcommerce.data.load import DATE_COL, PROCESSED_DIR, SERIES_KEYS, load_split
from qcommerce.data.outages import run_length
from qcommerce.data.segments import day_type, is_promotion_day
from qcommerce.data.splits import Fold
from qcommerce.latent_demand import profiles, recovery
from qcommerce.latent_demand.recovery import hidden_demand

LONG_OUTAGE_DAYS = 7  # D8
SCORING_DIR = PROCESSED_DIR / "scoring"
COLUMNS = [
    *SERIES_KEYS,
    DATE_COL,
    "fold",
    "sales",
    "in_stock",
    "demand_all_days",
    "long_outage",
    "is_promotion_day",
    "day_type",
]


def scoring_demand(
    df: pd.DataFrame, sales: np.ndarray, status: np.ndarray, fold: Fold
) -> pd.DataFrame:
    """One row per series and day of the fold's validation week, with the demand in both views.

    df: the training split from `load_split`, sorted by series and date, holding at least
        `sale_amount`, `discount`, `activity_flag`, `holiday_flag` and
        `management_group_id`. sales, status: its (n_rows, 24) hourly arrays.

    `demand_all_days` is NaN on long-outage days, which the all-days view leaves out.
    """
    dates = df[DATE_COL]
    upto = (dates <= fold.val_end).to_numpy()
    val = ((dates >= fold.val_start) & (dates <= fold.val_end)).to_numpy()
    if not val.any():
        raise ValueError(f"no rows in the validation week of fold {fold.label}")

    in_stock = fully_in_stock(status)
    full_day = stockout_hours(status) == N_SELLING
    long_outage = run_length(df, full_day) >= LONG_OUTAGE_DAYS  # over the whole split

    sub = df[upto].reset_index(drop=True)
    fit = in_stock[upto] & (sub[DATE_COL] <= fold.fit_end).to_numpy()
    hidden = hidden_demand(sub, sales[upto], status[upto], fit=fit)

    keep = val[upto]
    week = sub[keep].reset_index(drop=True)
    out = week[[*SERIES_KEYS, DATE_COL]].copy()
    out["fold"] = fold.label
    out["sales"] = week["sale_amount"].to_numpy()
    out["in_stock"] = in_stock[val]
    out["long_outage"] = long_outage[val]
    out["demand_all_days"] = np.where(out["long_outage"], np.nan, out["sales"] + hidden[keep])
    out["is_promotion_day"] = is_promotion_day(week).to_numpy()
    out["day_type"] = day_type(week).to_numpy()
    return out[COLUMNS]


def code_version() -> str:
    """A fingerprint of the code that builds the scoring demand, stored with each cached file.

    A cached file built by different code is rebuilt instead of reused.
    """
    modules = [calendar, hourly, outages, segments, profiles, recovery]
    source = "".join(inspect.getsource(m) for m in modules)
    source += inspect.getsource(scoring_demand)
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def read_cached(fold: Fold) -> pd.DataFrame | None:
    """The cached scoring demand for a fold, or None if missing or built by other code."""
    path = SCORING_DIR / f"{fold.label}.parquet"
    if not path.exists():
        return None
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    if meta.get(b"code_version", b"").decode() != code_version():
        return None
    return table.to_pandas()


def write_cached(frame: pd.DataFrame, fold: Fold) -> None:
    SCORING_DIR.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    meta = dict(table.schema.metadata or {}) | {b"code_version": code_version().encode()}
    pq.write_table(table.replace_schema_metadata(meta), SCORING_DIR / f"{fold.label}.parquet")


def load_scoring_demand(folds: list[Fold]) -> pd.DataFrame:
    """Scoring demand for the folds, from the cache where possible.

    Missing folds are built from the training split (loaded once) and cached.
    """
    frames = {fold.label: read_cached(fold) for fold in folds}
    missing = [fold for fold in folds if frames[fold.label] is None]
    if missing:
        columns = [
            "sale_amount",
            "hours_sale",
            "hours_stock_status",
            "discount",
            "activity_flag",
            "holiday_flag",
            "management_group_id",
        ]
        df = load_split("train", columns=columns)
        sales = hourly.hourly_matrix(df, "hours_sale")
        status = hourly.hourly_matrix(df, "hours_stock_status")
        df = df.drop(columns=["hours_sale", "hours_stock_status"])
        for fold in missing:
            frame = scoring_demand(df, sales, status, fold)
            write_cached(frame, fold)
            frames[fold.label] = frame
    return pd.concat([frames[fold.label] for fold in folds], ignore_index=True)
