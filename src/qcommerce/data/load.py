"""Load FreshRetailNet-50K from the Parquet files written by scripts/download_data.py.

One row is one store-SKU-day. `hours_sale` and `hours_stock_status` hold 24 hourly
values (index 0 = 00:00-01:00). In `hours_stock_status`, 1 means out of stock.
`sale_amount` is globally normalized by the dataset authors (not raw units).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"
PROCESSED_DIR = DATA_DIR.parent / "processed"
DATASET_REPO = "Dingdong-Inc/FreshRetailNet-50K"
# Dataset version 1.0: the Hugging Face commit as of 2026-12-15. Recorded with every result (D13).
DATASET_REVISION = "c374e85975c82816c495acfa904cc55ab14a47d3"

SERIES_KEYS = ["store_id", "product_id"]
DATE_COL = "dt"
OUT_OF_STOCK = 1
# stock_hour6_22_cnt counts out-of-stock hours 06:00-22:00, i.e. hourly indices 6..21.
SELLING_HOURS = range(6, 22)


def load_split(
    split: Literal["train", "eval"],
    columns: list[str] | None = None,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Load one split, with `dt` parsed to datetime and rows sorted by series and date."""
    path = data_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `uv run python scripts/download_data.py` first."
        )
    if columns is not None:
        columns = list(dict.fromkeys([*SERIES_KEYS, DATE_COL, *columns]))
    df = pd.read_parquet(path, columns=columns)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    return df.sort_values([*SERIES_KEYS, DATE_COL], ignore_index=True)
