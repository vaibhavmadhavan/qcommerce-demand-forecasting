"""Download FreshRetailNet-50K from Hugging Face into data/raw/.

The data is never committed. It is pinned to a fixed dataset revision so results
are reproducible; pass --revision main to fetch the latest version instead.

Usage:
    uv run python scripts/download_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Dingdong-Inc/FreshRetailNet-50K"
# Dataset version 1.0; Hugging Face commit as of 2026-12-15.
REVISION = "c374e85975c82816c495acfa904cc55ab14a47d3"
FILES = ("data/train.parquet", "data/eval.parquet")
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(out_dir: Path = DEFAULT_OUT, revision: str = REVISION) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FILES:
        cached = hf_hub_download(
            repo_id=REPO_ID, filename=name, repo_type="dataset", revision=revision
        )
        target = out_dir / Path(name).name
        if not target.exists() or target.stat().st_size != Path(cached).stat().st_size:
            target.write_bytes(Path(cached).read_bytes())
        paths.append(target)
        print(f"{target}  ({target.stat().st_size / 1e6:.1f} MB)")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--revision", default=REVISION, help="dataset commit or branch")
    args = parser.parse_args()
    download(args.out, args.revision)


if __name__ == "__main__":
    main()
