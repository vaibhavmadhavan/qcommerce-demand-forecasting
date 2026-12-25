"""Project-wide paths and the random seed (decision D13)."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # gitignored: forecasts, metrics, tuning runs
CONFIG_DIR = PROJECT_ROOT / "configs"  # committed: chosen model settings
SEED = 20241216
