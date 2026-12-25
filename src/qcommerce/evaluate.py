"""Score forecasts against the D6 demand views; write the metrics table and comparisons.

    uv run python -m qcommerce.evaluate                    # every model with forecasts
    uv run python -m qcommerce.evaluate --compare lightgbm seasonal_naive

The metrics table (artifacts/metrics/results.parquet for the final folds) has one row per
model, fold, view, cost ratio, horizon scope and segment value (docs/pipeline.md,
section 5). Rows with fold = "all" pool the fold set's weeks. A comparison applies the
D11 rule overall (3% margin) and within each segment value (5% margin).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from qcommerce.data.load import DATE_COL, SERIES_KEYS, load_split
from qcommerce.data.segments import stockout_exposure, volume_tier
from qcommerce.data.splits import FOLD_SETS, Fold, fold_set
from qcommerce.decision.compare import SEGMENT_MARGIN, d11_verdict
from qcommerce.decision.metrics import score_rows, summarise
from qcommerce.decision.newsvendor import COST_RATIOS, HEADLINE_COST_RATIO
from qcommerce.latent_demand.reference import load_scoring_demand
from qcommerce.run import FORECAST_DIR, forecast_path
from qcommerce.settings import ARTIFACTS_DIR
from qcommerce.tracking import tracked_run

METRICS_DIR = ARTIFACTS_DIR / "metrics"
VIEWS = ("in_stock", "all_days")
# Segment name -> column of the scored rows (D10). Cold start comes in Milestone 3.
SEGMENTS = {
    "volume_tier": "volume_tier",
    "stockout_exposure": "stockout_exposure",
    "category": "management_group_id",
    "promotion": "promotion",
    "day_type": "day_type",
}
KEYS = ["model", "treatment", "view", "cost_ratio", "horizons"]


def series_segments(daily: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    """Series-level D10 segments per fold, from each fold's fit window only."""
    category = daily.groupby(SERIES_KEYS)["management_group_id"].first()
    frames = []
    for fold in folds:
        tier = volume_tier(daily, fold.fit_end).astype(str)
        exposure = stockout_exposure(daily, fold.fit_end).map({True: "high", False: "rest"})
        frame = pd.DataFrame(
            {"volume_tier": tier, "stockout_exposure": exposure, "management_group_id": category}
        )
        frames.append(frame.reset_index().assign(fold=fold.label))
    out = pd.concat(frames, ignore_index=True)
    out["management_group_id"] = out["management_group_id"].astype(str)
    return out


def load_forecasts(model: str, folds: list[Fold]) -> pd.DataFrame:
    missing = [f.label for f in folds if not forecast_path(model, f).exists()]
    if missing:
        raise FileNotFoundError(
            f"no {model} forecasts for folds {missing}; run "
            f"`uv run python -m qcommerce.run {model}` first"
        )
    return pd.concat([pd.read_parquet(forecast_path(model, f)) for f in folds], ignore_index=True)


def scored_views(
    forecasts: pd.DataFrame, demand: pd.DataFrame, segments: pd.DataFrame
) -> pd.DataFrame:
    """Forecast rows joined with their demand, one row per forecast and view.

    In-stock view: days with no stockout hour, scored on recorded sales. All-days view:
    every day except long outages, scored on sales plus the reference recovery.
    """
    keys = [*SERIES_KEYS, DATE_COL, "fold"]
    merged = forecasts.merge(demand, on=keys, how="left", validate="one_to_one")
    if merged["sales"].isna().any():
        raise ValueError("some forecast rows have no scoring demand")
    merged = merged.merge(segments, on=[*SERIES_KEYS, "fold"], how="left", validate="many_to_one")
    merged["promotion"] = np.where(merged["is_promotion_day"], "promotion", "no promotion")
    in_stock = merged[merged["in_stock"]].assign(view="in_stock", demand=lambda d: d["sales"])
    all_days = merged[~merged["long_outage"]].assign(
        view="all_days", demand=lambda d: d["demand_all_days"]
    )
    return pd.concat([in_stock, all_days], ignore_index=True)


def _score(scored: pd.DataFrame, cost_ratio: float) -> pd.DataFrame:
    rows = score_rows(scored, scored["demand"].to_numpy(), cost_ratio)
    extra = ["model", "treatment", "view", "fold", "horizon", *SERIES_KEYS, *SEGMENTS.values()]
    return pd.concat([scored[extra], rows], axis=1).assign(cost_ratio=cost_ratio)


def metrics_table(scored: pd.DataFrame) -> pd.DataFrame:
    """The D5 metrics for every fold (and all folds pooled), segment value and horizon scope."""
    out = []
    for ratio in COST_RATIOS:
        rows = _score(scored, ratio)
        for horizons, subset in (("all", rows), ("h1", rows[rows["horizon"] == 1])):
            subset = subset.assign(horizons=horizons)
            for segment, column in [("all", None), *SEGMENTS.items()]:
                value = "all" if column is None else subset[column].astype(str)
                tagged = subset.assign(segment=segment, value=value)
                per_fold = summarise(tagged, [*KEYS, "fold", "segment", "value"])
                pooled = summarise(tagged, [*KEYS, "segment", "value"]).assign(fold="all")
                out += [per_fold, pooled]
    table = pd.concat(out, ignore_index=True)
    first = [*KEYS[:2], "fold", *KEYS[2:], "segment", "value"]
    return table[first + [c for c in table.columns if c not in first]]


def paired_costs(challenger: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Per series, fold, view and cost ratio: both models' summed cost (all horizons)."""
    keys = ["view", "cost_ratio", "fold", *SERIES_KEYS]
    frames = {}
    for name, scored in (("challenger", challenger), ("baseline", baseline)):
        parts = [_score(scored, r) for r in COST_RATIOS]
        rows = pd.concat(parts, ignore_index=True)
        frames[name] = rows.groupby(keys).agg(n_days=("cost", "size"), cost=("cost", "sum"))
    a, b = frames["challenger"], frames["baseline"]
    if not a["n_days"].equals(b["n_days"]):
        raise ValueError("the two models were not scored on the same store-SKU-days")
    return (
        a.rename(columns={"cost": "cost_challenger"})
        .join(b[["cost"]].rename(columns={"cost": "cost_baseline"}))
        .reset_index()
    )


def compare(
    challenger: pd.DataFrame, baseline: pd.DataFrame, segment_values: bool = True
) -> pd.DataFrame:
    """D11 verdicts overall and, optionally, for each segment value."""
    verdicts = [d11_verdict(paired_costs(challenger, baseline)).assign(segment="all", value="all")]
    if segment_values:
        for segment, column in SEGMENTS.items():
            for value in sorted(challenger[column].astype(str).unique()):
                a = challenger[challenger[column].astype(str) == value]
                b = baseline[baseline[column].astype(str) == value]
                verdict = d11_verdict(paired_costs(a, b), margin=SEGMENT_MARGIN)
                verdicts.append(verdict.assign(segment=segment, value=value))
    out = pd.concat(verdicts, ignore_index=True)
    return out[["segment", "value", "condition", "view", "result", "passed"]]


def available_models() -> list[str]:
    if not FORECAST_DIR.exists():
        return []
    return sorted(p.name for p in FORECAST_DIR.iterdir() if p.is_dir())


def evaluate(
    models: list[str], folds_name: str = "final", compare_pair: tuple[str, str] | None = None
) -> Path:
    """Score the models on a fold set, write the metrics table and any comparison."""
    daily = load_split(
        "train", columns=["sale_amount", "stock_hour6_22_cnt", "management_group_id"]
    )
    folds = fold_set(daily[DATE_COL], folds_name)
    demand = load_scoring_demand(folds)
    segments = series_segments(daily, folds)
    scored = {m: scored_views(load_forecasts(m, folds), demand, segments) for m in models}

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if folds_name == "final" else f"_{folds_name}"
    path = METRICS_DIR / f"results{suffix}.parquet"
    with tracked_run(
        "evaluation",
        f"evaluate-{folds_name}",
        params={"models": ",".join(models), "fold_set": folds_name},
    ):
        table = pd.concat([metrics_table(s) for s in scored.values()], ignore_index=True)
        table.to_parquet(path, index=False)
        mlflow.log_artifact(str(path))
        headline = table[
            (table["fold"] == "all")
            & (table["segment"] == "all")
            & (table["horizons"] == "all")
            & np.isclose(table["cost_ratio"], HEADLINE_COST_RATIO)
        ]
        for row in headline.itertuples():
            mlflow.log_metric(f"{row.model}.{row.view}.cost_3to1", row.cost_per_store_sku_day)
        print(headline[["model", "view", "cost_per_store_sku_day", "fill_rate", "waste_rate"]])
        if compare_pair:
            challenger, baseline = compare_pair
            for m in compare_pair:
                if m not in scored:
                    scored[m] = scored_views(load_forecasts(m, folds), demand, segments)
            verdict = compare(scored[challenger], scored[baseline])
            vpath = METRICS_DIR / f"compare_{challenger}_vs_{baseline}{suffix}.parquet"
            verdict.astype({"result": str}).to_parquet(vpath, index=False)
            mlflow.log_artifact(str(vpath))
            overall = verdict[verdict["segment"] == "all"]
            print(overall[["condition", "view", "result", "passed"]].to_string(index=False))
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", help="models to score (default: all with forecasts)")
    parser.add_argument("--folds", choices=sorted(FOLD_SETS), default="final")
    parser.add_argument("--compare", nargs=2, metavar=("CHALLENGER", "BASELINE"))
    args = parser.parse_args(argv)
    models = args.models or available_models()
    if not models:
        raise SystemExit("no forecasts found; run `uv run python -m qcommerce.run <model>` first")
    evaluate(models, args.folds, tuple(args.compare) if args.compare else None)


if __name__ == "__main__":
    main()
