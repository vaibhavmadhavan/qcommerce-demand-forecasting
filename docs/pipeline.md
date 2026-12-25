# Pipeline and architecture

How data moves through the project, from the raw download to scored order quantities and, in Milestone 4, a scheduled batch job.

- **Built (Milestone 1):** download, loading, splits, calendar and segments, the stockout EDA, scoring demand, features, both baselines, the newsvendor and cost evaluation, and experiment tracking.
- **Planned:** the rest. Module and file names for planned parts are proposals and may change.
- **D1-D14** refer to the evaluation and design rules in [decisions.md](decisions.md).

## 1. Overview

```mermaid
flowchart LR
    HF[("Hugging Face<br/>FreshRetailNet-50K")] -->|scripts/download_data.py| RAW[("data/raw/<br/>train + eval Parquet")]
    RAW --> LOAD["data.load<br/>store-SKU-day rows with<br/>24 hourly sales + stockout flags"]
    LOAD --> LAT["latent_demand<br/>estimate demand in<br/>stockout hours"]
    LAT --> DEM[("data/processed/demand.parquet<br/>sales + recovered demand")]
    DEM --> SPLIT["data.splits<br/>rolling weekly folds + test week"]
    SPLIT --> FEAT["data.features<br/>lags, calendar, discount, weather<br/>(only data up to fit_end)"]
    FEAT --> BASE["baselines<br/>seasonal-naive, LightGBM"]
    FEAT --> TORCH["models_torch<br/>global deep model, e.g. N-HiTS"]
    FEAT --> TF["models_tf<br/>Keras port"]
    BASE --> FC[("forecasts<br/>quantiles per store-SKU-day")]
    TORCH --> FC
    TF --> FC
    FC --> NV["decision.newsvendor<br/>quantile to order quantity"]
    NV --> COST["decision.metrics<br/>waste, lost sales, fill rate,<br/>cost per store-SKU-day"]
    COST --> RES[("results table<br/>overall + segments")]
```

Every model writes forecasts in the same format (section 5) and is scored by the same newsvendor and cost code. That is what makes the final results table a fair comparison.

**Three demand treatments.** The latent demand stage produces three versions of the training target, and each model is trained on each so the effect on cost can be measured:

1. **Recovered:** stockout hours filled with estimated demand.
2. **Dropped:** days with stockouts in selling hours left out of training.
3. **Raw:** sales used as they are, ignoring stockouts.

In Milestone 1 the baselines are trained on **raw** sales only, because latent demand recovery arrives in Milestone 2.

## 2. Stages

| Stage | Module | Reads | Writes | Milestone | Status |
|---|---|---|---|---|---|
| Download | `scripts/download_data.py` | Hugging Face, pinned version | `data/raw/{train,eval}.parquet` | 1 | Built |
| Load | `qcommerce.data.load` | `data/raw/` | DataFrame, sorted by series and date | 1 | Built |
| Splits | `qcommerce.data.splits` | dates | backtest folds; test = `eval` split | 1 | Built |
| Calendar, segments, outages | `qcommerce.data.calendar`, `.segments`, `.outages` | dates; raw data and fold | calendar features; D10 membership; full-day run lengths | 1 | Built |
| Stockout analysis | `notebooks/01`-`05` | raw data | findings for the README; figures in `reports/figures/` (written on each run, not committed) | 1 | Built |
| Panel | `qcommerce.data.panel` | daily rows | series × day matrices | 1 | Built |
| Features | `qcommerce.data.features` | panel, fold | D12 features for training examples and the forecast week | 1 | Built |
| Baselines | `qcommerce.baselines` (`seasonal_naive`, `lightgbm`, `tune_lightgbm`); run with `qcommerce.run` | panel, features; `configs/lightgbm.json` | forecast table | 1 | Built |
| Scoring demand | `qcommerce.latent_demand.reference` | raw hourly data, fold | scoring demand table (D6) | 1 | Built |
| Newsvendor + cost | `qcommerce.decision` (`newsvendor`, `metrics`, `compare`); run with `qcommerce.evaluate` | forecast table, scoring demand | metrics table, D11 comparison | 1 | Built |
| Tracking | `qcommerce.tracking` | every run | MLflow store `mlruns/` | 1 | Built |
| Latent demand | `qcommerce.latent_demand` | raw hourly data | `data/processed/demand.parquet` | 2 | Core built (`profiles`, `recovery`); table and masking check planned |
| Deep models | `qcommerce.models_torch`, `qcommerce.models_tf` | features | forecast table | 3 | Planned |
| Export + serving | `qcommerce.serving` | trained model | `model.onnx`, batch job outputs | 4 | Planned |
| Drift checks | `qcommerce.monitoring` | recent data vs training data | drift report | 4 | Planned |

## 3. One backtest fold

The same steps run for each validation fold (3 while tuning, 6 for the final comparison; D9), then once on the test week for final results.

```mermaid
flowchart TD
    A["Fold: fit_end, val_start, val_end"] --> B["Build features from data<br/>dated on or before fit_end"]
    B --> C["Fit model on fit window"]
    C --> D["Predict quantiles for<br/>val_start .. val_end"]
    D --> E["Newsvendor: choose order<br/>quantity per store-SKU-day"]
    E --> F["Compare orders with demand<br/>in the validation window<br/>(two views, D6)"]
    F --> G["Waste, lost sales, fill rate,<br/>cost per store-SKU-day, pinball loss"]
    G --> H[("metrics table<br/>model x fold x segment")]
```

**Leakage rule:** nothing dated after `fit_end` may reach steps B or C. This covers lag features, rolling averages, scaling statistics and target encodings. `tests/test_splits.py` checks the split itself, `tests/test_features.py` checks that no feature changes when anything dated after the origin changes, and `tests/test_baselines.py` does the same for seasonal-naive.

**Test week:** used once, at the end, for the reported results. Model and parameter choices are made on the validation folds only.

## 4. Latent demand: recovery and how it is checked

True demand during a stockout is never observed, so recovery is checked on hours where it *is* known.

```mermaid
flowchart LR
    A["In-stock hours<br/>(demand known = sales)"] --> B["Hide a sample of them,<br/>mimicking real stockout patterns"]
    B --> C["Recovery method<br/>fills hidden hours"]
    C --> D["Compare with the real sales<br/>-> recovery error"]
    E["Real stockout hours"] --> F["Same method fills them"]
    F --> G[("demand.parquet")]
```

The method and its settings come from EDA §3-6. `qcommerce.latent_demand.recovery.hidden_demand` fills each stockout hour from an hourly profile (the series' own, shrunk towards its product's) and a day level (a blend of the day's visible sales and the series' usual level). It never lowers recorded sales. The masking check hides real stockout patterns taken from partial-stockout days (D7).

The second check is downstream: does training on recovered demand lower cost per store-SKU-day compared with the dropped and raw treatments?

## 5. Data formats between stages

Accepted for Milestone 1 on 2026-12-24. All tables are long format, saved as Parquet. A fold is labelled by its last fit day, for example `2024-05-14`, so a fold that is in both the tuning and the final set has one label.

**Scoring demand table** (`data/processed/scoring/<fold>.parquet`; Milestone 1, D6)

One row per store-SKU-day of the fold's validation week.

| Column | Meaning |
|---|---|
| `store_id`, `product_id`, `dt` | series and day |
| `fold` | fold label |
| `sales` | recorded 24-hour `sale_amount` |
| `in_stock` | no stockout hours from 06:00 to 22:00; these rows form the in-stock view |
| `demand_all_days` | `sales` plus the reference recovery of hidden demand, fitted on the fold's fit window |
| `long_outage` | in a full-day stockout run of 7+ days; left out of the all-days view (D8) |
| `is_promotion_day`, `day_type` | day-level segments (D10) |

**Demand table** (`data/processed/demand.parquet`; Milestone 2)

| Column | Meaning |
|---|---|
| `store_id`, `product_id`, `dt` | series and day |
| `sales` | observed daily sales (normalized units) |
| `stockout_hours` | out-of-stock hours, 06:00-22:00 |
| `demand_recovered` | sales plus estimated demand in stockout hours |
| `split` | `train` or `test` |

**Forecast table** (`artifacts/forecasts/<model>/<fold>.parquet`)

One row per store-SKU and target day: 50,000 × 7 = 350,000 rows per fold.

| Column | Meaning |
|---|---|
| `store_id`, `product_id`, `dt` | series and target day |
| `horizon` | days ahead of the origin `fit_end`, 1-7 (D2) |
| `model`, `fold`, `treatment` | which model, fold and demand treatment (`raw` in Milestone 1) |
| `q0.05`, `q0.1`, `q0.25`, `q0.5`, `q0.75`, `q0.9`, `q0.95` | forecast quantiles, sorted so they never cross (D3) |

**Orders** are not stored while models are compared. Scoring computes them from the forecast table: the order is the quantile at the critical ratio, 0.75, 0.5 or 0.25 (D4). The Milestone 4 batch job writes an orders table with `store_id`, `product_id`, `dt`, `model`, `order_qty` and `cost_ratio`.

**Metrics table** (`artifacts/metrics/results.parquet`)

One row per combination of the keys. Overall rows have `segment` = `value` = `all`.

| Column | Meaning |
|---|---|
| `model`, `fold`, `treatment` | which forecasts were scored |
| `view` | `in_stock` or `all_days` (D6) |
| `cost_ratio` | lost-sale cost : waste cost: 3 (headline), 1 or 1/3 (D4) |
| `horizons` | `all` (days 1-7, the headline) or `h1` (day 1 only, D2) |
| `segment`, `value` | D10 segment and its value, such as `volume_tier` and `low` |
| `n_days` | store-SKU-days scored |
| `cost_per_store_sku_day` | headline metric |
| `waste_rate`, `lost_sales_rate`, `fill_rate` | decision metrics (D5) |
| `pinball_loss`, `wape`, `coverage` | forecast accuracy and the 90% interval check, for reference; the same for every `cost_ratio` |
| `below_q0.05` … `below_q0.95` | calibration: share of days with demand at or below each quantile, which should be close to the level itself |

## 6. Production architecture (Milestone 4)

```mermaid
flowchart LR
    subgraph local["Training: MacBook, Colab Pro as backup"]
        TRAIN["training pipeline"] --> MLF[("MLflow<br/>runs + model registry")]
        MLF --> ONNX["export chosen model<br/>to ONNX"]
    end
    subgraph gh["GitHub"]
        CODE["repo"] --> CI["Actions CI<br/>tests + image build"]
    end
    subgraph az["Azure"]
        ACR[("Container Registry")]
        BLOB[("Blob Storage<br/>inputs, model, outputs")]
        JOB["Container Apps Job<br/>scheduled daily"]
    end
    CI -->|push image| ACR
    ONNX -->|upload model| BLOB
    ACR --> JOB
    BLOB -->|latest data + model| JOB
    JOB -->|forecasts, orders,<br/>drift report| BLOB
```

**What the batch job does each run:**

1. Read the latest days of sales and stockout data from Blob Storage.
2. Recover latent demand for recent stockout hours.
3. Build features with the same code used in training.
4. Run the ONNX model to get quantile forecasts.
5. Turn them into order quantities with the newsvendor rule.
6. Run drift checks: demand level, stockout rate and feature distributions compared with training.
7. Write forecasts, orders and the drift report back to Blob Storage. Exit with an error if inputs are missing or drift passes a threshold, so the failure shows in Azure.

**Benchmarks** (`benchmarks/`): latency per batch and throughput (store-SKUs per second) for the ONNX model against the original PyTorch model, on the Mac and in the container.

**Production choices (D14, confirmed at Milestone 4):** the image is pushed to Azure by hand at first, with automated pushes from GitHub added later using federated credentials (no stored passwords). Since the dataset is static, the job simulates "the latest days" by replaying the test week one day at a time.
