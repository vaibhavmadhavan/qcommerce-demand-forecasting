# P3 Plan: Deep demand forecasting and replenishment for quick commerce

Track: **NN** (PyTorch first, TensorFlow fluent) · Domain: supply chain · Created 2026-12-15 from `project-plan.md`
Status: Milestone 0 done 2026-12-15. Starting now, alongside two other projects; no fixed deadline.

## 1. Problem

Quick-commerce and grocery dark stores sell perishables. Over-ordering means waste, under-ordering means lost sales, and stockouts hide true demand, so models trained on raw sales learn the wrong thing.

## 2. What the system does

1. Recovers **latent demand** during stockout hours.
2. Produces **probabilistic (quantile) forecasts** per store-SKU.
3. Turns them into **order quantities** and scores the decision in cost terms: waste, lost sales, fill rate.

## 3. Success criteria

- Headline metric: **cost per store-SKU-day** against the LightGBM baseline.
- If deep models don't win overall, report it and show where they do. Segments are fixed in `docs/decisions.md` (D10); "sparse" SKUs barely exist in this data (0.1% of series), so a low-volume tier and simulated cold-start SKUs replace sparse and new SKUs.
- One model ported to TensorFlow/Keras and evaluated under the same protocol.
- ONNX export, batch inference service, latency and throughput benchmark.
- Repo ships: MIT license, quickstart, CI, Docker, tests, README with results table and documented failure cases, 2-3 minute demo video.

## 4. Data

**FreshRetailNet-50K** (Dingdong Fresh): 50,000 store-product hourly series, 898 stores, 863 perishable SKUs, with hourly stockout flags verified against warehouse systems, plus discounts, holidays and weather.

- License: **CC BY 4.0, commercial use allowed.** Confirmed 2026-12-15 on the official `Dingdong-Inc/FreshRetailNet-50K` Hugging Face page (license field: cc-by-4.0).
- Credit required: the README must credit Dingdong and the dataset, cite the paper (arXiv 2505.16319), link the CC BY 4.0 license, and state what was changed (e.g. recovered latent demand).
- The data is from China, not the UAE. State that in the README; dark-store economics are the same.
- Downloaded by script, never committed.
- Size (checked 2026-12-15): two Parquet files, `train` 4.5M rows (106 MB) and `eval` 350K rows (8 MB). One row = one store-SKU-day with 24-hour arrays `hours_sale` and `hours_stock_status`; 90 train days + 7 eval days per series, about 116M hourly points. Other columns: store/city/category/product IDs, `dt`, `sale_amount`, `stock_hour6_22_cnt`, `discount`, `holiday_flag`, `activity_flag`, weather (`precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`).
- `sale_amount` and `hours_sale` are globally normalized by the authors (dataset README), so costs are in normalized units, not currency.
- `hours_stock_status`: 1 = out of stock, about 24% of hours. `stock_hour6_22_cnt` counts stockout hours in indices 6..21. Every series has all 97 days. About 2.9% of stockout hours still record a sale (training split, EDA §4; first quoted as 3.6%).
- Dataset card (checked 2026-12-15): "ready for commercial/non-commercial use", no terms beyond CC BY 4.0. Download pinned to Hugging Face commit `c374e85`.

## 5. Approach

### 5.1 Latent demand recovery
Estimate demand during stockout hours. Compare against (a) dropping stockout hours and (b) ignoring stockouts, and measure the effect on downstream forecasts and order costs.

### 5.2 Forecasting
- **Baselines (mandatory):** seasonal-naive; LightGBM (LightGBM-style models won the M5 accuracy track, so this is a real bar).
- **Deep global models (PyTorch):** for example N-HiTS, TFT or DeepAR, with quantile outputs.
- **TensorFlow/Keras port** of one model, under the same evaluation.
- **Validation:** time-based splits only; features available only as of prediction time. Test = official `eval` split (2024-06-26 to 07-02), used only for final results. Validation = rolling-origin 7-day folds inside `train`, the last ending 2024-06-25: 3 for tuning, 6 for the final comparison. Rules in `docs/decisions.md`.

### 5.3 Decision layer
Newsvendor with a perishability cost: quantile forecasts → order quantities. Score waste, lost sales and fill rate, not just forecast error.

## 6. Production

- Reproducible training pipeline; MLflow tracking and registry
- ONNX export; batch inference service
- Latency and throughput benchmark
- Drift checks on weekly mean demand (recorded and recovered), stockout rate, hidden share, promotion share and mean discount, category share of demand, and segment churn (chosen in EDA §8)
- **Compute:** train locally on a MacBook Pro (Apple M5, 10-core CPU and GPU, 32 GB, PyTorch MPS). Colab Pro is the backup if a model won't run locally.
- **Azure:** serving only. Batch inference as a scheduled Azure Container Apps Job. No Azure account yet: create it when Milestone 4 starts, since free-trial credit expires 30 days after sign-up.

## 7. Proposed repo layout

```
qcommerce-demand-forecasting/
├── README.md, LICENSE, plan.md, Dockerfile, pyproject.toml
├── .github/workflows/
├── docs/                        # brief, decisions, data assessment, pipeline, risks, findings, model card, runbook
├── scripts/download_data.py     # Hugging Face download, never committed
├── src/qcommerce/
│   ├── data/                    # loading, splits, feature building
│   ├── latent_demand/           # stockout demand recovery
│   ├── baselines/               # seasonal-naive, LightGBM
│   ├── models_torch/            # N-HiTS / TFT / DeepAR
│   ├── models_tf/               # Keras port
│   ├── decision/                # newsvendor, cost metrics
│   ├── serving/                 # ONNX export, batch inference
│   └── monitoring/              # drift checks
├── benchmarks/                  # latency and throughput
└── tests/
```

## 8. Milestones

### Milestone 0: before starting
- [x] Confirm the license on the official `Dingdong-Inc` Hugging Face page (CC BY 4.0, confirmed 2026-12-15)
- [x] Check dataset size against available compute (fits locally; Colab Pro as backup)

### Milestone 1: data and baselines
- [x] Repo scaffold: license, CI, Docker, README skeleton (2026-12-15)
- [x] Download script and time-based splits (2026-12-15)
- [x] Planning docs drafted in `docs/` (2026-12-16)
- [x] Review and accept `docs/decisions.md` (evaluation rules, before any results) (2026-12-16)
- [x] EDA of stockout patterns: notebooks 01-05; decision changes accepted (2026-12-23)
- [ ] Seasonal-naive and LightGBM baselines; newsvendor cost evaluation in place from day one

### Milestone 2: latent demand
- [ ] Demand recovery method vs drop/ignore; effect on cost per store-SKU-day

### Milestone 3: deep models
- [ ] PyTorch global model(s) with quantile outputs
- [ ] Keras port of one model under the same evaluation
- [ ] Results table, including segments (D10: volume tier, stockout exposure, day type, promotion, category, simulated cold start)

### Milestone 4: production
- [ ] MLflow, ONNX export, batch inference service
- [ ] Latency and throughput benchmark
- [ ] Drift checks; scheduled batch job on Azure Container Apps
- [ ] Failure cases, demo video

## 9. Risks

Full register with early warnings and fallbacks: `docs/risks.md`. The main ones:

- **Compute:** the data is small, but deep-model training on MPS may be slow or hit unsupported ops; subsample for iteration and fall back to Colab Pro.
- **Deep models may not beat LightGBM:** report honestly and show segment-level wins.
- **Domain transfer:** China data, UAE framing. State it plainly.

## 10. Open questions

- ~~License confirmed on the official page?~~ Yes: CC BY 4.0 (2026-12-15).
- ~~Dataset size vs available GPU compute?~~ About 115 MB download, fits locally (2026-12-15).
- ~~Units of `sale_amount`: scaled or raw?~~ Normalized by the authors (2026-12-15).
