# Quick-commerce demand forecasting and replenishment

[![CI](https://github.com/vaibhavmadhavan/qcommerce-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/vaibhavmadhavan/qcommerce-demand-forecasting/actions/workflows/ci.yml)

Forecasting demand for perishables in quick-commerce dark stores, and turning those forecasts into order quantities scored in cost terms: waste, lost sales and fill rate.

> **Status:** work in progress. Milestone 1 (data and baselines) has started. See [plan.md](plan.md), the [project brief](docs/brief.md) and the [evaluation rules](docs/decisions.md).

## The problem

Dark stores sell perishables. Over-ordering means waste; under-ordering means lost sales. Stockouts also hide true demand: when a product runs out at 3 pm, the sales record shows what was *sold*, not what customers *wanted*. Models trained on raw sales learn that hidden shortfall as if it were real.

This project:

1. **Recovers latent demand** during stockout hours.
2. **Forecasts demand as quantiles** per store-SKU, with LightGBM and deep global models (PyTorch, plus a TensorFlow/Keras port).
3. **Turns forecasts into orders** with a newsvendor decision that accounts for perishability, and reports **cost per store-SKU-day** against a LightGBM baseline.

## Results

Not yet available. The results table, including sparse and new-SKU segments, will go here.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 for the project.

```bash
git clone https://github.com/vaibhavmadhavan/qcommerce-demand-forecasting.git
cd qcommerce-demand-forecasting
uv sync                                  # create the environment
uv run python scripts/download_data.py   # download the dataset (~115 MB) to data/raw/
uv run pytest                            # run the tests
```

Reproduce the Milestone 1 baselines on the 6 validation weeks:

```bash
uv run python -m qcommerce.run seasonal_naive                # seasonal-naive forecasts
uv run python -m qcommerce.baselines.tune_lightgbm search    # LightGBM tuning: long, resumable
uv run python -m qcommerce.baselines.tune_lightgbm select    # writes configs/lightgbm.json
uv run python -m qcommerce.run lightgbm                      # LightGBM forecasts
uv run python -m qcommerce.evaluate --compare lightgbm seasonal_naive
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse tracked runs
```

The chosen LightGBM settings are committed in `configs/lightgbm.json`, so the tuning steps can be skipped. Forecasts and metrics are written to `artifacts/` (not committed); the results notebook `notebooks/06_baseline_results.ipynb` reads them.

With Docker:

```bash
docker build -t qcommerce .
docker run --rm qcommerce
```

## Repository layout

```
docs/                      Brief, evaluation decisions, data assessment, pipeline
                           diagrams, risks, findings log, model card, runbook
notebooks/                 Stockout EDA (01-05) and baseline results (06)
configs/                   Chosen model settings (LightGBM, from tuning)
scripts/download_data.py   Download the dataset (never committed)
src/qcommerce/
  data/                    Loading, time-based splits, calendar, segments, features
  latent_demand/           Stockout demand recovery; demand used for scoring
  baselines/               Seasonal-naive, LightGBM
  models_torch/            Deep global models (PyTorch)
  models_tf/               Keras port
  decision/                Newsvendor order quantities, cost metrics, model comparison
  run.py, evaluate.py      Forecast a fold set; score forecasts and compare models
  tracking.py              MLflow run records (commit, data version, fold, seed)
  serving/                 ONNX export, batch inference
  monitoring/              Drift checks
benchmarks/                Latency and throughput
tests/
```

## Data

This project uses **[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)** by Dingdong-Inc, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It holds 50,000 store-product series from 898 stores in 18 cities: 90 days of training data and 7 days of evaluation data, with hourly sales, hourly stockout flags, discounts, holidays and weather.

- Sales quantities are **globally normalized** by the dataset authors, so costs in this project are in normalized units, not currency.
- The data comes from China. The project is framed around quick commerce in general (including the UAE); dark-store economics are similar, but results are not a claim about any specific market.
- **Changes made:** this project derives estimated latent demand for stockout hours, along with features and forecasts. The original data is not redistributed.

If you use this work, please also cite the dataset:

```bibtex
@article{2025freshretailnet-50k,
  title={FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail},
  author={Yangyang Wang, Jiawei Gu, Li Long, Xin Li, Li Shen, Zhouyu Fu, Xiangjun Zhou, Xu Jiang},
  year={2025},
  eprint={2505.16319},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2505.16319},
}
```

## Known limitations and failure cases

To be documented as results come in.

## License

Code: [MIT](LICENSE). Data: CC BY 4.0, by Dingdong-Inc (see above).
