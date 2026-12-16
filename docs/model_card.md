# Model card

> **Skeleton.** Filled in at the end of Milestone 3 for the model chosen under [D11](decisions.md#d11-success-rule), and updated if the served model changes.

## Model details

- Name and version:
- Type (for example N-HiTS, global, quantile outputs):
- Framework and export format (PyTorch, ONNX):
- Training date, git commit, dataset version:
- MLflow run and registry version:

## Intended use

- Daily quantile forecasts and order quantities for perishable products in dark stores, under the assumptions in [brief.md](brief.md).
- **Not for:** pricing decisions, intraday replenishment, products or stores very unlike the training data, or real currency costs without recalibration.

## Training data

- FreshRetailNet-50K training split, demand treatment used, fit window, features. See [data.md](data.md).

## Evaluation

- Protocol: [decisions.md](decisions.md) D6, D9.
- Cost scenarios: D4.

## Results

| View | Cost scenario | Cost vs LightGBM | Fill rate | Waste rate | Pinball loss | Coverage (90% interval) |
|---|---|---|---|---|---|---|
| In-stock days | 3:1 (headline) | | | | | |
| All days | 3:1 (headline) | | | | | |
| In-stock days | 1:1 | | | | | |
| All days | 1:1 | | | | | |
| In-stock days | 1:3 | | | | | |
| All days | 1:3 | | | | | |

Segment results: table by D10 segment.

## Limitations and failure cases

- Where the model does worse than LightGBM, and why.
- Known weaknesses: short history, normalized units, Chinese market only, one-day shelf life.

## How to reproduce

- Commands to download data, train and evaluate.
