# Project brief

One page on why this project exists, what it delivers and what it deliberately leaves out. Milestones and progress live in [plan.md](../plan.md); measurement rules live in [decisions.md](decisions.md).

## Problem

Quick-commerce dark stores sell perishables with a shelf life of about a day. Each day, someone (or a system) decides how much of each product to stock in each store.

- **Order too much:** unsold stock is thrown away.
- **Order too little:** customers find the product out of stock and buy elsewhere.
- **Stockouts hide demand:** sales records show what was sold, not what was wanted. In this dataset about 20% of selling hours are out of stock, so models trained on raw sales learn to under-order.

## Who would use the output

A dark-store replenishment process: a planner reviewing suggested orders, or an automated ordering system placing them. They need, for each store and product, **how much to order for each day**, plus a sense of the uncertainty behind it.

Readers of this repository are technical reviewers. They need a fair comparison of methods, clear evidence and honest limits.

## What the project delivers

1. **Latent demand estimates** for stockout hours, checked on hours where demand is known.
2. **Quantile forecasts** of daily demand per store-SKU from a seasonal-naive baseline, LightGBM, a PyTorch deep model and a Keras port of it.
3. **Order quantities** from a newsvendor rule, scored by **cost per store-SKU-day** (waste plus lost sales), with fill rate.
4. **A batch inference service:** ONNX model, Docker image, scheduled Azure Container Apps job, drift checks, latency and throughput benchmark.
5. **A results table** with overall and segment results, documented failure cases, and a 2-3 minute demo video.

## Success

- **Headline metric:** cost per store-SKU-day relative to LightGBM.
- **Success rule:** set in advance in [decisions.md, D11](decisions.md#d11-success-rule). A deep model counts as better only if it beats LightGBM by a set margin, consistently across folds and on both scoring views.
- **If deep models don't win:** that's a valid result. Report it, and show the segments where they do or don't help.

## In scope

- Daily demand per store-SKU, one-day shelf life, single-period ordering.
- The 50,000 store-SKU series in FreshRetailNet-50K, 2024-03-28 to 2024-07-02.
- Offline evaluation on held-out time periods, plus a batch job that replays the test week.

## Non-goals

- **Pricing or promotion decisions.** Discounts are used as inputs, never optimized.
- **Intraday or real-time replenishment.** One order per store-SKU per day.
- **Warehouse-to-store supply.** No supplier lead times, minimum order quantities, pack sizes or warehouse stock limits.
- **Substitution between products.** A stocked-out product's demand is not moved to similar products.
- **Multi-day shelf life and stock carry-over.** A possible extension, not part of the main results.
- **Live data integration.** The dataset is public and static; "live" runs replay the test week.
- **A user interface.** Outputs are files and reports.

## Assumptions

- Costs are relative. The data has no prices and sales are normalized, so a wasted unit costs 1 and a lost sale costs a set multiple of that, with sensitivity analysis ([D4](decisions.md#d4-costs)).
- Stockout flags are accurate. The dataset authors say they were checked against warehouse systems.
- Dark-store dynamics in China carry over to other quick-commerce markets in shape, not in exact numbers.

## Constraints

- One person, alongside two other projects, with no fixed deadline.
- Compute: MacBook Pro (Apple M5, 32 GB); Colab Pro as backup for deep models.
- Cloud: an Azure account created at Milestone 4, so spending must stay within free or low-cost limits.
- Data: 97 days of history. That is too short for yearly seasonality and leaves only a few weeks for validation.
