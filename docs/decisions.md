# Decisions: evaluation and design

The rules every model is measured by, fixed **before** results exist so that results can't shape the rules. Each decision has a status:

- **Proposed:** drafted, waiting for review.
- **Accepted:** agreed; change it only with a dated note explaining why.
- **Deferred:** decided at a later milestone.

Data facts quoted here come from [data.md](data.md).

## Summary

| ID | Topic | Decision | Status |
|---|---|---|---|
| D1 | Forecast target | Daily demand per store-SKU | Accepted |
| D2 | Forecast origin and horizon | One origin per fold, 7 days ahead; also report day 1 | Accepted |
| D3 | Quantile levels | 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95 | Accepted |
| D4 | Costs | Waste = 1 per unit; lost sale = 1/3, 1 or 3; **headline 3:1** | Accepted |
| D5 | Metrics | Cost per store-SKU-day, waste, lost sales, fill rate, pinball loss, WAPE | Accepted |
| D6 | Demand used for scoring | Two views: fully in-stock days, and all days with reference recovered demand; claims need both | Accepted |
| D7 | Latent demand method and check | Hourly-profile method first; checked by hiding the last hours of in-stock days | Accepted |
| D8 | Demand treatments | Recovered, dropped, raw | Accepted |
| D9 | Validation and tuning | 3 rolling 7-day folds for tuning, 6 for the final comparison, test week once, equal tuning budgets | Accepted |
| D10 | Segments | Volume tier, stockout exposure, day type, promotion, category, simulated cold start | Accepted |
| D11 | Success rule | Deep model must beat LightGBM by at least 3% (5% in a segment), in at least 4 of 6 weeks, on both scoring views | Accepted |
| D12 | Baselines | Seasonal-naive with residual quantiles; LightGBM, one model per quantile | Accepted |
| D13 | Reproducibility | Fixed seeds; git commit and data version logged with every result | Accepted |
| D14 | Production choices | Replay the test week; push images by hand first | Deferred to Milestone 4 |

---

## D1. Forecast target

**Decision:** forecast **daily demand** per store-SKU, using the full 24-hour `sale_amount` (or its recovered version, D8).

**Why:** orders are placed per day. Hourly data is still used for latent demand recovery (D7) and can provide features.

**Alternatives considered:** forecasting hourly and summing to days. That's more work and noisier, and it doesn't change the ordering decision.

## D2. Forecast origin and horizon

**Decision:** for each fold, forecast once from `fit_end` for the next **7 days** (horizons 1 to 7). Report cost over all 7 days as the headline, and separately for **horizon 1**, which matches a realistic order placed the day before delivery.

**Why:** it matches the fold design, the official 7-day test week and the dataset paper's benchmark, so results are comparable. Re-forecasting every day would be more realistic but costs 7 times the compute; it is an optional extension.

## D3. Quantile levels

**Decision:** every model outputs the quantiles **0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95**. If quantiles cross (a lower level forecast above a higher one), they are sorted per row before use.

**Why:** the levels 0.25, 0.5 and 0.75 are exactly the order levels needed by the cost scenarios in D4, so no interpolation is needed. 0.05 and 0.95 show the tails for interval coverage. Seven levels keeps LightGBM (one model per level) affordable.

## D4. Costs

**Decision:** costs are relative, since the data has no prices and sales are normalized.

- A **wasted unit** costs `co = 1`.
- A **lost sale** costs `cu`, in three scenarios: **3** (availability-first quick commerce, **the headline**), **1** (neutral) and **1/3** (margin-only view, waste dominates).
- **Shelf life is one day:** anything unsold at the end of the day is waste, and nothing carries over.
- The newsvendor order is the forecast quantile at the critical ratio `cu / (cu + co)`: **0.25, 0.5 and 0.75** for the three scenarios.

**Why:** quick-commerce businesses compete on availability: a customer who finds a product missing may switch apps, so a lost sale costs more than its margin. The 3:1 headline reflects that, and orders sit at the 75th percentile of the forecast. Because it is an assumption (the data has no prices), results are **always** reported for all three scenarios, and a model must not lose in the other two (D11).

Multi-day shelf life with stock carry-over is a possible extension (brief, non-goals).

## D5. Metrics

For each store-SKU-day, with order `q` and demand `d`:

- `waste = max(q - d, 0)`
- `lost = max(d - q, 0)`
- `cost = co * waste + cu * lost`

Reported for each model, fold, demand treatment, cost scenario and segment:

| Metric | Definition | Role |
|---|---|---|
| **Cost per store-SKU-day** | mean of `cost` over store-SKU-days | headline; shown as % difference from LightGBM |
| Waste rate | total waste / total ordered | decision quality |
| Lost-sales rate | total lost / total demand | decision quality |
| Fill rate | 1 - lost-sales rate | service level |
| Pinball loss | mean quantile loss over the 7 levels in D3 | forecast accuracy, for reference |
| WAPE | total absolute error of the 0.5 quantile / total demand | forecast accuracy, for reference |
| Interval coverage | share of days with demand between q0.05 and q0.95 | calibration check (target 90%) |

Costs are in normalized units, so the headline is the **relative** difference from LightGBM.

## D6. Demand used for scoring

**Problem:** validation and test days are also cut off by stockouts, so their recorded sales understate demand on 44% of days. Scoring against recorded sales would count good high orders as waste.

**Decision:** score every model in two views.

1. **In-stock view:** only store-SKU-days with no stockout hours from 06:00 to 22:00 (56% of days, 59% in the test week). Demand is fully observed, so no assumptions are needed. Its weakness is that these days lean towards lower demand, because high-demand days are the ones that sell out.
2. **All-days view:** every day, with demand on stockout days replaced by a **reference recovery** that is fixed now and never tuned: the hourly-profile method (D7) fitted on training data only.

A claim needs support from **both** views (D11). If they disagree, the result is reported as inconclusive, with the reason.

**Why:** the in-stock view has no recovery assumptions; the all-days view has no selection bias. Requiring both stops a model, especially one trained on recovered demand, from winning only because of how the yardstick was built.

## D7. Latent demand: method and check

**First method (hourly profile):** for each series, learn the usual share of daily demand that falls in each hour, from fully in-stock days in the fit window. On a stockout day, estimate total demand as in-stock sales divided by the usual share of the in-stock hours, and fill the stockout hours from the profile. Profiles are shrunk towards the store-category average when a series has few clean days.

**Later methods (Milestone 2):** a model-based method, such as LightGBM on hourly data, or the approach in the dataset paper. A method is adopted only if it beats the hourly profile on the check below.

**Check (masking):** on fully in-stock days in the fit window, hide the last *k* selling hours, with *k* drawn from the real distribution of stockout lengths. This mimics the sell-out pattern: 92% of partial stockouts last until closing. Recover the hidden hours and compare with the real sales using WAPE of hidden-hour demand, plus bias (does the method over- or under-fill?).

**Limit:** masked in-stock days are not identical to real stockout days. Real sell-outs happen on high-demand days. The downstream cost test (D8) is the second check.

## D8. Demand treatments

Each forecasting model is trained on three versions of the target:

| Treatment | Training target |
|---|---|
| **Recovered** | daily demand with stockout hours filled (D7) |
| **Dropped** | recorded sales, with partial and full stockout days left out of the training target (still usable as lag inputs, flagged) |
| **Raw** | recorded sales as they are |

Latent demand recovery "helps" if the recovered treatment lowers cost against raw under the D11 rule. Milestone 1 baselines use raw only; all three come in Milestone 2.

## D9. Validation and tuning

- **Tuning folds:** 3 rolling-origin folds of 7 days, the last ending 2024-06-25. Each fold trains only on the days before it. Used for all experiments and tuning, where speed matters.
- **Final-comparison folds:** 6 rolling-origin folds of 7 days (2024-05-15 to 06-25; the earliest trains on 48 days). Used once per finished model for the D11 verdict, so the result rests on more weeks and covers more varied conditions. Both are built by `qcommerce.data.splits.backtest_folds`.
- **Why rolling folds, not a single 70/15/15 block:** the split is chronological either way, but rolling folds give several verdicts instead of one (needed for the luck check), mirror real use (retrain on everything so far, forecast the next week), and keep the dataset's official 7-day test week so results are comparable with the paper.
- **Test week:** 2024-06-26 to 07-02, used **once** per final model, after all choices are fixed.
- **Model selection:** on the mean of the tuning folds only.
- **Tuning budget:** the same for every model family, at most 20 configurations each, so no model wins just from extra tuning.
- **Leakage:** features use only data dated on or before `fit_end`; the feature code is tested for this, as the splits already are.
- **Uncertainty:** 95% bootstrap confidence intervals for cost differences, resampling store-SKU series, plus the week-to-week spread.

## D10. Segments

Fixed now, before results. Segment membership is computed from the fit window only.

| Segment | Definition |
|---|---|
| Volume tier | low / mid / high by the series' mean daily sales (terciles) |
| Stockout exposure | top quarter of series by stockout rate in selling hours, against the rest |
| Day type | `holiday_flag` = 1 (weekends and public holidays) against working days |
| Promotion | discount below 1.0 or `activity_flag` = 1, against neither |
| Category | the 7 management groups |
| Cold start (simulated) | 10% of products, chosen at random with a fixed seed: models see only their last 14 days of history (Milestone 3) |

**Change from the plan:** the plan names "sparse SKUs" as a segment, but only 0.1% of series have zero sales on more than half their days, so that segment would be nearly empty. It is replaced by the **low-volume tier**. "New SKUs" become the **simulated cold start**, because every product is present throughout the data.

## D11. Success rule

Fixed on 2026-12-16, before any model results exist.

**A deep model beats LightGBM overall** if, at the headline cost scenario, all of these hold:

1. Cost per store-SKU-day is **at least 3% lower** on the mean of the 6 final-comparison weeks (D9).
2. It is lower in **at least 4 of the 6** weeks.
3. Conditions 1 and 2 hold in **both** scoring views (D6).
4. The 95% bootstrap interval of the difference excludes zero.
5. It is **not worse** in the other two cost scenarios.
6. The test week shows a difference in the same direction.

**A segment win** needs the same conditions within a D10 segment, with a margin of **at least 5%**.

**Latent demand recovery helps** if the recovered treatment beats raw for LightGBM under conditions 1 to 4.

**Other targets:**

| Item | Target |
|---|---|
| Keras port | cost within 2% of the PyTorch model on the same folds |
| ONNX export | outputs within 1e-4 (maximum absolute difference) of the PyTorch model |
| Batch inference | all 50,000 series, 7-day forecast, under 60 seconds on the Mac's CPU; revisit after the first measurement |

## D12. Baselines

- **Seasonal-naive:** the forecast for a day is the value from the same weekday one week earlier. Quantiles are that value plus the series' own residual quantiles from the fit window (each series has 69-83 days of history).
- **LightGBM:** one global model across all series for each quantile level (quantile loss), with lag, rolling, calendar, discount, promotion, weather and category features. That's 7 models per fold and treatment.

## D13. Reproducibility

- Random seeds fixed and recorded.
- Every result row records the git commit, dataset version (`c374e85`), model settings and fold.
- Runs are tracked in MLflow from Milestone 1; results tables are generated from tracked runs, never typed by hand.

## D14. Production choices (deferred to Milestone 4)

- **Input for the batch job:** replay the test week one day at a time, as if it were arriving live.
- **Image delivery:** push to Azure Container Registry by hand at first. Automate from GitHub later using federated credentials (no stored passwords).
- **Model choice for serving:** the best model under D11. If no deep model qualifies, serve LightGBM and use the deep model for the ONNX benchmark only.

## Change log

| Date | Change |
|---|---|
| 2026-12-16 | First draft, all decisions proposed. |
| 2026-12-16 | Reviewed. D1-D13 accepted; D14 deferred to Milestone 4. Changes from the draft: headline cost scenario 3:1 instead of 1:1 (D4); 6 final-comparison weeks added to the 3 tuning weeks, so the win rule is 4 of 6 weeks (D9, D11). |
