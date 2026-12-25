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
| D6 | Demand used for scoring | Two views: fully in-stock days, and all days with reference recovered demand; claims need both; outages of 7+ days left out | Accepted (revised 2026-12-23) |
| D7 | Latent demand method and check | Hourly profile shrunk towards the product, with a day-level blend; checked by hiding real stockout patterns on in-stock days | Accepted (revised 2026-12-23) |
| D8 | Demand treatments | Recovered, dropped, raw; full-day outages of 7+ days treated as unavailable | Accepted (revised 2026-12-23) |
| D9 | Validation and tuning | 3 rolling 7-day folds for tuning, 6 for the final comparison, test week once, equal tuning budgets | Accepted |
| D10 | Segments | Volume tier, stockout exposure, day type, promotion (discount = 0 excluded), category, simulated cold start | Accepted (revised 2026-12-23) |
| D11 | Success rule | Deep model must beat LightGBM by at least 3% (5% in a segment), in at least 4 of 6 weeks, on both scoring views | Accepted |
| D12 | Baselines | Seasonal-naive with residual quantiles; LightGBM, one model per quantile, with the EDA feature list | Accepted (revised 2026-12-23) |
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

**Revised 2026-12-23 (from [EDA §4](../notebooks/03_stockouts_hidden_demand.ipynb)):** full-day stockouts in runs of 7 or more days are left out of the all-days view. Their demand can't be estimated from the day itself, and a week or more without stock means the product was not being supplied (D8).

## D7. Latent demand: method and check

**Method (hourly profile).** Recovery fills stockout hours from 06:00 to 22:00 only. It is fitted on each fold's own fit window, and so is the D6 reference recovery.

- **Profile:** the share of a day's selling-hour demand that falls in each hour, learned from fully in-stock days. Each series × day type profile (day type from the corrected calendar) is shrunk towards its product × day type profile, with weight n / (n + 10) on its own, where n is its clean days. Fallbacks: product × day type, then management group × day type.
- **Day level:** a blend of the day's own estimate (in-stock sales ÷ the profile share of the in-stock hours) and the series' usual level μ (mean selling-hour sales on clean days of the same day type). The weight on the day is s·μ / (s·μ + 2), where s is the in-stock share: the gamma-Poisson posterior mean. When almost nothing is visible, the fill falls back to μ.
- **Fill:** each stockout hour gets the day level × its profile share. Recovered demand in an hour is the larger of the recorded sales and the fill, so recovery never lowers recorded sales.
- **Multi-day outages:** full-day stockouts in runs of 7+ days are not recovered (D8).

Implemented in `qcommerce.latent_demand.profiles` and `qcommerce.latent_demand.recovery`.

**Later methods (Milestone 2):** a model-based method, such as LightGBM on hourly data, or the approach in the dataset paper. A method is adopted only if it beats the hourly profile on the check below.

**Check (masking):** on fully in-stock days in the fit window, hide **real stockout masks**, drawn from partial-stockout days in the fit window: sell-outs, morning, mid-day and multi-block stockouts in their real proportions. Recover the hidden hours and compare with the real sales, using WAPE of hidden-hour demand plus bias (does the method over- or under-fill?). Results are reported overall, by stockout shape, by volume tier and for promotion days.

**Limits:**

- Masked in-stock days are not identical to real stockout days: real sell-outs happen on high-demand days. The downstream cost test (D8) is the second check.
- μ lags the upward trend. The bias grows from -1% in the week after the fit window to -11% six weeks later, which is why recovery is refitted per fold.
- Low-volume series are under-filled (bias -13% in the masking check).
- Sell-out days run hotter before they sell out, but on clean days little of a busy morning carries into the rest of the day. The blend already weights the day at least as much as that carry-over supports, so there is no extra demand-level adjustment. Promotion days, where extra demand is planned, are where a higher day weight would matter.

**Revised 2026-12-23 (from [EDA §3-5](../notebooks/02_hourly_profiles.ipynb)).** The original method scaled each day from its in-stock hours alone, shrank profiles towards the store-category average, and was checked by hiding the last *k* hours. The settings above were chosen on 28 Mar to 14 May and confirmed on 15 May to 25 Jun (hidden-hour WAPE 0.516, against 0.667 for day scaling alone). The reasons:

- Series-level hourly shapes are mostly noise, and product × day type predicts them better than store × category.
- Pure day scaling amplifies noise when few hours are in stock.
- 15% of partial stockouts are not sell-outs, so the check uses real masks; with them the settings remain best for every shape ([EDA §4](../notebooks/03_stockouts_hidden_demand.ipynb)).

## D8. Demand treatments

Each forecasting model is trained on three versions of the target:

| Treatment | Training target |
|---|---|
| **Recovered** | daily demand with stockout hours filled (D7) |
| **Dropped** | recorded sales, with partial and full stockout days left out of the training target (still usable as lag inputs, flagged) |
| **Raw** | recorded sales as they are |

Latent demand recovery "helps" if the recovered treatment lowers cost against raw under the D11 rule. Milestone 1 baselines use raw only; all three come in Milestone 2.

**Revised 2026-12-23 (from [EDA §4](../notebooks/03_stockouts_hidden_demand.ipynb)):** full-day stockouts in runs of 7 or more consecutive days (0.36% of days, 2% of hidden demand) are treated as unavailable. In the recovered treatment they are left out of the training target, as in the dropped treatment, and they are left out of the all-days scoring view (D6). There is nothing to scale from on those days, and a week or more without stock suggests the product was not being supplied. Only 40 such runs reach the last day of the data, so most are supply gaps rather than delistings. Applied when the demand table is built (Milestone 2), using `qcommerce.data.outages.run_length`.

## D9. Validation and tuning

- **Tuning folds:** 3 rolling-origin folds of 7 days, the last ending 2024-06-25. Each fold trains only on the days before it. Used for all experiments and tuning, where speed matters.
- **Final-comparison folds:** 6 rolling-origin folds of 7 days (2024-05-15 to 06-25; the earliest trains on 48 days). Used once per finished model for the D11 verdict, so the result rests on more weeks and covers more varied conditions. Both are built by `qcommerce.data.splits.backtest_folds`.
- **Why rolling folds, not a single 70/15/15 block:** the split is chronological either way, but rolling folds give several verdicts instead of one (needed for the luck check), mirror real use (retrain on everything so far, forecast the next week), and keep the dataset's official 7-day test week so results are comparable with the paper.
- **Test week:** 2024-06-26 to 07-02, used **once** per final model, after all choices are fixed.
- **Model selection:** on the mean of the tuning folds only.
- **Tuning budget:** the same for every model family, at most 20 configurations each, so no model wins just from extra tuning.
- **Leakage:** features use only data dated on or before `fit_end`; the feature code is tested for this, as the splits already are.
- **Uncertainty:** 95% bootstrap confidence intervals for cost differences, resampling store-SKU series, plus the week-to-week spread.

**Applied in Milestone 1 (added 2026-12-24):**

- **Test week timing:** every model, the Milestone 1 baselines included, is scored on the test week together, once, at the final comparison at the end of Milestone 3. Milestone 1 results come from the 6 final-comparison weeks.
- **How LightGBM is tuned** (`qcommerce.baselines.tune_lightgbm`): 20 random configurations drawn with a fixed seed, each run on the 3 tuning folds. For each quantile level, the configuration with the lowest pinball loss at that level, averaged over the two D6 views and the 3 weeks, is chosen. For the 0.25, 0.5 and 0.75 models this is the same as choosing by newsvendor cost, since cost = (cu + co) × pinball loss at the critical ratio. Within a fold, early stopping uses the last 7 days of the fit window, then the model is refitted on the whole fit window with the same number of rounds. Deep models get the same budget and the same criterion.

## D10. Segments

Fixed now, before results. Segment membership is computed from the fit window only.

| Segment | Definition |
|---|---|
| Volume tier | low / mid / high by the series' mean daily sales (terciles) |
| Stockout exposure | top quarter of series by stockout rate in selling hours, against the rest |
| Day type | `holiday_flag` = 1 (weekends and public holidays) against working days |
| Promotion | a discount strictly between 0 and 1, or `activity_flag` = 1, against neither (discount = 0 is a missing value, [data.md](data.md#handling-rules)) |
| Category | the 7 management groups |
| Cold start (simulated) | 10% of products, chosen at random with a fixed seed: models see only their last 14 days of history (Milestone 3) |

**Revised 2026-12-23 (from [EDA §7](../notebooks/04_drivers.ipynb)):** discount = 0 no longer counts as a promotion. It is a missing price ratio for the two best-selling products, which the old rule (discount below 1.0) counted as promoted on almost every day. Implemented in `qcommerce.data.segments.is_promotion_day`.

**Reporting rules (added 2026-12-23, from [EDA §8](../notebooks/05_segments_drift_oddities.ipynb)).** These set how D10 is reported and change no definition:

- Membership is recomputed in every fold. About 4-5% of series change volume tier between consecutive folds (18% between the first and last), so segment results are computed per fold and then averaged, never with membership pooled across folds.
- Volume tier and stockout exposure barely overlap, so they can be read as separate effects. Category overlaps with both, so a category result is shown with its tier and exposure mix.
- The cold-start sample is 86 whole products in 6,664 series. Products differ widely in reach (median 10 stores, widest 783), so the sample's category mix is off by up to 10 points, and drawing within each category does not fix it. Its bootstrap interval resamples products, not series, and the result is described as these products, not the average product.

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

**How the conditions are checked (added 2026-12-24)** in `qcommerce.decision.compare.d11_verdict`:

- A difference is total challenger cost ÷ total baseline cost − 1 over the same store-SKU-days. Pooled over the 6 weeks for condition 1, per week for condition 2.
- Condition 4 is checked in each view, and the interval must lie below zero: an interval excluding zero on the wrong side is a loss, not a win.
- Condition 5: the pooled difference is at most 0 in each view, at 1:1 and at 1:3.
- Condition 6 is checked at the final comparison, the only time the test week is used.

**Latent demand recovery helps** if the recovered treatment beats raw for LightGBM under conditions 1 to 4.

**Other targets:**

| Item | Target |
|---|---|
| Keras port | cost within 2% of the PyTorch model on the same folds |
| ONNX export | outputs within 1e-4 (maximum absolute difference) of the PyTorch model |
| Batch inference | all 50,000 series, 7-day forecast, under 60 seconds on the Mac's CPU; revisit after the first measurement |

## D12. Baselines

- **Seasonal-naive:** the forecast for a day is the value from the same weekday one week earlier. Quantiles are that value plus the series' own residual quantiles from the fit window (each series has 69-83 days of history).
- **LightGBM:** one global model across all series for each quantile level (quantile loss), with the features below. That's 7 models per fold and treatment.

**Features (added 2026-12-23, from [EDA §7](../notebooks/04_drivers.ipynb)).** Every feature uses only data on or before `fit_end`, so each is usable at every horizon:

- **Calendar:** day of week, `is_day_off`, `is_public_holiday`, `is_makeup_workday` (`qcommerce.data.calendar`); the forecast day's position in the week (1-7).
- **Promotion:** `discount` (0 treated as missing and set to 1.0, values above 1 clipped), `discount_missing`, `activity_flag`. Treated as known in advance, since promotions are planned and the eval split provides both columns for the test week. Caveat: the recorded discount leans towards 1.0 on days that end with no sales, so it is partly derived from the outcome.
- **History:** same weekday last week (lag 7) and two weeks back (lag 14), mean of the latest 7 known days, mean of the latest 28 days.
- **Stockouts:** the series' stockout rate over the latest 7 days (weekly rates correlate 0.42 week to week); the product's recent stockout rate.
- **Weather (past only):** precipitation on `fit_end` and its 7-day mean. Humidity, temperature and wind carry no past signal and are left out. Low priority: most of the precipitation signal is slow local trend, which Milestone 1 checks by removing it.
- **Static:** management group, category levels, city, store, product.
- **Weather features use past weather only:** values dated on or before `fit_end`, never the actual weather of the forecast days, which would not be known when forecasting. The feature leakage tests (D9) cover this.

**Weather check result (added 2026-12-25).** The chosen settings were rerun on the three tuning weeks without the two precipitation features. Mean pinball loss was 0.10942 with them and 0.10974 without, so weather lowers loss by 0.3%. The gain is small but points the same way in all three weeks (0.1-0.3%) and in both views. It held in 24 of 42 level × week × view cells, and at five of the seven levels. **Weather is kept.** The chosen settings and full tuning scores are in `configs/lightgbm.json`.

## D13. Reproducibility

- Random seeds fixed and recorded.
- Every result row records the git commit, dataset version (`c374e85`), model settings and fold.
- Runs are tracked in MLflow from Milestone 1; results tables are generated from tracked runs, never typed by hand.
- **Implemented (2026-12-24)** in `qcommerce.tracking`: runs are stored locally in `mlruns/mlflow.db` (gitignored). Each run is tagged with the git commit, whether the working tree had uncommitted changes, and the dataset revision. The fold dates, seed and settings are recorded as parameters. Results that are reported are produced from committed code.

## D14. Production choices (deferred to Milestone 4)

- **Input for the batch job:** replay the test week one day at a time, as if it were arriving live.
- **Image delivery:** push to Azure Container Registry by hand at first. Automate from GitHub later using federated credentials (no stored passwords).
- **Model choice for serving:** the best model under D11. If no deep model qualifies, serve LightGBM and use the deep model for the ONNX benchmark only.

## Change log

| Date | Change |
|---|---|
| 2026-12-16 | First draft, all decisions proposed. |
| 2026-12-16 | Reviewed. D1-D13 accepted; D14 deferred to Milestone 4. Changes from the draft: headline cost scenario 3:1 instead of 1:1 (D4); 6 final-comparison weeks added to the 3 tuning weeks, so the win rule is 4 of 6 weeks (D9, D11). |
| 2026-12-23 | D12: weather features use past weather only (on or before `fit_end`), so no feature uses information unknown at forecast time. D10 unchanged: day type keeps `holiday_flag`, because its errors on makeup working days (28 April, 11 May) fall outside the scored weeks. |
| 2026-12-23 | D7 change proposed from EDA §3: profile = series × day type shrunk towards product × day type; day level = blend of day scaling and the series' usual level (c = 2); refit per fold. Awaiting review. |
| 2026-12-23 | From EDA §4-6: D7 masking check to use real stockout masks; D8 and D6 to treat full-day stockout runs of 7+ days as unavailable; no demand-level adjustment for sell-out days. Awaiting review. |
| 2026-12-23 | From EDA §7: D10 promotion to exclude discount = 0 (missing price ratio); D12 feature list proposed. Awaiting review. |
| 2026-12-23 | From EDA §8: D10 reporting notes (per-fold membership, overlaps, cold-start intervals resample products). `cold_start_series` fixed to sample whole products as D10 states; it had sampled series. Awaiting review. |
| 2026-12-23 | EDA proposals reviewed; all accepted. D7: profile shrunk towards product × day type, day-level blend (c = 2), real-mask check, no extra level adjustment. D6 and D8: full-day outages of 7+ days treated as unavailable. D10: promotion excludes discount = 0, plus reporting rules. D12: feature list, including past precipitation. `is_promotion_day` updated to the new rule. |
| 2026-12-24 | Milestone 1 rules agreed: D9 test week used once for all models at the end of Milestone 3; LightGBM tuned per quantile level on pinball loss averaged over both D6 views and the 3 tuning weeks. D11: how each condition is checked. D13: MLflow tracking implemented. Data formats between stages accepted ([pipeline.md](pipeline.md#5-data-formats-between-stages)). |
| 2026-12-25 | D12: LightGBM tuned (20 settings, 3 tuning weeks, settings chosen per quantile level); weather check passed, precipitation features kept. |
