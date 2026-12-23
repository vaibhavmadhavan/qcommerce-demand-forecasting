# Findings log

A dated record of what was learned and what changed because of it. Newest first. Detailed numbers for each run live in MLflow; this log keeps the conclusions.

Each entry: **what was found**, **evidence**, **what it changes**.

---

## 2026-12-23: Stockout EDA §8-9 (segments, drift, oddities)

Training split only. Evidence: [`notebooks/05_segments_drift_oddities.ipynb`](../notebooks/05_segments_drift_oddities.ipynb).

- **Every D10 segment is full-sized** in every final-comparison fold (about 16,670 series per tier, 12,300-12,500 high-exposure). Membership shifts 4-5% per fold; 20% of series change tier at least once.
  *Changes:* segment results are computed per fold (D10 reporting rule).
- **Volume and stockout exposure are nearly independent** (22-27% of each tier is high-exposure); category is entangled with both (group 4 is 70% low-volume; high exposure ranges from 9% of group 1 to 43% of group 0).
  *Changes:* category results are shown with their tier and exposure mix.
- **The cold-start sample is lumpy:** 86 whole products in 6,664 series, with a category mix off by up to 10 points, because product reach varies from 1 to 783 stores. Drawing within each category does not fix it.
  *Changes:* `cold_start_series` now samples whole products, as D10 states (it had sampled series); cold-start intervals resample products.
- **Drift:** recovered demand rose from 1.03 to 1.37 a day, the stockout rate fell from 19-28% in April to 15-17% in late May and rose again to 18-19% in June, and promotion days rose from 44% to 56-59%. The category mix is stable.
  *Changes:* these are the Milestone 4 drift statistics (plan.md).
- **The three tuning weeks are the three most eventful.** Week 4 holds the Dragon Boat break, week 5 the promotion and stockout peak, and week 6 an 11% jump in demand with the strongest weekend of the split (22-23 June). Weeks 1-3 are calm.
  *Changes:* results are read week by week; a model that wins only in weeks 1-3 fails D11 (4 of 6 weeks).
- **Oddities ruled:**
  - Extreme sales days are real (spread over the day) and kept uncapped.
  - 12 May is a one-off with no feature.
  - Discount above 1 is clipped; discount = 0 is a missing price ratio.
  - Long outages, sales in stockout hours and night flags follow the §4 rules.

  *Changes:* data.md handling rules completed.

## 2026-12-23: Stockout EDA §7 (drivers of sales and sell-outs)

Training split only. Evidence: [`notebooks/04_drivers.ipynb`](../notebooks/04_drivers.ipynb).

- **Discount = 0 is a missing price ratio.** 99% of the 16,039 rows belong to products 267 and 589, the two best-selling products, where discount is 0 on 97-100% of days and 1.0 otherwise; they hold 5.2% of all sales.
  *Changes:* treat as missing (set to 1.0 plus a flag); exclude from the D10 promotion segment.
- **The recorded discount partly depends on sales:** it is exactly 1.0 on 66% of zero-sales days against 48% of days with sales, so raw promotion lifts are overstated.
  *Changes:* lifts are measured on recovered demand and clean days; discount as a feature carries a caveat.
- **Combined promotions lift demand 43% and cause sell-outs.** Discount plus activity: +43% demand (95% interval 42-43%) and a 43% higher chance of a stockout day. A discount alone: +18%, with no rise in stockouts. Lift grows with depth up to 20% off (+12% at 0-5% off, +52% at 10-20% off); beyond that the estimate rests on few comparable days and is uncertain.
  *Changes:* promotion features are required; combined-promotion days are where recovery matters most.
- **Weather explains little, and most of it is slow local trend.** One standard deviation of local precipitation goes with +1.6% demand, but only +0.5% within a week; temperature and wind show nothing; all four variables explain 1.8% of local variation. Past precipitation carries nearly the same signal; past humidity and temperature carry none.
  *Changes:* past precipitation (last value and 7-day mean) as a low-priority feature; other weather fields left out.
- **Weekly memory.** Demand autocorrelation is 0.33 at lag 1, 0.18 at lags 4-5 and 0.29 at lag 7. For the forecast week, lag 7 correlates 0.29 with every day; the latest 7-day mean 0.39 for day 1 falling to 0.25 for day 7.
  Weekly stockout rates also persist (0.42 week to week).
  *Changes:* lag 7, lag 14, recent means and the recent stockout rate are the core history features (D12 feature list).
- **Promotion intensity rose over the split** (discounted days 42% to 58% a week; activity 32% to 43%).
  *Changes:* part of the recent growth is promotion-driven; noted for §8 drift and the week context.

## 2026-12-23: Stockout EDA §4-6 (stockouts, sell-out days, hidden demand)

Training split only. Evidence: [`notebooks/03_stockouts_hidden_demand.ipynb`](../notebooks/03_stockouts_hidden_demand.ipynb).

- **85% of partial stockouts are sell-outs;** 15% are restocked during the day (mostly at 14:00-16:00) or have several blocks. Replenishment is mostly overnight: 86% of products out at 21:00 are back by 06:00. The sell-out start (median 16:00) and length distributions are stable over time (TV 0.039).
  *Changes:* the D7 masking check draws real stockout masks; the §3 settings remain best for every shape.
- **Stockout exposure is a product trait:** 69% of the variance in series stockout rates lies between products, 3% between stores. Group 0 is often out all day (12.7% of days); groups 2, 4 and 5 sell out on 44-45% of days.
  *Changes:* product-level stockout features are candidates; §8 checks how the exposure segment overlaps with category.
- **Long outages are rare:** 9% of full-day stockout days lie in runs of 7+ days, and only 40 such runs reach the last day (little delisting).
  *Changes:* runs of 7+ days are treated as unavailable, not recovered (D8).
- **Sales in stockout hours are small:** 2.9% of stockout hours record a sale (not 3.6%), 2.5% of all sales, mostly flag noise and night hours. Night flags follow closing time.
  *Changes:* keep recorded sales; recovery never reduces them. data.md figures corrected.
- **Stockouts persist briefly:** a stockout yesterday doubles today's chance (62% against 30%); the within-series correlation is 0.29 at lag 1 and 0.05 at lag 7.
  *Changes:* recent stockouts are a feature candidate, useful mainly for day 1.
- **Sell-out days are 46% busier before they sell out** (pooled ratio 1.456, interval 1.450-1.462), more so for early sell-outs and low-volume series. But on clean days a busy morning carries little into the rest of the day (slope 0.05-0.34), and the blend already weights the day at least that much.
  *Changes:* no extra demand-level adjustment in D7. Promotion days, which run hotter (1.58), are reported separately in the masking check.
- **Stockouts hide about 17% of demand** (range 16-23%), 31% on stockout days. High-exposure series lose 25%, group 0 23%. The hidden share fell from 22-26% in early April to 12-14% from mid-May.
  *Changes:* recovery matters across all segments, not a niche.
- **About 45% of the rise in sales is availability.** Recorded sales rose 36.5% from the first two weeks to the last two, recovered demand 20.0%.
  *Changes:* the §2 trend finding is restated as about +20% in demand. Raw-trained models see a steeper trend than demand had.
- **The in-stock view understates demand by about 11%** (pooled ratio 0.894; median series 0.863; low-volume series 0.83), although clean days look normal on raw sales.
  *Changes:* report this gap with D6 results; it supports requiring both views.

## 2026-12-23: Stockout EDA §3 (hourly demand profile)

Training split only. Evidence: [`notebooks/02_hourly_profiles.ipynb`](../notebooks/02_hourly_profiles.ipynb). Method settings chosen on 28 Mar to 14 May, confirmed on 15 May to 25 Jun.

- **Two daily peaks, shifted by day type.** Selling-hour sales peak at 09:00 (9.7%) and 16:00 (9.3%). Days off move sales into the morning (12.2% at 09:00, against 8.3% on working days; TV distance 0.114). Management groups differ by up to 0.177 from the overall shape (group 4 peaks at 20:00); volume tiers barely differ (0.015 or less).
  *Changes:* profiles are split by day type, using the corrected calendar.
- **Series-level shapes are mostly noise.** Two halves of a series differ by a median TV of 0.265, and a group profile predicts a series' half better than its own other half for 71-86% of series, even with 15-30 clean days per half. Shapes do not drift over time.
  *Changes:* series profiles are shrunk towards product × day type ([D7](decisions.md#d7-latent-demand-method-and-check)).
- **Scaling hidden hours from the day's visible sales is the weakest way to set the day's level.** In the masking check, day scaling scores hidden-hour WAPE 0.69-0.75, the series' usual level alone 0.54-0.57, and a gamma-Poisson blend of the two (c = 2) 0.52. Day scaling breaks down when few hours are visible (WAPE 0.85-0.89 with 13-14 hours hidden, against 0.42).
  *Changes:* D7 day level becomes the blend. Confirmed on later weeks: 0.516 against 0.667.
- **The usual level lags the trend.** Bias grows from -1.4% in the week after the fit window to -10.6% six weeks later.
  *Changes:* recovery is refitted for every fold, including the D6 reference recovery. A recency-weighted level is a Milestone 2 candidate.
- **Low-volume series are under-filled** (bias -12.9%, against -1.3% for high-volume), partly regression to the mean in tiers defined on the same window.
  *Changes:* report recovery quality by volume tier.
- **Clean days are plentiful:** the median series has 26 clean days in the 48-day settings window; 4.7% have fewer than 10 and 0.6% none. A few products are almost never in stock (product 752: one clean day in five weeks).
  *Changes:* the usual level falls back to the series over all fit days when it has no clean day. Chronic outages are studied in §4.
- **The single-block share differs from the earlier figure.** On the training split, 93.0% of partial-stockout days form one block in selling hours (data.md quotes 91% from the first check on both splits), and 85.0% are one block that runs to 22:00.
  *Changes:* reconciled in §4.

## 2026-12-20: Stockout EDA, sections 1-2 (grain, daily demand)

Training split only. Evidence for every point: [`notebooks/01_stockout_eda.ipynb`](../notebooks/01_stockout_eda.ipynb), §1-2.

- **Stockout hours record almost no sales.** Out-of-stock selling hours average 0.005 sales per hour against 0.073 in stock, and only 2.9% of them record any sale. In the example series, each stockout is one block that runs to 22:00, starting anywhere from 09:00 to 21:00. Sell-outs on Saturday and Sunday, normally the strongest days, made them the weakest days of that week.
  *Changes:* confirms that raw sales understate demand most on high-demand days. Latent demand recovery ([D7](decisions.md#d7-latent-demand-method-and-check)) is required, and the stockout start hour is a central input to it.
- **Daily sales are heavily right-skewed.**
  - mean 1.00, median 0.70, 99th percentile 5.8, max 44.9
  - skewness 8.5, or 1.6 after `log1p`
  - the top 10% of store-SKU-days carry 38% of sales
  - 4.5% of days have zero sales

  *Changes:* supports quantile loss ([D3](decisions.md#d3-quantile-levels)). Try a `log1p` target; avoid squared error on raw sales.
- **Strong, regular weekly cycle.** Saturday (1.18) and Sunday (1.20) sell about 30% more than working weekdays (0.92). Thursday is the low point (0.87).
  *Changes:* day of week is a required feature. This refines the earlier "about 25%": across both splits, flagged days sell 27% more than unflagged days. Comparing weekends with working weekdays gives the sharper figure of about 30%.
- **Public holidays differ by day.** On weekdays they average 0.98, between working days and weekends.
  - 4 Apr, 1 May and 10 Jun sell 24-34% above the local weekday-adjusted level.
  - 2-3 May, mid Labour Day break, sell like ordinary weekdays.

  *Changes:* split `holiday_flag` into weekend and public holiday, and consider a feature for position within a holiday break. Report holiday days separately from ordinary weekends within the day-type segment ([D10](decisions.md#d10-segments)).
- **`holiday_flag` mislabels makeup working days.** 7 Apr and 28 Apr were Sundays worked under China's 2024 holiday schedule, and both sold like weekdays (0.84, 0.96). They are the two largest dips in the split.
  - The flag is 0 on 7 Apr but 1 on 28 Apr.
  - It is also 1 on 11 May, another makeup working day.

  *Changes:* add a working-weekend correction from the official 2024 calendar. Add a handling rule to [data.md](data.md#handling-rules).
- **Upward trend.** Mean sales rose from 0.83 in the first two weeks to 1.13 in the last two (+36%). After removing the weekday effect, that is about +10% a month.
  - Stockout hours fell from 3.4-4.3 per day in April to 2.5-3.0 from late May, so better availability explains part of the early rise.
  - June keeps rising while stockouts stay flat, which points to real demand growth.

  *Changes:* recent weeks need more weight, since a long-history average would under-forecast the test week. The rolling folds ([D9](decisions.md#d9-validation-and-tuning)) will show whether models track the trend.
- **12 May (Sunday, Mother's Day)** is the highest day in the split (1.46), about 20% above the local level.
  *Changes:* note it as a one-off event; it is not a public holiday in the data.

## 2026-12-16: Evaluation rules accepted

- `docs/decisions.md` reviewed: D1-D13 accepted, D14 deferred to Milestone 4.
- **Headline cost scenario is 3:1** (a lost sale costs 3x a wasted unit), reflecting how quick commerce values availability. 1:1 and 1:3 are always reported too.
- **Validation:** 3 rolling weeks for tuning, 6 for the final comparison. A deep model must be at least 3% cheaper than LightGBM (5% in a segment), win at least 4 of 6 weeks, and win under both scoring views.
- Fixed before any model results exist.

## 2026-12-16: Data checks

- **Almost no intermittent demand.** Only 0.1% of series have zero sales on more than half their days; 4.4% of all days have zero sales, and 74% of those were out of stock all day.
  *Evidence:* data check across both splits. *Changes:* the plan's "sparse SKUs" segment is replaced by a low-volume tier ([D10](decisions.md#d10-segments)).
- **Stockouts are mostly sell-outs.** 92% of partial-stockout days stay out of stock to 22:00; 91% have one unbroken block.
  *Changes:* the latent demand check hides the *last* hours of in-stock days ([D7](decisions.md#d7-latent-demand-method-and-check)).
- **56% of days are fully in stock** (59% in the test week).
  *Changes:* makes the in-stock scoring view large enough to use ([D6](decisions.md#d6-demand-used-for-scoring)).
- **`holiday_flag` includes weekends**, and weekends sell about 25% more than weekdays.
  *Changes:* day type is a segment; weekday features are essential.
- **Data is clean:** no missing values, no negative sales, no duplicate days; discount has a few outliers (0.36% at 0, 34 rows above 1).
  *Changes:* clipping and flag rules in [data.md](data.md#handling-rules).
- **865 products**, not 863 as the paper says. No effect.

## 2026-12-15: Dataset confirmed

- FreshRetailNet-50K is CC BY 4.0, published by Dingdong-Inc and linked from the paper's abstract. Commercial use allowed with credit.
- 115 MB, 50,000 series, 90 training days plus a 7-day eval week. Fits on the MacBook; Colab Pro is only a backup.
- Sales are globally normalized by the authors, so costs are relative.
