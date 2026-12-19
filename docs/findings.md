# Findings log

A dated record of what was learned and what changed because of it. Newest first. Detailed numbers for each run live in MLflow; this log keeps the conclusions.

Each entry: **what was found**, **evidence**, **what it changes**.

---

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
