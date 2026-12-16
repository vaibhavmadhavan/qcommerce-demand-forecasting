# Findings log

A dated record of what was learned and what changed because of it. Newest first. Detailed numbers for each run live in MLflow; this log keeps the conclusions.

Each entry: **what was found**, **evidence**, **what it changes**.

---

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
