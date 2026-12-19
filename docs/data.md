# Data assessment: FreshRetailNet-50K

What the data contains, how clean it is, and what it can and can't support. Numbers come from checks run on 2026-12-16 on both splits (4.85M rows); the stockout analysis in Milestone 1 adds detail.

## Source

| | |
|---|---|
| Dataset | [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), version 1.0 |
| Publisher | Dingdong-Inc (Dingdong Ltd.), linked from the paper [arXiv 2505.16319](https://arxiv.org/abs/2505.16319) |
| License | CC BY 4.0: commercial use allowed with credit |
| Pinned version | Hugging Face commit `c374e85` (in `scripts/download_data.py`) |
| Size | 115 MB Parquet; about 1.8 GB in memory as a pandas DataFrame (all columns, both splits) |

## Coverage

| | |
|---|---|
| Series (store-SKU) | 50,000; the same series in train and eval |
| Stores / cities | 898 stores in 18 Chinese cities |
| Products | 865 (the paper says 863) in 7 management groups, 32 / 84 / 233 category levels |
| Train | 2024-03-28 to 2024-06-25, 90 days, 4.5M rows |
| Eval (our test week) | 2024-06-26 to 2024-07-02, 7 days, 350K rows |
| Grain | one row per store-SKU-day, with 24-hour arrays for sales and stock status |
| Completeness | every series has all 97 days |

## Columns and coding

- **`sale_amount`, `hours_sale`:** daily and hourly sales, **globally normalized** by the authors. The hourly values sum exactly to the daily value.
- **`hours_stock_status`:** 1 = out of stock, per hour, index 0 = 00:00-01:00.
- **`stock_hour6_22_cnt`:** out-of-stock hours from 06:00 to 22:00 (hourly indices 6..21). It matches the hourly flags exactly.
- **`discount`:** price ratio; 1.0 = full price, 0.9 = 10% off.
- **`holiday_flag`:** 1 on weekends **and** public holidays (Qingming 4-6 April, Labour Day 1-5 May, Dragon Boat 10 June); it is not a public-holiday-only flag. It is **inconsistent on makeup working days**, Sundays and Saturdays worked under China's 2024 holiday schedule:
  - 7 April: 0 (correct).
  - 28 April: 1 (wrong).
  - 11 May: 1 (wrong).

  Sales on those days look like working days ([findings](findings.md#2026-12-20-stockout-eda-sections-1-2-grain-daily-demand)).
- **`activity_flag`:** a promotion or marketing activity is running; 37.5% of days.
- **Weather** (`precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`): varies between stores in the same city on the same day, so it is probably local to each store.

## Quality checks

| Check | Result |
|---|---|
| Missing values | none in any column |
| Negative sales | none (daily or hourly) |
| Hourly arrays | always 24 values; hourly sales sum to daily sales |
| Stockout count vs hourly flags | consistent for every row |
| Discount outliers | 17,339 rows (0.36%) have discount = 0; 34 rows are above 1.0 (max 1.09) |
| Duplicate store-SKU-days | none; each series has exactly 97 days |

## Demand and stockout profile

**Sales**

- Daily sales per store-SKU: mean 1.01, median 0.70, 99th percentile 5.9, max 49.9 (normalized units).
- **Zero-sales days are rare (4.4%)**, and 74% of them were out of stock all day. Only 0.1% of series have zero sales on more than half their days. **There is almost no intermittent demand in this dataset.**
- Series volume terciles (mean daily sales): below 0.54, 0.54-0.88, above 0.88.
- Weekends sell about 25% more than weekdays (Saturday and Sunday mean 1.19 and 1.22, against 0.88-0.97 on weekdays).
- 4.8% of sales happen outside 06:00-22:00.

**Stockouts**

- 19.7% of selling hours (06:00-22:00) are out of stock; 24.7% of all 24 hours, so night hours are often flagged out of stock.
- Store-SKU-days: **56% fully in stock**, 40% partly out of stock, 4% out of stock all day. The test week is 59% fully in stock.
- **Stockouts are mostly sell-outs:** 92% of partial-stockout days stay out of stock through to 22:00, and 91% have a single unbroken stockout block. The typical pattern is that a product sells out and isn't restocked that day.
- Every series has stockouts. Median series stockout rate is 17.5% of selling hours; the 90th percentile is 28.7%.
- About 3.6% of stockout hours still record sales, probably products that ran out partway through the hour.

**Discounts**

- 51% of store-SKU-days have some discount; median discount ratio 0.99, lower quartile 0.85.

## What the data supports

- Daily and hourly demand modelling across many related series, which suits global models.
- Latent demand recovery with accurate stockout labels; the sell-out pattern makes masking tests realistic.
- Effects of discounts, promotions, weekends, holidays and weather.

## What it can't support

- **Money.** No prices, costs or margins, and sales are normalized, so all costs are relative ([D4](decisions.md#d4-costs)).
- **Yearly seasonality or long-term trend:** only 97 days.
- **Real new products:** every series is present throughout, so cold start has to be simulated ([D10](decisions.md#d10-segments)).
- **Intermittent-demand methods:** there is almost no intermittent demand.
- **Stock levels, shelf life and waste:** only in-stock/out-of-stock is recorded, so waste is modelled, not observed.
- **Direct claims about other markets.** The data is from 18 Chinese cities.

## Handling rules

- **Daily target:** the full 24-hour `sale_amount`, so the 4.8% of off-hours sales are kept.
- **Latent demand recovery:** applied only to hours 06:00-22:00. Night-time stockout flags are ignored.
- **Discount outliers:** clip values above 1.0 to 1.0, keep discount = 0 rows, and add a flag feature for them. Revisit after the stockout analysis.
- **Units:** keep normalized units everywhere; report results as relative differences.
- **Calendar:** do not use `holiday_flag` as a feature. Derive calendar features from the date and the official 2024 holiday schedule, kept as a small table in code with tests:
  - `day_of_week`
  - `is_public_holiday`: official days off in the holiday breaks: 4-6 April, 1-5 May and 8-10 June.
  - `is_makeup_workday`: 7 April, 28 April and 11 May.
  - `is_day_off`: a weekend or public holiday that is not a makeup working day.

  No public holidays or makeup working days fall in the test week (26 June to 2 July). `holiday_flag` is kept in the raw data for reference only.

## Open questions for the stockout analysis

- How does stockout timing vary by category, store and weekday?
- Do discounts and promotions raise stockout rates?
- Is stockout behaviour different in the test week (59% fully in stock against 56% in training)?
- What do the 3.6% of sales recorded in stockout hours look like? Are they partial hours or flag errors?
- What are the 0-discount rows: giveaways, bundles or errors?
