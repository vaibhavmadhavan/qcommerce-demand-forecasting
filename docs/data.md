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
- **`discount`:** price ratio; 1.0 = full price, 0.9 = 10% off. Set mostly per city, product and date. **0 means missing**, not free: it occurs almost only for the two best-selling products (267 and 589), on 97-100% of their days ([EDA §7](../notebooks/04_drivers.ipynb)). The value partly depends on sales: it is exactly 1.0 on 66% of zero-sales days, against 48% of days with sales.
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
- **Stockouts are mostly sell-outs:** on the training split, 92% of partial-stockout days stay out of stock through to 22:00, 93% have a single unbroken stockout block in selling hours, and 85% are both: the product sells out and isn't restocked that day. (The first check, on both splits, gave 91% for a single block; that figure could not be reproduced on the training split.) 15% of partial-stockout days are restocked during the day, mostly at 14:00-16:00, and replenishment is mostly overnight ([EDA §4](../notebooks/03_stockouts_hidden_demand.ipynb)).
- Every series has stockouts. Median series stockout rate is 17.5% of selling hours; the 90th percentile is 28.7%.
- About 2.9% of stockout hours record a sale (training split; earlier quoted as 3.6%), 2.5% of all sales. They are mostly flag noise and night hours. The first stockout hour of a sell-out barely sells, so the flag starts when stock runs out; hours just before a restock sell more often (22%), consistent with restocks partway through the hour.
- **Stockout exposure is a product trait:** 69% of the variance in series stockout rates lies between products, 3% between stores.
- **Full-day stockouts are short:** 69% of runs last one day; 9% of full-day days lie in runs of 7+ days, and only 40 such runs reach the last day of the data.
- **Hidden demand:** stockouts hide about 17% of demand (range 16-23%), and about 45% of the rise in recorded sales over the split is better availability rather than demand ([EDA §6](../notebooks/03_stockouts_hidden_demand.ipynb)).

**Discounts**

- 51% of store-SKU-days have some discount; median discount ratio 0.99, lower quartile 0.85. Promotion rose over the split (discounted days from 42% to 58% a week).
- **Promotion lift** (recovered demand, within series, day type and week): discount and activity together +43%; a discount alone +18%; deeper discounts lift more up to 20% off (+12% at 0-5% off, +52% at 10-20% off), beyond which the estimate is uncertain. Combined promotions make a stockout day 43% more likely.
- **Weather** explains little: precipitation is the only notable signal (+1.6% demand per standard deviation of a store's local deviation), and most of that is slow local trend (+0.5% within a week). The weather fields change slowly, so past precipitation carries nearly the same signal as same-day precipitation.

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
- **Latent demand recovery:** applied only to hours 06:00-22:00. Night-time stockout flags are ignored: they follow closing time (37-42% of night hours are flagged), not stock.
- **Sales in stockout hours:** kept as recorded. Recovered demand in a stockout hour is the larger of the recorded sales and the fill, so recovery never reduces recorded sales.
- **Multi-day outages ([D8](decisions.md#d8-demand-treatments)):** full-day stockouts in runs of 7 or more days are treated as unavailable: not recovered, and left out of the recovered training target and of the all-days scoring view. They are 0.36% of days and 2% of hidden demand. Shorter full-day stockouts are recovered from the series' usual level. Implemented with `qcommerce.data.outages.run_length`.
- **Profiles and usual levels:** learned only from fully in-stock days in the fit window, by day type from the corrected calendar. A series with no clean day in the fit window takes its usual level from all its fit days, which understates it; this affects 0.6% of series in the first final-comparison fit window.
- **Discount outliers:** clip values above 1.0 to 1.0. Treat discount = 0 as **missing**: set it to 1.0 for features and add a `discount_missing` flag; it is not a promotion (decided in EDA §7; replaces "keep and flag").
- **Extreme sales days:** kept as real demand, with no cap on targets or profiles. The largest days are the two best-selling products on strong June days, spread across the day; days above 10× their series' mean are 105, 0.02% of sales ([EDA §9](../notebooks/05_segments_drift_oddities.ipynb)).
- **12 May (Mother's Day):** the strongest day of the split, inside every final-comparison fit window. A one-off event with no feature.
- **Units:** keep normalized units everywhere; report results as relative differences.
- **Calendar:** do not use `holiday_flag` as a feature. Derive calendar features from the date and the official 2024 holiday schedule, kept as a small table in code with tests (`qcommerce.data.calendar`):
  - `day_of_week`
  - `is_public_holiday`: official days off in the holiday breaks: 4-6 April, 1-5 May and 8-10 June.
  - `is_makeup_workday`: 7 April, 28 April and 11 May.
  - `is_day_off`: a weekend or public holiday that is not a makeup working day.

  No public holidays or makeup working days fall in the test week (26 June to 2 July). `holiday_flag` is kept in the raw data for reference only.

## Open questions for the stockout analysis

- ~~How does stockout timing vary by category, store and weekday?~~ Answered in EDA §4: the median sell-out starts at 16:00 everywhere; stockout rates vary by product far more than by store or city, and are highest on Sundays.
- ~~Do discounts and promotions raise stockout rates?~~ Answered in EDA §7: discount and activity together make a stockout day 43% more likely; either alone does not.
- Is stockout behaviour different in the test week (59% fully in stock against 56% in training)? Left open on purpose: answering it means studying the test week, which stays untouched until the final evaluation. The training split already shows the stockout rate moving week to week (15-28%, [EDA §8](../notebooks/05_segments_drift_oddities.ipynb)).
- ~~What do the 3.6% of sales recorded in stockout hours look like? Are they partial hours or flag errors?~~ Answered in EDA §4: 2.9% of stockout hours record a sale. Interior stockout hours are flag noise (a sale 2.0% of the time, mean 0.003); hours just before a restock are partial hours (22%).
- ~~What are the 0-discount rows: giveaways, bundles or errors?~~ Answered in EDA §7: a missing price ratio for the two best-selling products.
