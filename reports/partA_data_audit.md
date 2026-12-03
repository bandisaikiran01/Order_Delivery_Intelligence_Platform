# Part A: Data foundation and statistical audit

## 1. Cleaning log

Counts are logged after each cleaning step. The missing-cell count covers
`distance_km`, `prep_time_min`, `rider_load` and `weather` together.

| Step | Rows | Missing cells (distance_km, prep_time_min, rider_load, weather) |
| --- | ---: | ---: |
| raw file | 12,400 | 1,245 |
| 1. remove exact duplicates | 12,000 | 1,200 |
| 2. standardise strings (NA text -> missing) | 12,000 | 1,440 |
| 3. correct types (value, timestamp) | 12,000 | 1,440 |
| 4. remove impossible values | 11,960 | 1,437 |
| 5. flag value outliers (rows kept) | 11,960 | 1,437 |
| 6. impute from train medians/mode | 11,960 | 0 |

Reading the table:
- Step 1 removes the exact duplicate rows (400 rows).
- Step 2 changes no row count, but the missing count rises by 240 because the text `NA` in `weather` becomes a true missing value.
- Step 3 changes types only (order value to float, timestamp to datetime, each of the two date formats parsed with its own explicit format string).
- Step 4 removes 40 rows with impossible values (`items` equal to 0 or negative `distance_km`).
- Steps 5 and 6 act on the train/test pair (rows shown are train plus test).

Cleaned row count: **11,960**.
`order_value_inr` and `items` were not altered, so the extreme baskets remain for Part C.

## 2. Assertions (all passed)

No duplicate rows; exactly five cities (Bengaluru, Mumbai, Delhi, Hyderabad, Pune); `items` >= 1;
`distance_km` > 0 wherever present; every `order_ts` parsed and within 2026-01-01 00:00 to 2026-04-30 23:59;
`order_value_inr` numeric; `order_id` unique.

## 3. Train/test split (done before any statistic)

80/20 split, `random_state=42`, stratified on `cancelled`.

| Set | Rows | Cancelled | Cancel rate |
| --- | ---: | ---: | ---: |
| train | 9,568 | 626 | 0.0654 |
| test | 2,392 | 157 | 0.0656 |

## 4. Value outliers (IQR fences from the training set only)

Q1 = 404.0, Q3 = 1066.0, IQR = 662.0;
fences: lower = -589.0, upper = 2059.0.
The fences were computed on the training set and applied unchanged to the test set.
Flagged rows are kept (not removed or capped).

| Set | Rows flagged `is_value_outlier` |
| --- | ---: |
| train | 124 |
| test | 30 |

## 5. Imputation (training-set statistics only)

Medians for numeric columns and the mode for `weather` were computed on the training set
and applied to both sets. Zero missing values remain in `data/train_imputed.csv` and
`data/test_imputed.csv` (asserted). `data/train.csv` and `data/test.csv` keep their missing
values; the Part B pipelines impute inside cross-validation.

| Column | Fill value |
| --- | --- |
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

## 6. Merged training table (task 5)

`data/train_imputed.csv` left-joined to `restaurants.csv` (indicator `_merge_restaurant`) and `customers.csv` (indicator `_merge_customer`; `customers.city` dropped before the merge so there is no duplicate city column). Rows: 9,568. No row is `left_only` in either indicator (asserted).

**(a) Mean delivery time, order count and cancellation rate by city and weather**

| city | weather | mean_delivery_min | orders | cancel_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

**(b) Percentage of orders with delivery_time_min above 60, by city**

| city | pct_over_60_min |
| --- | --- |
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |

## 7. NumPy cross-check (task 6)

Computed from the same imputed training frame with Boolean masks and matrix operations (no Python loop over rows). The 5 x 3 matrix has cities as rows and weather as columns.

| index | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683 | 65.616 | 57.988 |
| Delhi | 51.388 | 64.714 | 57.213 |
| Hyderabad | 51.418 | 65.839 | 56.650 |
| Mumbai | 51.495 | 64.611 | 58.150 |
| Pune | 51.621 | 67.694 | 57.215 |

Maximum absolute difference from the pandas tables: matrix = 1.07e-13, per-city percentage = 3.55e-15 (both below 1e-6, asserted).

## 8. Exploratory analysis, training set only (task 7)

**Skewness before and after a natural-log transform**

| column | skew_raw | skew_after_log |
| --- | --- | --- |
| delivery_time_min | 0.717 | -0.089 |
| order_value_inr | 10.576 | 0.667 |

**Three features most correlated with delivery_time_min** (Pearson r on the merged training table; identifiers, `cancelled` and `refund_issued` are excluded because they are not order-time features)

| index | pearson_r |
| --- | --- |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

**Full correlation list (for reference)**

| index | pearson_r |
| --- | --- |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |
| rider_load | 0.1915 |
| order_value_inr | 0.0210 |
| price_tier | 0.0178 |
| items | 0.0148 |
| late_night_share | 0.0112 |
| rating | 0.0112 |
| promo_share | -0.0110 |
| promo_used | -0.0100 |
| avg_order_value_inr | 0.0064 |
| is_value_outlier | 0.0064 |
| monthly_orders | -0.0011 |

## 9. Data-quality table (task 7)

Defects are counted on the raw file after removing the 400 exact duplicates (the duplicates are an additional uniqueness defect fixed by step 1). These are counts of defects in the source data that the cleaning steps remove, not statistics used by any model. Completeness counts missing cells; the other rows count affected rows (a row can have more than one defect).

| dimension | defect found | affected rows (cells for completeness) | fixed by |
| --- | --- | --- | --- |
| accuracy | impossible values: items = 0 (25 rows) and distance_km < 0 (15 rows) | 40 | step 4 (remove impossible values) |
| completeness | missing cells in distance_km/prep_time_min/rider_load (1200) plus the text NA in weather (240) | 1440 | step 2 (NA text -> missing); imputed from training medians/mode after the split |
| consistency | dates in two formats (2400 day-first rows), city spelling/case/spaces (1438 rows), order value stored as text (1200 rows) | 5038 | steps 2 and 3 (strings, types) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: none found | 0 | none needed (checked by assertion in step 3 output) |

## 10. Hypothesis tests, imputed training set (task 8)

All tests use significance level 0.05 and `data/train_imputed.csv` only.

### Test 1: delivery time, clear vs rain weather

- Sample: 500 random orders per group (`random_state=42`); clear mean = 51.50 min, rain mean = 58.28 min.
- Normality (Shapiro-Wilk, H0: the sample is normally distributed): clear W = 0.9658, p = 2.17e-09; rain W = 0.9823, p = 9.23e-06.
- Choice of test: at least one sample rejects normality, so the rank-based Mann-Whitney U test is used instead of the t-test.
- **H0:** delivery time has the same distribution (no location shift) in clear and rain weather. **H1:** it differs.
- Test: Mann-Whitney U test; statistic = 89128.5000; p-value = 4e-15; significance level = 0.05.
- **Decision:** p = 3.996e-15 < 0.05: reject H0. Rain changes delivery time, so the ETA must account for weather.
- **Type I error** here would mean concluding that rain changes delivery time when it does not; **Type II error** would mean missing a real rain effect and showing customers unrealistic estimates on rainy days.

### Test 2: delivery time across the five cities

**City means**

| city | mean | count |
| --- | --- | --- |
| Bengaluru | 54.114 | 1892 |
| Delhi | 53.734 | 1862 |
| Hyderabad | 53.510 | 1733 |
| Mumbai | 54.000 | 2119 |
| Pune | 54.169 | 1962 |

- Choice of test: test 1 argued against normality, so the Kruskal-Wallis test is used instead of ANOVA.
- **H0:** delivery time has the same distribution in all five cities. **H1:** at least one city differs.
- Test: Kruskal-Wallis H test; H = 2.9936; p-value = 0.559; significance level = 0.05.
- **Decision:** p = 0.5589 >= 0.05: fail to reject H0. City alone does not explain delivery-time differences here, so a single city-independent ETA baseline is reasonable. Every city has same set of problems like heavy traffic with long waits at signals. Crowded streets and busy roads round the clock and high number of orders, so there is not much difference in which city the average delivery time stays the same.

### Test 3: payment mode vs cancellation (chi-square test of independence)

**Observed frequencies**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected frequencies under independence**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- **H0:** payment_mode and cancelled are independent. **H1:** they are associated.
- Test: chi-square; statistic = 182.2249; degrees of freedom = 3; p-value = 2.92e-39; significance level = 0.05.
- **Decision:** p = 2.917e-39 < 0.05: reject H0. Cancellation rates differ by payment mode, so payment mode is worth keeping as a risk feature.
- A significant association does not prove that payment mode causes cancellation: other factors (for example order value or distance) can differ across payment modes and drive both.

### Test 4: 95 percent confidence interval for mean delivery time

- n = 9,568; x-bar = 53.917 min; s = 14.557 min; interval = x-bar +/- 1.96 * s / sqrt(n) = 53.917 +/- 0.292, i.e. **(53.625, 54.208) minutes**.
- Correct interpretation: if we repeated the sampling and built an interval this way many times, about 95 percent of those intervals would contain the true mean; it does not say there is a 95 percent chance that this particular interval contains it.
