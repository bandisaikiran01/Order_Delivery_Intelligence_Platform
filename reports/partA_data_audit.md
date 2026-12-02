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
