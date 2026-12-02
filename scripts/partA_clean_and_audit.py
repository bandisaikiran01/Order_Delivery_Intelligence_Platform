"""Part A, script 1: clean, assert, split, flag outliers, impute, write audit log.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py)
"""
import json
import numpy as np
from src import cleaning as C

np.random.seed(C.SEED)

# ---- load, clean, assert ----
raw = C.load_raw()
clean, log = C.clean_orders(raw)
C.check_cleaned(clean)
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# ---- split BEFORE any statistics ----
train, test = C.split_orders(clean)
print(f"Split: train={len(train)}, test={len(test)}")
print("Cancel rate train/test:", round(train.cancelled.mean(), 4), round(test.cancelled.mean(), 4))

# ---- outlier flag (fences from train only), keep the rows ----
train, test, fences = C.flag_outliers(train, test)
n_tr, n_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print(f"Outlier fences (train only): {fences['lower']:.1f} .. {fences['upper']:.1f}")
print(f"Flagged outliers: train={n_tr}, test={n_te}")

# data/train.csv and data/test.csv keep their missing values
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
n_missing = C._missing(train) + C._missing(test)
log.append(("5. flag value outliers (rows kept)", len(train) + len(test), n_missing))

# ---- impute (train-only statistics), save imputed copies ----
train_i, test_i, fill = C.impute_train_test(train, test)
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
log.append(("6. impute from train medians/mode", len(train_i) + len(test_i), 0))
print("Imputation values (from train):", fill)
print("Missing after imputation: train=0, test=0 (asserted)")

# ---- audit report ----
report = f"""# Part A: Data foundation and statistical audit

## 1. Cleaning log

Counts are logged after each cleaning step. The missing-cell count covers
`distance_km`, `prep_time_min`, `rider_load` and `weather` together.

{C.log_to_markdown(log)}

Reading the table:
- Step 1 removes the exact duplicate rows ({log[0][1] - log[1][1]} rows).
- Step 2 changes no row count, but the missing count rises by {log[2][2] - log[1][2]} because the text `NA` in `weather` becomes a true missing value.
- Step 3 changes types only (order value to float, timestamp to datetime, each of the two date formats parsed with its own explicit format string).
- Step 4 removes {log[3][1] - log[4][1]} rows with impossible values (`items` equal to 0 or negative `distance_km`).
- Steps 5 and 6 act on the train/test pair (rows shown are train plus test).

Cleaned row count: **{len(clean):,}**.
`order_value_inr` and `items` were not altered, so the extreme baskets remain for Part C.

## 2. Assertions (all passed)

No duplicate rows; exactly five cities (Bengaluru, Mumbai, Delhi, Hyderabad, Pune); `items` >= 1;
`distance_km` > 0 wherever present; every `order_ts` parsed and within 2026-01-01 00:00 to 2026-04-30 23:59;
`order_value_inr` numeric; `order_id` unique.

## 3. Train/test split (done before any statistic)

80/20 split, `random_state=42`, stratified on `cancelled`.

| Set | Rows | Cancelled | Cancel rate |
| --- | ---: | ---: | ---: |
| train | {len(train):,} | {int(train.cancelled.sum())} | {train.cancelled.mean():.4f} |
| test | {len(test):,} | {int(test.cancelled.sum())} | {test.cancelled.mean():.4f} |

## 4. Value outliers (IQR fences from the training set only)

Q1 = {fences['q1']:.1f}, Q3 = {fences['q3']:.1f}, IQR = {fences['iqr']:.1f};
fences: lower = {fences['lower']:.1f}, upper = {fences['upper']:.1f}.
The fences were computed on the training set and applied unchanged to the test set.
Flagged rows are kept (not removed or capped).

| Set | Rows flagged `is_value_outlier` |
| --- | ---: |
| train | {n_tr} |
| test | {n_te} |

## 5. Imputation (training-set statistics only)

Medians for numeric columns and the mode for `weather` were computed on the training set
and applied to both sets. Zero missing values remain in `data/train_imputed.csv` and
`data/test_imputed.csv` (asserted). `data/train.csv` and `data/test.csv` keep their missing
values; the Part B pipelines impute inside cross-validation.

| Column | Fill value |
| --- | --- |
""" + "\n".join(f"| {k} | {v} |" for k, v in fill.items()) + "\n"

with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write(report)
print("Wrote reports/partA_data_audit.md")