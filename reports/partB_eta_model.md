# Part B, Stage 1: delivery-time (ETA) regression

## 1. Problem framing

**Business brief:** show customers a delivery time they can trust.

**ML problem:** supervised regression. Target `delivery_time_min` (minutes from order to delivery),
predicted from information available when the estimate is shown. Success metric: RMSE, which is in
minutes and penalises large misses (a badly wrong estimate costs more trust than several small ones).
MAE and R-squared are reported as secondary figures.

**Baseline:** predict the training-set mean (53.917 min) for every order.
Baseline RMSE on the test set (reporting figure only, not used for any choice): **14.750 min**.

**Success criterion:** the final model must reduce test RMSE by at least 30 percent relative to the baseline,
i.e. reach a test RMSE of at most **10.325 min**. Whether the final model meets this is reported from
the FINAL row of `experiments/experiment_log.csv`.

**Protocol:** the test set is never used to choose a model, hyper-parameter, feature or stopping point.
Choices use 5-fold cross-validation on the training set (`KFold`, shuffle, seed 42) and the ETA validation split
(80/20 random split of the training set, seed 42, defined once in `src/features.py`).

## 2. Features and leakage register

`build_features(df, freq_counts)` in `src/features.py` (a) joins `restaurants.csv`, (b) extracts the hour and a
peak-hour flag (19 to 21 inclusive), (c) encodes the hour as sine and cosine, (d) frequency-encodes `restaurant_id`
from a dictionary of training-set order counts (an unseen id gets 0), and (e) builds one interaction feature
(`dist_x_rain` = distance times a rain indicator) and one binned feature (`dist_band`: 0-2, 2-5, 5-10, over 10 km).

It is the **first step of every saved pipeline**, wrapped as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, followed by a column transformer
(median imputation and scaling for numeric features; most-frequent imputation and one-hot encoding for categorical
features, unknown categories ignored). Everything is fitted on training data only. The frequency counts use no target,
so computing them once on the whole training set is acceptable; they are stored inside the pipeline and are never
recomputed from new data.

Linear-family models use `OneHotEncoder(drop="first", handle_unknown="ignore")`; tree models may keep the full
one-hot encoding.

**Full-rank check (linear-family design matrix with intercept):** columns = 31, `np.linalg.matrix_rank` = 31.
The rank equals the number of columns, so individual coefficients are identifiable.

**Leakage register**

| column | decision | reason |
| --- | --- | --- |
| order_id | excluded | Identifier: no predictive meaning, only memorisation risk. |
| customer_id | excluded | Identifier; customer behaviour is not part of the ETA design, and ids would not generalise. |
| restaurant_id | used indirectly | Not used raw. Used to join restaurant attributes and as a training-set frequency count. |
| order_ts | used indirectly | Known at order time. Only hour, a peak flag and sine/cosine of the hour are used. |
| city, items, order_value_inr, distance_km, weather, payment_mode, promo_used | used | All known when the order is placed (weather from the current conditions). |
| rider_load | **kept** | Orders already assigned to the rider is known to the dispatch system at the moment the estimate is shown, so it is available at serving time. |
| prep_time_min | **excluded** | This is the realised kitchen time for this order, only known after the kitchen has finished. The restaurant's typical preparation time (`avg_prep_min`) is known in advance and is used instead. |
| delivery_time_min | excluded (target) | This is the quantity being predicted. |
| cancelled | excluded | Outcome of the order, recorded after the fact; also the Stage 2 target. |
| refund_issued | excluded | Recorded after the order outcome; it is 1 for every cancelled order, so it would leak the outcome. |
| is_value_outlier | excluded | Flag derived in Part A from order value; adds nothing beyond `order_value_inr`. |

## 3. Linear and distance-based models

**Linear regression** (scaled numeric features, `drop="first"` dummies): 5-fold CV RMSE = 5.416 (std 0.169),
validation RMSE = 5.414 min.

**Three largest coefficients by absolute value** (fit on the whole training set). Numeric features were standardised,
so `coefficient` is minutes per one standard deviation; the last column converts it to minutes per original unit.
A dummy coefficient is a difference from its baseline category (baselines: city=Bengaluru, weather=clear, payment_mode=card, cuisine=Biryani, dist_band=d1_0to2km).

| feature | coefficient | meaning |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.0297 | +14.030 min vs baseline category 'clear' |
| num__distance_km | 11.5018 | +4.242 min per +1 unit of distance_km |
| cat__weather_rain | 5.9600 | +5.960 min vs baseline category 'clear' |

**k-nearest-neighbours regression** (features scaled; k from the odd values 3 to 31; 5-fold CV on the training set,
shuffle, seed 42). Chosen k = **13** (lowest mean CV RMSE).

| k | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- |
| 3.0000 | 8.1472 | 0.1939 | 8.0444 |
| 5.0000 | 7.7391 | 0.2171 | 7.6369 |
| 7.0000 | 7.5475 | 0.2118 | 7.4625 |
| 9.0000 | 7.4465 | 0.2345 | 7.3264 |
| 11.0000 | 7.4098 | 0.2081 | 7.3166 |
| 13.0000 | 7.3963 | 0.2073 | 7.2803 |
| 15.0000 | 7.4178 | 0.2024 | 7.3031 |
| 17.0000 | 7.4200 | 0.1920 | 7.3056 |
| 19.0000 | 7.4381 | 0.2045 | 7.3360 |
| 21.0000 | 7.4646 | 0.2165 | 7.3506 |
| 23.0000 | 7.4740 | 0.2138 | 7.3670 |
| 25.0000 | 7.4846 | 0.2102 | 7.3967 |
| 27.0000 | 7.4968 | 0.2091 | 7.3939 |
| 29.0000 | 7.5167 | 0.2146 | 7.4110 |
| 31.0000 | 7.5389 | 0.2120 | 7.4422 |

KNN loses to Linear Regression because delivery time showed a reasonably predictable trend with features such as weather, distance, and traffic conditions. Unlike KNN, which depends heavily on finding similar historical orders, Linear Regression generalizes the relationship across the entire dataset, making predictions faster and often more reliable for large-scale food delivery systems.

## 4. Regularisation

Penalty strength chosen by 5-fold CV over a logarithmic grid of 11 values
(10^-3 to 10^2). ElasticNet uses `l1_ratio = 0.5`. All grid points are recorded in `experiments/experiment_log.csv`.

**Ridge** (best alpha = 1)

| alpha | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- |
| 0.0010 | 5.4164 | 0.1690 | 5.4135 |
| 0.0032 | 5.4164 | 0.1690 | 5.4135 |
| 0.0100 | 5.4164 | 0.1690 | 5.4135 |
| 0.0316 | 5.4164 | 0.1690 | 5.4135 |
| 0.1000 | 5.4164 | 0.1691 | 5.4134 |
| 0.3162 | 5.4164 | 0.1691 | 5.4133 |
| 1.0000 | 5.4164 | 0.1691 | 5.4129 |
| 3.1623 | 5.4164 | 0.1691 | 5.4116 |
| 10.0000 | 5.4175 | 0.1694 | 5.4086 |
| 31.6228 | 5.4266 | 0.1701 | 5.4068 |
| 100.0000 | 5.4806 | 0.1724 | 5.4373 |

**Lasso** (best alpha = 0.01)

| alpha | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- |
| 0.0010 | 5.4157 | 0.1690 | 5.4124 |
| 0.0032 | 5.4145 | 0.1689 | 5.4105 |
| 0.0100 | 5.4138 | 0.1689 | 5.4081 |
| 0.0316 | 5.4178 | 0.1691 | 5.4048 |
| 0.1000 | 5.4606 | 0.1707 | 5.4264 |
| 0.3162 | 5.7786 | 0.1742 | 5.7112 |
| 1.0000 | 6.4877 | 0.1658 | 6.4518 |
| 3.1623 | 8.6740 | 0.1828 | 8.7055 |
| 10.0000 | 13.5031 | 0.3130 | 13.2688 |
| 31.6228 | 14.5551 | 0.2913 | 14.3093 |
| 100.0000 | 14.5551 | 0.2913 | 14.3093 |

**ElasticNet** (best alpha = 0.001)

| alpha | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- |
| 0.0010 | 5.4162 | 0.1691 | 5.4107 |
| 0.0032 | 5.4176 | 0.1693 | 5.4072 |
| 0.0100 | 5.4304 | 0.1702 | 5.4073 |
| 0.0316 | 5.5080 | 0.1730 | 5.4583 |
| 0.1000 | 5.7472 | 0.1756 | 5.6653 |
| 0.3162 | 6.2275 | 0.1795 | 6.1149 |
| 1.0000 | 7.6240 | 0.2023 | 7.4820 |
| 3.1623 | 10.6873 | 0.2378 | 10.5318 |
| 10.0000 | 13.6479 | 0.2770 | 13.4436 |
| 31.6228 | 14.5551 | 0.2913 | 14.3093 |
| 100.0000 | 14.5551 | 0.2913 | 14.3093 |

**Lasso at its chosen strength** sets exactly **10** of 30 coefficients to zero:
num__items, num__rating, num__hour_sin, num__rest_freq, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza.
A zeroed dummy means that category is no different from its baseline category. Ridge sets 0 coefficients exactly to zero.

**Why Lasso can zero coefficients and Ridge cannot:** the L1 penalty (sum of absolute values) has a kink at zero, so the
optimum often sits exactly on that kink for weak features; the L2 penalty (sum of squares) has a zero gradient at zero and
only shrinks coefficients smoothly towards, but never exactly to, zero.

Lasso set 10 feature coefficients to zero, effectively removing those features from the model. This reduced model complexity and helped mitigate overfitting, improving the model's ability to generalize to unseen data.

## 5. Tree ensembles

**Random forest** (200 trees, `min_samples_leaf=10`, full one-hot encoding), fitted on the 80% part of the training set
with out-of-bag scoring.

| Measure | R-squared |
| --- | ---: |
| Out-of-bag (80% part) | 0.8361 |
| ETA validation split (20%) | 0.8341 |
| Test set (reporting figure only) | 0.8299 |

The out-of-bag and validation figures should be close, because both measure performance on rows the trees did not train on.

The Random Forest achieved an OOB R² of 0.8361 and a validation R² of 0.8341, which are almost identical. This is expected because both metrics evaluate the model on observations that were not used to train the corresponding trees. During bootstrap sampling, approximately one-third of the training records are left out of each tree and become Out-of-Bag samples. The OOB score therefore acts as an internal validation measure. Since both OOB and validation scores estimate performance on unseen data, similar values indicate that the Random Forest generalizes consistently and is not heavily overfitting.

**Five most important features, two methods** (random forest fitted on the 80% part; permutation importance on the
validation split, 10 repeats, measured as the increase in RMSE in minutes when the column is shuffled)

Impurity-based importance:

| feature | impurity |
| --- | --- |
| num__distance_km | 0.6966 |
| num__avg_prep_min | 0.1294 |
| num__dist_x_rain | 0.0577 |
| num__rider_load | 0.0276 |
| num__is_peak | 0.0245 |

Permutation importance:

| feature | permutation_rmse_increase |
| --- | --- |
| num__distance_km | 9.8783 |
| num__avg_prep_min | 2.7841 |
| num__dist_x_rain | 1.3859 |
| num__is_peak | 0.6992 |
| num__rider_load | 0.6745 |

The two rankings can disagree because impurity importance is computed on training data and favours features with many
possible split points, and it splits the credit between correlated features, while permutation importance measures the
loss in held-out accuracy when a feature is scrambled.

As a result, impurity importance reports relative contributions, while permutation importance reports the actual impact on predictive accuracy. This explains why distance_km has an impurity score of 0.6966 but causes a much larger RMSE increase of 9.88 minutes when shuffled.

**XGBoost** with early stopping (patience 50 rounds, learning rate 0.05, depth 4) evaluated on the same ETA validation
split: best iteration = **170**. Early stopping is used only for this fit; the cross-validated and tuned versions
use a fixed number of trees.

## 6. Validation protocol, tuning and experiment tracking

**Protocol.** Candidates are compared by 5-fold CV RMSE on the training set (shuffle, seed 42). `val_rmse` is the RMSE
on the ETA validation split for a fit on the other 80% of the training set. The test set is evaluated once, for the
single chosen model, after the choice is made.

**Tuning.** An exhaustive grid search (`GridSearchCV`) over the random forest (max_depth in 8, 12, none;
min_samples_leaf in 10, 20, 40; 200 trees: 9 configurations), and a randomised search (`RandomizedSearchCV`, 20 sampled
configurations) over XGBoost (trees, depth, learning rate, subsample, column sample, min child weight, L2 penalty).
No `early_stopping_rounds` is set on any estimator inside a cross-validated search (asserted on the log).

**Experiment log.** `experiments/experiment_log.csv` holds **81 rows** (80 runs plus the FINAL row).
`data_version` is the SHA-256 of `data/train.csv`: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Test columns are empty everywhere except the
FINAL row.

Best run per model family (by mean CV RMSE):

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- | --- |
| LAS-02 | Lasso | 5.4138 | 0.1689 | 5.4081 |
| ELA-00 | ElasticNet | 5.4162 | 0.1691 | 5.4107 |
| RID-06 | Ridge | 5.4164 | 0.1691 | 5.4129 |
| LIN-01 | LinearRegression | 5.4164 | 0.1690 | 5.4135 |
| XGBRS-15 | XGBRegressor | 5.5110 | 0.1873 | 5.5049 |
| RFGS-03 | RandomForestRegressor | 5.8789 | 0.1551 | 5.8291 |
| KNN-13 | KNeighborsRegressor | 7.3963 | 0.2073 | 7.2803 |

**Chosen model:** run `LAS-02` (Lasso), the lowest mean CV RMSE of all logged runs
(5.4138), parameters `{"alpha": 0.01}`. Where two runs are within one fold standard
deviation of each other the choice is not statistically clear; the rule used here is still the lowest mean CV RMSE.

Lasso has a fold standard deviation of 0.1689.

The difference between:
Lasso and ElasticNet = 0.0024
Lasso and Ridge = 0.0026
Lasso and Linear Regression = 0.0026

All these differences are far smaller than the fold-to-fold variation of 0.1689.

Therefore, the performance differences between these top models are not statistically meaningful based on the cross-validation results. The winner was selected by the project's rule of choosing the model with the lowest mean CV RMSE, but the top four linear models should be considered effectively tied.

The linear models all performed extremely similarly, suggesting that delivery time is largely explained by stable linear relationships among predictors. Lasso was chosen because it had the lowest average validation error while also providing feature selection through coefficient shrinkage.

**Final result (FINAL row of the log; test set evaluated once):**

| Measure | Value |
| --- | ---: |
| Test RMSE (minutes) | 5.5809 |
| Test MAE (minutes) | 4.1493 |
| Test R-squared | 0.8568 |
| Baseline test RMSE (minutes) | 14.7496 |
| Reduction vs baseline | 62.2% |

**Success criterion (at least 30% reduction): MET** (5.581 against a limit of 10.325).

## 7. Residual and segment analysis (test set, final model)

Residual = actual minus predicted. Overall: mean = 0.009 min, standard deviation = 5.582 min.

**RMSE by city**

| segment | orders | rmse | mean_residual | residual_std |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 5.280 | 0.017 | 5.285 |
| Delhi | 450 | 5.480 | 0.166 | 5.483 |
| Hyderabad | 426 | 5.432 | -0.064 | 5.438 |
| Mumbai | 525 | 5.424 | 0.196 | 5.426 |
| Pune | 473 | 6.259 | -0.290 | 6.259 |

**RMSE by distance band** (cut points 2 km and 5 km; the orders with a missing distance fall in no band and are reported
separately)

| segment | orders | rmse | mean_residual | residual_std |
| --- | --- | --- | --- | --- |
| short (<= 2 km) | 540 | 4.186 | 0.140 | 4.187 |
| medium (2 to 5 km) | 1075 | 4.782 | -0.085 | 4.783 |
| long (> 5 km) | 686 | 5.688 | -0.147 | 5.691 |
| distance missing | 91 | 14.166 | 1.521 | 14.162 |

**Does the spread of errors grow with distance?** Residual standard deviation by band: short 4.19,
medium 4.78, long 5.69 min. It widens steadily with distance.
For the customer this means a single number is less trustworthy on long trips, so the app could show a range for them
(for example, a window around the estimate) and a point estimate for short trips.

**In business language:** a typical estimate is off by about 5.6 minutes (RMSE), and the average absolute miss is 4.1 minutes.

**Limitations:** The model performs well overall but has several limitations. Prediction accuracy deteriorates substantially when distance information is missing, producing an RMSE of about 14 minutes compared with roughly 4-6 minutes for most other segments. The model is also limited to the information available in its features and cannot account for unexpected operational events such as rider breakdowns, restaurant-specific delays, accidents, or road closures. In addition, the model was trained on synthetic data collected over a four-month period, so its performance may differ when applied to real-world delivery operations or future conditions that were not represented in the training data.

## 8. Artefact

The final pipeline (`build_features` as its first step, then preprocessing, then the Lasso) is saved with
`joblib.dump(..., compress=3)` as `models/eta_pipeline.joblib`.

| Property | Value |
| --- | --- |
| Size | 0.00 MB (limit 25 MB) |
| SHA-256 | `db8e2ff557b23f0b7a12d3025b163fad3c835bbd73348496e2dfc2a76c6e732c` |
| Check | loads, and predicts five rows of `data/test.csv` identically to the in-memory pipeline |

Predictions for the first five test rows: [50.09, 58.96, 57.54, 37.32, 58.08] minutes.

**Security note:** a joblib/pickle model file can run arbitrary code when loaded, so a model file must never be loaded
from an untrusted source.
