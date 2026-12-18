# Model card: delivery-time (ETA) estimator

*Draft generated from the saved model and the test set; read it, correct it and add your own judgement before you submit.*

**Model.** `Lasso` regression inside a scikit-learn pipeline (`build_features` -> imputation, scaling, one-hot -> model), version `eta-db8e2ff5`, file `models/eta_pipeline.joblib`, served by `POST /predict/eta`.
**Features.** Numeric: distance_km, rider_load, items, order_value_inr, promo_used, avg_prep_min, rating, price_tier, hour_sin, hour_cos, is_peak, rest_freq, dist_x_rain. Categorical: city, weather, payment_mode, cuisine, dist_band. They are built from the raw order columns restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used by `build_features` (the first step of the saved pipeline). `prep_time_min`, `refund_issued` and the target are excluded (leakage register).

## Intended use
Show a customer an estimated delivery time in minutes when an order is placed, and give operations a planning figure. It is **not** meant for rider performance evaluation, penalties, pricing, or any decision about an individual.

## Training data
`data/train.csv`: 9568 synthetic orders (seed 2026 generator, cleaned in Part A, 80/20 train/test split with seed 42). Model selection used 5-fold cross-validation and an 80/20 validation split of the training set; the test set was used once, for the final figures.
Five cities, six cuisines, 240 restaurants. Restaurant order frequencies from the training set are stored inside the pipeline.

## Metrics (test set, 2392 orders)
| metric | value |
| --- | --- |
| RMSE (minutes) | 5.581 |
| MAE (minutes) | 4.149 |
| R2 | 0.857 |
| Baseline RMSE (train mean) | 14.750 |
| Reduction vs baseline | 62.2% (target: at least 30%) |

### By segment
| segment type | segment | orders | RMSE (min) | MAE (min) |
| --- | --- | --- | --- | --- |
| city | Bengaluru | 518 | 5.280 | 4.096 |
| city | Delhi | 450 | 5.480 | 4.033 |
| city | Hyderabad | 426 | 5.432 | 3.869 |
| city | Mumbai | 525 | 5.424 | 4.087 |
| city | Pune | 473 | 6.259 | 4.640 |
| peak hour (19 to 21) | off-peak | 1448 | 5.482 | 4.097 |
| peak hour (19 to 21) | peak | 944 | 5.730 | 4.230 |
| weather | clear | 1670 | 5.623 | 4.103 |
| weather | heavy_rain | 184 | 5.066 | 4.066 |
| weather | missing | 46 | 6.450 | 5.059 |
| weather | rain | 492 | 5.532 | 4.252 |
| distance band | d1_0to2km | 540 | 4.186 | 3.373 |
| distance band | d2_2to5km | 1075 | 4.782 | 3.793 |
| distance band | d3_5to10km | 579 | 5.423 | 4.303 |
| distance band | d4_over10km | 107 | 6.952 | 5.601 |
| distance band | missing | 91 | 14.166 | 10.283 |

## Limitations
- Trained on synthetic data from a simple generator; real traffic, road closures, restaurant outages and festival peaks are not represented, so real-world error will be larger.
- The model gives one number without an uncertainty interval, so a customer cannot be told how reliable it is.
- Segments with few orders (see the counts above) have noisy error estimates; differences between segments of this size should not be over-read.
- It does not use the realised kitchen time, so it cannot react to a slow kitchen after the order is placed.
- Restaurants unseen in training get a frequency count of 0; accuracy for new restaurants is unmeasured.

## Ethical considerations
- The estimate affects customer expectations and could be used to pressure riders if it were repurposed for performance targets; the intended use above excludes this.
- Errors are reported by city, peak hour, weather and distance so that a systematically worse service area would be visible; no personal attributes of customers or riders are used.
- Drift is monitored (`mlops/drift.py`) and the release gates (`mlops/pipeline_gates.py`) must pass before a new version is released.
