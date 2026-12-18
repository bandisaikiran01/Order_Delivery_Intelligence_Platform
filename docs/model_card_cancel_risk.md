# Model card: order cancellation-risk model

*Draft generated from the saved model and the test set; read it, correct it and add your own judgement before you submit.*

**Model.** `XGBClassifier` ((e) XGBoost, scale_pos_weight) inside a scikit-learn pipeline, version `cancel-e4bdbdd5`, file `models/cancel_pipeline.joblib`, served by `POST /predict/cancel-risk`.
The decision threshold **0.60** was chosen on training out-of-fold predictions by business cost (a missed cancellation INR 120, a needless intervention INR 15) and saved in `models/cancel_threshold.json`.
**Features.** Numeric: distance_km, rider_load, items, order_value_inr, promo_used, avg_prep_min, rating, price_tier, hour_sin, hour_cos, is_peak, rest_freq, dist_x_rain. Categorical: city, weather, payment_mode, cuisine, dist_band. They are built from the raw order columns restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used by `build_features` (the first step of the saved pipeline). `refund_issued`, `delivery_time_min` and `prep_time_min` are excluded (leakage register; a model that used `refund_issued` scored near-perfectly because the column contains the answer).

## Intended use
Rank new orders by cancellation risk so that support can act early: a proactive confirmation message for medium risk and a human call for high risk (see the oversight policy in the Part E report). It is **not** meant to refuse, delay or penalise a customer or restaurant, and a flag is a reason to look, not a decision.

## Training data
`data/train.csv`: 9568 synthetic orders, 6.5% cancelled (an imbalanced target, so PR-AUC and class weighting were used; SMOTE was compared inside the cross-validation folds). Test set: 2392 orders, 6.6% cancelled.

## Metrics (test set)
| metric | value |
| --- | --- |
| PR-AUC | 0.323 (positive rate 0.066; gate: at least twice the rate) |
| ROC-AUC | 0.792 |
| Cost per 1,000 orders at threshold 0.60 | INR 5543 |
| Cost per 1,000 orders at threshold 0.50 | INR 5387 |

### By segment (at threshold 0.60)
| segment type | segment | orders | cancellations | PR-AUC | recall at 0.60 | precision at 0.60 | cost per 1,000 (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all orders | all | 2392 | 157 | 0.323 | 0.548 | 0.214 | 5543.478 |
| city | Bengaluru | 518 | 33 | 0.216 | 0.485 | 0.178 | 6081.081 |
| city | Delhi | 450 | 25 | 0.419 | 0.600 | 0.231 | 4333.333 |
| city | Hyderabad | 426 | 29 | 0.294 | 0.586 | 0.246 | 5211.268 |
| city | Mumbai | 525 | 29 | 0.363 | 0.655 | 0.183 | 4714.286 |
| city | Pune | 473 | 41 | 0.425 | 0.463 | 0.257 | 7325.581 |
| weather | clear | 1670 | 102 | 0.306 | 0.559 | 0.213 | 5119.760 |
| weather | heavy_rain | 184 | 28 | 0.489 | 0.679 | 0.288 | 9701.087 |
| weather | missing | 46 | 2 | n/a | 0.500 | 0.125 | 4891.304 |
| weather | rain | 492 | 25 | 0.199 | 0.360 | 0.148 | 5487.805 |
| promo used | no | 1662 | 129 | 0.359 | 0.581 | 0.223 | 6254.513 |
| promo used | yes | 730 | 28 | 0.150 | 0.393 | 0.167 | 3924.658 |

## Limitations
- Only about 157 real cancellations in the test set, and a few dozen per city or weather type, so segment figures are noisy (PR-AUC is blank where fewer than 5 positives exist).
- Probabilities are inflated by class weighting and are not calibrated, so a score of 0.6 does not mean a 60 percent chance; use the score for ranking and thresholds, not as a literal probability.
- Precision at the chosen threshold is low (most flagged orders do not cancel), so the action taken on a flag must be cheap or reversible.
- Synthetic data: real cancellation reasons (stock-outs, rider shortage, app outages) are not modelled.
- The threshold depends on the cost assumptions; if the real costs differ, the threshold must be recomputed.

## Ethical considerations
- Fairness across the five cities is reported in the Part E report; with few positives per city the differences are uncertain, and per-city thresholds were considered but not adopted.
- Flags must not lead to automatic denial of service or a worse experience for the flagged customer; a human decides in the high-risk band.
- No identifiers are logged (privacy decision in the Part E report), and the model uses no personal attributes beyond city and order details.
- Drift monitoring and the release gates apply; retraining follows the rule in the drift section.
