# Part B, Stage 2: cancellation-risk classifier

## 1. Framing and imbalance diagnostics

**Positive class:** `cancelled = 1` (the order was cancelled before delivery). The task is to estimate, at order time,
the probability that an order will be cancelled, so operations can confirm shaky orders proactively.

**Business costs:** a cancellation that is not flagged (false negative) costs INR 120 (a wasted rider dispatch); a flag on
an order that would have been completed (false positive) costs INR 15 (a confirmation call).

| Set | Orders | Cancelled (positive) | Completed (negative) | Positive rate |
| --- | ---: | ---: | ---: | ---: |
| Train | 9,568 | 626 | 8,942 | 0.0654 |
| Test | 2,392 | 157 | 2,235 | 0.0656 |

A dummy classifier that always predicts "never cancelled" reaches **0.9344 accuracy** on the test set while
catching no cancellation at all. The precision-recall AUC of a no-skill classifier equals the positive rate,
**0.0656** on the test set.

Accuracy is a poor headline metric because about 93 percent of orders are completed, so a model that never flags anything
already scores about 93 percent; ROC-AUC is also flattering here because the huge number of negatives keeps the false
positive rate small even when many flags are wrong. The precision-recall AUC is preferred because it ignores true
negatives and directly measures how precise the flags are at each level of recall, which is what the operations team pays for.

## 2. Leakage audit with evidence

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` added as features reaches a test
**ROC-AUC of 0.9978** (a reporting figure only). That near-perfect score is the warning sign: those columns
describe what happened after the order, so they would not exist when the prediction has to be made. `refund_issued` is 1
for every cancelled order, and a cancelled order has no real delivery time.

Both columns are removed. Everything that follows uses the leak-free feature set from Stage 1 (`build_features`).
New and re-confirmed entries for the leakage register (the Stage 1 register still applies):

| column | decision | reason |
| --- | --- | --- |
| refund_issued | excluded | Recorded after the order outcome: it equals 1 for every cancelled order, so it contains the answer. |
| delivery_time_min | excluded as a feature | The realised delivery time exists only after delivery, and a cancelled order never gets one. (A predicted ETA from the Stage 1 model could be used; the realised value cannot.) |
| prep_time_min | excluded | Same decision as Stage 1: the realised kitchen time is not known when the order is placed; the restaurant's typical `avg_prep_min` is used instead. |
| rider_load | kept | Same decision as Stage 1: known to dispatch at order time. |

The leakage experiment demonstrates why unusually high performance should always be investigated. A test ROC-AUC of 0.9978 is almost perfect and is highly unlikely for a real cancellation prediction problem. The reason is that refund_issued directly reflects the final outcome because every cancelled order receives a refund, while delivery_time_min is only known after the order has completed. Including these variables gives the model access to information that would not exist at prediction time. Therefore, the near-perfect score is evidence of leakage rather than evidence of a genuinely powerful model.

## 3. Logistic regression

Fitted on the leak-free features (scaled numeric, `drop="first"` dummies, imputation inside the pipeline). Metrics on the
test set at the default threshold of 0.5 (reporting only; no choice is made from them):

| model | TN | FP | FN | TP | precision | recall | F1 | precision (by hand) | recall (by hand) | F1 (by hand) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 2228 | 7 | 144 | 13 | 0.6500 | 0.0828 | 0.1469 | 0.6500 | 0.0828 | 0.1469 |
| class_weight='balanced' | 1652 | 583 | 41 | 116 | 0.1660 | 0.7389 | 0.2710 | 0.1660 | 0.7389 | 0.2710 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells
(precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R)); the hand-computed values equal the library values
(asserted to 1e-12). Precision is reported as 0 when a model flags nothing.

**Class prediction vs probability** for five test orders (ranked by predicted probability: 1st, 26th, 151st, 1201st and
last of 2392):

| test_row | predicted_probability | class_prediction_at_0.5 | actual |
| --- | --- | --- | --- |
| 373 | 0.8451 | 1 | 1 |
| 1982 | 0.4773 | 0 | 1 |
| 1024 | 0.2095 | 0 | 1 |
| 449 | 0.0358 | 0 | 0 |
| 892 | 0.0001 | 0 | 0 |

The class prediction is only a thresholded version of the probability: an order at 0.30 and one at 0.01 both get class 0,
although the first is far riskier. This is why the threshold is chosen later by business cost rather than fixed at 0.5.

## 4. Resampling inside the validation loop

Five approaches compared with **stratified 5-fold cross-validation** on the training set (`shuffle=True`,
`random_state=42`, the **same folds for every approach**). Precision, recall and F1 are at the 0.5 threshold; PR-AUC is
average precision. Positive-to-negative weighting for XGBoost: `scale_pos_weight` = 14.28 (negatives / positives of the training labels).

**Structure that keeps oversampling inside the training folds** (approach c):
`imblearn.pipeline.Pipeline([features, prep, SMOTE(random_state=42), LogisticRegression])`. scikit-learn's own `Pipeline`
rejects a sampler step. The imblearn pipeline calls the sampler only while fitting, so each validation fold, and the
test set, are scored on original, un-oversampled rows.

| approach | precision | recall | F1 | PR-AUC (mean) | PR-AUC (fold std) | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| (a) logistic regression, default | 0.5152 | 0.0543 | 0.0977 | 0.2605 | 0.0343 | 0.7791 |
| (b) logistic regression, class weights | 0.1526 | 0.6854 | 0.2495 | 0.2513 | 0.0322 | 0.7768 |
| (c) logistic regression + SMOTE (in-fold) | 0.1514 | 0.6806 | 0.2477 | 0.2487 | 0.0313 | 0.7733 |
| (d) random forest, class weights | 0.2912 | 0.3531 | 0.3182 | 0.2534 | 0.0373 | 0.7751 |
| (e) XGBoost, scale_pos_weight | 0.1708 | 0.6023 | 0.2659 | 0.2650 | 0.0282 | 0.7750 |

**Best approach by mean cross-validated PR-AUC: (e) XGBoost, scale_pos_weight** (PR-AUC 0.2650).
The gap to the runner-up ((a) logistic regression, default) is 0.0045, against a fold standard deviation of 0.0282:
this is a **near-tie** (the gap is smaller than one fold standard deviation); the stated criterion still picks the approach above.

At first glance, the default logistic regression appears strong because it achieves a precision of 0.65, meaning that most orders it flags are genuinely cancelled. However, this comes at the cost of extremely low recall. The model identifies only 13 of the 157 cancelled orders in the test set, missing more than 90% of the cancellations. In a business setting where false negatives are expensive, this behaviour is not desirable. High accuracy and high precision create a positive impression, but both metrics hide the fact that the model rarely raises a cancellation warning.

Applying class weights or SMOTE substantially increases recall by encouraging the model to predict more positive cases. However, the PR-AUC changes very little compared with the default model. This is because class balancing mainly changes how the model converts probabilities into class labels at the 0.5 threshold rather than dramatically improving the ranking of risky orders. Since PR-AUC evaluates ranking quality across all thresholds, similar PR-AUC values indicate that the models have learned roughly the same underlying signal. For this reason, threshold selection is treated as a separate business decision and is tuned later using the actual costs of false positives and false negatives.

## 5. Interpretable tree and pruning

Decision tree (Gini criterion) on the leak-free features. The pruned tree's `max_depth` and `min_samples_leaf` were chosen
by 5-fold CV PR-AUC on the training set (grid below), not on the test set.

| tree | depth | leaves | train PR-AUC | test PR-AUC | train-test gap |
| --- | --- | --- | --- | --- | --- |
| unpruned (no depth limit) | 21 | 749 | 1.0000 | 0.0898 | 0.9102 |
| pruned (max_depth=4, min_samples_leaf=50) | 4 | 14 | 0.2033 | 0.2071 | -0.0038 |

The unpruned tree memorises the training data (train PR-AUC 1.000) and falls to
0.090 on the test set, a gap of 0.910. Pruning shrinks the gap to -0.004.

The comparison between the two trees shows a classic overfitting problem. The unpruned tree grows to a depth of 21 with 749 leaves and achieves a perfect training PR-AUC of 1.000, indicating that it has effectively memorised the training data. However, its test PR-AUC drops to only 0.090, revealing that the patterns it learned do not generalise to new orders. By limiting the tree to a depth of 4 and requiring at least 50 samples per leaf, the pruned tree is forced to focus on broader and more stable patterns. Although its training performance is lower, its test performance is higher and the train-test gap is almost eliminated, showing much better generalisation.

**Pruning grid (CV on the training set)**

| max_depth | min_samples_leaf | cv_pr_auc_mean | cv_pr_auc_std |
| --- | --- | --- | --- |
| 2 | 20 | 0.1260 | 0.0116 |
| 2 | 50 | 0.1260 | 0.0116 |
| 2 | 100 | 0.1288 | 0.0156 |
| 3 | 20 | 0.1520 | 0.0208 |
| 3 | 50 | 0.1535 | 0.0198 |
| 3 | 100 | 0.1530 | 0.0230 |
| 4 | 20 | 0.1719 | 0.0212 |
| 4 | 50 | 0.1782 | 0.0155 |
| 4 | 100 | 0.1671 | 0.0215 |

**Root-node Gini impurity by hand:** 1 - (p0^2 + p1^2) with p1 = 0.065426 gives **0.1222916096**; the library's
root impurity equals it to within 1e-9 (asserted for both trees).

**Rules of the pruned tree** (depth at most 4; numeric feature values are standardised; `weights: [completed, cancelled]` gives the training counts in each leaf):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- weights: [55.00, 37.00] class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- weights: [75.00, 24.00] class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- weights: [44.00, 6.00] class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- weights: [39.00, 11.00] class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- weights: [40.00, 13.00] class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- weights: [63.00, 45.00] class: 0

```

Every leaf is labelled class 0 because no leaf reaches a cancellation share above 50 percent: with a base rate near 6.5 percent
and only moderate signal, a tree's hard class label hides the useful part. Its value is the leaf's cancellation share
(the weights above), which ranks orders by risk and shows which conditions (long distance, cash on delivery, a busy rider)
raise it.

The root split is based on distance, which means distance provides the largest reduction in uncertainty about cancellation risk. From an operational perspective, this suggests that travel distance is one of the strongest drivers of cancellations. Longer journeys expose orders to more traffic uncertainty, longer waiting times, and a greater chance that customers change their minds before delivery. The fact that distance appears at the very top of the tree indicates that managing long-distance orders is likely to have a meaningful impact on reducing cancellations.

## 6. Threshold tuning by business cost

Model used: **(e) XGBoost, scale_pos_weight** (best by cross-validated PR-AUC in section 4). Out-of-fold probabilities on the training set
come from `cross_val_predict` with the same stratified folds, so every training order is scored by a model that never saw it.
Cost per 1,000 orders = (120 x false negatives + 15 x false positives) / orders x 1,000. The sweep covers thresholds
0.05 to 0.95 in steps of 0.01 (91 values); the part shown here is every 0.05 plus the chosen value.

| threshold | cost_per_1000 | flagged |
| --- | --- | --- |
| 0.05 | 13118.73 | 8949 |
| 0.10 | 11688.96 | 7821 |
| 0.15 | 10301.53 | 6783 |
| 0.20 | 9015.99 | 5792 |
| 0.25 | 8076.92 | 4932 |
| 0.30 | 7368.31 | 4210 |
| 0.35 | 6807.07 | 3573 |
| 0.40 | 6459.03 | 3108 |
| 0.45 | 6137.65 | 2651 |
| 0.50 | 5988.71 | 2205 |
| 0.55 | 5778.64 | 1819 |
| 0.60 | 5742.58 | 1490 |
| 0.65 | 5802.15 | 1150 |
| 0.70 | 5933.84 | 856 |
| 0.75 | 6137.65 | 590 |
| 0.80 | 6466.87 | 386 |
| 0.85 | 6956.00 | 194 |
| 0.90 | 7391.83 | 76 |
| 0.95 | 7791.60 | 7 |

**Chosen threshold: 0.60** (lowest out-of-fold cost, 5742.6 INR per 1,000 orders; ties go to the lowest
threshold). It is saved in `models/cancel_threshold.json`. If the chosen model was trained with class weights or
oversampling its probabilities are inflated, so the best threshold can sit well above the naive cost ratio of
15 / (120 + 15) = 0.11; the sweep finds it empirically.

A probability threshold of 0.5 is only a default classification rule and does not account for business consequences. In this problem, a missed cancellation costs INR 120, whereas an unnecessary confirmation call costs only INR 15. Because false negatives are much more expensive than false positives, the business objective is to identify more risky orders, even if that means flagging some orders that would have completed successfully. The threshold is therefore chosen by minimising expected business cost rather than by maximising accuracy.

**Test set at the fixed threshold** (the threshold was not tuned on these rows):

| rule | threshold | cost per 1,000 orders (INR) | recall | precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chosen threshold | 0.600 | 5543.478 | 0.548 | 0.214 | 1919 | 316 | 71 | 86 |
| default 0.5 | 0.500 | 5386.706 | 0.682 | 0.189 | 1776 | 459 | 50 | 107 |

The threshold of 0.60 was selected using out-of-fold predictions from the training data before the test set was examined. On the test set, the default threshold of 0.50 happened to achieve a slightly lower cost per 1,000 orders than 0.60. However, the difference is small and could easily be caused by normal sampling variation, especially given that the test set contains only 157 cancelled orders. Importantly, the threshold was pre-selected using the training process and was not changed after viewing the test results. Keeping the original threshold preserves the integrity of the evaluation and avoids tuning decisions on the test data.

For reference on the same test orders: flagging nothing costs 7876.3 INR per 1,000 orders and flagging every order
costs 14015.5.

At the chosen threshold of 0.60, the model produces an expected cost of approximately INR 5,543 per 1,000 orders, compared with INR 7,876 per 1,000 orders when no orders are flagged. This represents a reduction of roughly INR 2,333 per 1,000 orders, or about 30% lower operational cost. Even though the model is not perfect, it delivers measurable business value by reducing the number of costly missed cancellations.

## 7. Explanation with SHAP

Tree model: **(e) XGBoost, scale_pos_weight** (it is also the best approach).
SHAP values come from `shap.TreeExplainer`; for XGBoost they are in log-odds units, and the model's raw output is
`predict(X, output_margin=True)`, not the probability.

**Global importance: five features with the highest mean absolute SHAP value** (test set)

| feature | mean |SHAP| |
| --- | --- |
| rider_load | 0.4940 |
| distance_km | 0.4743 |
| order_value_inr | 0.4475 |
| payment_mode_cod | 0.4401 |
| promo_used | 0.2509 |

**Three test orders.** For each, base value + sum of SHAP values equals the raw margin to within 1e-4 (asserted; the largest
difference over all 2,392 test orders is 2.6e-06).

| case | test_row | predicted probability | base value (log-odds) | raw margin (log-odds) | top three contributions (log-odds) |
| --- | --- | --- | --- | --- | --- |
| highest risk | 2138 | 0.9539 | 0.1172 | 3.0289 | distance_km +0.986; payment_mode_cod +0.713; rider_load +0.501 |
| near median | 817 | 0.2699 | 0.1172 | -0.9953 | avg_prep_min -0.963; order_value_inr +0.808; promo_used -0.613 |
| lowest risk | 412 | 0.0063 | 0.1172 | -5.0619 | order_value_inr -1.700; rider_load -0.899; rating -0.887 |

In plain language:

- Test order 2138 (highest risk, predicted risk 95.4%): This order is considered highly likely to be cancelled because several risk factors occur together. The delivery distance is relatively long, the customer selected cash on delivery, and the assigned rider already has a high workload. Taken together, these conditions resemble previous orders that frequently ended in cancellation, which is why the model assigns a very high cancellation risk.
- Test order 817 (near median, predicted risk 27.0%): This order shows a mixed risk profile. Its order value increases the estimated cancellation risk, but other characteristics reduce that risk. The overall result is a moderate cancellation probability, meaning the order should be monitored but is not among the highest-priority cases for intervention.
- Test order 412 (lowest risk, predicted risk 0.6%): This order closely resembles past orders that were completed successfully. The customer rating, rider workload, and order value all contribute to a lower cancellation risk, and no strong risk factors are present. As a result, the model considers the chance of cancellation to be very small.

## 8. Saved artefacts

| File | Content | Size / hash |
| --- | --- | --- |
| `models/cancel_pipeline.joblib` | (e) XGBoost, scale_pos_weight: `build_features` (first step, via `FunctionTransformer(..., kw_args=...)`), preprocessing and model, fitted on the whole training set | 0.07 MB; SHA-256 `e4bdbdd5ad107b6d4a9fe40c73616d07d9fb811383dd62e40065e5e15fae2fa8` |
| `models/cancel_threshold.json` | threshold 0.60, chosen on training out-of-fold predictions | small |

The pipeline loads and gives the same probabilities as the in-memory one (checked on five test rows). As with the ETA
model, never load a model file from an untrusted source.
