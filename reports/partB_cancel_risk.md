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

