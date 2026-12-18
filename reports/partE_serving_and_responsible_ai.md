# Part E: Serving, MLOps, monitoring and responsible AI

<!-- BEGIN drift -->
## 5. Drift detection

`mlops/drift.py` compares each numeric input with the reference (`data/train.csv`, 9568 rows) using the two-sample Kolmogorov-Smirnov test and the Population Stability Index
(10 bins whose edges are the reference quantiles; duplicate edges are dropped, so the bins actually used are reported; a share of 0 is replaced by 1e-4; values outside the
reference range fall in the first or last bin). Missing values are ignored for the numeric features. `prep_time_min` is monitored as a data input but is **not a model feature**
(the leakage register excludes it because the realised kitchen time is not known when the estimate is shown). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

**Shifted copy of the test set:** `distance_km` + 4, and 414 rows of other weather values (missing included) relabelled `heavy_rain` (random choice, seed 42) so that heavy_rain has
598 of 2392 rows (25 percent; it was 184).

### (a) Reference train vs test

| feature | role | bins used | KS statistic | KS p-value | PSI | flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.847 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather (4 categories) | model feature | 4 | n/a | n/a | 0.0007 | no drift |

### (b) Reference train vs shifted test

| feature | role | bins used | KS statistic | KS p-value | PSI | flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 3.41e-321 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather (4 categories) | model feature | 4 | n/a | n/a | 0.2326 | significant drift |

### Weather (clear, rain, heavy_rain, missing; a missing value is its own category)

| category | reference share (train) | test share | shifted test share |
| --- | --- | --- | --- |
| clear | 0.6862 | 0.6982 | 0.5656 |
| rain | 0.2146 | 0.2057 | 0.1672 |
| heavy_rain | 0.0790 | 0.0769 | 0.2500 |
| missing | 0.0202 | 0.0192 | 0.0171 |

**Reading the tables.** KS p-values depend on the sample size (with large samples even a trivial difference can give a small p-value), so the flag is taken from the PSI, which measures the size of the shift; the KS statistic is the largest gap between the two cumulative distributions.
In (a) no feature has a PSI above 0.2, as expected for a random split of the same data; in (b) the shifted `distance_km` and the weather mix are flagged. `promo_used` has two values, so its
quantile edges collapse to a single bin and its PSI is 0 by definition (a limit of PSI on binary features; the KS statistic and the share of 1s are the better signal there).

**Retraining rule** (draft; rewrite in your own words): retrain and re-run the release gates when any model feature has a PSI above 0.2 for two consecutive weekly checks, or when the monitored
cancel-risk flag share moves outside the range seen in validation. A PSI between 0.1 and 0.2 triggers investigation only, and a drift in `prep_time_min`, which the model does not use, is reported but does not by itself trigger retraining.
<!-- END drift -->

<!-- BEGIN fairness -->
## 6(i). Fairness by city

Cancel-risk flags at the saved threshold (**0.60**) on the test set (2392 orders, 157 real cancellations). City is not a model input that the business would want to
penalise, but it is a model feature and a proxy for where customers live, so the flags are compared across the five cities.

| city | orders | positives | flagged | selection rate | TPR | TPR 95% CI (Wilson) | FPR | precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 90 | 0.174 | 0.485 | 0.33 to 0.65 | 0.153 | 0.178 |
| Delhi | 450 | 25 | 65 | 0.144 | 0.600 | 0.41 to 0.77 | 0.118 | 0.231 |
| Hyderabad | 426 | 29 | 69 | 0.162 | 0.586 | 0.41 to 0.74 | 0.131 | 0.246 |
| Mumbai | 525 | 29 | 104 | 0.198 | 0.655 | 0.47 to 0.80 | 0.171 | 0.183 |
| Pune | 473 | 41 | 74 | 0.156 | 0.463 | 0.32 to 0.61 | 0.127 | 0.257 |

| measure | value | reading |
| --- | --- | --- |
| Demographic parity difference (max - min selection rate) | 0.0537 | gap between Mumbai (highest) and Delhi (lowest) |
| Equal-opportunity difference (max - min TPR) | 0.1918 | gap in the share of real cancellations that are caught |
| Selection ratio (min / max selection rate) | 0.729 | **below 0.80: flagged** |

**Interpretation** (draft; rewrite in your own words after reading the table): the true cancellation rate differs by city on the test set (Bengaluru 0.064, Delhi 0.056, Hyderabad 0.068, Mumbai 0.055, Pune 0.087),
so some difference in selection rate is expected from a model that works, and a gap in selection rate alone is not proof of unfair treatment. The numbers that matter more are the TPR and FPR: a city
with a lower TPR has real cancellations that the model misses more often, a city with a higher FPR has more customers contacted without need. Each city has only 25 to 41 real cancellations,
so one extra caught or missed cancellation moves a city's TPR by about 4.0 points at most, and the Wilson intervals above overlap widely: the differences should be treated as
indications to monitor, not as established bias. Equal selection rates would also be the wrong target when base rates differ.

**Mitigation proposal** (draft): choose a separate threshold per city on the training out-of-fold predictions so that the TPR is about equal across cities (an equal-opportunity adjustment), keeping the
cost-based threshold as the overall anchor. Trade-off: a lower threshold in a city raises its TPR but also its FPR and therefore the number of needless interventions and the total cost, and with so few
positives per city the per-city thresholds would themselves be noisy and could overfit; the gain in parity has to be weighed against that cost and instability.
<!-- END fairness -->

<!-- BEGIN oversight -->
## 6(iv). Human oversight policy

Bands for the cancel-risk score. The upper edge **0.60** is the cost-optimal threshold chosen in Part B Stage 2 (INR 120 per missed cancellation, INR 15 per needless intervention). It is
confirmed here by recomputing the cost sweep from the saved pipeline's out-of-fold predictions on the training set (same 5 stratified folds, seed 42): optimum 0.60; identical to the saved result.
At that threshold the marginal orders cancel at about the call break-even rate c_FP / (c_FP + c_FN) = 0.111, which is why a human call is not worth making below it. A cheaper action has a lower
break-even rate: a confirmation message is worth sending when (cancel rate) x (share prevented) x INR 120 exceeds its cost, i.e. above 0.056 (this uses the assumed message cost and prevention rate below). The lower edge
**0.20** is the lowest score at which the training out-of-fold cancel rate of the band from that score up to 0.60 still exceeds 0.056 (at least 30 orders in the band).

| band | cancel-risk score | action | orders per 1,000 (test) | orders per 1,000 (train OOF) | cancel rate in band (test) | cost per 1,000 orders (INR, test) |
| --- | --- | --- | --- | --- | --- | --- |
| low | below 0.20 | no action | 390.05 | 394.65 | 0.02 | 752.51 |
| middle | 0.20 to below 0.60 | proactive confirmation message | 441.89 | 449.62 | 0.05 | 2850.33 |
| high | 0.60 and above | human support call | 168.06 | 155.73 | 0.21 | 1981.61 |

**Cost implication on the test set, per 1,000 orders:** no action at all INR 7876; the Stage 2 policy (human call at or above 0.60 only, nothing below) INR 5543; this three-band policy INR 5584.
Costs for the high band and the low band follow the Stage 2 accounting. **Assumptions for the middle band, not taken from the brief:** a confirmation message costs INR 2 and prevents 30% of the
cancellations in that band; if messages work less well or cost more, the saving shrinks or disappears, and the first thing to measure after release is the real prevention rate (constants `MESSAGE_COST` and `MESSAGE_SAVE_RATE` at the top of `scripts/partE_fairness_oversight.py`).
**Does the middle band pay off?** Not on the test set: the middle band's cancel rate (0.053) is below its break-even 0.056, so under these assumptions the policy costs INR 41 per 1,000 orders MORE than the Stage 2 policy. The band edges were chosen on training data only, so this is an honest out-of-sample result; with a cheaper message or a better prevention rate the band would pay, and the assumptions are the thing to measure after release.
Humans stay in the loop for the high band (an agent decides how to contact the customer, and can override), and the bands and their volumes are reviewed whenever the drift check flags a model feature.
<!-- END oversight -->

<!-- BEGIN privacy -->
## 6(ii). Privacy

The data is synthetic, but it is treated as if it were real. Every column of the six CSV files and every key of the two JSON files is classified below (38 rows: 6 direct identifiers,
14 quasi-identifiers, 18 non-identifying). A direct identifier points to a person, account or record on its own; a quasi-identifier does not, but several together can single a person out.

| file | column or key | class | decision and reason |
| --- | --- | --- | --- |
| restaurants.csv | restaurant_id | quasi-identifier | Keep for modelling; identifies a business, not a person, but with city and time it narrows an order down. Not stored in prediction logs. |
| restaurants.csv | cuisine | non-identifying | Keep; descriptive attribute of a business. |
| restaurants.csv | rating | non-identifying | Keep; aggregate rating of a business. |
| restaurants.csv | avg_prep_min | non-identifying | Keep; typical kitchen time of a business. |
| restaurants.csv | price_tier | non-identifying | Keep; descriptive attribute of a business. |
| customers.csv | customer_id | direct identifier | Pseudonymous account key that links all of one person's records. Needed for the customer analysis (Part C); never put in prediction logs or model inputs. |
| customers.csv | city | quasi-identifier | Keep for modelling and fairness checks; coarse location. |
| customers.csv | monthly_orders | quasi-identifier | Behavioural profile; with other columns it can single out a person. Keep for segmentation, aggregate before sharing. |
| customers.csv | avg_order_value_inr | quasi-identifier | Behavioural profile, same reasoning as monthly_orders. |
| customers.csv | promo_share | quasi-identifier | Behavioural profile, same reasoning as monthly_orders. |
| customers.csv | late_night_share | quasi-identifier | Habit pattern (when a person orders); sensitive in combination, aggregate before sharing. |
| orders.csv | order_id | direct identifier | Transaction key that links to a customer and to anomaly_truth. Not logged. |
| orders.csv | customer_id | direct identifier | Pseudonymous account key. Excluded from model inputs and logs. |
| orders.csv | restaurant_id | quasi-identifier | Business identifier; model input via the restaurant join and frequency count; not logged. |
| orders.csv | order_ts | quasi-identifier | Exact timestamp; with city and distance it can single out an order. Only the hour is used as a feature; not logged. |
| orders.csv | city | quasi-identifier | Coarse location; model input and fairness grouping. |
| orders.csv | items | quasi-identifier | Order detail; low risk alone, a quasi-identifier together with value, time and city. |
| orders.csv | order_value_inr | quasi-identifier | Order detail, same reasoning as items. |
| orders.csv | distance_km | quasi-identifier | Distance between restaurant and delivery point; narrows down where a customer lives. |
| orders.csv | prep_time_min | non-identifying | Operational; excluded from the model by the leakage register (not known at order time). |
| orders.csv | rider_load | non-identifying | Operational; model input. |
| orders.csv | weather | non-identifying | Environmental; model input. |
| orders.csv | payment_mode | non-identifying | Payment category only (no card or account number); model input. |
| orders.csv | promo_used | non-identifying | Binary flag; model input. |
| orders.csv | delivery_time_min | non-identifying | Outcome of an order; ETA target, never a feature. |
| orders.csv | cancelled | non-identifying | Outcome; cancel-risk target, never a feature. |
| orders.csv | refund_issued | non-identifying | Outcome recorded after the order; excluded as leakage. |
| anomaly_truth.csv | order_id | direct identifier | Transaction key marking which orders are true anomalies; evaluation only. |
| interactions.csv | user_id | direct identifier | Pseudonymous user key; rating histories can re-identify a person, so keep inside the recommender and do not log. |
| interactions.csv | restaurant_id | quasi-identifier | A set of rated restaurants works like a fingerprint of a person. |
| interactions.csv | rating | non-identifying | A single rating says little alone; sensitive only together with user_id. |
| tickets.csv | ticket_id | direct identifier | Record key of a support ticket. |
| tickets.csv | text | quasi-identifier | Free text: real tickets can contain names, phone numbers or addresses, so treat as potentially identifying and never log the text (here it is synthetic). |
| tickets.csv | category | non-identifying | Label of the ticket type. |
| help_center.json | doc_id | non-identifying | Identifier of a public policy document. |
| help_center.json | text | non-identifying | Company policy text; contains no personal data. |
| golden_set.json | question | non-identifying | Synthetic test question; a real question log would be quasi-identifying free text. |
| golden_set.json | expected_doc_id | non-identifying | Reference label. |

**Pseudonymisation versus anonymisation.** Pseudonymisation replaces an identifier with a token (for example a keyed hash) so that whoever holds the key or a lookup table can link the records back to the person, which means the
data is still personal data; anonymisation changes the data so that nobody can reasonably re-identify an individual, even with other data, and cannot be undone.

**Decision for the prediction logs: store no identifiers at all, not even pseudonymised ones.** The log exists to monitor the service (time, version, endpoint, prediction, confidence, latency), which needs no person-level key; a pseudonymised id would still be personal data
that must be protected, retained and deleted on request, and together with the timestamp it would allow one customer's behaviour to be reconstructed. `mlops/monitoring.py` therefore writes exactly six fields and the traffic simulation asserts that no request field, e-mail or long number appears in the file.
If a future debugging need requires tracing a single request, a random request id (unrelated to any customer) can be added instead of a customer pseudonym.
<!-- END privacy -->
