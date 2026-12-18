# Part E: Serving, MLOps, monitoring and responsible AI

<!-- BEGIN overview -->
## Overview

| task | what | code | evidence |
| --- | --- | --- | --- |
| 1 | FastAPI service: validated prediction and support endpoints, models loaded once at start-up | `app/main.py`, `app/schemas.py` | `tests/api_checks.py`, block "api" of `docs/verification_log.md` |
| 2 | Docker image and pinned requirements | `Dockerfile`, `.dockerignore`, `requirements.txt`, `requirements-api.txt`, `scripts/make_requirements.py` | `scripts/docker_check.py`, block "docker" of the log |
| 3 | Release gates (data quality, model, output) with a passing and a failing run | `mlops/pipeline_gates.py`, `mlops/gates_demo.py` | block "gates" of the log |
| 4 | Structured logging, counters, gauge, latency percentiles | `mlops/monitoring.py`, `mlops/simulate_traffic.py` | block "monitoring" of the log |
| 5 | Drift detection with KS and PSI | `mlops/drift.py` | section 5 below |
| 6 | Responsible AI: fairness, privacy, model cards, decisions, oversight | `scripts/partE_fairness_oversight.py`, `scripts/partE_docs.py`, `docs/` | sections 6(i), 6(ii), 6(iv) below, `docs/model_card_*.md`, `docs/decisions.md` |
<!-- END overview -->

<!-- BEGIN api -->
## 1. FastAPI service

`GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. Both prediction pipelines, the cancel-risk threshold and the support assistant are loaded once at start-up
(a FastAPI lifespan handler), never per request. Request bodies are validated by Pydantic (`app/schemas.py`): every field is required, `weather` and `city` are restricted to their allowed values, `items` must be at least 1, and
unknown fields such as `prep_time_min` are rejected with a 422, because that column is excluded by the leakage register.

**No training-serving skew.** Both saved pipelines begin with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, the same function used in training; the service passes raw order columns and the training-set restaurant counts travel inside the pipeline.
`tests/api_checks.py` asserts this and compares the API with the offline pipelines on five complete test rows: the maximum absolute difference is below 1e-9 (it was 0.0 in the run in the log). The same script checks 200 responses, six kinds of invalid body (422 on both prediction endpoints),
and that an injection attempt on `/support/ask` is refused by the input guard.

`/support/ask` applies the full path of Part D (input guard, harm policy, similarity guard, grounded generation, output guard). Where the assistant cannot be loaded (for example in the lean Docker image), it returns the refusal text with `refused: true` and says so in `/info`.

*Analysis:* 
The training-serving parity test ensures that the model produces consistent predictions during development and deployment. Since both environments use the same build_features function, the risk of generating different features for identical inputs is reduced. The test confirmed this consistency, with a maximum prediction difference of 0.0 across five test orders.

This is important because even a small difference in feature engineering between training and production could change the model's predictions and affect their reliability. The test would also help detect future changes made to feature processing in only one environment.

However, testing five orders does not guarantee consistency across every possible input. Additional tests covering missing values, unusual order combinations, and boundary conditions would provide stronger confidence in the deployed system.
<!-- END api -->

<!-- BEGIN packaging -->
## 2. Packaging

The image is `python:3.12-slim` with a non-root user, a health check, and the dependency layer before the code layer so rebuilds are fast. It copies the models and `data/` (the service needs `data/restaurants.csv` because `build_features` joins it).
**The first build installed the full `requirements.txt` and produced a 10.2 GB image** (about 40 minutes), because pip pulled the CUDA builds of torch, and the container then failed because `fastapi` was missing from that file. Both were fixed:
`requirements.txt` stays the full pinned list for local work, and the image installs `requirements-api.txt`, a pinned runtime subset (numpy, pandas, scipy, scikit-learn, xgboost, joblib, fastapi, uvicorn, pydantic, starlette) generated from the same environment by `scripts/make_requirements.py`.
The final image is **1.24GB**. Inside the container `/health`, `/info`, `/predict/eta` and `/predict/cancel-risk` work, and `/support/ask` refuses because torch, the retrieval stack and the Chroma store are not part of the image (a stated alternative; see the docker block of the log).

*Analysis:* 
The initial Docker image was unnecessarily large because it included dependencies required for model development rather than just production inference. By separating runtime dependencies from development dependencies, the image size was reduced from 10.2 GB to 1.24 GB.

This demonstrates the importance of keeping deployment environments lightweight, as smaller images are easier to distribute, rebuild, and maintain.

However, this optimization introduces a trade-off. The prediction endpoints work successfully, but the support assistant cannot run inside the lightweight container because its additional dependencies and retrieval components are excluded.

For a production environment, I would prefer deploying the support assistant as a separate service. This would allow the prediction API to remain lightweight while the assistant runs with its own dependencies and computing resources. It would also allow both services to be maintained and scaled independently.
<!-- END packaging -->

<!-- BEGIN gates -->
## 3. Release gates

`mlops/pipeline_gates.py` runs three gates and exits with status 1 if any fails: the **data-quality gate** (no missing values after the pipeline's imputation, exact expected feature count, binary target, no constant feature, minority share at least 5 percent, configurable),
the **model gate** (ETA test RMSE at least 30 percent below the train-mean baseline, cancel-risk PR-AUC at least twice the positive rate, no NaN probabilities) and the **output gate** (cancel labels only 0 or 1, ETA predictions all positive).
`mlops/gates_demo.py` runs it twice for the log: once on the real data (exit status 0) and once on a copy of the training data with `distance_km` made constant (exit status 1, the data-quality gate names the constant feature). Both statuses are in the log.

*Analysis:* 
The release gates act as an automated quality-control mechanism before a model is deployed. They check whether the input data meets expectations, whether the models achieve minimum performance requirements, and whether their predictions are valid.

The experiment demonstrates that these checks work as intended. The original dataset passed all gates, while the modified dataset containing a constant distance feature was rejected by the data-quality gate.

However, passing these checks does not necessarily mean that a model is completely reliable or suitable for production. A model could satisfy the accuracy requirements while still producing inconsistent results for different customer groups or experiencing performance degradation as data distributions change.

Therefore, I would treat release gates as the first level of protection rather than a complete evaluation framework. Fairness analysis, drift monitoring, and periodic performance reviews should complement these automated checks.
<!-- END gates -->

<!-- BEGIN monitoring -->
## 4. Monitoring and logging

`mlops/monitoring.py` keeps a **counter** (total predictions and errors, per endpoint), a **gauge** (share of the last 100 cancel-risk predictions that were flagged) and a **latency distribution** (P50, P95, P99), exposed at `GET /metrics`.
Every served prediction appends one JSON line to `logs/predictions.jsonl` (gitignored) with exactly: timestamp, model version, endpoint, prediction, confidence, latency in ms. Request bodies, customer fields and the support message text are never logged;
`mlops/simulate_traffic.py` asserts this. Confidence is the probability of the predicted class for cancel-risk, the top retrieval similarity for the assistant, and null for ETA (a point regression has no probability).

After 200 simulated requests (10 warm-up requests excluded) the handler latency was mean 11.74 ms, P50 10.95 ms, P95 15.44 ms, P99 22.16 ms. The 20 sample log lines and the full table (server and client side) are in the monitoring block of `docs/verification_log.md`.

*Analysis:* 
The monitoring results show an average response time of 11.74 ms, while the P50 latency is 10.95 ms and the P99 latency is 22.16 ms.

Although the average response time appears low, it does not fully represent the experience of customers receiving slower responses. The P99 latency indicates that approximately 99% of measured requests completed within 22.16 ms, while the slowest 1% took longer.

The P99 is approximately 2.02 times the P50, showing that some requests take considerably longer than a typical request.

This difference could be caused by factors such as garbage collection, operating-system scheduling, or variations in request processing. Since warm-up requests were excluded, initial model-loading effects are less likely to explain the measured gap.

Under real production traffic, I would monitor latency at different concurrency levels, CPU and memory utilization, and response times for each endpoint separately. This would help determine whether the slower requests are caused by increased system load or specific operations.
<!-- END monitoring -->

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

**Retraining rule**: 
The drift analysis shows that the original training and test datasets have very similar feature distributions, with PSI values well below 0.1. However, after increasing delivery distances and introducing more heavy-rain orders, the monitoring system detected significant changes in distance (PSI = 4.8945) and weather (PSI = 0.2326).

These results demonstrate that the monitoring system can identify substantial changes in the characteristics of incoming orders.

My retraining strategy would be to trigger a model review and retraining process when any model input feature exceeds a PSI of 0.2 for two consecutive weekly monitoring periods. The retrained model must also pass the release gates before deployment.

A PSI between 0.1 and 0.2 would trigger further investigation rather than immediate retraining. Changes in prep_time_min would be monitored but would not independently trigger retraining because this variable is excluded from the model.

Importantly, detecting drift does not automatically mean that prediction accuracy has deteriorated. Therefore, I would also examine recent model performance before deciding whether retraining is necessary.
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

**Interpretation**: 
The fairness analysis shows that cancellation-risk predictions vary across cities. Mumbai has the highest selection rate of 19.8%, while Delhi has the lowest at 14.4%, resulting in a demographic parity difference of approximately 5.4 percentage points.

However, different selection rates do not necessarily indicate unfair treatment because the actual cancellation rates also vary between cities. For example, Pune has a higher observed cancellation rate than the other cities.

The more important concern is the difference in the model's ability to identify actual cancellations. Mumbai achieves the highest recall (65.5%), while Pune has the lowest (46.3%). This means the model misses a larger proportion of genuine cancellations in Pune.

False-positive rates also differ. Mumbai has the highest FPR of 17.1%, indicating that more completed orders are unnecessarily flagged compared with the other cities.

However, each city contains only 25 to 41 cancellations, and the confidence intervals overlap considerably. Therefore, these findings suggest possible disparities that require further investigation rather than providing conclusive evidence of unfairness.

**Mitigation proposal**: 
To reduce differences in cancellation detection across cities, I would explore adjusting the classification threshold separately for each city using out-of-fold predictions from the training data.

The objective would be to bring the true-positive rates closer together so that genuine cancellations have a more similar chance of being detected regardless of city.

However, reducing a city's threshold would also increase false positives, resulting in more unnecessary customer confirmation calls and higher operational costs.

Another challenge is the limited number of cancelled orders in each city, which could make city-specific thresholds unstable and sensitive to small changes in the data.

Therefore, I would compare the fairness improvements against the additional business costs and validate the thresholds on independent data before considering deployment.
<!-- END fairness -->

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
