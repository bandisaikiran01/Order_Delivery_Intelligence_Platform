# Decision records and risk register

*Draft: the numbers come from the saved models and files; check that the reasoning matches what you actually decided and add your own.*

## DR-1: Choose the cancel-risk threshold by business cost, not 0.5
- **Context.** About 7% of orders cancel, a missed cancellation costs INR 120 and a needless intervention INR 15; accuracy and the default 0.5 ignore this asymmetry.
- **Decision.** Sweep thresholds 0.05 to 0.95 on training out-of-fold predictions, pick the cheapest (0.60), save it in `models/cancel_threshold.json`, and apply it unchanged to the test set.
- **Consequence.** On the test set the cost at 0.60 is INR 5543 per 1,000 orders versus INR 5387 at 0.50; a threshold chosen on training data is not guaranteed to be best on new data, and the report states the result either way. The threshold must be recomputed if the cost figures change.

## DR-2: Exclude columns that are not known at prediction time
- **Context.** `refund_issued` and `delivery_time_min` exist only after the outcome; `prep_time_min` is the realised kitchen time; a model with `refund_issued` scored near-perfectly.
- **Decision.** Keep a leakage register; exclude those columns (use the restaurant's typical `avg_prep_min` instead); keep `rider_load`, which dispatch knows at order time. The API rejects unknown fields such as `prep_time_min`.
- **Consequence.** Lower but honest accuracy; the service cannot use information that arrives later, and the register has to be updated when columns are added.

## DR-3: One `build_features` function inside both saved pipelines
- **Context.** Training-serving skew happens when training and serving compute features differently.
- **Decision.** `build_features` is the first step of every pipeline (`FunctionTransformer` with the training-set restaurant counts as an argument); the API passes raw order columns and never recomputes counts.
- **Consequence.** `tests/api_checks.py` shows API and offline predictions equal to 1e-9. The cost is that changing a feature means retraining and re-saving the pipeline, and `data/restaurants.csv` must ship with the service.

## DR-4: Guardrail the support assistant with a similarity threshold of 0.3 plus input, harm and output guards
- **Context.** A small language model can answer fluently from irrelevant context.
- **Decision.** Refuse when the best retrieval similarity is below the threshold chosen by the sweep on 16 golden and 8 out-of-scope questions; run a two-level injection check, a harm policy and an output guard (personal data masking, link allow-list).
- **Consequence.** Near-domain out-of-scope questions can still pass (a higher threshold would refuse more in-scope questions) and the model-based injection check has limited recall, so the guards are layered and the limits are reported, not hidden.

## DR-5: Log no identifiers and no request bodies
- **Context.** Prediction logs are long-lived and widely readable.
- **Decision.** Six fields only (timestamp, model version, endpoint, prediction, confidence, latency); no customer id, not even pseudonymised.
- **Consequence.** Per-customer debugging from logs is impossible by design; a random request id can be added if needed.

## Risk register
| # | risk | likelihood | impact | mitigation | detection |
| --- | --- | --- | --- | --- | --- |
| R1 | Input drift (distance, weather mix) degrades the models | medium | high | retraining rule, release gates | `mlops/drift.py` PSI and KS on each release and weekly |
| R2 | Different cancel-capture rates by city | medium | medium | per-city review, optional per-city thresholds | fairness table per city |
| R3 | Assistant hallucinates on a near-domain question | medium | medium | similarity threshold, grounded prompt, output guard, human escalation text | judge scores, failure table, user reports |
| R4 | Prompt injection gets through the model-based check | medium | high | phrase-based level 1, harm policy, no tools or secrets in the assistant | guard evaluation recall, log review |
| R5 | Personal data in answers or logs | low | high | output guard masking, six-field log, no request bodies | log privacy assertions |
| R6 | Pickled model and library versions differ between training and serving | medium | high | pinned requirements, version hash in every response, API-equals-offline test | `tests/api_checks.py`, `/info` |
| R7 | Low-precision flags cause needless interventions | high | low | cheap action in the middle band, human review in the high band | flag share gauge, cost per 1,000 |
| R8 | Latency tail breaks the user experience | low | medium | measure P99, keep models in memory | `/metrics` latency percentiles |
