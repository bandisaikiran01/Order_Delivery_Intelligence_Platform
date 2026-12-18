"""Part E task 6 (ii) privacy and (iii) documentation. Writes the privacy section of reports/partE_serving_and_responsible_ai.md,
docs/model_card_eta.md, docs/model_card_cancel_risk.md and docs/decisions.md. All numbers come from the saved models and data.

    PYTHONPATH=. python scripts/partE_docs.py
The prose parts are drafts: read them, correct them and add your own judgement before you submit.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

import src.features as F
from mlops.pipeline_gates import load_models
from src.report_util import upsert_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
TITLE = "# Part E: Serving, MLOps, monitoring and responsible AI\n"
COST_FN, COST_FP = 120.0, 15.0
MODELS = Path("models")


def _version(path, name):
    """Same rule as app/main.py: model name plus the first 8 hex characters of the file SHA-256."""
    return f"{name}-{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]}"


DIRECT, QUASI, NONID = "direct identifier", "quasi-identifier", "non-identifying"


def md(df, fmt="{:.3f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(("n/a" if isinstance(v, (float, np.floating)) and np.isnan(v) else fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)).replace("|", "\\|") for v in r) + " |")
    return "\n".join(lines)


# ================================================================ (ii) privacy: every column of every generated data file
P = {  # (file, column): (class, decision and reason)
    ("restaurants.csv", "restaurant_id"): (QUASI, "Keep for modelling; identifies a business, not a person, but with city and time it narrows an order down. Not stored in prediction logs."),
    ("restaurants.csv", "cuisine"): (NONID, "Keep; descriptive attribute of a business."),
    ("restaurants.csv", "rating"): (NONID, "Keep; aggregate rating of a business."),
    ("restaurants.csv", "avg_prep_min"): (NONID, "Keep; typical kitchen time of a business."),
    ("restaurants.csv", "price_tier"): (NONID, "Keep; descriptive attribute of a business."),
    ("customers.csv", "customer_id"): (DIRECT, "Pseudonymous account key that links all of one person's records. Needed for the customer analysis (Part C); never put in prediction logs or model inputs."),
    ("customers.csv", "city"): (QUASI, "Keep for modelling and fairness checks; coarse location."),
    ("customers.csv", "monthly_orders"): (QUASI, "Behavioural profile; with other columns it can single out a person. Keep for segmentation, aggregate before sharing."),
    ("customers.csv", "avg_order_value_inr"): (QUASI, "Behavioural profile, same reasoning as monthly_orders."),
    ("customers.csv", "promo_share"): (QUASI, "Behavioural profile, same reasoning as monthly_orders."),
    ("customers.csv", "late_night_share"): (QUASI, "Habit pattern (when a person orders); sensitive in combination, aggregate before sharing."),
    ("orders.csv", "order_id"): (DIRECT, "Transaction key that links to a customer and to anomaly_truth. Not logged."),
    ("orders.csv", "customer_id"): (DIRECT, "Pseudonymous account key. Excluded from model inputs and logs."),
    ("orders.csv", "restaurant_id"): (QUASI, "Business identifier; model input via the restaurant join and frequency count; not logged."),
    ("orders.csv", "order_ts"): (QUASI, "Exact timestamp; with city and distance it can single out an order. Only the hour is used as a feature; not logged."),
    ("orders.csv", "city"): (QUASI, "Coarse location; model input and fairness grouping."),
    ("orders.csv", "items"): (QUASI, "Order detail; low risk alone, a quasi-identifier together with value, time and city."),
    ("orders.csv", "order_value_inr"): (QUASI, "Order detail, same reasoning as items."),
    ("orders.csv", "distance_km"): (QUASI, "Distance between restaurant and delivery point; narrows down where a customer lives."),
    ("orders.csv", "prep_time_min"): (NONID, "Operational; excluded from the model by the leakage register (not known at order time)."),
    ("orders.csv", "rider_load"): (NONID, "Operational; model input."),
    ("orders.csv", "weather"): (NONID, "Environmental; model input."),
    ("orders.csv", "payment_mode"): (NONID, "Payment category only (no card or account number); model input."),
    ("orders.csv", "promo_used"): (NONID, "Binary flag; model input."),
    ("orders.csv", "delivery_time_min"): (NONID, "Outcome of an order; ETA target, never a feature."),
    ("orders.csv", "cancelled"): (NONID, "Outcome; cancel-risk target, never a feature."),
    ("orders.csv", "refund_issued"): (NONID, "Outcome recorded after the order; excluded as leakage."),
    ("anomaly_truth.csv", "order_id"): (DIRECT, "Transaction key marking which orders are true anomalies; evaluation only."),
    ("interactions.csv", "user_id"): (DIRECT, "Pseudonymous user key; rating histories can re-identify a person, so keep inside the recommender and do not log."),
    ("interactions.csv", "restaurant_id"): (QUASI, "A set of rated restaurants works like a fingerprint of a person."),
    ("interactions.csv", "rating"): (NONID, "A single rating says little alone; sensitive only together with user_id."),
    ("tickets.csv", "ticket_id"): (DIRECT, "Record key of a support ticket."),
    ("tickets.csv", "text"): (QUASI, "Free text: real tickets can contain names, phone numbers or addresses, so treat as potentially identifying and never log the text (here it is synthetic)."),
    ("tickets.csv", "category"): (NONID, "Label of the ticket type."),
    ("help_center.json", "doc_id"): (NONID, "Identifier of a public policy document."),
    ("help_center.json", "text"): (NONID, "Company policy text; contains no personal data."),
    ("golden_set.json", "question"): (NONID, "Synthetic test question; a real question log would be quasi-identifying free text."),
    ("golden_set.json", "expected_doc_id"): (NONID, "Reference label."),
}
actual = []
for f in ["restaurants", "customers", "orders", "anomaly_truth", "interactions", "tickets"]:
    actual += [(f + ".csv", c) for c in pd.read_csv(f"data/{f}.csv", nrows=1).columns]
for f in ["help_center", "golden_set"]:
    actual += [(f + ".json", k) for k in json.load(open(f"data/{f}.json", encoding="utf-8"))[0].keys()]
missing = [a for a in actual if a not in P]
extra = [k for k in P if k not in actual]
assert not missing and not extra, (missing, extra)           # the table covers every column of every generated file, and nothing else
ptab = pd.DataFrame([[f, c, *P[(f, c)]] for f, c in actual], columns=["file", "column or key", "class", "decision and reason"])
counts = ptab["class"].value_counts().to_dict()
print("privacy table rows:", len(ptab), counts)

upsert_section(REPORT, "privacy", f"""## 6(ii). Privacy

The data is synthetic, but it is treated as if it were real. Every column of the six CSV files and every key of the two JSON files is classified below ({len(ptab)} rows: {counts.get(DIRECT, 0)} direct identifiers,
{counts.get(QUASI, 0)} quasi-identifiers, {counts.get(NONID, 0)} non-identifying). A direct identifier points to a person, account or record on its own; a quasi-identifier does not, but several together can single a person out.

{md(ptab)}

**Pseudonymisation versus anonymisation.** Pseudonymisation replaces an identifier with a token (for example a keyed hash) so that whoever holds the key or a lookup table can link the records back to the person, which means the
data is still personal data; anonymisation changes the data so that nobody can reasonably re-identify an individual, even with other data, and cannot be undone.

**Decision for the prediction logs: store no identifiers at all, not even pseudonymised ones.** The log exists to monitor the service (time, version, endpoint, prediction, confidence, latency), which needs no person-level key; a pseudonymised id would still be personal data
that must be protected, retained and deleted on request, and together with the timestamp it would allow one customer's behaviour to be reconstructed. `mlops/monitoring.py` therefore writes exactly six fields and the traffic simulation asserts that no request field, e-mail or long number appears in the file.
If a future debugging need requires tracing a single request, a random request id (unrelated to any customer) can be added instead of a customer pseudonym.
""", title=TITLE)

# ================================================================ metrics for the model cards
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta_pipe, can_pipe, thr = load_models()
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
y_eta, p_eta = test[F.TARGET].to_numpy(), eta_pipe.predict(test)
base = rmse(y_eta, np.full(len(test), train[F.TARGET].mean()))
hour = pd.to_datetime(test["order_ts"]).dt.hour
seg = {"city": test["city"], "peak hour (19 to 21)": np.where((hour >= 19) & (hour <= 21), "peak", "off-peak"),
       "weather": test["weather"].fillna("missing"), "distance band": pd.cut(test["distance_km"], F.DIST_EDGES, labels=F.DIST_LABELS).astype(object).fillna("missing").astype(str)}
rows = []
for name, s in seg.items():
    for v in sorted(pd.unique(s)):
        m = (np.asarray(s) == v)
        rows.append([name, v, int(m.sum()), rmse(y_eta[m], p_eta[m]), float(mean_absolute_error(y_eta[m], p_eta[m]))])
eta_seg = pd.DataFrame(rows, columns=["segment type", "segment", "orders", "RMSE (min)", "MAE (min)"])
eta_overall = dict(rmse=rmse(y_eta, p_eta), mae=float(mean_absolute_error(y_eta, p_eta)), r2=float(r2_score(y_eta, p_eta)), base=base)
eta_ver, can_ver = _version(MODELS / "eta_pipeline.joblib", "eta"), _version(MODELS / "cancel_pipeline.joblib", "cancel")
eta_name, can_name = type(eta_pipe.steps[-1][1]).__name__, type(can_pipe.steps[-1][1]).__name__
sel = json.load(open("models/cancel_threshold.json"))

y_c, p_c = test["cancelled"].to_numpy(), can_pipe.predict_proba(test)[:, 1]
def cost1000(y, f):
    return (COST_FN * int(((y == 1) & (f == 0)).sum()) + COST_FP * int(((y == 0) & (f == 1)).sum())) / len(y) * 1000
f_c = (p_c >= thr).astype(int)
def cancel_row(m):
    y, p, f = y_c[m], p_c[m], f_c[m]
    tp = int(((y == 1) & (f == 1)).sum())
    return [int(m.sum()), int(y.sum()), average_precision_score(y, p) if y.sum() >= 5 else np.nan, tp / y.sum() if y.sum() else np.nan, tp / f.sum() if f.sum() else np.nan, cost1000(y, f)]
rows = [["all orders", "all", *cancel_row(np.ones(len(test), bool))]]
for name, s in [("city", test["city"]), ("weather", test["weather"].fillna("missing")), ("promo used", test["promo_used"].map({0: "no", 1: "yes"}))]:
    for v in sorted(pd.unique(s)):
        rows.append([name, v, *cancel_row(np.asarray(s) == v)])
can_seg = pd.DataFrame(rows, columns=["segment type", "segment", "orders", "cancellations", "PR-AUC", f"recall at {thr:.2f}", f"precision at {thr:.2f}", "cost per 1,000 (INR)"])
can_overall = dict(pr=float(average_precision_score(y_c, p_c)), roc=float(roc_auc_score(y_c, p_c)), rate=float(y_c.mean()), c_thr=cost1000(y_c, f_c), c_05=cost1000(y_c, (p_c >= 0.5).astype(int)))
print("ETA", eta_overall, "| cancel", can_overall)

Path("docs").mkdir(exist_ok=True)
FEATS = f"""Numeric: {", ".join(F.NUMERIC_FEATURES)}. Categorical: {", ".join(F.CATEGORICAL_FEATURES)}. They are built from the raw order columns {", ".join(F.FEATURE_INPUT_COLUMNS)} by `build_features` (the first step of the saved pipeline)."""

Path("docs/model_card_eta.md").write_text(f"""# Model card: delivery-time (ETA) estimator

*Draft generated from the saved model and the test set; read it, correct it and add your own judgement before you submit.*

**Model.** `{eta_name}` regression inside a scikit-learn pipeline (`build_features` -> imputation, scaling, one-hot -> model), version `{eta_ver}`, file `models/eta_pipeline.joblib`, served by `POST /predict/eta`.
**Features.** {FEATS} `prep_time_min`, `refund_issued` and the target are excluded (leakage register).

## Intended use
Show a customer an estimated delivery time in minutes when an order is placed, and give operations a planning figure. It is **not** meant for rider performance evaluation, penalties, pricing, or any decision about an individual.

## Training data
`data/train.csv`: {len(train)} synthetic orders (seed 2026 generator, cleaned in Part A, 80/20 train/test split with seed 42). Model selection used 5-fold cross-validation and an 80/20 validation split of the training set; the test set was used once, for the final figures.
Five cities, six cuisines, 240 restaurants. Restaurant order frequencies from the training set are stored inside the pipeline.

## Metrics (test set, {len(test)} orders)
| metric | value |
| --- | --- |
| RMSE (minutes) | {eta_overall['rmse']:.3f} |
| MAE (minutes) | {eta_overall['mae']:.3f} |
| R2 | {eta_overall['r2']:.3f} |
| Baseline RMSE (train mean) | {eta_overall['base']:.3f} |
| Reduction vs baseline | {100 * (1 - eta_overall['rmse'] / eta_overall['base']):.1f}% (target: at least 30%) |

### By segment
{md(eta_seg)}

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
""", encoding="utf-8")

Path("docs/model_card_cancel_risk.md").write_text(f"""# Model card: order cancellation-risk model

*Draft generated from the saved model and the test set; read it, correct it and add your own judgement before you submit.*

**Model.** `{can_name}` ({sel.get('model', '')}) inside a scikit-learn pipeline, version `{can_ver}`, file `models/cancel_pipeline.joblib`, served by `POST /predict/cancel-risk`.
The decision threshold **{thr:.2f}** was chosen on training out-of-fold predictions by business cost (a missed cancellation INR {COST_FN:.0f}, a needless intervention INR {COST_FP:.0f}) and saved in `models/cancel_threshold.json`.
**Features.** {FEATS} `refund_issued`, `delivery_time_min` and `prep_time_min` are excluded (leakage register; a model that used `refund_issued` scored near-perfectly because the column contains the answer).

## Intended use
Rank new orders by cancellation risk so that support can act early: a proactive confirmation message for medium risk and a human call for high risk (see the oversight policy in the Part E report). It is **not** meant to refuse, delay or penalise a customer or restaurant, and a flag is a reason to look, not a decision.

## Training data
`data/train.csv`: {len(train)} synthetic orders, {train['cancelled'].mean():.1%} cancelled (an imbalanced target, so PR-AUC and class weighting were used; SMOTE was compared inside the cross-validation folds). Test set: {len(test)} orders, {y_c.mean():.1%} cancelled.

## Metrics (test set)
| metric | value |
| --- | --- |
| PR-AUC | {can_overall['pr']:.3f} (positive rate {can_overall['rate']:.3f}; gate: at least twice the rate) |
| ROC-AUC | {can_overall['roc']:.3f} |
| Cost per 1,000 orders at threshold {thr:.2f} | INR {can_overall['c_thr']:.0f} |
| Cost per 1,000 orders at threshold 0.50 | INR {can_overall['c_05']:.0f} |

### By segment (at threshold {thr:.2f})
{md(can_seg)}

## Limitations
- Only about {int(y_c.sum())} real cancellations in the test set, and a few dozen per city or weather type, so segment figures are noisy (PR-AUC is blank where fewer than 5 positives exist).
- Probabilities are inflated by class weighting and are not calibrated, so a score of 0.6 does not mean a 60 percent chance; use the score for ranking and thresholds, not as a literal probability.
- Precision at the chosen threshold is low (most flagged orders do not cancel), so the action taken on a flag must be cheap or reversible.
- Synthetic data: real cancellation reasons (stock-outs, rider shortage, app outages) are not modelled.
- The threshold depends on the cost assumptions; if the real costs differ, the threshold must be recomputed.

## Ethical considerations
- Fairness across the five cities is reported in the Part E report; with few positives per city the differences are uncertain, and per-city thresholds were considered but not adopted.
- Flags must not lead to automatic denial of service or a worse experience for the flagged customer; a human decides in the high-risk band.
- No identifiers are logged (privacy decision in the Part E report), and the model uses no personal attributes beyond city and order details.
- Drift monitoring and the release gates apply; retraining follows the rule in the drift section.
""", encoding="utf-8")

# ================================================================ decision records and risk register
gs = json.load(open("models/guardrail_threshold.json"))["similarity_threshold"] if Path("models/guardrail_threshold.json").exists() else None
Path("docs/decisions.md").write_text(f"""# Decision records and risk register

*Draft: the numbers come from the saved models and files; check that the reasoning matches what you actually decided and add your own.*

## DR-1: Choose the cancel-risk threshold by business cost, not 0.5
- **Context.** About {train['cancelled'].mean():.0%} of orders cancel, a missed cancellation costs INR {COST_FN:.0f} and a needless intervention INR {COST_FP:.0f}; accuracy and the default 0.5 ignore this asymmetry.
- **Decision.** Sweep thresholds 0.05 to 0.95 on training out-of-fold predictions, pick the cheapest ({thr:.2f}), save it in `models/cancel_threshold.json`, and apply it unchanged to the test set.
- **Consequence.** On the test set the cost at {thr:.2f} is INR {can_overall['c_thr']:.0f} per 1,000 orders versus INR {can_overall['c_05']:.0f} at 0.50; a threshold chosen on training data is not guaranteed to be best on new data, and the report states the result either way. The threshold must be recomputed if the cost figures change.

## DR-2: Exclude columns that are not known at prediction time
- **Context.** `refund_issued` and `delivery_time_min` exist only after the outcome; `prep_time_min` is the realised kitchen time; a model with `refund_issued` scored near-perfectly.
- **Decision.** Keep a leakage register; exclude those columns (use the restaurant's typical `avg_prep_min` instead); keep `rider_load`, which dispatch knows at order time. The API rejects unknown fields such as `prep_time_min`.
- **Consequence.** Lower but honest accuracy; the service cannot use information that arrives later, and the register has to be updated when columns are added.

## DR-3: One `build_features` function inside both saved pipelines
- **Context.** Training-serving skew happens when training and serving compute features differently.
- **Decision.** `build_features` is the first step of every pipeline (`FunctionTransformer` with the training-set restaurant counts as an argument); the API passes raw order columns and never recomputes counts.
- **Consequence.** `tests/api_checks.py` shows API and offline predictions equal to 1e-9. The cost is that changing a feature means retraining and re-saving the pipeline, and `data/restaurants.csv` must ship with the service.

## DR-4: Guardrail the support assistant with a similarity threshold of {gs if gs is not None else 'n/a'} plus input, harm and output guards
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
""", encoding="utf-8")
print("Wrote docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md and the privacy section of", REPORT)