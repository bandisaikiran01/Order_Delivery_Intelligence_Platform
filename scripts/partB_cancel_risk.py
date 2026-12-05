"""Part B, Stage 2: cancellation-risk classifier for a rare event.
Tasks 9-12 (framing, leakage audit, logistic regression, resampling comparison in CV).
Later tasks (tree and pruning, cost-based threshold, SHAP, saved pipeline) are added to this script.

Protocol: the test set never chooses anything. Models are chosen by stratified 5-fold CV on the
training set; the test set only supplies reporting figures.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel_risk.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partB_cancel_risk.py)
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

from src import features as F

SEED = 42
np.random.seed(SEED)
REPORT = "reports/partB_cancel_risk.md"
TARGET = "cancelled"


def md(df, index=False, floatfmt="{:.4f}"):
    d = df.reset_index() if index else df
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "| " + " | ".join("---" for _ in d.columns) + " |"]
    for _, r in d.astype(object).iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = F.freq_counts_from(train)
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]      # X keeps every other column on purpose;
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]        # build_features selects only order-time inputs
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # the SAME folds for every approach
sections = []

# ================================================================ Task 9: framing and imbalance diagnostics
n_pos_tr, n_pos_te = int(y_tr.sum()), int(y_te.sum())
rate_tr, rate_te = y_tr.mean(), y_te.mean()
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
dummy_acc = float((dummy.predict(X_te) == y_te).mean())
noskill_pr = float(rate_te)        # PR-AUC of a no-skill classifier equals the positive rate
print(f"Positives: train {n_pos_tr}/{len(y_tr)} ({rate_tr:.4f}), test {n_pos_te}/{len(y_te)} ({rate_te:.4f})")
print(f"'Never cancelled' accuracy on test = {dummy_acc:.4f}; no-skill PR-AUC = {noskill_pr:.4f}")

sections.append(f"""# Part B, Stage 2: cancellation-risk classifier

## 1. Framing and imbalance diagnostics

**Positive class:** `cancelled = 1` (the order was cancelled before delivery). The task is to estimate, at order time,
the probability that an order will be cancelled, so operations can confirm shaky orders proactively.

**Business costs:** a cancellation that is not flagged (false negative) costs INR 120 (a wasted rider dispatch); a flag on
an order that would have been completed (false positive) costs INR 15 (a confirmation call).

| Set | Orders | Cancelled (positive) | Completed (negative) | Positive rate |
| --- | ---: | ---: | ---: | ---: |
| Train | {len(y_tr):,} | {n_pos_tr} | {len(y_tr) - n_pos_tr:,} | {rate_tr:.4f} |
| Test | {len(y_te):,} | {n_pos_te} | {len(y_te) - n_pos_te:,} | {rate_te:.4f} |

A dummy classifier that always predicts "never cancelled" reaches **{dummy_acc:.4f} accuracy** on the test set while
catching no cancellation at all. The precision-recall AUC of a no-skill classifier equals the positive rate,
**{noskill_pr:.4f}** on the test set.

Accuracy is a poor headline metric because about 93 percent of orders are completed, so a model that never flags anything
already scores about 93 percent; ROC-AUC is also flattering here because the huge number of negatives keeps the false
positive rate small even when many flags are wrong. The precision-recall AUC is preferred because it ignores true
negatives and directly measures how precise the flags are at each level of recall, which is what the operations team pays for.
""")

# ================================================================ Task 10: leakage audit with evidence
LEAK_COLS = ["refund_issued", "delivery_time_min"]

def build_features_leaky(df, freq_counts):
    """AUDIT ONLY: the normal features plus two columns that are not available at order time."""
    out = F.build_features(df, freq_counts)
    for c in LEAK_COLS:
        out[c] = df[c].to_numpy()
    return out

leak_pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
     F.NUMERIC_FEATURES + LEAK_COLS),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]),
     F.CATEGORICAL_FEATURES),
])
leak_model = Pipeline([("features", FunctionTransformer(build_features_leaky, kw_args={"freq_counts": freq_counts})),
                       ("prep", leak_pre), ("model", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
leak_auc = float(roc_auc_score(y_te, leak_model.predict_proba(X_te)[:, 1]))
print(f"Leakage demo: logistic regression WITH refund_issued and delivery_time_min -> test ROC-AUC = {leak_auc:.4f}")

leak_register_new = pd.DataFrame([
    ["refund_issued", "excluded", "Recorded after the order outcome: it equals 1 for every cancelled order, so it contains the answer."],
    ["delivery_time_min", "excluded as a feature", "The realised delivery time exists only after delivery, and a cancelled order never gets one. (A predicted ETA from the Stage 1 model could be used; the realised value cannot.)"],
    ["prep_time_min", "excluded", "Same decision as Stage 1: the realised kitchen time is not known when the order is placed; the restaurant's typical `avg_prep_min` is used instead."],
    ["rider_load", "kept", "Same decision as Stage 1: known to dispatch at order time."],
], columns=["column", "decision", "reason"])

sections.append(f"""## 2. Leakage audit with evidence

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` added as features reaches a test
**ROC-AUC of {leak_auc:.4f}** (a reporting figure only). That near-perfect score is the warning sign: those columns
describe what happened after the order, so they would not exist when the prediction has to be made. `refund_issued` is 1
for every cancelled order, and a cancelled order has no real delivery time.

Both columns are removed. Everything that follows uses the leak-free feature set from Stage 1 (`build_features`).
New and re-confirmed entries for the leakage register (the Stage 1 register still applies):

{md(leak_register_new)}
""")

# ================================================================ Task 11: logistic regression
def clean_logreg(**kw):
    return F.make_pipeline(LogisticRegression(max_iter=1000, **kw), freq_counts, True)

def metrics_at(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0))

def by_hand(m):
    p = m["tp"] / (m["tp"] + m["fp"]) if (m["tp"] + m["fp"]) else 0.0
    r = m["tp"] / (m["tp"] + m["fn"]) if (m["tp"] + m["fn"]) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f

lr_default = clean_logreg().fit(X_tr, y_tr)
lr_weight = clean_logreg(class_weight="balanced").fit(X_tr, y_tr)
rows, cms = [], {}
for name, mdl in [("default", lr_default), ("class_weight='balanced'", lr_weight)]:
    pr = mdl.predict_proba(X_te)[:, 1]
    m = metrics_at(y_te, pr)
    hp, hr, hf = by_hand(m)
    assert abs(hp - m["precision"]) < 1e-12 and abs(hr - m["recall"]) < 1e-12 and abs(hf - m["f1"]) < 1e-12
    cms[name] = m
    rows.append((name, m["tn"], m["fp"], m["fn"], m["tp"], m["precision"], m["recall"], m["f1"], hp, hr, hf))
    print(f"LogReg {name}: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}  (by hand: {hp:.4f} {hr:.4f} {hf:.4f})")
lr_table = pd.DataFrame(rows, columns=["model", "TN", "FP", "FN", "TP", "precision", "recall", "F1",
                                       "precision (by hand)", "recall (by hand)", "F1 (by hand)"])

# five test orders: class prediction vs predicted probability (default model)
p_def = lr_default.predict_proba(X_te)[:, 1]
order = np.argsort(-p_def)
pick = [order[i] for i in (0, 25, 150, 1200, len(order) - 1)]
five = pd.DataFrame({"test_row": pick, "predicted_probability": p_def[pick],
                     "class_prediction_at_0.5": (p_def[pick] >= 0.5).astype(int), "actual": y_te.to_numpy()[pick]})

sections.append(f"""## 3. Logistic regression

Fitted on the leak-free features (scaled numeric, `drop="first"` dummies, imputation inside the pipeline). Metrics on the
test set at the default threshold of 0.5 (reporting only; no choice is made from them):

{md(lr_table, floatfmt="{:.4f}")}

Precision, recall and F1 were also computed by hand from the confusion-matrix cells
(precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R)); the hand-computed values equal the library values
(asserted to 1e-12). Precision is reported as 0 when a model flags nothing.

**Class prediction vs probability** for five test orders (ranked by predicted probability: 1st, 26th, 151st, 1201st and
last of {len(order)}):

{md(five, floatfmt="{:.4f}")}

The class prediction is only a thresholded version of the probability: an order at 0.30 and one at 0.01 both get class 0,
although the first is far riskier. This is why the threshold is chosen later by business cost rather than fixed at 0.5.
""")

# ================================================================ Task 12: resampling inside the validation loop
print("\n--- Task 12: five approaches, stratified 5-fold CV ---")
neg_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())
scoring = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}

def smote_pipeline():
    # SMOTE sits AFTER preprocessing and BEFORE the model inside an imblearn Pipeline, so it is
    # applied to each training fold only; validation folds and the test set are never oversampled.
    return ImbPipeline([
        ("features", FunctionTransformer(F.build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", F.make_preprocessor(True)),
        ("smote", SMOTE(random_state=SEED)),
        ("model", LogisticRegression(max_iter=1000)),
    ])

approaches = {
    "(a) logistic regression, default": clean_logreg(),
    "(b) logistic regression, class weights": clean_logreg(class_weight="balanced"),
    "(c) logistic regression + SMOTE (in-fold)": smote_pipeline(),
    "(d) random forest, class weights": F.make_pipeline(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED), freq_counts, False),
    "(e) XGBoost, scale_pos_weight": F.make_pipeline(
        xgb.XGBClassifier(scale_pos_weight=neg_pos, n_estimators=300, learning_rate=0.05, max_depth=3,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2,
                          random_state=SEED), freq_counts, False),
}
rows = []
for name, pipe in approaches.items():
    s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
    rows.append((name, s["test_precision"].mean(), s["test_recall"].mean(), s["test_f1"].mean(),
                 s["test_pr_auc"].mean(), s["test_pr_auc"].std(), s["test_roc_auc"].mean()))
    print(f"{name:45s} P={rows[-1][1]:.3f} R={rows[-1][2]:.3f} F1={rows[-1][3]:.3f} PR-AUC={rows[-1][4]:.4f}+/-{rows[-1][5]:.4f} ROC-AUC={rows[-1][6]:.4f}")
cmp_df = pd.DataFrame(rows, columns=["approach", "precision", "recall", "F1", "PR-AUC (mean)", "PR-AUC (fold std)", "ROC-AUC"])
ranked = cmp_df.sort_values("PR-AUC (mean)", ascending=False).reset_index(drop=True)
best_name = ranked.loc[0, "approach"]
gap = ranked.loc[0, "PR-AUC (mean)"] - ranked.loc[1, "PR-AUC (mean)"]
fold_sd = ranked.loc[0, "PR-AUC (fold std)"]
near_tie = gap < fold_sd
print(f"Best by mean CV PR-AUC: {best_name}; gap to runner-up {gap:.4f} vs fold std {fold_sd:.4f} -> {'NEAR-TIE' if near_tie else 'clear'}")

sections.append(f"""## 4. Resampling inside the validation loop

Five approaches compared with **stratified 5-fold cross-validation** on the training set (`shuffle=True`,
`random_state=42`, the **same folds for every approach**). Precision, recall and F1 are at the 0.5 threshold; PR-AUC is
average precision. Positive-to-negative weighting for XGBoost: `scale_pos_weight` = {neg_pos:.2f} (negatives / positives of the training labels).

**Structure that keeps oversampling inside the training folds** (approach c):
`imblearn.pipeline.Pipeline([features, prep, SMOTE(random_state=42), LogisticRegression])`. scikit-learn's own `Pipeline`
rejects a sampler step. The imblearn pipeline calls the sampler only while fitting, so each validation fold, and the
test set, are scored on original, un-oversampled rows.

{md(cmp_df, floatfmt="{:.4f}")}

**Best approach by mean cross-validated PR-AUC: {best_name}** (PR-AUC {ranked.loc[0, 'PR-AUC (mean)']:.4f}).
The gap to the runner-up ({ranked.loc[1, 'approach']}) is {gap:.4f}, against a fold standard deviation of {fold_sd:.4f}:
{"this is a **near-tie** (the gap is smaller than one fold standard deviation); the stated criterion still picks the approach above." if near_tie else "the gap exceeds one fold standard deviation, so the choice is clear."}
""")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(sections))
print(f"\nWrote {REPORT}")