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

# ================================================================ Task 13: decision tree and pruning
print("\n--- Task 13: decision tree, unpruned vs pruned ---")
import json, os
import joblib
import shap
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text


def dt_pipe(**kw):
    return F.make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED, **kw), freq_counts, False)

def pr_auc(pipe, X, y):
    return float(average_precision_score(y, pipe.predict_proba(X)[:, 1]))

dt_full = dt_pipe().fit(X_tr, y_tr)
dt_full_stats = dict(depth=int(dt_full["model"].get_depth()), leaves=int(dt_full["model"].get_n_leaves()),
                     train=pr_auc(dt_full, X_tr, y_tr), test=pr_auc(dt_full, X_te, y_te))

# prune by limiting growth; the setting is chosen by CV PR-AUC on the training set, never on the test set
grid_rows = []
for depth in (2, 3, 4):
    for leaf in (20, 50, 100):
        sc = cross_validate(dt_pipe(max_depth=depth, min_samples_leaf=leaf), X_tr, y_tr, cv=cv, scoring="average_precision")
        grid_rows.append((depth, leaf, sc["test_score"].mean(), sc["test_score"].std()))
dt_grid = pd.DataFrame(grid_rows, columns=["max_depth", "min_samples_leaf", "cv_pr_auc_mean", "cv_pr_auc_std"])
bd = dt_grid.sort_values("cv_pr_auc_mean", ascending=False).iloc[0]
dt_pruned = dt_pipe(max_depth=int(bd["max_depth"]), min_samples_leaf=int(bd["min_samples_leaf"])).fit(X_tr, y_tr)
dt_pruned_stats = dict(depth=int(dt_pruned["model"].get_depth()), leaves=int(dt_pruned["model"].get_n_leaves()),
                       train=pr_auc(dt_pruned, X_tr, y_tr), test=pr_auc(dt_pruned, X_te, y_te))
print("unpruned:", {k: round(v, 4) for k, v in dt_full_stats.items()})
print("pruned  :", {k: round(v, 4) for k, v in dt_pruned_stats.items()}, "max_depth", int(bd["max_depth"]), "min_samples_leaf", int(bd["min_samples_leaf"]))

# Gini impurity of the root node by hand: 1 - sum(class proportions squared)
p1 = float(y_tr.mean()); p0 = 1 - p1
gini_hand = 1 - (p0 ** 2 + p1 ** 2)
for nm, t in (("unpruned", dt_full), ("pruned", dt_pruned)):
    assert abs(gini_hand - t["model"].tree_.impurity[0]) < 1e-9, f"root Gini mismatch ({nm})"
print(f"Root Gini by hand = {gini_hand:.10f}; library root impurity = {dt_pruned['model'].tree_.impurity[0]:.10f} (assert passed)")

tree_names = list(dt_pruned["prep"].get_feature_names_out())
rules = export_text(dt_pruned["model"], feature_names=tree_names, max_depth=4, show_weights=True)
gap_full = dt_full_stats["train"] - dt_full_stats["test"]
gap_pruned = dt_pruned_stats["train"] - dt_pruned_stats["test"]
tree_cmp = pd.DataFrame([
    ["unpruned (no depth limit)", dt_full_stats["depth"], dt_full_stats["leaves"], dt_full_stats["train"], dt_full_stats["test"], gap_full],
    [f"pruned (max_depth={int(bd['max_depth'])}, min_samples_leaf={int(bd['min_samples_leaf'])})", dt_pruned_stats["depth"],
     dt_pruned_stats["leaves"], dt_pruned_stats["train"], dt_pruned_stats["test"], gap_pruned],
], columns=["tree", "depth", "leaves", "train PR-AUC", "test PR-AUC", "train-test gap"])

sections.append(f"""## 5. Interpretable tree and pruning

Decision tree (Gini criterion) on the leak-free features. The pruned tree's `max_depth` and `min_samples_leaf` were chosen
by 5-fold CV PR-AUC on the training set (grid below), not on the test set.

{md(tree_cmp, floatfmt="{:.4f}")}

The unpruned tree memorises the training data (train PR-AUC {dt_full_stats['train']:.3f}) and falls to
{dt_full_stats['test']:.3f} on the test set, a gap of {gap_full:.3f}. Pruning shrinks the gap to {gap_pruned:.3f}.

**Pruning grid (CV on the training set)**

{md(dt_grid, floatfmt="{:.4f}")}

**Root-node Gini impurity by hand:** 1 - (p0^2 + p1^2) with p1 = {p1:.6f} gives **{gini_hand:.10f}**; the library's
root impurity equals it to within 1e-9 (asserted for both trees).

**Rules of the pruned tree** (depth at most 4; numeric feature values are standardised; `weights: [completed, cancelled]` gives the training counts in each leaf):

```
{rules}
```

Every leaf is labelled class 0 because no leaf reaches a cancellation share above 50 percent: with a base rate near 6.5 percent
and only moderate signal, a tree's hard class label hides the useful part. Its value is the leaf's cancellation share
(the weights above), which ranks orders by risk and shows which conditions (long distance, cash on delivery, a busy rider)
raise it.
""")

# ================================================================ Task 14: threshold tuning by business cost
print("\n--- Task 14: cost-based threshold ---")
COST_FN, COST_FP = 120.0, 15.0
best_pipe = approaches[best_name]
oof = cross_val_predict(clone(best_pipe), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
assert len(oof) == len(y_tr) and not np.isnan(oof).any()

def cost_per_1000(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    fn = int(((y == 1) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000.0

thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
assert len(thresholds) == 91 and thresholds[0] == 0.05 and thresholds[-1] == 0.95
sweep = pd.DataFrame({"threshold": thresholds,
                      "cost_per_1000": [cost_per_1000(y_tr, oof >= t) for t in thresholds],
                      "flagged": [int((oof >= t).sum()) for t in thresholds]})
chosen_thr = float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])      # ties -> lowest threshold
oof_cost = float(sweep["cost_per_1000"].min())
print(f"Chosen threshold (training out-of-fold) = {chosen_thr:.2f}; OOF cost = {oof_cost:.1f} INR per 1,000 orders")

# fit on the whole training set and apply the FIXED threshold to the test set
final_pipe = clone(best_pipe).fit(X_tr, y_tr)
p_te = final_pipe.predict_proba(X_te)[:, 1]
def test_row(label, thr):
    pred = (p_te >= thr).astype(int)
    m = metrics_at(y_te, p_te, thr)
    return [label, thr, cost_per_1000(y_te, pred), m["recall"], m["precision"], m["tn"], m["fp"], m["fn"], m["tp"]]
test_tab = pd.DataFrame([test_row("chosen threshold", chosen_thr), test_row("default 0.5", 0.5)],
                        columns=["rule", "threshold", "cost per 1,000 orders (INR)", "recall", "precision", "TN", "FP", "FN", "TP"])
flag_none = COST_FN * int(y_te.sum()) / len(y_te) * 1000
flag_all = COST_FP * int((y_te == 0).sum()) / len(y_te) * 1000
print(test_tab.round(3).to_string(index=False))
view = pd.concat([sweep[np.isclose(sweep["threshold"] * 100 % 5, 0) | np.isclose(sweep["threshold"] * 100 % 5, 5)],
                  sweep[sweep["threshold"] == chosen_thr]]).drop_duplicates().sort_values("threshold")

THR_PATH = "models/cancel_threshold.json"
with open(THR_PATH, "w") as f:
    json.dump({"threshold": chosen_thr, "model": best_name, "selected_on": "training out-of-fold predictions (5-fold, seed 42)",
               "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP, "oof_cost_per_1000_orders_inr": oof_cost}, f, indent=2)

sections.append(f"""## 6. Threshold tuning by business cost

Model used: **{best_name}** (best by cross-validated PR-AUC in section 4). Out-of-fold probabilities on the training set
come from `cross_val_predict` with the same stratified folds, so every training order is scored by a model that never saw it.
Cost per 1,000 orders = (120 x false negatives + 15 x false positives) / orders x 1,000. The sweep covers thresholds
0.05 to 0.95 in steps of 0.01 (91 values); the part shown here is every 0.05 plus the chosen value.

{md(view, floatfmt="{:.2f}")}

**Chosen threshold: {chosen_thr:.2f}** (lowest out-of-fold cost, {oof_cost:.1f} INR per 1,000 orders; ties go to the lowest
threshold). It is saved in `models/cancel_threshold.json`. If the chosen model was trained with class weights or
oversampling its probabilities are inflated, so the best threshold can sit well above the naive cost ratio of
15 / (120 + 15) = 0.11; the sweep finds it empirically.

**Test set at the fixed threshold** (the threshold was not tuned on these rows):

{md(test_tab, floatfmt="{:.3f}")}

For reference on the same test orders: flagging nothing costs {flag_none:.1f} INR per 1,000 orders and flagging every order
costs {flag_all:.1f}.
""")

# ================================================================ Task 15: SHAP explanation
print("\n--- Task 15: SHAP ---")
xgb_name = [k for k in approaches if k.startswith("(e)")][0]
xgb_pipe = final_pipe if best_name == xgb_name else clone(approaches[xgb_name]).fit(X_tr, y_tr)
xgb_model = xgb_pipe["model"]
pre_x = xgb_pipe[:-1]
Z_te = np.asarray(pre_x.transform(X_te), dtype=float)
feat_names = [n.split("__", 1)[1] for n in xgb_pipe["prep"].get_feature_names_out()]

explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(Z_te)
if isinstance(sv, list):                      # older shap versions return one array per class
    sv = sv[-1]
sv = np.asarray(sv)
if sv.ndim == 3:
    sv = sv[:, :, -1]
base = float(np.ravel(explainer.expected_value)[-1])
margin = np.asarray(xgb_model.predict(Z_te, output_margin=True), dtype=float).ravel()   # log-odds, not probability
max_add_err = float(np.abs(base + sv.sum(axis=1) - margin).max())
print(f"SHAP base value (log-odds) = {base:.4f}; max |base + sum(SHAP) - margin| over all test orders = {max_add_err:.2e}")

mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=feat_names).sort_values(ascending=False)
top5 = mean_abs.head(5).rename("mean |SHAP|").to_frame().reset_index().rename(columns={"index": "feature"})

p_x = xgb_pipe.predict_proba(X_te)[:, 1]
i_hi, i_lo = int(np.argmax(p_x)), int(np.argmin(p_x))
i_mid = int(np.argmin(np.abs(p_x - np.median(p_x))))
case_rows, case_text = [], []
for label, i in (("highest risk", i_hi), ("near median", i_mid), ("lowest risk", i_lo)):
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, f"SHAP additivity failed for {label}"
    top3 = pd.Series(sv[i], index=feat_names).sort_values(key=np.abs, ascending=False).head(3)
    contribs = "; ".join(f"{n} {v:+.3f}" for n, v in top3.items())
    case_rows.append((label, i, p_x[i], base, margin[i], contribs))
    ups = [n for n, v in top3.items() if v > 0]; downs = [n for n, v in top3.items() if v < 0]
    sentence = (f"Test order {i} ({label}, predicted risk {p_x[i]:.1%}): "
                + (f"{', '.join(ups)} push the risk up" if ups else "nothing in the top three pushes the risk up")
                + (f", while {', '.join(downs)} pull it down." if downs else "."))
    case_text.append("- " + sentence)
cases = pd.DataFrame(case_rows, columns=["case", "test_row", "predicted probability", "base value (log-odds)",
                                         "raw margin (log-odds)", "top three contributions (log-odds)"])

sections.append(f"""## 7. Explanation with SHAP

Tree model: **{xgb_name}** ({"it is also the best approach" if best_name == xgb_name else "fitted here for this task because it is not the best approach"}).
SHAP values come from `shap.TreeExplainer`; for XGBoost they are in log-odds units, and the model's raw output is
`predict(X, output_margin=True)`, not the probability.

**Global importance: five features with the highest mean absolute SHAP value** (test set)

{md(top5, floatfmt="{:.4f}")}

**Three test orders.** For each, base value + sum of SHAP values equals the raw margin to within 1e-4 (asserted; the largest
difference over all {len(Z_te):,} test orders is {max_add_err:.1e}).

{md(cases, floatfmt="{:.4f}")}

In plain language (drafts; rewrite them as an operations manager would read them):

""" + "\n".join(case_text) + "\n")

# ================================================================ Task 16: save the pipeline
print("\n--- Task 16: save the pipeline ---")
CAN_PATH = "models/cancel_pipeline.joblib"
joblib.dump(final_pipe, CAN_PATH, compress=3)
size_mb = os.path.getsize(CAN_PATH) / 1e6
assert size_mb < 25, f"{size_mb:.1f} MB is over the 25 MB limit"
loaded = joblib.load(CAN_PATH)
assert loaded[0].func is F.build_features, "build_features must be the first step"
assert np.allclose(loaded.predict_proba(X_te.head(5)), final_pipe.predict_proba(X_te.head(5)), atol=1e-12)
sha = F.file_sha256(CAN_PATH)
print(f"Saved {CAN_PATH}: {size_mb:.2f} MB sha256={sha}; threshold file {THR_PATH}")

sections.append(f"""## 8. Saved artefacts

| File | Content | Size / hash |
| --- | --- | --- |
| `models/cancel_pipeline.joblib` | {best_name}: `build_features` (first step, via `FunctionTransformer(..., kw_args=...)`), preprocessing and model, fitted on the whole training set | {size_mb:.2f} MB; SHA-256 `{sha}` |
| `models/cancel_threshold.json` | threshold {chosen_thr:.2f}, chosen on training out-of-fold predictions | small |

The pipeline loads and gives the same probabilities as the in-memory one (checked on five test rows). As with the ETA
model, never load a model file from an untrusted source.
""")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(sections))
print(f"\nWrote {REPORT}")