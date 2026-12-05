"""Part B, Stage 1: delivery-time (ETA) regression, all eight tasks (framing, features and
leakage register, linear and kNN models, regularisation, tree ensembles, tuning and
experiment tracking, residual analysis, saved artefact).

Protocol: the test set is NEVER used to choose anything. It only supplies reporting
figures (baseline RMSE here); the single FINAL row of the log is written at the end.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta_model.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partB_eta_model.py)
"""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor

from src import features as F

SEED = 42
np.random.seed(SEED)
LOG_PATH = "experiments/experiment_log.csv"
REPORT = "reports/partB_eta_model.md"
LOG_COLS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
            "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def md(df, index=False, floatfmt="{:.4f}"):
    d = df.reset_index() if index else df
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "| " + " | ".join("---" for _ in d.columns) + " |"]
    for _, r in d.astype(object).iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = F.freq_counts_from(train)                 # training set only, no target used
data_version = F.file_sha256("data/train.csv")
X_tr, y_tr = train.drop(columns=[F.TARGET]), train[F.TARGET]
X_te, y_te = test.drop(columns=[F.TARGET]), test[F.TARGET]

eta_tr, eta_val = F.eta_validation_split(train)          # the ETA validation split (80/20, seed 42)
Xa, ya = eta_tr.drop(columns=[F.TARGET]), eta_tr[F.TARGET]
Xv, yv = eta_val.drop(columns=[F.TARGET]), eta_val[F.TARGET]
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"train={len(train)} test={len(test)} eta_fit={len(eta_tr)} eta_val={len(eta_val)}")
print("data_version (sha256 of data/train.csv):", data_version)

# ---------------------------------------------------------------- experiment log
runs = []
registry = {}   # run_id -> (unfitted estimator, linear flag), used to refit the chosen model


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def record_run(run_id, model_name, estimator, linear, params, cvm, cvs, notes=""):
    """Add one row to the log: val_rmse comes from a fit on the 80% part of the training set,
    scored on the ETA validation split. Test columns stay empty."""
    pipe = F.make_pipeline(clone(estimator), freq_counts, linear)
    pipe.fit(Xa, ya)
    val = rmse(yv, pipe.predict(Xv))
    registry[run_id] = (clone(estimator), linear)
    runs.append(dict(run_id=run_id, model=model_name, data_version=data_version,
                     params_json=json.dumps({k: _py(v) for k, v in params.items()}, sort_keys=True),
                     cv_rmse_mean=float(cvm), cv_rmse_std=float(cvs), val_rmse=val,
                     test_rmse="", test_mae="", test_r2="", notes=notes))
    return float(cvm), float(cvs), val


def run_experiment(run_id, model_name, estimator, linear, params, notes=""):
    """5-fold CV on the whole training set, then record_run."""
    pipe = F.make_pipeline(estimator, freq_counts, linear)
    s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
    return record_run(run_id, model_name, estimator, linear, params,
                      -s["test_score"].mean(), s["test_score"].std(), notes)


def save_log():
    pd.DataFrame(runs, columns=LOG_COLS).to_csv(LOG_PATH, index=False)

sections = []

# ================================================================ Task 1: framing + baseline
baseline_value = float(y_tr.mean())
baseline_rmse_test = rmse(y_te, np.full(len(y_te), baseline_value))
target_rmse = 0.70 * baseline_rmse_test
print(f"Baseline (train mean = {baseline_value:.3f} min): test RMSE = {baseline_rmse_test:.3f}; "
      f"success needs test RMSE <= {target_rmse:.3f}")
sections.append(f"""# Part B, Stage 1: delivery-time (ETA) regression

## 1. Problem framing

**Business brief:** show customers a delivery time they can trust.

**ML problem:** supervised regression. Target `delivery_time_min` (minutes from order to delivery),
predicted from information available when the estimate is shown. Success metric: RMSE, which is in
minutes and penalises large misses (a badly wrong estimate costs more trust than several small ones).
MAE and R-squared are reported as secondary figures.

**Baseline:** predict the training-set mean ({baseline_value:.3f} min) for every order.
Baseline RMSE on the test set (reporting figure only, not used for any choice): **{baseline_rmse_test:.3f} min**.

**Success criterion:** the final model must reduce test RMSE by at least 30 percent relative to the baseline,
i.e. reach a test RMSE of at most **{target_rmse:.3f} min**. Whether the final model meets this is reported from
the FINAL row of `experiments/experiment_log.csv`.

**Protocol:** the test set is never used to choose a model, hyper-parameter, feature or stopping point.
Choices use 5-fold cross-validation on the training set (`KFold`, shuffle, seed 42) and the ETA validation split
(80/20 random split of the training set, seed 42, defined once in `src/features.py`).
""")

# ================================================================ Task 2: features + leakage register
fp = F.make_pipeline(LinearRegression(), freq_counts, True).fit(X_tr, y_tr)
Z = fp[:-1].transform(X_tr)
design = np.column_stack([np.ones(len(Z)), Z])
rank = int(np.linalg.matrix_rank(design))
print(f"Linear-family design matrix: columns incl. intercept = {Z.shape[1] + 1}, rank = {rank}")
assert rank == Z.shape[1] + 1, "design matrix is rank-deficient"
n_features_linear = Z.shape[1]

leak = pd.DataFrame([
    ["order_id", "excluded", "Identifier: no predictive meaning, only memorisation risk."],
    ["customer_id", "excluded", "Identifier; customer behaviour is not part of the ETA design, and ids would not generalise."],
    ["restaurant_id", "used indirectly", "Not used raw. Used to join restaurant attributes and as a training-set frequency count."],
    ["order_ts", "used indirectly", "Known at order time. Only hour, a peak flag and sine/cosine of the hour are used."],
    ["city, items, order_value_inr, distance_km, weather, payment_mode, promo_used", "used", "All known when the order is placed (weather from the current conditions)."],
    ["rider_load", "**kept**", "Orders already assigned to the rider is known to the dispatch system at the moment the estimate is shown, so it is available at serving time."],
    ["prep_time_min", "**excluded**", "This is the realised kitchen time for this order, only known after the kitchen has finished. The restaurant's typical preparation time (`avg_prep_min`) is known in advance and is used instead."],
    ["delivery_time_min", "excluded (target)", "This is the quantity being predicted."],
    ["cancelled", "excluded", "Outcome of the order, recorded after the fact; also the Stage 2 target."],
    ["refund_issued", "excluded", "Recorded after the order outcome; it is 1 for every cancelled order, so it would leak the outcome."],
    ["is_value_outlier", "excluded", "Flag derived in Part A from order value; adds nothing beyond `order_value_inr`."],
], columns=["column", "decision", "reason"])

sections.append(f"""## 2. Features and leakage register

`build_features(df, freq_counts)` in `src/features.py` (a) joins `restaurants.csv`, (b) extracts the hour and a
peak-hour flag (19 to 21 inclusive), (c) encodes the hour as sine and cosine, (d) frequency-encodes `restaurant_id`
from a dictionary of training-set order counts (an unseen id gets 0), and (e) builds one interaction feature
(`dist_x_rain` = distance times a rain indicator) and one binned feature (`dist_band`: 0-2, 2-5, 5-10, over 10 km).

It is the **first step of every saved pipeline**, wrapped as
`FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`, followed by a column transformer
(median imputation and scaling for numeric features; most-frequent imputation and one-hot encoding for categorical
features, unknown categories ignored). Everything is fitted on training data only. The frequency counts use no target,
so computing them once on the whole training set is acceptable; they are stored inside the pipeline and are never
recomputed from new data.

Linear-family models use `OneHotEncoder(drop="first", handle_unknown="ignore")`; tree models may keep the full
one-hot encoding.

**Full-rank check (linear-family design matrix with intercept):** columns = {Z.shape[1] + 1}, `np.linalg.matrix_rank` = {rank}.
The rank equals the number of columns, so individual coefficients are identifiable.

**Leakage register**

{md(leak)}
""")

# ================================================================ Task 3: linear and kNN
print("\n--- Task 3: linear regression and kNN ---")
lin_cv = run_experiment("LIN-01", "LinearRegression", LinearRegression(), True, {}, "")
print("LinearRegression  cv_rmse=%.3f+/-%.3f  val=%.3f" % lin_cv)

knn_rows = []
for k in range(3, 32, 2):
    cvm, cvs, val = run_experiment(f"KNN-{k:02d}", "KNeighborsRegressor", KNeighborsRegressor(n_neighbors=k), True,
                                   {"n_neighbors": k}, "k sweep")
    knn_rows.append((k, cvm, cvs, val))
knn_df = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std", "val_rmse"])
best_k = int(knn_df.sort_values("cv_rmse_mean").iloc[0]["k"])
print(knn_df.round(3).to_string(index=False)); print("best k:", best_k)

# coefficients of the linear model fitted on the whole training set
prep = fp["prep"]
names = list(prep.get_feature_names_out())
coef = fp["model"].coef_
scales = prep.named_transformers_["num"]["scaler"].scale_
cat_enc = prep.named_transformers_["cat"]["onehot"]
baseline_cat = {f: cat_enc.categories_[i][0] for i, f in enumerate(F.CATEGORICAL_FEATURES)}
rows = []
for n, c in zip(names, coef):
    kind, feat = n.split("__", 1)
    if kind == "num":
        per_unit = c / scales[F.NUMERIC_FEATURES.index(feat)]
        meaning = f"{per_unit:+.3f} min per +1 unit of {feat}"
    else:
        base = [b for f, b in baseline_cat.items() if feat.startswith(f + "_")][0]
        meaning = f"{c:+.3f} min vs baseline category '{base}'"
    rows.append((n, c, meaning))
coef_df = pd.DataFrame(rows, columns=["feature", "coefficient", "meaning"])
top3 = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index).head(3)
print(top3.to_string(index=False))

sections.append(f"""## 3. Linear and distance-based models

**Linear regression** (scaled numeric features, `drop="first"` dummies): 5-fold CV RMSE = {lin_cv[0]:.3f} (std {lin_cv[1]:.3f}),
validation RMSE = {lin_cv[2]:.3f} min.

**Three largest coefficients by absolute value** (fit on the whole training set). Numeric features were standardised,
so `coefficient` is minutes per one standard deviation; the last column converts it to minutes per original unit.
A dummy coefficient is a difference from its baseline category (baselines: {", ".join(f"{k}={v}" for k, v in baseline_cat.items())}).

{md(top3, floatfmt="{:.4f}")}

**k-nearest-neighbours regression** (features scaled; k from the odd values 3 to 31; 5-fold CV on the training set,
shuffle, seed 42). Chosen k = **{best_k}** (lowest mean CV RMSE).

{md(knn_df, floatfmt="{:.4f}")}
""")

# ================================================================ Task 4: regularisation
print("\n--- Task 4: Ridge / Lasso / ElasticNet ---")
alphas = np.logspace(-3, 2, 11)           # 11 values on a logarithmic grid
reg_tables, best_alpha, fitted = {}, {}, {}
makers = {
    "Ridge": lambda a: Ridge(alpha=a),
    "Lasso": lambda a: Lasso(alpha=a, max_iter=50000),
    "ElasticNet": lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=50000),
}
for name, mk in makers.items():
    rows = []
    for i, a in enumerate(alphas):
        extra = {"l1_ratio": 0.5} if name == "ElasticNet" else {}
        cvm, cvs, val = run_experiment(f"{name[:3].upper()}-{i:02d}", name, mk(a), True,
                                       {"alpha": float(a), **extra}, "alpha grid")
        rows.append((float(a), cvm, cvs, val))
    t = pd.DataFrame(rows, columns=["alpha", "cv_rmse_mean", "cv_rmse_std", "val_rmse"])
    reg_tables[name] = t
    best_alpha[name] = float(t.sort_values("cv_rmse_mean").iloc[0]["alpha"])
    print(name, "best alpha", best_alpha[name], "cv_rmse", round(t["cv_rmse_mean"].min(), 4))
    fitted[name] = F.make_pipeline(mk(best_alpha[name]), freq_counts, True).fit(X_tr, y_tr)

lasso = fitted["Lasso"]["model"]
zero_mask = lasso.coef_ == 0.0
zero_names = [n for n, z in zip(names, zero_mask) if z]
print(f"Lasso (alpha={best_alpha['Lasso']}): {zero_mask.sum()} of {len(names)} coefficients exactly zero: {zero_names}")
ridge_zero = int((fitted["Ridge"]["model"].coef_ == 0.0).sum())

sections.append(f"""## 4. Regularisation

Penalty strength chosen by 5-fold CV over a logarithmic grid of {len(alphas)} values
(10^-3 to 10^2). ElasticNet uses `l1_ratio = 0.5`. All grid points are recorded in `experiments/experiment_log.csv`.

""" + "\n\n".join(f"**{n}** (best alpha = {best_alpha[n]:.4g})\n\n{md(t, floatfmt='{:.4f}')}" for n, t in reg_tables.items()) + f"""

**Lasso at its chosen strength** sets exactly **{int(zero_mask.sum())}** of {len(names)} coefficients to zero:
{", ".join(zero_names) if zero_names else "none"}.
A zeroed dummy means that category is no different from its baseline category. Ridge sets {ridge_zero} coefficients exactly to zero.

**Why Lasso can zero coefficients and Ridge cannot:** the L1 penalty (sum of absolute values) has a kink at zero, so the
optimum often sits exactly on that kink for weak features; the L2 penalty (sum of squares) has a zero gradient at zero and
only shrinks coefficients smoothly towards, but never exactly to, zero.
""")

# ================================================================ Task 5: tree ensembles
print("\n--- Task 5: random forest (OOB) and XGBoost (early stopping) ---")
import joblib, os
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score

RF_BASE = dict(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
rf_pipe = F.make_pipeline(RandomForestRegressor(oob_score=True, **RF_BASE), freq_counts, False).fit(Xa, ya)
rf = rf_pipe["model"]
oob_r2 = float(rf.oob_score_)
val_r2_rf = float(r2_score(yv, rf_pipe.predict(Xv)))
test_r2_rf = float(r2_score(y_te, rf_pipe.predict(X_te)))      # reporting figure only, not logged, not used
print(f"RF: OOB R2={oob_r2:.4f}  validation R2={val_r2_rf:.4f}  (test R2 shown for reference: {test_r2_rf:.4f})")

rf_names = list(rf_pipe["prep"].get_feature_names_out())
Zv_rf = rf_pipe[:-1].transform(Xv)
perm = permutation_importance(rf, Zv_rf, yv, n_repeats=10, random_state=SEED,
                              scoring="neg_root_mean_squared_error")
imp_df = pd.DataFrame({"feature": rf_names, "impurity": rf.feature_importances_,
                       "permutation_rmse_increase": perm.importances_mean})
top_imp = imp_df.sort_values("impurity", ascending=False).head(5)[["feature", "impurity"]]
top_perm = imp_df.sort_values("permutation_rmse_increase", ascending=False).head(5)[["feature", "permutation_rmse_increase"]]
print(top_imp.to_string(index=False)); print(top_perm.to_string(index=False))

# XGBoost with early stopping on the ETA validation split. The preprocessing is fitted on the
# 80% part only. Early stopping is used ONLY for this fit, never inside a cross-validated estimator.
XGB_FIXED = dict(learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                 tree_method="hist", n_jobs=2, random_state=SEED)
pre = F.make_pipeline("passthrough", freq_counts, False)[:-1].fit(Xa)
Za, Zv = pre.transform(Xa), pre.transform(Xv)
xgb_es = xgb.XGBRegressor(n_estimators=2000, early_stopping_rounds=50, eval_metric="rmse", **XGB_FIXED)
xgb_es.fit(Za, ya, eval_set=[(Zv, yv)], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"XGBoost early stopping: best iteration = {best_iter}, validation RMSE = {rmse(yv, xgb_es.predict(Zv)):.4f}")

# log both as runs (the CV versions use a fixed number of trees; no early stopping inside CV)
run_experiment("RF-01", "RandomForestRegressor", RandomForestRegressor(**RF_BASE), False, RF_BASE, "task 5 reference fit")
xgb_params = dict(XGB_FIXED, n_estimators=best_iter + 1)
run_experiment("XGB-ES", "XGBRegressor", xgb.XGBRegressor(**xgb_params), False, xgb_params,
               f"n_estimators = early-stopping best iteration + 1 ({best_iter + 1})")

sections.append(f"""## 5. Tree ensembles

**Random forest** (200 trees, `min_samples_leaf=10`, full one-hot encoding), fitted on the 80% part of the training set
with out-of-bag scoring.

| Measure | R-squared |
| --- | ---: |
| Out-of-bag (80% part) | {oob_r2:.4f} |
| ETA validation split (20%) | {val_r2_rf:.4f} |
| Test set (reporting figure only) | {test_r2_rf:.4f} |

The out-of-bag and validation figures should be close, because both measure performance on rows the trees did not train on.

**Five most important features, two methods** (random forest fitted on the 80% part; permutation importance on the
validation split, 10 repeats, measured as the increase in RMSE in minutes when the column is shuffled)

Impurity-based importance:

{md(top_imp, floatfmt="{:.4f}")}

Permutation importance:

{md(top_perm, floatfmt="{:.4f}")}

The two rankings can disagree because impurity importance is computed on training data and favours features with many
possible split points, and it splits the credit between correlated features, while permutation importance measures the
loss in held-out accuracy when a feature is scrambled.

**XGBoost** with early stopping (patience 50 rounds, learning rate 0.05, depth 4) evaluated on the same ETA validation
split: best iteration = **{best_iter}**. Early stopping is used only for this fit; the cross-validated and tuned versions
use a fixed number of trees.
""")

# ================================================================ Task 6: tuning and tracking
print("\n--- Task 6: grid search (random forest) and randomised search (XGBoost) ---")
from scipy.stats import randint, uniform
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV

def strip(params):
    return {k.replace("model__", ""): v for k, v in params.items()}

# exhaustive grid search for the random forest family
rf_grid = {"model__max_depth": [8, 12, None], "model__min_samples_leaf": [10, 20, 40]}
gs = GridSearchCV(F.make_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED), freq_counts, False),
                  rf_grid, cv=cv, scoring="neg_root_mean_squared_error", refit=False)
gs.fit(X_tr, y_tr)
for i, prm in enumerate(gs.cv_results_["params"]):
    p = strip(prm); full = dict(n_estimators=200, n_jobs=-1, random_state=SEED, **p)
    record_run(f"RFGS-{i:02d}", "RandomForestRegressor", RandomForestRegressor(**full), False, full,
               -gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i], "grid search")
print("RF grid best:", strip(gs.best_params_), round(-gs.best_score_, 4))

# randomised search (20 sampled configurations) for XGBoost
xgb_dist = {"model__n_estimators": randint(100, 500), "model__max_depth": randint(2, 6),
            "model__learning_rate": uniform(0.02, 0.16), "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10),
            "model__reg_lambda": uniform(0.5, 4.0)}
rs = RandomizedSearchCV(F.make_pipeline(xgb.XGBRegressor(tree_method="hist", n_jobs=2, random_state=SEED), freq_counts, False),
                        xgb_dist, n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, refit=False)
rs.fit(X_tr, y_tr)
for i, prm in enumerate(rs.cv_results_["params"]):
    p = strip(prm); full = dict(tree_method="hist", n_jobs=2, random_state=SEED, **p)
    record_run(f"XGBRS-{i:02d}", "XGBRegressor", xgb.XGBRegressor(**full), False, full,
               -rs.cv_results_["mean_test_score"][i], rs.cv_results_["std_test_score"][i], "randomised search")
print("XGB random search best:", {k: round(float(v), 4) for k, v in strip(rs.best_params_).items()}, round(-rs.best_score_, 4))

# ---- choose ONE model: lowest mean CV RMSE over every logged run (the test set plays no part) ----
log_df = pd.DataFrame(runs)
assert not log_df["params_json"].str.contains("early_stopping_rounds").any(), "early stopping inside CV"
chosen = log_df.sort_values("cv_rmse_mean").iloc[0]
print(f"Chosen run: {chosen['run_id']} ({chosen['model']}) cv_rmse={chosen['cv_rmse_mean']:.4f} val_rmse={chosen['val_rmse']:.4f}")
top_runs = log_df.sort_values("cv_rmse_mean").head(8)[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
best_per_family = (log_df.sort_values("cv_rmse_mean").groupby("model").head(1)
                   [["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]])

# refit on the whole training set and evaluate on the test set exactly ONCE
est, linear = registry[chosen["run_id"]]
final_pipe = F.make_pipeline(clone(est), freq_counts, linear).fit(X_tr, y_tr)
pred_te = final_pipe.predict(X_te)
test_rmse = rmse(y_te, pred_te)
test_mae = float(mean_absolute_error(y_te, pred_te))
test_r2 = float(r2_score(y_te, pred_te))
reduction = 100 * (1 - test_rmse / baseline_rmse_test)
meets = test_rmse <= target_rmse
runs.append(dict(run_id="FINAL", model=chosen["model"], data_version=data_version,
                 params_json=chosen["params_json"], cv_rmse_mean=chosen["cv_rmse_mean"],
                 cv_rmse_std=chosen["cv_rmse_std"], val_rmse=chosen["val_rmse"], test_rmse=test_rmse,
                 test_mae=test_mae, test_r2=test_r2,
                 notes=f"chosen run {chosen['run_id']}; refit on the whole training set"))
save_log()
chk = pd.read_csv(LOG_PATH, dtype=str).fillna("")
assert len(chk) >= 12 and (chk["test_rmse"] != "").sum() == 1 and chk.loc[chk.run_id == "FINAL"].shape[0] == 1
assert chk["data_version"].nunique() == 1 and len(chk["data_version"].iloc[0]) == 64
print(f"FINAL: test RMSE={test_rmse:.4f} MAE={test_mae:.4f} R2={test_r2:.4f}  "
      f"reduction vs baseline = {reduction:.1f}%  ->  {'MEETS' if meets else 'MISSES'} the 30% target")

sections.append(f"""## 6. Validation protocol, tuning and experiment tracking

**Protocol.** Candidates are compared by 5-fold CV RMSE on the training set (shuffle, seed 42). `val_rmse` is the RMSE
on the ETA validation split for a fit on the other 80% of the training set. The test set is evaluated once, for the
single chosen model, after the choice is made.

**Tuning.** An exhaustive grid search (`GridSearchCV`) over the random forest (max_depth in 8, 12, none;
min_samples_leaf in 10, 20, 40; 200 trees: 9 configurations), and a randomised search (`RandomizedSearchCV`, 20 sampled
configurations) over XGBoost (trees, depth, learning rate, subsample, column sample, min child weight, L2 penalty).
No `early_stopping_rounds` is set on any estimator inside a cross-validated search (asserted on the log).

**Experiment log.** `experiments/experiment_log.csv` holds **{len(runs)} rows** ({len(runs) - 1} runs plus the FINAL row).
`data_version` is the SHA-256 of `data/train.csv`: `{data_version}`. Test columns are empty everywhere except the
FINAL row.

Best run per model family (by mean CV RMSE):

{md(best_per_family, floatfmt="{:.4f}")}

**Chosen model:** run `{chosen['run_id']}` ({chosen['model']}), the lowest mean CV RMSE of all logged runs
({chosen['cv_rmse_mean']:.4f}), parameters `{chosen['params_json']}`. Where two runs are within one fold standard
deviation of each other the choice is not statistically clear; the rule used here is still the lowest mean CV RMSE.

**Final result (FINAL row of the log; test set evaluated once):**

| Measure | Value |
| --- | ---: |
| Test RMSE (minutes) | {test_rmse:.4f} |
| Test MAE (minutes) | {test_mae:.4f} |
| Test R-squared | {test_r2:.4f} |
| Baseline test RMSE (minutes) | {baseline_rmse_test:.4f} |
| Reduction vs baseline | {reduction:.1f}% |

**Success criterion (at least 30% reduction): {"MET" if meets else "NOT MET"}** ({test_rmse:.3f} against a limit of {target_rmse:.3f}).
""")

# ================================================================ Task 7: residual and segment analysis (test set)
print("\n--- Task 7: residual and segment analysis ---")
res = y_te.to_numpy() - pred_te
dist = test["distance_km"].to_numpy()
bands = np.where(np.isnan(dist), "distance missing",
        np.where(dist <= 2, "short (<= 2 km)", np.where(dist <= 5, "medium (2 to 5 km)", "long (> 5 km)")))
def seg_table(labels, order):
    rows = []
    for g in order:
        m_ = labels == g
        rows.append((g, int(m_.sum()), float(np.sqrt(np.mean(res[m_] ** 2))), float(res[m_].mean()), float(res[m_].std(ddof=1))))
    return pd.DataFrame(rows, columns=["segment", "orders", "rmse", "mean_residual", "residual_std"])
city_t = seg_table(test["city"].to_numpy(), sorted(test["city"].unique()))
band_t = seg_table(bands, ["short (<= 2 km)", "medium (2 to 5 km)", "long (> 5 km)", "distance missing"])
print(city_t.round(3).to_string(index=False)); print(band_t.round(3).to_string(index=False))
sd = band_t.set_index("segment")["residual_std"]
grows = sd["short (<= 2 km)"] < sd["medium (2 to 5 km)"] < sd["long (> 5 km)"]
worst = pd.concat([city_t, band_t]).sort_values("rmse", ascending=False).iloc[0]

sections.append(f"""## 7. Residual and segment analysis (test set, final model)

Residual = actual minus predicted. Overall: mean = {res.mean():.3f} min, standard deviation = {res.std(ddof=1):.3f} min.

**RMSE by city**

{md(city_t, floatfmt="{:.3f}")}

**RMSE by distance band** (cut points 2 km and 5 km; the orders with a missing distance fall in no band and are reported
separately)

{md(band_t, floatfmt="{:.3f}")}

**Does the spread of errors grow with distance?** Residual standard deviation by band: short {sd['short (<= 2 km)']:.2f},
medium {sd['medium (2 to 5 km)']:.2f}, long {sd['long (> 5 km)']:.2f} min. {"It widens steadily with distance." if grows else "It does not widen steadily across the three bands."}
For the customer this means a single number is less trustworthy on long trips, so the app could show a range for them
(for example, a window around the estimate) and a point estimate for short trips.

**In business language:** a typical estimate is off by about {test_rmse:.1f} minutes (RMSE), and the average absolute miss is {test_mae:.1f} minutes.

**Limitations (draft; rewrite in your own words):** the model is least reliable for the segment "{worst['segment']}"
(RMSE {worst['rmse']:.2f} min). It also cannot know events outside its features (for example a rider's breakdown or a
restaurant that runs late for one order) and was trained on synthetic data from one four-month window.
""")

# ================================================================ Task 8: artefact
print("\n--- Task 8: save the pipeline ---")
ETA_PATH = "models/eta_pipeline.joblib"
joblib.dump(final_pipe, ETA_PATH, compress=3)
size_mb = os.path.getsize(ETA_PATH) / 1e6
sha = F.file_sha256(ETA_PATH)
assert size_mb < 25, f"model file too large: {size_mb:.1f} MB"
loaded = joblib.load(ETA_PATH)
five = X_te.head(5)
assert np.allclose(loaded.predict(five), final_pipe.predict(five), atol=1e-9)
assert loaded[0].func is F.build_features, "build_features must be the first pipeline step"
print(f"Saved {ETA_PATH}: {size_mb:.2f} MB, sha256={sha}")
print("Loaded pipeline predictions for 5 test rows:", np.round(loaded.predict(five), 2).tolist())

sections.append(f"""## 8. Artefact

The final pipeline (`build_features` as its first step, then preprocessing, then the {chosen['model']}) is saved with
`joblib.dump(..., compress=3)` as `models/eta_pipeline.joblib`.

| Property | Value |
| --- | --- |
| Size | {size_mb:.2f} MB (limit 25 MB) |
| SHA-256 | `{sha}` |
| Check | loads, and predicts five rows of `data/test.csv` identically to the in-memory pipeline |

Predictions for the first five test rows: {np.round(loaded.predict(five), 2).tolist()} minutes.

**Security note:** a joblib/pickle model file can run arbitrary code when loaded, so a model file must never be loaded
from an untrusted source.
""")

# ---------------------------------------------------------------- write report
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(sections))
print(f"\nWrote {REPORT}, {LOG_PATH} ({len(runs)} rows incl. FINAL) and {ETA_PATH}.")