"""Part B, Stage 1: delivery-time (ETA) regression. Tasks 1-4 (framing, features and
leakage register, linear and kNN models, regularisation). Later tasks are added to this
same script and report (tree ensembles, tuning, residual analysis, artefact).

Protocol: the test set is NEVER used to choose anything. It only supplies reporting
figures (baseline RMSE here); the single FINAL row of the log is written at the end.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta_model.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partB_eta_model.py)
"""
import json
import numpy as np
import pandas as pd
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
    for _, r in d.iterrows():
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
def run_experiment(run_id, model_name, estimator, linear, params, notes=""):
    """5-fold CV on the whole training set, plus val_rmse from a fit on the 80% part."""
    pipe = F.make_pipeline(estimator, freq_counts, linear)
    s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
    cvm, cvs = float(-s["test_score"].mean()), float(s["test_score"].std())
    pipe.fit(Xa, ya)
    val = rmse(yv, pipe.predict(Xv))
    runs.append(dict(run_id=run_id, model=model_name, data_version=data_version,
                     params_json=json.dumps(params, sort_keys=True), cv_rmse_mean=cvm,
                     cv_rmse_std=cvs, val_rmse=val, test_rmse="", test_mae="", test_r2="", notes=notes))
    return cvm, cvs, val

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

# ---------------------------------------------------------------- write outputs
save_log()
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(sections))
print(f"\nWrote {REPORT} and {LOG_PATH} ({len(runs)} runs so far; the FINAL row is added in a later task).")