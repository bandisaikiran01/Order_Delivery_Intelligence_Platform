"""Part A, script 2: merge, NumPy cross-check, EDA, data-quality table, hypothesis tests.

Needs the files written by partA_clean_and_audit.py. Every statistic here is learned
from the TRAINING set only (data/train_imputed.csv); the test files are never opened.

Run from the repository root:  PYTHONPATH=. python scripts/partA_eda_and_tests.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partA_eda_and_tests.py)
"""
import numpy as np
import pandas as pd
from scipy import stats
from src import cleaning as C

np.random.seed(C.SEED)
SEED = C.SEED
ALPHA = 0.05
REPORT = "reports/partA_data_audit.md"


def md(df, index=True, floatfmt="{:.4f}"):
    """Small DataFrame -> Markdown table (no extra dependency needed)."""
    d = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    rows = []
    for _, r in d.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + rows)


out = []   # report sections, appended in order
def section(title, body):
    out.append(f"\n## {title}\n\n{body}\n")


# =====================================================================
# Task 5: merge imputed TRAIN with restaurants and customers
# =====================================================================
train = pd.read_csv("data/train_imputed.csv")
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])   # avoid duplicate city column

m = train.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert (m["_merge_restaurant"] != "left_only").all(), "unmatched restaurants"
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_customer"] != "left_only").all(), "unmatched customers"
assert len(m) == len(train), "merge changed the row count"
print(f"Merge OK: {len(m)} rows, no left_only rows in either indicator.")

m["over_60"] = (m["delivery_time_min"] > 60).astype(int)
tab_a = (m.groupby(["city", "weather"])
           .agg(mean_delivery_min=("delivery_time_min", "mean"),
                orders=("order_id", "count"),
                cancel_rate=("cancelled", "mean"))
           .reset_index())
tab_b = (m.groupby("city")["over_60"].mean() * 100).rename("pct_over_60_min")

# =====================================================================
# Task 6: NumPy recomputation, no Python loops over rows
# =====================================================================
y = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].to_numpy()
weather_arr = m["weather"].to_numpy()
cities, weathers = np.unique(city_arr), np.unique(weather_arr)       # sorted, as pandas sorts

Cm = (city_arr[:, None] == cities[None, :])                          # n x 5 Boolean mask
Wm = (weather_arr[:, None] == weathers[None, :])                     # n x 3 Boolean mask
counts = Cm.T.astype(float) @ Wm.astype(float)                       # 5 x 3 order counts
sums = Cm.T.astype(float) @ (Wm * y[:, None])                        # 5 x 3 delivery-time sums
mean_matrix_np = sums / counts                                       # 5 x 3 mean delivery time
pct_over_60_np = 100.0 * (Cm & (y > 60)[:, None]).sum(axis=0) / Cm.sum(axis=0)

pivot_pd = tab_a.pivot(index="city", columns="weather", values="mean_delivery_min")
diff_matrix = np.abs(mean_matrix_np - pivot_pd.loc[cities, weathers].to_numpy()).max()
diff_pct = np.abs(pct_over_60_np - tab_b.loc[cities].to_numpy()).max()
assert diff_matrix < 1e-6 and diff_pct < 1e-6
print(f"NumPy vs pandas max abs difference: matrix={diff_matrix:.2e}, per-city pct={diff_pct:.2e}")

section("6. Merged training table (task 5)",
        "`data/train_imputed.csv` left-joined to `restaurants.csv` (indicator `_merge_restaurant`) "
        "and `customers.csv` (indicator `_merge_customer`; `customers.city` dropped before the merge "
        f"so there is no duplicate city column). Rows: {len(m):,}. No row is `left_only` in either indicator (asserted).\n\n"
        "**(a) Mean delivery time, order count and cancellation rate by city and weather**\n\n"
        + md(tab_a, index=False, floatfmt="{:.3f}") +
        "\n\n**(b) Percentage of orders with delivery_time_min above 60, by city**\n\n"
        + md(tab_b.to_frame(), floatfmt="{:.3f}"))

section("7. NumPy cross-check (task 6)",
        "Computed from the same imputed training frame with Boolean masks and matrix operations "
        "(no Python loop over rows). The 5 x 3 matrix has cities as rows and weather as columns.\n\n"
        + md(pd.DataFrame(mean_matrix_np, index=cities, columns=weathers), floatfmt="{:.3f}") +
        f"\n\nMaximum absolute difference from the pandas tables: matrix = {diff_matrix:.2e}, "
        f"per-city percentage = {diff_pct:.2e} (both below 1e-6, asserted).")

# =====================================================================
# Task 7a: skewness and correlations (training set only)
# =====================================================================
sk = pd.DataFrame({
    "column": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(m["delivery_time_min"]), stats.skew(m["order_value_inr"])],
    "skew_after_log": [stats.skew(np.log(m["delivery_time_min"])), stats.skew(np.log(m["order_value_inr"]))],
})
print(sk.round(3).to_string(index=False))

exclude = {"order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued",
           "delivery_time_min", "over_60"}
num_cols = [c for c in m.select_dtypes("number").columns if c not in exclude]
corr = m[num_cols].corrwith(m["delivery_time_min"]).sort_values(key=np.abs, ascending=False)
top3 = corr.head(3).rename("pearson_r").to_frame()
print("Top-3 correlated with delivery_time_min:\n", top3.round(4))

section("8. Exploratory analysis, training set only (task 7)",
        "**Skewness before and after a natural-log transform**\n\n" + md(sk, index=False, floatfmt="{:.3f}") +
        "\n\n**Three features most correlated with delivery_time_min** (Pearson r on the merged training table; "
        "identifiers, `cancelled` and `refund_issued` are excluded because they are not order-time features)\n\n"
        + md(top3, floatfmt="{:.4f}") +
        "\n\n**Full correlation list (for reference)**\n\n" + md(corr.rename("pearson_r").to_frame(), floatfmt="{:.4f}"))

# =====================================================================
# Task 7b: data-quality table (defects counted on the raw, de-duplicated file)
# =====================================================================
raw = C.load_raw()
dedup = raw.drop_duplicates(keep="first")
clean_all, _ = C.clean_orders(raw)
n_items0 = int((dedup["items"] == 0).sum())
n_negd = int((dedup["distance_km"] < 0).sum())
n_miss_num = int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_na_text = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
n_datefmt = int(dedup["order_ts"].astype(str).str.contains("/", regex=False).sum())
n_city_bad = int((~dedup["city"].isin(C.VALID_CITIES)).sum())
n_val_text = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
n_time_bad = int((~clean_all["order_ts"].between(lo, hi)).sum())
n_future = int((clean_all["order_ts"] > pd.Timestamp("2026-12-02")).sum())

dq = pd.DataFrame([
    ["accuracy", "impossible values: items = 0 (%d rows) and distance_km < 0 (%d rows)" % (n_items0, n_negd),
     n_items0 + n_negd, "step 4 (remove impossible values)"],
    ["completeness", "missing cells in distance_km/prep_time_min/rider_load (%d) plus the text NA in weather (%d)" % (n_miss_num, n_na_text),
     n_miss_num + n_na_text, "step 2 (NA text -> missing); imputed from training medians/mode after the split"],
    ["consistency", "dates in two formats (%d day-first rows), city spelling/case/spaces (%d rows), order value stored as text (%d rows)" % (n_datefmt, n_city_bad, n_val_text),
     n_datefmt + n_city_bad + n_val_text, "steps 2 and 3 (strings, types)"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future: none found", n_time_bad + n_future,
     "none needed (checked by assertion in step 3 output)"],
], columns=["dimension", "defect found", "affected rows (cells for completeness)", "fixed by"])
print(dq[["dimension", "affected rows (cells for completeness)"]].to_string(index=False))

section("9. Data-quality table (task 7)",
        "Defects are counted on the raw file after removing the 400 exact duplicates (the duplicates are an additional uniqueness defect fixed by step 1). "
        "These are counts of defects in the source data that the cleaning steps remove, not statistics used by any model. "
        "Completeness counts missing cells; the other rows count affected rows (a row can have more than one defect).\n\n"
        + md(dq, index=False))

# =====================================================================
# Task 8: hypothesis tests on the imputed training set
# =====================================================================
def decision(p, reject_text, keep_text):
    return (f"p = {p:.4g} < {ALPHA}: reject H0. {reject_text}" if p < ALPHA
            else f"p = {p:.4g} >= {ALPHA}: fail to reject H0. {keep_text}")

# ---- Test 1: clear vs rain ----
clear = m.loc[m.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = m.loc[m.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
normal = (sw_c.pvalue >= ALPHA) and (sw_r.pvalue >= ALPHA)
if normal:
    t1_name = "independent two-sample t-test (Welch)"
    t1 = stats.ttest_ind(clear, rain, equal_var=False)
else:
    t1_name = "Mann-Whitney U test"
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
print(f"T1 Shapiro clear p={sw_c.pvalue:.3g}, rain p={sw_r.pvalue:.3g}; {t1_name}: stat={t1.statistic:.2f}, p={t1.pvalue:.3g}")

t1_text = f"""### Test 1: delivery time, clear vs rain weather

- Sample: 500 random orders per group (`random_state=42`); clear mean = {clear.mean():.2f} min, rain mean = {rain.mean():.2f} min.
- Normality (Shapiro-Wilk, H0: the sample is normally distributed): clear W = {sw_c.statistic:.4f}, p = {sw_c.pvalue:.3g}; rain W = {sw_r.statistic:.4f}, p = {sw_r.pvalue:.3g}.
- Choice of test: {"both samples look normal, so a t-test is used" if normal else "at least one sample rejects normality, so the rank-based Mann-Whitney U test is used instead of the t-test"}.
- **H0:** delivery time has the same {"mean" if normal else "distribution (no location shift)"} in clear and rain weather. **H1:** it differs.
- Test: {t1_name}; statistic = {t1.statistic:.4f}; p-value = {t1.pvalue:.3g}; significance level = {ALPHA}.
- **Decision:** {decision(t1.pvalue, "Rain changes delivery time, so the ETA must account for weather.", "No evidence that rain changes delivery time in this sample.")}
- **Type I error** here would mean concluding that rain changes delivery time when it does not; **Type II error** would mean missing a real rain effect and showing customers unrealistic estimates on rainy days."""

# ---- Test 2: cities ----
groups = [g["delivery_time_min"].to_numpy() for _, g in m.groupby("city")]
if normal:
    t2_name, t2 = "one-way ANOVA", stats.f_oneway(*groups)
    t2_stat_name = "F"
else:
    t2_name, t2 = "Kruskal-Wallis H test", stats.kruskal(*groups)
    t2_stat_name = "H"
city_means = m.groupby("city")["delivery_time_min"].agg(["mean", "count"])
print(f"T2 {t2_name}: {t2_stat_name}={t2.statistic:.3f}, p={t2.pvalue:.3g}")
t2_text = f"""### Test 2: delivery time across the five cities

**City means**

{md(city_means, floatfmt="{:.3f}")}

- Choice of test: {"normality in test 1 holds, so ANOVA is used" if normal else "test 1 argued against normality, so the Kruskal-Wallis test is used instead of ANOVA"}.
- **H0:** delivery time has the same {"mean" if normal else "distribution"} in all five cities. **H1:** at least one city differs.
- Test: {t2_name}; {t2_stat_name} = {t2.statistic:.4f}; p-value = {t2.pvalue:.3g}; significance level = {ALPHA}.
- **Decision:** {decision(t2.pvalue, "Cities differ, so city-specific effects belong in the model and in operations planning.", "City alone does not explain delivery-time differences here, so a single city-independent ETA baseline is reasonable. Every city has same set of problems like heavy traffic with long waits at signals. Crowded streets and busy roads round the clock and high number of orders, so there is not much difference in which city the average delivery time stays the same.")}"""

# ---- Test 3: chi-square ----
obs = pd.crosstab(m["payment_mode"], m["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
print(f"T3 chi2={chi2:.3f}, dof={dof}, p={p3:.3g}")
t3_text = f"""### Test 3: payment mode vs cancellation (chi-square test of independence)

**Observed frequencies**

{md(obs)}

**Expected frequencies under independence**

{md(exp_df, floatfmt="{:.2f}")}

- **H0:** payment_mode and cancelled are independent. **H1:** they are associated.
- Test: chi-square; statistic = {chi2:.4f}; degrees of freedom = {dof}; p-value = {p3:.3g}; significance level = {ALPHA}.
- **Decision:** {decision(p3, "Cancellation rates differ by payment mode, so payment mode is worth keeping as a risk feature.", "No evidence that cancellation depends on payment mode in this sample.")}
- A significant association does not prove that payment mode causes cancellation: other factors (for example order value or distance) can differ across payment modes and drive both."""

# ---- Test 4: confidence interval ----
x = m["delivery_time_min"].to_numpy()
n, xbar, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
print(f"T4 mean={xbar:.3f}, 95% CI=({xbar-half:.3f}, {xbar+half:.3f})")
t4_text = f"""### Test 4: 95 percent confidence interval for mean delivery time

- n = {n:,}; x-bar = {xbar:.3f} min; s = {s:.3f} min; interval = x-bar +/- 1.96 * s / sqrt(n) = {xbar:.3f} +/- {half:.3f}, i.e. **({xbar-half:.3f}, {xbar+half:.3f}) minutes**.
- Correct interpretation: if we repeated the sampling and built an interval this way many times, about 95 percent of those intervals would contain the true mean; it does not say there is a 95 percent chance that this particular interval contains it."""

section("10. Hypothesis tests, imputed training set (task 8)",
        "All tests use significance level 0.05 and `data/train_imputed.csv` only.\n\n"
        + "\n\n".join([t1_text, t2_text, t3_text, t4_text]))

# =====================================================================
# Append to the report (idempotent: cut anything from section 6 onward first)
# =====================================================================
with open(REPORT, encoding="utf-8") as f:
    existing = f.read()
cut = existing.find("\n## 6. ")
head = existing if cut == -1 else existing[:cut]
with open(REPORT, "w", encoding="utf-8") as f:
    f.write(head.rstrip() + "\n" + "".join(out))
print(f"Appended sections 6-10 to {REPORT}")