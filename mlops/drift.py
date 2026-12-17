"""Drift detection (Part E, task 5): two-sample Kolmogorov-Smirnov test and Population Stability Index against the training data.

    PYTHONPATH=. python mlops/drift.py

Reference: data/train.csv. Compared with (a) data/test.csv and (b) a SHIFTED copy of the test set (distance_km + 4, and rows relabelled to heavy_rain,
chosen at random with seed 42, until heavy_rain is exactly 25 percent of the rows). Writes the Part E report section "drift".

PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share); 10 bins whose edges are the reference quantiles; duplicate
edges are dropped (so a feature with few distinct values uses fewer bins); a share of 0 is replaced by 1e-4 so the logarithm exists. Values outside the
reference range fall in the first or last bin. Missing values are ignored for numeric features; for weather a missing value is its own category.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import src.features as F
from src.report_util import upsert_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
TITLE = "# Part E: Serving, MLOps, monitoring and responsible AI\n"
NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4
SEED = 42


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def _psi_from_shares(expected, actual):
    e = np.where(np.asarray(expected) == 0, EPS, expected)
    a = np.where(np.asarray(actual) == 0, EPS, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, new, n_bins=10):
    """Returns (psi, bins actually used). Edges = reference quantiles with duplicates dropped."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    ref, new = ref[~np.isnan(ref)], new[~np.isnan(new)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    k = len(edges) - 1                                   # number of bins after dropping duplicate edges
    if k <= 1:
        return 0.0, 1                                    # a single bin: PSI is 0 by definition
    inner = edges[1:-1]
    exp = np.bincount(np.digitize(ref, inner), minlength=k) / len(ref)
    act = np.bincount(np.digitize(new, inner), minlength=k) / len(new)
    return _psi_from_shares(exp, act), k


def weather_shares(series):
    s = series.fillna("missing")
    return np.array([(s == c).mean() for c in WEATHER_CATEGORIES])


def make_shifted(test):
    """distance_km + 4; rows of every other weather value (missing included) relabelled heavy_rain until heavy_rain is exactly 25 percent."""
    sh = test.copy()
    sh["distance_km"] = sh["distance_km"] + 4
    target = int(round(0.25 * len(sh)))
    have = int((sh["weather"] == "heavy_rain").sum())
    candidates = np.flatnonzero((sh["weather"] != "heavy_rain").to_numpy())
    pick = np.random.default_rng(SEED).choice(candidates, target - have, replace=False)
    sh.iloc[pick, sh.columns.get_loc("weather")] = "heavy_rain"
    assert int((sh["weather"] == "heavy_rain").sum()) == target
    return sh, have, target, len(pick)


def drift_table(ref, new):
    rows = []
    for c in NUMERIC_INPUTS:
        ks = ks_2samp(ref[c].dropna(), new[c].dropna())
        psi, bins = psi_numeric(ref[c], new[c])
        rows.append(dict(feature=c, role="model feature" if c in F.NUMERIC_FEATURES else "not a model feature", bins_used=bins,
                         ks_statistic=ks.statistic, ks_p_value=ks.pvalue, psi=psi, flag=flag(psi)))
    exp, act = weather_shares(ref["weather"]), weather_shares(new["weather"])
    wpsi = _psi_from_shares(exp, act)
    rows.append(dict(feature="weather (4 categories)", role="model feature", bins_used=4, ks_statistic=np.nan, ks_p_value=np.nan, psi=wpsi, flag=flag(wpsi)))
    return pd.DataFrame(rows), exp, act


def md(df):
    cols = ["feature", "role", "bins used", "KS statistic", "KS p-value", "PSI", "flag"]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        ks = "n/a" if pd.isna(r.ks_statistic) else f"{r.ks_statistic:.4f}"
        p = "n/a" if pd.isna(r.ks_p_value) else (f"{r.ks_p_value:.3g}")
        out.append(f"| {r.feature} | {r.role} | {r.bins_used} | {ks} | {p} | {r.psi:.4f} | {r.flag} |")
    return "\n".join(out)


def main():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    shifted, have, target, n_relabel = make_shifted(test)
    print(f"reference train rows {len(train)}; test rows {len(test)}; heavy_rain in test {have} -> {target} after shifting ({n_relabel} rows relabelled)")
    print(f"missing weather: train {int(train.weather.isna().sum())} of {len(train)}, test {int(test.weather.isna().sum())} of {len(test)}")
    tab_a, exp, act_a = drift_table(train, test)
    tab_b, _, act_b = drift_table(train, shifted)
    print("\n(a) train vs test\n", tab_a.to_string(index=False), "\n\n(b) train vs shifted test\n", tab_b.to_string(index=False))

    # acceptance checks from the brief
    assert tab_a["psi"].max() <= 0.2, "unshifted comparison should show no PSI above 0.2"
    assert float(tab_b.loc[tab_b.feature == "distance_km", "psi"].iloc[0]) > 0.2, "shifted distance_km must show significant drift"
    assert int(tab_a.loc[tab_a.feature == "promo_used", "bins_used"].iloc[0]) == 1 and float(tab_a.loc[tab_a.feature == "promo_used", "psi"].iloc[0]) == 0.0

    wdf = pd.DataFrame({"category": WEATHER_CATEGORIES, "reference share (train)": exp, "test share": act_a, "shifted test share": act_b})
    wmd = "| category | reference share (train) | test share | shifted test share |\n| --- | --- | --- | --- |\n" + "\n".join(
        f"| {r.category} | {r['reference share (train)']:.4f} | {r['test share']:.4f} | {r['shifted test share']:.4f} |" for _, r in wdf.iterrows())

    upsert_section(REPORT, "drift", f"""## 5. Drift detection

`mlops/drift.py` compares each numeric input with the reference (`data/train.csv`, {len(train)} rows) using the two-sample Kolmogorov-Smirnov test and the Population Stability Index
(10 bins whose edges are the reference quantiles; duplicate edges are dropped, so the bins actually used are reported; a share of 0 is replaced by 1e-4; values outside the
reference range fall in the first or last bin). Missing values are ignored for the numeric features. `prep_time_min` is monitored as a data input but is **not a model feature**
(the leakage register excludes it because the realised kitchen time is not known when the estimate is shown). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

**Shifted copy of the test set:** `distance_km` + 4, and {n_relabel} rows of other weather values (missing included) relabelled `heavy_rain` (random choice, seed {SEED}) so that heavy_rain has
{target} of {len(test)} rows (25 percent; it was {have}).

### (a) Reference train vs test

{md(tab_a)}

### (b) Reference train vs shifted test

{md(tab_b)}

### Weather (clear, rain, heavy_rain, missing; a missing value is its own category)

{wmd}

**Reading the tables.** KS p-values depend on the sample size (with large samples even a trivial difference can give a small p-value), so the flag is taken from the PSI, which measures the size of the shift; the KS statistic is the largest gap between the two cumulative distributions.
In (a) no feature has a PSI above 0.2, as expected for a random split of the same data; in (b) the shifted `distance_km` and the weather mix are flagged. `promo_used` has two values, so its
quantile edges collapse to a single bin and its PSI is 0 by definition (a limit of PSI on binary features; the KS statistic and the share of 1s are the better signal there).

**Retraining rule** (draft; rewrite in your own words): retrain and re-run the release gates when any model feature has a PSI above 0.2 for two consecutive weekly checks, or when the monitored
cancel-risk flag share moves outside the range seen in validation. A PSI between 0.1 and 0.2 triggers investigation only, and a drift in `prep_time_min`, which the model does not use, is reported but does not by itself trigger retraining.
""", title=TITLE)
    print("\nWrote the drift section of", REPORT)


if __name__ == "__main__":
    main()