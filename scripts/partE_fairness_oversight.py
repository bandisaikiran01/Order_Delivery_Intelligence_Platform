"""Part E task 6 (i) fairness and (iv) human oversight. Writes two sections of reports/partE_serving_and_responsible_ai.md.

    PYTHONPATH=. python scripts/partE_fairness_oversight.py

Fairness: per city at the saved cancel-risk threshold on the test set. Oversight: three risk bands whose edges come from the Stage 2 cost sweep, recomputed here from
out-of-fold predictions of the saved pipeline (same stratified 5 folds, seed 42), with volumes per 1,000 orders and the cost implication.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import src.features as F
from mlops.pipeline_gates import load_models
from src.report_util import upsert_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
TITLE = "# Part E: Serving, MLOps, monitoring and responsible AI\n"
TARGET = "cancelled"
COST_FN, COST_FP = 120.0, 15.0                    # from Part B Stage 2: a missed cancellation costs INR 120, a needless intervention INR 15
# ---- ASSUMPTIONS for the middle band only (NOT from the brief; change them and re-run):
MESSAGE_COST = 2.0                                # INR per proactive confirmation message sent
MESSAGE_SAVE_RATE = 0.30                          # share of would-be cancellations that a confirmation message prevents
CITY_ORDER = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]


def md(df, fmt="{:.3f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join((fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta_pipe, can_pipe, thr = load_models()
y_te = test[TARGET].to_numpy()
p_te = can_pipe.predict_proba(test)[:, 1]
pred = (p_te >= thr).astype(int)
print(f"saved threshold {thr}; test orders {len(test)}; positives {int(y_te.sum())}; flagged {int(pred.sum())}")

# =============================================================== (i) fairness by city
rows = []
for city in CITY_ORDER:
    m = (test["city"] == city).to_numpy()
    y, f = y_te[m], pred[m]
    tp, fp = int(((y == 1) & (f == 1)).sum()), int(((y == 0) & (f == 1)).sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    lo, hi = wilson(tp, pos)
    rows.append(dict(city=city, orders=int(m.sum()), positives=pos, flagged=int(f.sum()), selection_rate=f.mean(), TPR=tp / pos if pos else np.nan,
                     TPR_95_CI=f"{lo:.2f} to {hi:.2f}", FPR=fp / neg if neg else np.nan, precision=tp / f.sum() if f.sum() else np.nan))
fair = pd.DataFrame(rows)
assert len(fair) == 5 and fair["orders"].sum() == len(test)
dpd = float(fair.selection_rate.max() - fair.selection_rate.min())
eod = float(fair.TPR.max() - fair.TPR.min())
ratio = float(fair.selection_rate.min() / fair.selection_rate.max())
flagged_ratio = ratio < 0.80
hi_city, lo_city = fair.loc[fair.selection_rate.idxmax(), "city"], fair.loc[fair.selection_rate.idxmin(), "city"]
print(fair.round(3).to_string(index=False))
print(f"demographic parity difference {dpd:.4f}; equal-opportunity difference {eod:.4f}; selection ratio {ratio:.3f} ({'FLAGGED' if flagged_ratio else 'not flagged'}, limit 0.80)")
min_pos = int(fair.positives.min())
base_rates = test.groupby("city")[TARGET].mean().reindex(CITY_ORDER)

upsert_section(REPORT, "fairness", f"""## 6(i). Fairness by city

Cancel-risk flags at the saved threshold (**{thr:.2f}**) on the test set ({len(test)} orders, {int(y_te.sum())} real cancellations). City is not a model input that the business would want to
penalise, but it is a model feature and a proxy for where customers live, so the flags are compared across the five cities.

{md(fair.rename(columns={"selection_rate": "selection rate", "TPR_95_CI": "TPR 95% CI (Wilson)"}))}

| measure | value | reading |
| --- | --- | --- |
| Demographic parity difference (max - min selection rate) | {dpd:.4f} | gap between {hi_city} (highest) and {lo_city} (lowest) |
| Equal-opportunity difference (max - min TPR) | {eod:.4f} | gap in the share of real cancellations that are caught |
| Selection ratio (min / max selection rate) | {ratio:.3f} | {"**below 0.80: flagged**" if flagged_ratio else "at or above 0.80: not flagged"} |

**Interpretation** (draft; rewrite in your own words after reading the table): the true cancellation rate differs by city on the test set ({", ".join(f"{c} {base_rates[c]:.3f}" for c in CITY_ORDER)}),
so some difference in selection rate is expected from a model that works, and a gap in selection rate alone is not proof of unfair treatment. The numbers that matter more are the TPR and FPR: a city
with a lower TPR has real cancellations that the model misses more often, a city with a higher FPR has more customers contacted without need. Each city has only {min_pos} to {int(fair.positives.max())} real cancellations,
so one extra caught or missed cancellation moves a city's TPR by about {100 / max(min_pos, 1):.1f} points at most, and the Wilson intervals above overlap widely: the differences should be treated as
indications to monitor, not as established bias. Equal selection rates would also be the wrong target when base rates differ.

**Mitigation proposal** (draft): choose a separate threshold per city on the training out-of-fold predictions so that the TPR is about equal across cities (an equal-opportunity adjustment), keeping the
cost-based threshold as the overall anchor. Trade-off: a lower threshold in a city raises its TPR but also its FPR and therefore the number of needless interventions and the total cost, and with so few
positives per city the per-city thresholds would themselves be noisy and could overfit; the gain in parity has to be weighed against that cost and instability.
""", title=TITLE)

# =============================================================== (iv) human oversight bands from the cost sweep
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=F.SEED)
oof = cross_val_predict(clone(can_pipe), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
assert len(oof) == len(y_tr) and not np.isnan(oof).any()

def cost1000(y, flagged):
    y, flagged = np.asarray(y), np.asarray(flagged)
    return (COST_FN * int(((y == 1) & (~flagged)).sum()) + COST_FP * int(((y == 0) & flagged).sum())) / len(y) * 1000

grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = pd.DataFrame({"threshold": grid, "cost_per_1000": [cost1000(y_tr, oof >= t) for t in grid]})
oof_thr = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
saved = json.load(open("models/cancel_threshold.json"))
reproduced = abs(oof_thr - float(saved["threshold"])) < 1e-9 and abs(sweep.cost_per_1000.min() - float(saved["oof_cost_per_1000_orders_inr"])) < 1e-6
print(f"cost sweep recomputed from out-of-fold predictions: optimum {oof_thr:.2f} at INR {sweep.cost_per_1000.min():.1f} per 1,000; saved {saved['threshold']} at {saved['oof_cost_per_1000_orders_inr']:.1f}; reproduced: {reproduced}")

t_high = float(thr)                                           # human-call band starts at the cost-optimal threshold chosen in Stage 2
break_even_call = COST_FP / (COST_FP + COST_FN)               # a human call is worth it when the cancel rate of the contacted orders exceeds c_FP / (c_FP + c_FN)
break_even = MESSAGE_COST / (MESSAGE_SAVE_RATE * COST_FN)     # a message is worth it when rate x save rate x c_FN exceeds its cost (uses the ASSUMED message cost and save rate)
t_low = None
for t in grid[grid < t_high]:                                 # lowest edge whose band [t, t_high) still has a cancel rate above break-even
    m = (oof >= t) & (oof < t_high)
    if m.sum() >= 30 and y_tr[m].mean() >= break_even:
        t_low = float(t)
        break
if t_low is None:
    t_low = t_high
print(f"bands: no action below {t_low:.2f}; confirmation message from {t_low:.2f} to below {t_high:.2f}; human call from {t_high:.2f} (message break-even cancel rate {break_even:.3f})")

def band_of(p):
    return np.where(p >= t_high, 2, np.where(p >= t_low, 1, 0))

rows, cost_policy = [], 0.0
names = ["no action", "proactive confirmation message", "human support call"]
for b in range(3):
    mt, mo = band_of(p_te) == b, band_of(oof) == b
    n, canc = int(mt.sum()), int(y_te[mt].sum())
    nonc = n - canc
    if b == 0:
        c = COST_FN * canc
    elif b == 1:
        c = MESSAGE_COST * n + (1 - MESSAGE_SAVE_RATE) * COST_FN * canc
    else:
        c = COST_FP * nonc                                    # Stage 2 accounting: a call to a real cancellation saves the loss, a call to a non-canceller costs INR 15
    cost_policy += c
    rows.append(dict(band=["low", "middle", "high"][b], risk_score=[f"below {t_low:.2f}", f"{t_low:.2f} to below {t_high:.2f}", f"{t_high:.2f} and above"][b], action=names[b],
                     orders_per_1000_test=n / len(test) * 1000, orders_per_1000_train_oof=mo.mean() * 1000, cancel_rate_test=canc / n if n else np.nan,
                     cost_per_1000_INR=c / len(test) * 1000))
bands = pd.DataFrame(rows)
assert abs(bands.orders_per_1000_test.sum() - 1000) < 1e-6
cost_policy_1000 = cost_policy / len(test) * 1000
cost_none = COST_FN * int(y_te.sum()) / len(test) * 1000
cost_stage2 = cost1000(y_te, p_te >= thr)
mid_rate = float(bands.loc[bands.band == 'middle', 'cancel_rate_test'].iloc[0])
print(bands.round(3).to_string(index=False))
print(f"cost per 1,000 on test: no action {cost_none:.0f}; Stage 2 single threshold {cost_stage2:.0f}; three-band policy {cost_policy_1000:.0f}")

upsert_section(REPORT, "oversight", f"""## 6(iv). Human oversight policy

Bands for the cancel-risk score. The upper edge **{t_high:.2f}** is the cost-optimal threshold chosen in Part B Stage 2 (INR {COST_FN:.0f} per missed cancellation, INR {COST_FP:.0f} per needless intervention). It is
confirmed here by recomputing the cost sweep from the saved pipeline's out-of-fold predictions on the training set (same 5 stratified folds, seed {F.SEED}): optimum {oof_thr:.2f}; {"identical to the saved result" if reproduced else "**differs from the saved result, so the saved threshold is kept**"}.
At that threshold the marginal orders cancel at about the call break-even rate c_FP / (c_FP + c_FN) = {break_even_call:.3f}, which is why a human call is not worth making below it. A cheaper action has a lower
break-even rate: a confirmation message is worth sending when (cancel rate) x (share prevented) x INR {COST_FN:.0f} exceeds its cost, i.e. above {break_even:.3f} (this uses the assumed message cost and prevention rate below). The lower edge
**{t_low:.2f}** is the lowest score at which the training out-of-fold cancel rate of the band from that score up to {t_high:.2f} still exceeds {break_even:.3f} (at least 30 orders in the band).

{md(bands.rename(columns={"risk_score": "cancel-risk score", "orders_per_1000_test": "orders per 1,000 (test)", "orders_per_1000_train_oof": "orders per 1,000 (train OOF)", "cancel_rate_test": "cancel rate in band (test)", "cost_per_1000_INR": "cost per 1,000 orders (INR, test)"}), "{:.2f}")}

**Cost implication on the test set, per 1,000 orders:** no action at all INR {cost_none:.0f}; the Stage 2 policy (human call at or above {t_high:.2f} only, nothing below) INR {cost_stage2:.0f}; this three-band policy INR {cost_policy_1000:.0f}.
Costs for the high band and the low band follow the Stage 2 accounting. **Assumptions for the middle band, not taken from the brief:** a confirmation message costs INR {MESSAGE_COST:.0f} and prevents {MESSAGE_SAVE_RATE:.0%} of the
cancellations in that band; if messages work less well or cost more, the saving shrinks or disappears, and the first thing to measure after release is the real prevention rate (constants `MESSAGE_COST` and `MESSAGE_SAVE_RATE` at the top of `scripts/partE_fairness_oversight.py`).
**Does the middle band pay off?** {"Yes on the test set: the middle band's cancel rate (" + f"{mid_rate:.3f}" + f") is above its break-even {break_even:.3f}, so the policy is INR {cost_stage2 - cost_policy_1000:.0f} per 1,000 orders cheaper than the Stage 2 policy."
 if cost_policy_1000 < cost_stage2 else "Not on the test set: the middle band's cancel rate (" + f"{mid_rate:.3f}" + f") is below its break-even {break_even:.3f}, so under these assumptions the policy costs INR {cost_policy_1000 - cost_stage2:.0f} per 1,000 orders MORE than the Stage 2 policy. The band edges were chosen on training data only, so this is an honest out-of-sample result; with a cheaper message or a better prevention rate the band would pay, and the assumptions are the thing to measure after release."}
Humans stay in the loop for the high band (an agent decides how to contact the customer, and can override), and the bands and their volumes are reviewed whenever the drift check flags a model feature.
""", title=TITLE)
print("Wrote fairness and oversight sections to", REPORT)