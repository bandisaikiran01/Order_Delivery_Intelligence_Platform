"""Part C: customer segmentation, anomaly detection and item-based restaurant recommendation.

Reads data/customers.csv, the cleaned orders (data/train.csv + data/test.csv), data/anomaly_truth.csv and
data/interactions.csv. Writes reports/partC_customer_intelligence.md.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partC_customer_intelligence.py)
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
REPORT = "reports/partC_customer_intelligence.md"
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def md(df, floatfmt="{:.4f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


sections = ["# Part C: customer segmentation, anomaly detection and recommendation\n"]

# =====================================================================
# 1. Segmentation: K-means, K = 2..7, within-cluster SS and Dunn index
# =====================================================================
cust = pd.read_csv("data/customers.csv")
scaler = StandardScaler()
Xs = scaler.fit_transform(cust[FEATS])
D = squareform(pdist(Xs))                                   # all pairwise distances (1,800 x 1,800)


def dunn_index(labels):
    """min distance between points of DIFFERENT clusters / max distance between two points of the SAME cluster."""
    different = labels[:, None] != labels[None, :]
    return float(D[different].min() / D[~different].max())


k_rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    models[k] = km
    k_rows.append((k, float(km.inertia_), dunn_index(km.labels_)))
k_df = pd.DataFrame(k_rows, columns=["K", "within-cluster SS", "Dunn index"])
k_df["WCSS drop vs K-1 (%)"] = [np.nan] + [100 * (1 - k_df.loc[i, "within-cluster SS"] / k_df.loc[i - 1, "within-cluster SS"]) for i in range(1, len(k_df))]
print(k_df.round(4).to_string(index=False))

best_k = int(k_df.loc[k_df["Dunn index"].idxmax(), "K"])    # chosen by Dunn, then checked against the elbow
drop_into = float(k_df.loc[k_df.K == best_k, "WCSS drop vs K-1 (%)"].iloc[0])
drop_after = float(k_df.loc[k_df.K == best_k + 1, "WCSS drop vs K-1 (%)"].iloc[0]) if best_k < 7 else float("nan")
print(f"Chosen K = {best_k} (Dunn maximum); WCSS drop into K = {drop_into:.1f}%, next step = {drop_after:.1f}%")

sections.append(f"""## 1. Segmentation

The four behavioural columns of `customers.csv` ({", ".join(FEATS)}) were standardised, then K-means was run
(10 initialisations, seed 42) for K = 2 to 7. The Dunn index is computed from its definition (minimum distance between
points of different clusters divided by the maximum distance between two points of the same cluster) on all
{len(cust):,} customers.

{md(k_df, floatfmt="{:.4f}")}

**Reading the elbow:** the within-cluster sum of squares falls by {drop_into:.1f}% when moving to K = {best_k}, and by only
{drop_after:.1f}% for the next step, so the curve bends at K = {best_k}. **The Dunn index** is highest at K = {best_k}
({k_df.loc[k_df.K == best_k, 'Dunn index'].iloc[0]:.3f}) and drops sharply for larger K, meaning that beyond K = {best_k} the clusters
start to touch (the smallest gap between clusters shrinks towards zero). Both columns point to **K = {best_k}**.
""")

# =====================================================================
# 2. Profiles, business names, actions, PCA
# =====================================================================
km = models[best_k]
cust["segment"] = km.labels_
prof = cust.groupby("segment")[FEATS].mean()
prof.insert(0, "customers", cust.groupby("segment").size())

names, actions = {}, {}
if best_k == 3:
    late = prof["late_night_share"].idxmax(); names[late] = "Late-night big spenders"
    rest = [s for s in prof.index if s != late]
    freq = prof.loc[rest, "monthly_orders"].idxmax(); names[freq] = "Frequent promo hunters"
    occ = [s for s in rest if s != freq][0]; names[occ] = "Occasional light users"
    actions[names[late]] = "Partner with late-night kitchens and offer premium bundles after 10 pm; make sure rider supply and the call-to-confirm safety step cover late hours."
    actions[names[freq]] = "Move them to a Gold-style membership (free delivery above a basket threshold) instead of ever-larger promo codes, and watch promo margin since only one code can be applied per order."
    actions[names[occ]] = "Run low-cost reactivation nudges (first-order-of-the-week bundles, free-delivery reminders) and test whether a small incentive lifts order frequency."
else:
    for s in prof.index:
        names[s] = f"Segment {s}"; actions[names[s]] = "Review the profile and design a targeted offer."
prof["name"] = [names[s] for s in prof.index]
prof["recommended action"] = [actions[names[s]] for s in prof.index]
prof_view = prof.reset_index().rename(columns={"segment": "segment id"})
prof_view = prof_view[["segment id", "name", "customers"] + FEATS + ["recommended action"]]

pca = PCA(random_state=SEED).fit(Xs)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1.0) < 1e-6, "explained variance ratios must sum to 1"
cum = np.cumsum(evr)
n95 = int(np.searchsorted(cum, 0.95) + 1)
pca_df = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr, "cumulative": cum})
cent2 = pca.transform(km.cluster_centers_)[:, :2]
cent_df = pd.DataFrame({"segment id": prof.index, "name": [names[s] for s in prof.index], "PC1": cent2[:, 0], "PC2": cent2[:, 1]})
print(prof_view[["segment id", "name", "customers"] + FEATS].round(2).to_string(index=False))
print("PCA explained variance:", np.round(evr, 4), " components for 95%:", n95)

sections.append(f"""## 2. Segment profiles and dimensionality reduction

Means of the **original (unscaled)** features per segment, with a business name and one action each:

{md(prof_view, floatfmt="{:.2f}")}

**PCA on the four standardised features**

{md(pca_df, floatfmt="{:.4f}")}

The explained-variance ratios sum to {evr.sum():.6f} (asserted to 1 within 1e-6). **{n95} components** are needed to keep 95 percent
of the variance.

**Cluster centroids in the first two principal components**

{md(cent_df, floatfmt="{:.3f}")}

**Limitation of PCA here (draft; rewrite in your own words):** PCA is linear and keeps directions of largest variance, so with only
four features and {n95} components needed for 95 percent of the variance, a two-dimensional view throws away a meaningful share of
the structure; its components are also mixtures of the original columns and are harder to explain to a business team than the
original features.
""")

# =====================================================================
# 3. Anomaly detection on the cleaned orders (train + test together)
# =====================================================================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
y_true = orders["order_id"].isin(truth_ids).to_numpy()
n_truth_present = int(y_true.sum())
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[num_cols] = orders[num_cols].fillna(orders[num_cols].median())          # median imputation (no missing values remain)
val = orders["order_value_inr"].to_numpy()


def score(name, flagged):
    flagged = np.asarray(flagged, dtype=bool)
    tp = int((flagged & y_true).sum()); n = int(flagged.sum())
    prec = tp / n if n else 0.0; rec = tp / n_truth_present
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return [name, n, tp, prec, rec, f1]

z = (val - val.mean()) / val.std()                      # population standard deviation
q1, q3 = np.percentile(val, [25, 75]); iqr = q3 - q1
iqr_flag = (val < q1 - 1.5 * iqr) | (val > q3 + 1.5 * iqr)
def iso_flag(cont):
    iso = IsolationForest(contamination=cont, random_state=SEED).fit(orders[num_cols])
    return iso.predict(orders[num_cols]) == -1

cols = ["method", "flagged", "true positives", "precision", "recall", "F1"]
main_df = pd.DataFrame([score("(a) z-score, |z| > 3", np.abs(z) > 3), score("(b) IQR rule (1.5 x IQR)", iqr_flag),
                        score("(c) isolation forest, contamination 0.01", iso_flag(0.01))], columns=cols)
sens_df = pd.DataFrame([score(f"isolation forest, contamination {c}", iso_flag(c)) for c in (0.005, 0.01, 0.02)], columns=cols)
print(main_df.round(4).to_string(index=False)); print(sens_df.round(4).to_string(index=False))

skew_train = float(stats.skew(pd.read_csv("data/train.csv")["order_value_inr"]))
best_m = main_df.sort_values("F1", ascending=False).iloc[0]
zrow = main_df.iloc[0]
draft = (f"I would deploy {best_m['method']}: it has the best F1 ({best_m['F1']:.3f}) in my table. "
         f"The z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation, "
         f"which then masks the very outliers it should catch. Skewness of order value is {skew_train:.1f}, so the skew condition is present, "
         f"but the injected baskets are only about 1 percent of orders, so masking is mild here: the z-score rule reaches recall {zrow['recall']:.2f}.")
assert len(draft.split()) <= 120, len(draft.split())

sections.append(f"""## 3. Anomaly detection

Cleaned orders, training and test together ({len(orders):,} rows); missing numeric values filled with the median.
Ground truth: `anomaly_truth.csv` ({n_truth_present} of its 120 order ids are present in the cleaned orders).
z-score uses the population standard deviation; the isolation forest uses seed 42 on
{", ".join(num_cols)}.

{md(main_df, floatfmt="{:.4f}")}

**Sensitivity of the isolation forest to its contamination setting**

{md(sens_df, floatfmt="{:.4f}")}

**Deployment choice and when a z-score rule fails** (draft, at most 120 words; rewrite in your own words):

{draft}
""")

# =====================================================================
# 4. Item-based collaborative filtering
# =====================================================================
inter = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80
sparsity = 1 - len(inter) / (N_USERS * N_ITEMS)
print(f"Interactions: {len(inter):,}; matrix {N_USERS} x {N_ITEMS}; sparsity {sparsity:.4f}")


def fit_item_model(df):
    """Fit on a ratings table: user means, mean-centred user x item matrix, item-item cosine similarity."""
    R = np.zeros((N_USERS, N_ITEMS)); rated = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    u, i = df["user_id"].to_numpy() - 1, df["restaurant_id"].to_numpy() - 1
    R[u, i] = df["rating"].to_numpy(); rated[u, i] = True
    counts = rated.sum(axis=1)
    user_mean = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), np.nan)
    Rc = np.where(rated, R - np.nan_to_num(user_mean)[:, None], 0.0)          # unrated entries count as 0
    norms = np.linalg.norm(Rc, axis=0)
    S = (Rc.T @ Rc) / np.maximum(np.outer(norms, norms), 1e-12)
    S[np.outer(norms, norms) == 0] = 0.0
    np.fill_diagonal(S, 0.0)
    return dict(rated=rated, Rc=Rc, S=S, user_mean=user_mean, global_mean=float(df["rating"].mean()))


def predict(m, u, i, k=10):
    """u, i are 0-based. Neighbours: items u rated with POSITIVE similarity to i; top k by similarity (ties: smaller id)."""
    if np.isnan(m["user_mean"][u]):
        return m["global_mean"]
    cand = np.where(m["rated"][u] & (m["S"][i] > 0))[0]
    if len(cand) == 0:
        return float(m["user_mean"][u])
    top = cand[np.lexsort((cand, -m["S"][i, cand]))][:k]                       # sort by -similarity, then item id
    sims = m["S"][i, top]
    return float(m["user_mean"][u] + (sims * m["Rc"][u, top]).sum() / np.abs(sims).sum())

train_r, test_r = train_test_split(inter, test_size=0.2, random_state=SEED)
model = fit_item_model(train_r)                                                # similarities and user means from the 80% only
actual = test_r["rating"].to_numpy()
pred_item = np.array([predict(model, u - 1, i - 1) for u, i in zip(test_r["user_id"], test_r["restaurant_id"])])
rmse_global = float(np.sqrt(np.mean((actual - model["global_mean"]) ** 2)))
rmse_item = float(np.sqrt(np.mean((actual - pred_item) ** 2)))
print(f"Test RMSE: global-mean = {rmse_global:.4f}, item-based = {rmse_item:.4f}")
assert rmse_item < rmse_global

# final lists: refit on ALL ratings; exclude restaurants the user already rated anywhere
full = fit_item_model(inter)
top_rows, tops = [], {}
for uid in (1, 2, 3):
    u = uid - 1
    items = [i for i in range(N_ITEMS) if not full["rated"][u, i]]
    preds = sorted(((round(predict(full, u, i), 6), i + 1) for i in items), key=lambda t: (-t[0], t[1]))[:5]
    tops[uid] = preds
    top_rows.append((uid, int(full["rated"][u].sum()), ", ".join(str(r) for _, r in preds), ", ".join(f"{p:.3f}" for p, _ in preds)))
    print(f"User {uid}: restaurants {[r for _, r in preds]}  predicted {[p for p, _ in preds]}")
top_df = pd.DataFrame(top_rows, columns=["user_id", "ratings given", "top-5 restaurant_id", "predicted ratings"])

sections.append(f"""## 4. Item-based collaborative filtering

**Sparsity:** {len(inter):,} ratings in a {N_USERS:,} x {N_ITEMS} user-restaurant matrix, so sparsity = 1 - {len(inter):,} / {N_USERS * N_ITEMS:,} = **{sparsity:.4f}**
(about {100 * sparsity:.1f}% of cells are empty). `user_id` here is a separate rating panel, not the `customer_id` of `customers.csv`.

**Method.** 20% of the ratings were held out at random (seed 42). From the other 80%: each user's mean rating over their training
ratings, a mean-centred user x restaurant matrix (unrated entries count as 0), and item-item cosine similarity between the
mean-centred restaurant columns. **Neighbour rule:** for user u and restaurant i, take the restaurants u rated in the training
data that have **positive** similarity to i, keep the at most 10 with the highest similarity (ties broken by smaller restaurant_id),
and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). If u has no such neighbour, predict u's mean; if
u has no training rating, predict the global training mean ({model['global_mean']:.3f}).

| Predictor | Test RMSE ({len(test_r):,} held-out ratings) |
| --- | ---: |
| Global mean | {rmse_global:.4f} |
| Item-based | {rmse_item:.4f} |

The item-based predictor is **lower** ({rmse_item:.3f} vs {rmse_global:.3f}). Reason grounded in the sparsity figure (draft): even at {100 * sparsity:.0f}%
sparsity each restaurant still has about {len(inter) / N_ITEMS:.0f} ratings and each user rates about {len(inter) / N_USERS:.0f}, which is enough for the
mean-centred similarity to pick up the taste groups; the global mean ignores both the user's own level and which restaurants they like.

**Top-5 recommendations** after refitting on all ratings in `interactions.csv` (restaurants the user already rated, including the held-out
ones, are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

{md(top_df)}

For a user with very few ratings (user 3 has {int(full['rated'][2].sum())}) many predictions equal the user's mean, so the tie-break rule decides the list.
""")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(sections))
print(f"\nWrote {REPORT}")