# Part C: customer segmentation, anomaly detection and recommendation

## 1. Segmentation

The four behavioural columns of `customers.csv` (monthly_orders, avg_order_value_inr, promo_share, late_night_share) were standardised, then K-means was run
(10 initialisations, seed 42) for K = 2 to 7. The Dunn index is computed from its definition (minimum distance between
points of different clusters divided by the maximum distance between two points of the same cluster) on all
1,800 customers.

| K | within-cluster SS | Dunn index | WCSS drop vs K-1 (%) |
| --- | --- | --- | --- |
| 2 | 3587.0425 | 0.1740 | nan |
| 3 | 900.6426 | 0.3342 | 74.8918 |
| 4 | 811.7905 | 0.0108 | 9.8654 |
| 5 | 741.7513 | 0.0138 | 8.6277 |
| 6 | 702.1487 | 0.0282 | 5.3391 |
| 7 | 667.2131 | 0.0282 | 4.9755 |

**Reading the elbow:** the within-cluster sum of squares falls by 74.9% when moving to K = 3, and by only
9.9% for the next step, so the curve bends at K = 3. **The Dunn index** is highest at K = 3
(0.334) and drops sharply for larger K, meaning that beyond K = 3 the clusters
start to touch (the smallest gap between clusters shrinks towards zero). Both columns point to **K = 3**.

## 2. Segment profiles and dimensionality reduction

Means of the **original (unscaled)** features per segment, with a business name and one action each:

| segment id | name | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night big spenders | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Partner with late-night kitchens and offer premium bundles after 10 pm; make sure rider supply and the call-to-confirm safety step cover late hours. |
| 1 | Occasional light users | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Run low-cost reactivation nudges (first-order-of-the-week bundles, free-delivery reminders) and test whether a small incentive lifts order frequency. |
| 2 | Frequent promo hunters | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Move them to a Gold-style membership (free delivery above a basket threshold) instead of ever-larger promo codes, and watch promo margin since only one code can be applied per order. |

**PCA on the four standardised features**

| component | explained variance ratio | cumulative |
| --- | --- | --- |
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The explained-variance ratios sum to 1.000000 (asserted to 1 within 1e-6). **3 components** are needed to keep 95 percent
of the variance.

**Cluster centroids in the first two principal components**

| segment id | name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Late-night big spenders | 1.434 | 2.230 |
| 1 | Occasional light users | -1.511 | 0.040 |
| 2 | Frequent promo hunters | 1.270 | -1.270 |

**Limitation of PCA here:** PCA reduced the four customer-segmentation features to three principal components while retaining about 97% of the total variance. This suggests that little information was lost, but variance preservation does not guarantee business interpretability. The principal components are combinations of multiple original variables, making them harder to explain to stakeholders than the original features such as order frequency or average basket value. In addition, PCA is a linear transformation and may not capture nonlinear relationships between customer behaviours. For this reason, PCA is useful for visualization and dimensionality reduction, but the final customer segments are easier to interpret when described using the original business variables.

## 3. Anomaly detection

Cleaned orders, training and test together (11,960 rows); missing numeric values filled with the median.
Ground truth: `anomaly_truth.csv` (120 of its 120 order ids are present in the cleaned orders).
z-score uses the population standard deviation; the isolation forest uses seed 42 on
items, order_value_inr, distance_km, prep_time_min, rider_load.

| method | flagged | true positives | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- |
| (a) z-score, abs(z) > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

**Sensitivity of the isolation forest to its contamination setting**

| method | flagged | true positives | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- |
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment choice and when a z-score rule fails**:

I would deploy the z-score rule (|z| > 3) because it achieved the best balance of precision and recall in this experiment, detecting all injected anomalies and achieving an F1 score of 1.00. However, this result should be interpreted cautiously. Order values are highly skewed (skewness = 10.6), which is normally a weakness of z-score methods because extreme observations can inflate the mean and standard deviation, making other outliers harder to detect. The rule performs well here because the injected fraudulent baskets are dramatically larger than typical orders and represent only about 1% of the data, so masking effects are limited. In a real deployment with less extreme anomalies or a higher proportion of unusual orders, Isolation Forest would likely provide a more robust solution.

## 4. Item-based collaborative filtering

**Sparsity:** 19,694 ratings in a 3,000 x 80 user-restaurant matrix, so sparsity = 1 - 19,694 / 240,000 = **0.9179**
(about 91.8% of cells are empty). `user_id` here is a separate rating panel, not the `customer_id` of `customers.csv`.

**Method.** 20% of the ratings were held out at random (seed 42). From the other 80%: each user's mean rating over their training
ratings, a mean-centred user x restaurant matrix (unrated entries count as 0), and item-item cosine similarity between the
mean-centred restaurant columns. **Neighbour rule:** for user u and restaurant i, take the restaurants u rated in the training
data that have **positive** similarity to i, keep the at most 10 with the highest similarity (ties broken by smaller restaurant_id),
and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). If u has no such neighbour, predict u's mean; if
u has no training rating, predict the global training mean (2.938).

| Predictor | Test RMSE (3,939 held-out ratings) |
| --- | ---: |
| Global mean | 1.1751 |
| Item-based | 1.0055 |

The item-based predictor is **lower** (1.005 vs 1.175). Reason grounded in the sparsity figure: The interaction matrix contains 3,000 users, 80 restaurants and is approximately 91.8% sparse, meaning that most user-restaurant combinations have no recorded rating. A global-mean predictor ignores all personalization and simply returns the same estimate to every user. In contrast, the item-based recommender uses similarities between restaurants to transfer information from items a user has already rated. Even in a sparse environment, popular restaurants still accumulate enough interactions to establish reliable neighbourhood relationships. This allows the model to make more personalized predictions and reduces RMSE from 1.1751 to 1.0055. The improvement shows that user preferences contain useful structure that cannot be captured by a single average rating. However, sparsity remains a challenge, especially for new restaurants with few ratings, where similarity estimates become less reliable and the recommender approaches baseline behaviour.

**Top-5 recommendations** after refitting on all ratings in `interactions.csv` (restaurants the user already rated, including the held-out
ones, are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user_id | ratings given | top-5 restaurant_id | predicted ratings |
| --- | --- | --- | --- |
| 1 | 7 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |

For a user with very few ratings (user 3 has 3) many predictions equal the user's mean, so the tie-break rule decides the list.
