# Part E: Serving, MLOps, monitoring and responsible AI

<!-- BEGIN drift -->
## 5. Drift detection

`mlops/drift.py` compares each numeric input with the reference (`data/train.csv`, 9568 rows) using the two-sample Kolmogorov-Smirnov test and the Population Stability Index
(10 bins whose edges are the reference quantiles; duplicate edges are dropped, so the bins actually used are reported; a share of 0 is replaced by 1e-4; values outside the
reference range fall in the first or last bin). Missing values are ignored for the numeric features. `prep_time_min` is monitored as a data input but is **not a model feature**
(the leakage register excludes it because the realised kitchen time is not known when the estimate is shown). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

**Shifted copy of the test set:** `distance_km` + 4, and 414 rows of other weather values (missing included) relabelled `heavy_rain` (random choice, seed 42) so that heavy_rain has
598 of 2392 rows (25 percent; it was 184).

### (a) Reference train vs test

| feature | role | bins used | KS statistic | KS p-value | PSI | flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.847 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather (4 categories) | model feature | 4 | n/a | n/a | 0.0007 | no drift |

### (b) Reference train vs shifted test

| feature | role | bins used | KS statistic | KS p-value | PSI | flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 3.41e-321 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather (4 categories) | model feature | 4 | n/a | n/a | 0.2326 | significant drift |

### Weather (clear, rain, heavy_rain, missing; a missing value is its own category)

| category | reference share (train) | test share | shifted test share |
| --- | --- | --- | --- |
| clear | 0.6862 | 0.6982 | 0.5656 |
| rain | 0.2146 | 0.2057 | 0.1672 |
| heavy_rain | 0.0790 | 0.0769 | 0.2500 |
| missing | 0.0202 | 0.0192 | 0.0171 |

**Reading the tables.** KS p-values depend on the sample size (with large samples even a trivial difference can give a small p-value), so the flag is taken from the PSI, which measures the size of the shift; the KS statistic is the largest gap between the two cumulative distributions.
In (a) no feature has a PSI above 0.2, as expected for a random split of the same data; in (b) the shifted `distance_km` and the weather mix are flagged. `promo_used` has two values, so its
quantile edges collapse to a single bin and its PSI is 0 by definition (a limit of PSI on binary features; the KS statistic and the share of 1s are the better signal there).

**Retraining rule** (draft; rewrite in your own words): retrain and re-run the release gates when any model feature has a PSI above 0.2 for two consecutive weekly checks, or when the monitored
cancel-risk flag share moves outside the range seen in validation. A PSI between 0.1 and 0.2 triggers investigation only, and a drift in `prep_time_min`, which the model does not use, is reported but does not by itself trigger retraining.
<!-- END drift -->
