"""Feature engineering and shared pipeline pieces for the Part B models.

build_features is the FIRST step of every saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
so the training-set restaurant counts travel inside the pickled pipeline and are never
recomputed from new data (training and serving use the same code path).
"""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = ROOT / "data" / "restaurants.csv"
TARGET = "delivery_time_min"

# Raw order columns that build_features reads (this is also the serving input contract).
# prep_time_min is deliberately NOT here: see the leakage register in the Stage 1 report.
FEATURE_INPUT_COLUMNS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
    "rider_load", "weather", "payment_mode", "promo_used",
]

NUMERIC_FEATURES = [
    "distance_km", "rider_load", "items", "order_value_inr", "promo_used",
    "avg_prep_min", "rating", "price_tier", "hour_sin", "hour_cos", "is_peak",
    "rest_freq", "dist_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "dist_band"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Binned feature: distance bands. Labels sort alphabetically in natural order.
DIST_EDGES = [0, 2, 5, 10, np.inf]
DIST_LABELS = ["d1_0to2km", "d2_2to5km", "d3_5to10km", "d4_over10km"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH).set_index("restaurant_id")


def build_features(df, freq_counts):
    """Raw order rows -> model feature table. Missing values are left as NaN here and
    imputed later inside the pipeline (fitted on training data only).

    freq_counts: {restaurant_id: number of training orders}; an unseen id gets 0.
    """
    df = df.reset_index(drop=True)
    out = pd.DataFrame(index=df.index)

    # (a) join restaurant attributes by id (row order preserved)
    rest = _restaurants().reindex(df["restaurant_id"].to_numpy())
    out["avg_prep_min"] = rest["avg_prep_min"].to_numpy()
    out["rating"] = rest["rating"].to_numpy()
    out["price_tier"] = rest["price_tier"].to_numpy()
    out["cuisine"] = rest["cuisine"].to_numpy()

    # plain order-time columns
    for c in ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
              "city", "weather", "payment_mode"]:
        out[c] = df[c].to_numpy()

    # (b) hour and peak flag (19 to 21 inclusive) and (c) cyclical encoding
    ts = pd.to_datetime(df["order_ts"])
    hour = ts.dt.hour.to_numpy()
    out["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # (d) frequency encoding from the training-set counts
    out["rest_freq"] = df["restaurant_id"].map(freq_counts).fillna(0).to_numpy()

    # (e) interaction (distance x any rain; NaN stays NaN so it is imputed later) and binned feature
    weather = df["weather"].astype(object)
    is_rain = weather.isin(["rain", "heavy_rain"]).astype(float).where(weather.notna(), np.nan)
    out["dist_x_rain"] = (df["distance_km"].astype(float) * is_rain).to_numpy()
    band = pd.cut(df["distance_km"].astype(float), DIST_EDGES, labels=DIST_LABELS, right=True)
    out["dist_band"] = band.astype(object).where(band.notna(), np.nan).to_numpy()

    return out[ALL_FEATURES]


def make_preprocessor(linear):
    """Imputation, scaling and one-hot encoding, all fitted on training data only.
    linear=True: drop='first' so the design matrix with an intercept has full column rank."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, linear):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def freq_counts_from(train):
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def eta_validation_split(train):
    """The ETA validation split, defined once and reused everywhere:
    80/20 random split of the training set, random_state=42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()