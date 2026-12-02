"""Cleaning, splitting, outlier flagging and imputation for the orders table (Part A).

Every statistic (IQR fences, medians, mode) is learned from the TRAINING set only
and then applied to both sets. The test set never influences any of them.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW_PATH = "data/orders.csv"
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
CATEGORICAL_IMPUTE = ["weather"]


def load_raw(path=RAW_PATH):
    """keep_default_na=False keeps the text 'NA' as text until cleaning step 2;
    na_values=[''] still reads genuinely empty cells as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing(df):
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(df):
    """Apply cleaning steps 1-4 in order. Returns (clean_df, log) where log is a
    list of (step, rows, missing_cells) tuples."""
    log = [("raw file", len(df), _missing(df))]

    # Step 1: exact duplicates, keep first occurrence
    df = df.drop_duplicates(keep="first").copy()
    log.append(("1. remove exact duplicates", len(df), _missing(df)))

    # Step 2: standardise strings
    df["city"] = (
        df["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    )
    df["weather"] = df["weather"].astype("string").str.strip()
    df["weather"] = df["weather"].replace({"NA": pd.NA}).astype(object)
    df["weather"] = df["weather"].where(df["weather"].notna(), np.nan)
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip()
    log.append(("2. standardise strings (NA text -> missing)", len(df), _missing(df)))

    # Step 3: correct types. Each date format is parsed with its OWN explicit format.
    value_text = df["order_value_inr"].astype(str).str.replace(r"[^0-9.]", "", regex=True)
    df["order_value_inr"] = pd.to_numeric(value_text).astype(float)

    ts = df["order_ts"].astype(str).str.strip()
    day_first = ts.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed.loc[day_first] = pd.to_datetime(ts[day_first], format="%d/%m/%Y %H:%M")
    parsed.loc[~day_first] = pd.to_datetime(ts[~day_first], format="%Y-%m-%d %H:%M")
    df["order_ts"] = parsed
    log.append(("3. correct types (value, timestamp)", len(df), _missing(df)))

    # Step 4: impossible values. NaN distance is NOT negative, so those rows stay.
    impossible = (df["items"] < 1) | (df["distance_km"] < 0)
    df = df.loc[~impossible].copy()
    log.append(("4. remove impossible values", len(df), _missing(df)))

    return df.reset_index(drop=True), log


def check_cleaned(df):
    """Assertions that fail loudly if cleaning left anything wrong."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == VALID_CITIES, f"bad cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lo, hi).all(), "timestamp outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert df["order_id"].is_unique, "order_id not unique"
    return True


def split_orders(df):
    """80/20 split stratified on cancelled, seed 42. Done BEFORE any statistics."""
    train, test = train_test_split(
        df, test_size=0.2, stratify=df["cancelled"], random_state=SEED
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences computed on TRAIN only. Rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    fences = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(lo), "upper": float(hi)}
    return train, test, fences


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) from TRAIN only, applied to both."""
    train, test = train.copy(), test.copy()
    fill = {c: float(train[c].median()) for c in NUMERIC_IMPUTE}
    fill.update({c: train[c].mode().iloc[0] for c in CATEGORICAL_IMPUTE})
    for d in (train, test):
        for c, v in fill.items():
            d[c] = d[c].fillna(v)
    assert train.isna().sum().sum() == 0, "train still has missing values"
    assert test.isna().sum().sum() == 0, "test still has missing values"
    return train, test, fill


def log_to_markdown(log):
    lines = ["| Step | Rows | Missing cells (distance_km, prep_time_min, rider_load, weather) |",
             "| --- | ---: | ---: |"]
    for step, rows, miss in log:
        lines.append(f"| {step} | {rows:,} | {miss:,} |")
    return "\n".join(lines)