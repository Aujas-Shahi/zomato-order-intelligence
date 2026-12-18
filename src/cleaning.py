"""Part A cleaning, validation, outlier flagging and imputation for orders.csv.

Every statistic that is *learned* (outlier fences, medians, mode) is computed on the
training set only and then applied unchanged to the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw file keeping the text 'NA' as text (cleaning step 2 converts it)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame) -> int:
    """Total missing cells across the four columns that can be missing."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _parse_value(s: pd.Series) -> pd.Series:
    """'INR 1,240' -> 1240.0; plain numbers pass through."""
    txt = s.astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(txt, errors="raise").astype(float)


def _parse_ts(s: pd.Series) -> pd.Series:
    """Parse each of the two formats with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = s.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    assert bool((year_first | day_first).all()), "order_ts has a format other than the two expected"
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df: pd.DataFrame):
    """Apply the four cleaning steps in order.

    Returns (clean_df, log) where log is a list of dicts with the row count and the
    missing-cell count (distance_km, prep_time_min, rider_load, weather) after each step.
    """
    log = [{"step": "raw (as loaded)", "rows": len(df), "missing_cells": missing_cells(df)}]

    # step 1: exact duplicate rows, keep first occurrence
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1. remove exact duplicates", "rows": len(df), "missing_cells": missing_cells(df)})

    # step 2: standardise strings
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(object).where(df[col].isna(), df[col].astype(str).str.strip())
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log.append({"step": "2. standardise strings (city, text NA -> missing)", "rows": len(df), "missing_cells": missing_cells(df)})

    # step 3: correct types
    df["order_value_inr"] = _parse_value(df["order_value_inr"])
    df["order_ts"] = _parse_ts(df["order_ts"])
    for col in ["distance_km", "prep_time_min", "rider_load"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    for col in ["order_id", "customer_id", "restaurant_id", "items", "promo_used", "cancelled", "refund_issued"]:
        df[col] = df[col].astype(int)
    df["delivery_time_min"] = df["delivery_time_min"].astype(float)
    log.append({"step": "3. correct types (value text -> float, two date formats)", "rows": len(df), "missing_cells": missing_cells(df)})

    # step 4: impossible values (items == 0, negative distance); missing distance is kept
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    log.append({"step": "4. remove impossible values (items = 0, distance < 0)", "rows": len(df), "missing_cells": missing_cells(df)})
    return df, log


def validate_clean(df: pd.DataFrame) -> None:
    """Plain assertions that fail loudly if cleaning left anything wrong."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert set(df["weather"].dropna().unique()) <= set(WEATHER), "unexpected weather value"


def iqr_fences(s: pd.Series):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add is_value_outlier using IQR fences learned on the training set only. Rows are kept."""
    lo, hi = iqr_fences(train["order_value_inr"])
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"lower_fence": lo, "upper_fence": hi}


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Median for numeric columns and mode for weather, learned on train, applied to both."""
    train, test = train.copy(), test.copy()
    num_cols = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c])]
    medians = {c: float(train[c].median()) for c in num_cols}
    mode_weather = train["weather"].mode().iloc[0]
    for d in (train, test):
        d[num_cols] = d[num_cols].fillna(medians)
        d["weather"] = d["weather"].fillna(mode_weather)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values remain"
    used = {c: medians[c] for c in NUMERIC_IMPUTE_COLS}
    return train, test, {"medians": used, "weather_mode": mode_weather}
