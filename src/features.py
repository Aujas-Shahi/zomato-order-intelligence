"""Feature engineering shared by training (Part B) and serving (Part E).

`build_features(df, freq_counts)` is the first step of every saved pipeline, wrapped as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the
training-set restaurant frequency counts travel inside the pickled pipeline and are never
recomputed from new data. The API calls the very same pipelines, so training and serving
cannot drift apart.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS_PATH = "data/restaurants.csv"

# Raw columns of orders.csv that the models are allowed to see (see the leakage register).
# prep_time_min is EXCLUDED: it is the realised kitchen time, only known after the food is
# ready; the restaurant's historical avg_prep_min is used instead. rider_load is KEPT: the
# dispatcher knows how many orders the candidate rider already holds when the ETA is shown.
INPUT_COLUMNS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr",
                 "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]

NUMERIC_FEATURES = ["items", "order_value_inr", "log_order_value", "distance_km", "rider_load",
                    "promo_used", "hour_sin", "hour_cos", "peak_hour", "restaurant_freq",
                    "rest_rating", "rest_avg_prep_min", "rest_price_tier", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DISTANCE_BINS = [0, 3, 7, np.inf]          # km: short (<=3], medium (3, 7], long > 7
DISTANCE_LABELS = ["short", "medium", "long"]


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    r = pd.read_csv(RESTAURANTS_PATH)
    return r.rename(columns={"rating": "rest_rating", "avg_prep_min": "rest_avg_prep_min",
                             "price_tier": "rest_price_tier"})


def frequency_counts(train: pd.DataFrame) -> dict:
    """{restaurant_id: number of training orders}; computed once on the training set."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Turn raw order rows into model features (no target, no statistics learned here)."""
    d = df.copy()
    d["restaurant_id"] = d["restaurant_id"].astype(int)
    # (a) join restaurant attributes
    d = d.merge(_restaurants(), on="restaurant_id", how="left")
    # (b) hour and peak flag (19 to 21 inclusive)
    ts = pd.to_datetime(d["order_ts"], format="ISO8601")
    hour = ts.dt.hour
    d["peak_hour"] = hour.between(19, 21).astype(int)
    # (c) cyclical hour
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # (d) frequency encoding from the training counts (absent id -> 0)
    d["restaurant_freq"] = d["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)
    # (e) interaction and binned features
    for c in ["items", "order_value_inr", "distance_km", "rider_load", "promo_used"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    wet = d["weather"].isin(["rain", "heavy_rain"]).astype(float)
    d["distance_x_rain"] = d["distance_km"] * wet
    d["log_order_value"] = np.log1p(d["order_value_inr"])
    band = pd.cut(d["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS)
    d["distance_band"] = band.astype(object).where(band.notna(), np.nan)
    d["weather"] = d["weather"].astype(object).where(d["weather"].notna(), np.nan)
    out = d[FEATURES].copy()
    out.index = df.index
    return out


LEAKY_COLUMNS = ["refund_issued", "delivery_time_min"]


def build_features_with_leaks(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """ONLY for the Stage 2 leakage demonstration: build_features plus two post-outcome columns."""
    out = build_features(df, freq_counts)
    for c in LEAKY_COLUMNS:
        out[c] = df[c].astype(float).values
    return out


def make_preprocessor(linear: bool, extra_numeric: list | None = None) -> ColumnTransformer:
    """Imputation + scaling for numeric, imputation + one-hot for categorical.

    linear=True uses drop="first" so the design matrix with an intercept has full rank.
    """
    ohe = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES + list(extra_numeric or [])),
                              ("cat", cat, CATEGORICAL_FEATURES)])


def feature_step(freq_counts: dict) -> FunctionTransformer:
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})


def make_pipeline(model, freq_counts: dict, linear: bool) -> Pipeline:
    return Pipeline([("features", feature_step(freq_counts)),
                     ("preprocess", make_preprocessor(linear)),
                     ("model", model)])


def eta_validation_split(train: pd.DataFrame):
    """The single ETA validation split used everywhere in Stage 1 (80/20, seed 42)."""
    return train_test_split(train, test_size=0.2, random_state=42)


def load_split():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    return train, test
