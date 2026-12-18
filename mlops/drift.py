"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_numeric(ref: pd.Series, cur: pd.Series, n_bins: int = 10):
    """PSI with edges at the reference deciles; duplicate edges dropped; 1e-4 added to empty bins.

    Returns (psi, number_of_bins_used).
    """
    r, c = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, n_bins + 1)))
    n_used = len(edges) - 1
    if n_used < 1:                                     # every reference value identical
        return 0.0, 1
    inner = edges[1:-1]
    rb = np.bincount(np.searchsorted(inner, r, side="right"), minlength=n_used)
    cb = np.bincount(np.searchsorted(inner, c, side="right"), minlength=n_used)
    if n_used == 1:
        return 0.0, 1                                  # a single bin has equal shares: PSI 0 by definition
    e = rb / rb.sum(); a = cb / cb.sum()
    e = np.where(rb == 0, EPS, e); a = np.where(cb == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e))), n_used


def psi_categorical(ref: pd.Series, cur: pd.Series, cats=WEATHER_CATS) -> float:
    r = ref.fillna("missing").value_counts().reindex(cats, fill_value=0)
    c = cur.fillna("missing").value_counts().reindex(cats, fill_value=0)
    e = (r / r.sum()).to_numpy(); a = (c / c.sum()).to_numpy()
    e = np.where(r.to_numpy() == 0, EPS, e); a = np.where(c.to_numpy() == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e)))


def status(psi: float) -> str:
    return "no drift" if psi < 0.1 else "monitor" if psi <= 0.2 else "significant drift"


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, model_features: set) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_INPUTS:
        ks = ks_2samp(ref[col].dropna(), cur[col].dropna())
        psi, bins = psi_numeric(ref[col], cur[col])
        rows.append({"feature": col, "model feature?": "yes" if col in model_features else "not a model feature",
                     "bins used": bins, "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue),
                     "PSI": psi, "status": status(psi)})
    pw = psi_categorical(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (clear/rain/heavy_rain/missing)", "model feature?": "yes", "bins used": 4,
                 "KS statistic": np.nan, "KS p-value": np.nan, "PSI": pw, "status": status(pw)})
    return pd.DataFrame(rows)


def shifted_copy(test: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """distance +4 km; relabel random non-heavy_rain rows (missing included) until heavy_rain = 25% of rows."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    is_hr = s["weather"] == "heavy_rain"
    need = target - int(is_hr.sum())
    cand = np.flatnonzero(~is_hr.to_numpy())
    idx = np.random.default_rng(seed).choice(cand, size=need, replace=False)
    s.iloc[idx, s.columns.get_loc("weather")] = "heavy_rain"
    return s, need, target
