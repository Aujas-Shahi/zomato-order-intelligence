"""Release gates: data quality, model quality, output sanity. Exit status 1 if any gate fails.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py                       # real training data
    PYTHONPATH=. python mlops/pipeline_gates.py --train some_copy.csv # e.g. a deliberately broken copy
"""
from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import INPUT_COLUMNS

CONFIG = {
    "expected_n_features": 30,        # columns produced by the cancel pipeline's preprocessing (drop-first one-hot)
    # The 5 percent floor is configurable and relaxed for naturally rare events: cancellations are ~6.5 percent of
    # orders, and a stricter default (e.g. 20 percent) would block every legitimate retrain of a rare-event model.
    "min_minority_share": 0.05,
    "eta_min_rmse_reduction": 0.30,
    "cancel_min_prauc_over_base": 2.0,
}


def gate(name, checks):
    reasons = [msg for ok, msg in checks if not ok]
    return {"gate": name, "passed": not reasons, "reasons": reasons or ["all checks passed"]}


def data_gate(train: pd.DataFrame, cancel_pipe) -> dict:
    Z = cancel_pipe[:-1].transform(train[INPUT_COLUMNS])
    Z = np.asarray(Z.toarray() if hasattr(Z, "toarray") else Z, dtype=float)
    y = train["cancelled"]
    raw_const = [c for c in INPUT_COLUMNS if train[c].nunique(dropna=True) <= 1]
    feat_const = int((Z.std(axis=0) == 0).sum())
    share = float(min(y.mean(), 1 - y.mean())) if set(y.unique()) <= {0, 1} else 0.0
    return gate("data quality", [
        (not np.isnan(Z).any(), f"{int(np.isnan(Z).sum())} missing values remain after the pipeline's imputation"),
        (Z.shape[1] == CONFIG["expected_n_features"], f"feature count {Z.shape[1]} != expected {CONFIG['expected_n_features']}"),
        (set(y.dropna().unique()) == {0, 1}, f"target 'cancelled' is not binary 0/1: values {sorted(y.dropna().unique())}"),
        (not raw_const and feat_const == 0, f"constant feature(s): raw {raw_const}, {feat_const} constant model column(s)"),
        (share >= CONFIG["min_minority_share"], f"minority-class share {share:.4f} below {CONFIG['min_minority_share']}"),
    ])


def model_gate(train, test, eta_pipe, cancel_pipe):
    base = root_mean_squared_error(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))
    rmse = root_mean_squared_error(test["delivery_time_min"], eta_pipe.predict(test[INPUT_COLUMNS]))
    p = cancel_pipe.predict_proba(test[INPUT_COLUMNS])[:, 1]
    ap, pos = average_precision_score(test["cancelled"], p), test["cancelled"].mean()
    need = (1 - CONFIG["eta_min_rmse_reduction"]) * base
    return gate("model quality", [
        (rmse <= need, f"ETA test RMSE {rmse:.3f} not at least 30% below baseline {base:.3f} (needs <= {need:.3f})"),
        (ap >= CONFIG["cancel_min_prauc_over_base"] * pos, f"cancel PR-AUC {ap:.3f} < 2 x positive rate {pos:.3f}"),
        (not np.isnan(p).any(), "predicted probabilities contain NaN"),
    ]), {"eta_rmse": rmse, "eta_baseline": base, "cancel_pr_auc": ap, "positive_rate": pos}


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    labels = (cancel_pipe.predict_proba(test[INPUT_COLUMNS])[:, 1] >= threshold).astype(int)
    eta = eta_pipe.predict(test[INPUT_COLUMNS])
    return gate("output", [
        (set(np.unique(labels)) <= {0, 1}, f"cancel labels outside {{0,1}}: {sorted(set(np.unique(labels)))}"),
        (bool((eta > 0).all()), f"{int((eta <= 0).sum())} non-positive ETA predictions"),
    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    args = ap.parse_args(argv)
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    results = [data_gate(train, cancel_pipe)]
    mg, nums = model_gate(train, test, eta_pipe, cancel_pipe)
    results += [mg, output_gate(test, eta_pipe, cancel_pipe, thr)]
    print(f"Release gates on train={args.train} test={args.test}")
    print("  metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in nums.items()))
    for r in results:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['gate']}: " + "; ".join(r["reasons"]))
    ok = all(r["passed"] for r in results)
    print("RESULT: " + ("all gates passed" if ok else "release BLOCKED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
