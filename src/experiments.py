"""Experiment tracking: one CSV row per run in experiments/experiment_log.csv."""
from __future__ import annotations

import json
import os

import pandas as pd

from src.reporting import sha256_file

LOG_PATH = "experiments/experiment_log.csv"
COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
           "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


class ExperimentLog:
    def __init__(self, train_path: str = "data/train.csv"):
        self.data_version = sha256_file(train_path)
        self.rows: list[dict] = []

    def log(self, run_id, model, params, cv_mean, cv_std, val_rmse, notes="", test=None):
        row = {"run_id": run_id, "model": model, "data_version": self.data_version,
               "params_json": json.dumps(params, sort_keys=True, default=str),
               "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "val_rmse": val_rmse,
               "test_rmse": None, "test_mae": None, "test_r2": None, "notes": notes}
        if test is not None:
            row.update({"test_rmse": test[0], "test_mae": test[1], "test_r2": test[2]})
        self.rows.append(row)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=COLUMNS)

    def save(self, path: str = LOG_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.frame().to_csv(path, index=False, lineterminator="\n")
