"""In-process metrics and structured prediction logging for the API.

Metric types: counters (total predictions, total errors), a gauge (share of the last 100
cancel-risk predictions that were flagged) and a latency distribution (P50/P95/P99).
Every prediction writes one JSON line to logs/predictions.jsonl with timestamp, model version,
endpoint, prediction, a confidence value and latency, and never the raw request body, personal
data or any key.
"""
from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")


class Monitor:
    def __init__(self, log_path: str = LOG_PATH):
        self.log_path = log_path
        self.total_predictions = 0          # counter
        self.total_errors = 0               # counter
        self._flags = deque(maxlen=100)     # window behind the gauge
        self._latencies: list[float] = []   # distribution
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    # ---------------------------------------------------------------- metrics
    def record_error(self):
        with self._lock:
            self.total_errors += 1

    @property
    def flagged_share_last_100(self) -> float:
        return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self) -> dict:
        if not self._latencies:
            return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "n": 0}
        a = np.asarray(self._latencies)
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "n": int(a.size)}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100_cancel": self.flagged_share_last_100, "latency": self.latency_percentiles()}

    # ---------------------------------------------------------------- logging
    def log_prediction(self, endpoint: str, model_version: str, prediction, confidence: dict, latency_ms: float,
                       flagged: bool | None = None):
        rec = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
               "confidence": confidence, "latency_ms": round(latency_ms, 3)}
        with self._lock:
            self.total_predictions += 1
            self._latencies.append(latency_ms)
            if flagged is not None:
                self._flags.append(1 if flagged else 0)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return rec
