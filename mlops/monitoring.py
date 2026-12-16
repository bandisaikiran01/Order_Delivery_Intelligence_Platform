"""Structured prediction logging and in-process metrics (Part E, task 4).

Three metric types:
  * counter  - total predictions served and total errors (per endpoint as well)
  * gauge    - share of the last 100 cancel-risk predictions that were flagged
  * latency distribution - every handler latency kept, P50/P95/P99 computed on demand

Every served prediction appends ONE JSON line to logs/predictions.jsonl (gitignored) with exactly these fields:
timestamp, model_version, endpoint, prediction, confidence, latency_ms.
The raw request body, order or customer fields, the support message text and any key are never logged.
"""
import json
import os
import threading
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = Path(os.environ.get("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))
LOG_FIELDS = ["timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"]


class Monitor:
    def __init__(self, log_path=None, window=100, max_latencies=100_000):
        self.log_path = Path(log_path) if log_path else LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.total_predictions = 0                       # counter
        self.total_errors = 0                            # counter
        self.by_endpoint = Counter()
        self.errors_by_endpoint = Counter()
        self._flags = deque(maxlen=window)               # gauge source: last `window` cancel-risk flags
        self._latencies = deque(maxlen=max_latencies)    # latency distribution (milliseconds)
        self._lat_by_endpoint = {}

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flagged=None):
        """Count one served prediction, update the gauge and latency distribution, and write one log line."""
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
                "endpoint": endpoint, "prediction": prediction, "confidence": None if confidence is None else round(float(confidence), 6),
                "latency_ms": round(float(latency_ms), 3)}
        with self._lock:
            self.total_predictions += 1
            self.by_endpoint[endpoint] += 1
            self._latencies.append(float(latency_ms))
            self._lat_by_endpoint.setdefault(endpoint, deque(maxlen=100_000)).append(float(latency_ms))
            if flagged is not None:
                self._flags.append(int(flagged))
            with open(self.log_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line

    def record_error(self, endpoint):
        with self._lock:
            self.total_errors += 1
            self.errors_by_endpoint[endpoint] += 1

    @staticmethod
    def _pct(values):
        if not values:
            return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}
        a = np.asarray(values, dtype=float)
        p50, p95, p99 = np.percentile(a, [50, 95, 99])
        return {"count": int(a.size), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(float(p50), 3),
                "p95_ms": round(float(p95), 3), "p99_ms": round(float(p99), 3)}

    def snapshot(self):
        with self._lock:
            flags = list(self._flags)
            return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                    "predictions_by_endpoint": dict(self.by_endpoint), "errors_by_endpoint": dict(self.errors_by_endpoint),
                    "cancel_flag_share_last_100": (sum(flags) / len(flags)) if flags else None, "cancel_flag_window_size": len(flags),
                    "latency_ms": self._pct(list(self._latencies)),
                    "latency_ms_by_endpoint": {k: self._pct(list(v)) for k, v in self._lat_by_endpoint.items()}}