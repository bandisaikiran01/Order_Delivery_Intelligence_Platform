"""Part E, task 4: sends 200 simulated requests through the test client, then reports the monitoring metrics and 20 sample log lines.

    PYTHONPATH=. python mlops/simulate_traffic.py
Plan: 10 warm-up requests (model and thread start-up cost, not counted), then 200 counted requests (100 ETA + 100 cancel-risk, built from 100 complete
rows of data/test.csv), then 3 deliberately invalid requests so the error counter is shown. logs/predictions.jsonl is recreated by this run.
The evidence is written to docs/verification_log.md (section "monitoring").
"""
import json
import re
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import src.features as F
from app.main import app
from mlops.monitoring import LOG_FIELDS, LOG_PATH, Monitor
from src.report_util import upsert_section

LOG = "docs/verification_log.md"
TITLE = "# Verification log\n\nEvery block below is the verbatim output of a command run from the repository root with PYTHONPATH=. (the command is given above each block).\n"
lines = []


def say(t=""):
    print(t)
    lines.append(t)


def body(row):
    return {"restaurant_id": int(row["restaurant_id"]), "order_ts": str(row["order_ts"]).replace(" ", "T"), "city": str(row["city"]), "items": int(row["items"]),
            "order_value_inr": float(row["order_value_inr"]), "distance_km": float(row["distance_km"]), "rider_load": float(row["rider_load"]),
            "weather": str(row["weather"]), "payment_mode": str(row["payment_mode"]), "promo_used": int(row["promo_used"])}


test = pd.read_csv("data/test.csv")
rows = test[test[F.FEATURE_INPUT_COLUMNS].notna().all(axis=1)].head(100)
bodies = [body(r) for _, r in rows.iterrows()]
assert len(bodies) == 100

client_ms = {"/predict/eta": [], "/predict/cancel-risk": []}
with TestClient(app) as client:
    for b in bodies[:5]:                                              # warm-up (not counted)
        client.post("/predict/eta", json=b)
        client.post("/predict/cancel-risk", json=b)
    client.app.state.monitor = Monitor()                              # fresh counters ...
    if LOG_PATH.exists():
        LOG_PATH.unlink()                                             # ... and a fresh log file for this run
    client.app.state.monitor = Monitor()

    for b in bodies:                                                  # 200 counted requests
        for ep in ["/predict/eta", "/predict/cancel-risk"]:
            t0 = time.perf_counter()
            r = client.post(ep, json=b)
            client_ms[ep].append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, (ep, r.text)
    after_200 = client.get("/metrics").json()
    for bad in [{**bodies[0], "items": 0}, {**bodies[0], "weather": "snow"}, {k: v for k, v in bodies[0].items() if k != "city"}]:
        assert client.post("/predict/eta", json=bad).status_code == 422
    final = client.get("/metrics").json()

assert after_200["total_predictions"] == 200 and after_200["total_errors"] == 0
assert final["total_predictions"] == 200 and final["total_errors"] == 3

say("Monitoring metrics after 200 simulated requests (100 ETA + 100 cancel-risk; 10 warm-up requests excluded):")
say(f"  counter  total_predictions = {after_200['total_predictions']}   total_errors = {after_200['total_errors']}")
say(f"  counter  after 3 deliberately invalid requests: total_predictions = {final['total_predictions']}   total_errors = {final['total_errors']}  {final['errors_by_endpoint']}")
say(f"  gauge    share of the last {after_200['cancel_flag_window_size']} cancel-risk predictions flagged = {after_200['cancel_flag_share_last_100']:.2f}")

raw = [json.loads(l) for l in open(LOG_PATH, encoding="utf-8")]
assert len(raw) == 200
last100 = [r["prediction"]["flag"] for r in raw if r["endpoint"] == "/predict/cancel-risk"][-100:]
assert abs(np.mean(last100) - after_200["cancel_flag_share_last_100"]) < 1e-12
say("  (gauge cross-checked against the flags in the last 100 cancel-risk log lines)")

def row(name, d):
    return f"| {name} | {d['count']} | {d['mean_ms']:.2f} | {d['p50_ms']:.2f} | {d['p95_ms']:.2f} | {d['p99_ms']:.2f} |"

def client_stats(v):
    a = np.asarray(v); p = np.percentile(a, [50, 95, 99])
    return {"count": len(a), "mean_ms": a.mean(), "p50_ms": p[0], "p95_ms": p[1], "p99_ms": p[2]}

say("\nLatency (milliseconds), 200 counted requests:\n")
say("| measured | requests | mean | P50 | P95 | P99 |")
say("| --- | --- | --- | --- | --- | --- |")
say(row("server handler, all 200", after_200["latency_ms"]))
for ep, d in after_200["latency_ms_by_endpoint"].items():
    say(row(f"server handler, {ep}", d))
say(row("client round trip (TestClient), all 200", client_stats(client_ms["/predict/eta"] + client_ms["/predict/cancel-risk"])))
say("\nThe P99 matters more than the average because the average hides the slow tail: 1 request in 100 that is several times slower than typical "
    "is still a customer waiting too long, and the tail is what triggers time-outs and breaks latency promises.")

# ---- privacy checks on the log
banned = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "rider_load", "weather", "payment_mode", "promo_used", "message"]
for r in raw:
    assert list(r) == LOG_FIELDS, r
text = open(LOG_PATH, encoding="utf-8").read()
assert not any(f'"{k}"' in text for k in banned), "a request field name appears in the log"
assert not re.search(r"@|\b\d{10}\b|\b\d{16}\b", text), "personal-data pattern found in the log"
say(f"\nLog privacy checks passed: every line has exactly the fields {LOG_FIELDS}; no request field name, e-mail, ten-digit or sixteen-digit number appears in the file.")

sample = open(LOG_PATH, encoding="utf-8").read().splitlines()[::10]      # every 10th of the 200 lines = 20 lines
assert len(sample) == 20
say("\n20 sample lines from logs/predictions.jsonl (every 10th line; ETA and cancel-risk requests alternate):\n")
for l in sample:
    say(l)

block = ("### Monitoring: counters, gauge, latency and log lines (`mlops/simulate_traffic.py`)\n\nCommand: `PYTHONPATH=. python mlops/simulate_traffic.py`\n\n```text\n"
         + "\n".join(lines) + "\n```")
upsert_section(LOG, "monitoring", block, title=TITLE)