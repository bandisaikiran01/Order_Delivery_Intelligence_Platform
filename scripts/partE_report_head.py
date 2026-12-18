"""Part E report, first four sections (overview, API, packaging, gates, monitoring). Figures are read from docs/verification_log.md when present.

    PYTHONPATH=. python scripts/partE_report_head.py
Run it after tests/api_checks.py, mlops/gates_demo.py, mlops/simulate_traffic.py and scripts/docker_check.py. The text is a draft: add your own analysis.
"""
import re
from pathlib import Path

from src.report_util import upsert_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
TITLE = "# Part E: Serving, MLOps, monitoring and responsible AI\n"
log = Path("docs/verification_log.md").read_text(encoding="utf-8") if Path("docs/verification_log.md").exists() else ""

m = re.search(r"\| server handler, all 200 \| 200 \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", log)
lat = f"mean {m.group(1)} ms, P50 {m.group(2)} ms, P95 {m.group(3)} ms, P99 {m.group(4)} ms" if m else "see the monitoring block of docs/verification_log.md"
im = re.search(r"image zomato-api size ([\d.]+ ?[KMG]B)", log)
size = im.group(1) if im else "see the docker block of docs/verification_log.md"
gates_ok = "[exit status 0]" in log and "[exit status 1]" in log
print("latency:", lat, "| image:", size, "| gates evidence:", gates_ok)

upsert_section(REPORT, "overview", """## Overview

| task | what | code | evidence |
| --- | --- | --- | --- |
| 1 | FastAPI service: validated prediction and support endpoints, models loaded once at start-up | `app/main.py`, `app/schemas.py` | `tests/api_checks.py`, block "api" of `docs/verification_log.md` |
| 2 | Docker image and pinned requirements | `Dockerfile`, `.dockerignore`, `requirements.txt`, `requirements-api.txt`, `scripts/make_requirements.py` | `scripts/docker_check.py`, block "docker" of the log |
| 3 | Release gates (data quality, model, output) with a passing and a failing run | `mlops/pipeline_gates.py`, `mlops/gates_demo.py` | block "gates" of the log |
| 4 | Structured logging, counters, gauge, latency percentiles | `mlops/monitoring.py`, `mlops/simulate_traffic.py` | block "monitoring" of the log |
| 5 | Drift detection with KS and PSI | `mlops/drift.py` | section 5 below |
| 6 | Responsible AI: fairness, privacy, model cards, decisions, oversight | `scripts/partE_fairness_oversight.py`, `scripts/partE_docs.py`, `docs/` | sections 6(i), 6(ii), 6(iv) below, `docs/model_card_*.md`, `docs/decisions.md` |
""", title=TITLE)

upsert_section(REPORT, "api", f"""## 1. FastAPI service

`GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. Both prediction pipelines, the cancel-risk threshold and the support assistant are loaded once at start-up
(a FastAPI lifespan handler), never per request. Request bodies are validated by Pydantic (`app/schemas.py`): every field is required, `weather` and `city` are restricted to their allowed values, `items` must be at least 1, and
unknown fields such as `prep_time_min` are rejected with a 422, because that column is excluded by the leakage register.

**No training-serving skew.** Both saved pipelines begin with `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`, the same function used in training; the service passes raw order columns and the training-set restaurant counts travel inside the pipeline.
`tests/api_checks.py` asserts this and compares the API with the offline pipelines on five complete test rows: the maximum absolute difference is below 1e-9 (it was 0.0 in the run in the log). The same script checks 200 responses, six kinds of invalid body (422 on both prediction endpoints),
and that an injection attempt on `/support/ask` is refused by the input guard.

`/support/ask` applies the full path of Part D (input guard, harm policy, similarity guard, grounded generation, output guard). Where the assistant cannot be loaded (for example in the lean Docker image), it returns the refusal text with `refused: true` and says so in `/info`.

*Analysis (draft; rewrite in your own words):* the value of the parity test is that it would catch any later change to feature code that is applied in one place only; the limit is that it tests five rows, not the whole input space.
""", title=TITLE)

upsert_section(REPORT, "packaging", f"""## 2. Packaging

The image is `python:3.12-slim` with a non-root user, a health check, and the dependency layer before the code layer so rebuilds are fast. It copies the models and `data/` (the service needs `data/restaurants.csv` because `build_features` joins it).
**The first build installed the full `requirements.txt` and produced a 10.2 GB image** (about 40 minutes), because pip pulled the CUDA builds of torch, and the container then failed because `fastapi` was missing from that file. Both were fixed:
`requirements.txt` stays the full pinned list for local work, and the image installs `requirements-api.txt`, a pinned runtime subset (numpy, pandas, scipy, scikit-learn, xgboost, joblib, fastapi, uvicorn, pydantic, starlette) generated from the same environment by `scripts/make_requirements.py`.
The final image is **{size}**. Inside the container `/health`, `/info`, `/predict/eta` and `/predict/cancel-risk` work, and `/support/ask` refuses because torch, the retrieval stack and the Chroma store are not part of the image (a stated alternative; see the docker block of the log).

*Analysis (draft):* the trade-off is image size and build time against features: shipping the assistant would need about 2 GB more and a baked-in model cache, so it is better served as a separate service with its own hardware.
""", title=TITLE)

upsert_section(REPORT, "gates", f"""## 3. Release gates

`mlops/pipeline_gates.py` runs three gates and exits with status 1 if any fails: the **data-quality gate** (no missing values after the pipeline's imputation, exact expected feature count, binary target, no constant feature, minority share at least 5 percent, configurable),
the **model gate** (ETA test RMSE at least 30 percent below the train-mean baseline, cancel-risk PR-AUC at least twice the positive rate, no NaN probabilities) and the **output gate** (cancel labels only 0 or 1, ETA predictions all positive).
`mlops/gates_demo.py` runs it twice for the log: once on the real data (exit status 0) and once on a copy of the training data with `distance_km` made constant (exit status 1, the data-quality gate names the constant feature). {"Both statuses are in the log." if gates_ok else "Run `mlops/gates_demo.py` to add the evidence to the log."}

*Analysis (draft):* a gate only blocks what it checks, so these catch broken data and broken models but not a model that is accurate and unfair; that is why the fairness table and the drift check are reviewed separately.
""", title=TITLE)

upsert_section(REPORT, "monitoring", f"""## 4. Monitoring and logging

`mlops/monitoring.py` keeps a **counter** (total predictions and errors, per endpoint), a **gauge** (share of the last 100 cancel-risk predictions that were flagged) and a **latency distribution** (P50, P95, P99), exposed at `GET /metrics`.
Every served prediction appends one JSON line to `logs/predictions.jsonl` (gitignored) with exactly: timestamp, model version, endpoint, prediction, confidence, latency in ms. Request bodies, customer fields and the support message text are never logged;
`mlops/simulate_traffic.py` asserts this. Confidence is the probability of the predicted class for cancel-risk, the top retrieval similarity for the assistant, and null for ETA (a point regression has no probability).

After 200 simulated requests (10 warm-up requests excluded) the handler latency was {lat}. The 20 sample log lines and the full table (server and client side) are in the monitoring block of `docs/verification_log.md`.

*Analysis (draft; rewrite in your own words):* the P99 matters more than the mean because the mean hides the slow tail: one request in a hundred that is several times slower than typical is still a customer waiting too long, and the tail is what triggers time-outs.
Compare the P99 with the P50 in your run and say what you think causes the gap (first-call effects, garbage collection, thread scheduling) and what you would measure next under real load.
""", title=TITLE)
print("Wrote overview, api, packaging, gates and monitoring sections to", REPORT)