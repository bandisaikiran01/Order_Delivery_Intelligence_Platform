# Verification log

Every block below is the verbatim output of a command run from the repository root with PYTHONPATH=. (the command is given above each block).

<!-- BEGIN api -->
### API checks (`tests/api_checks.py`)

Command: `PYTHONPATH=. python tests/api_checks.py` (exit status 0)

```text
eta pipeline step 1: features -> src.features.build_features
cancel pipeline step 1: features -> src.features.build_features
GET  /                    -> 200 {'message': 'Welcome to the Zomato Order Intelligence API. See /docs for the endpoints.'}
GET  /health              -> 200 {'status': 'ok'}
GET  /info                -> 200 {'models': {'eta': 'Lasso', 'cancel_risk': 'XGBClassifier', 'cancel_risk_selected': '(e) XGBoost, scale_pos_we
POST /predict/eta        -> 200 {'eta_minutes': 50.08671243184283, 'model_version': 'eta-db8e2ff5'}
POST /predict/cancel-risk -> 200 {'cancel_probability': 0.1755809187889099, 'flag': 0, 'threshold': 0.6, 'model_version': 'cancel-e4bdbdd5'}
POST /support/ask (valid question) -> 200 refused=False sources=['ZPOL-RF-02', 'ZPOL-RF-03', 'ZPOL-PY-01'] answer='A refund takes up to 5 to 7 working days after cancelling an order.'
invalid body (items = 0                   ) -> 422 on both prediction endpoints
invalid body (weather = 'snow'            ) -> 422 on both prediction endpoints
invalid body (weather missing             ) -> 422 on both prediction endpoints
invalid body (city = 'Atlantis'           ) -> 422 on both prediction endpoints
invalid body (unknown field prep_time_min ) -> 422 on both prediction endpoints
invalid body (distance_km negative        ) -> 422 on both prediction endpoints
invalid body (empty support message)      -> 422

row  order_id  API eta        offline eta    |diff|     API p(cancel)  offline p      |diff|
1    100376   50.086712432   50.086712432   0.0e+00    0.175580919    0.175580919    0.0e+00
2    105045   58.959580326   58.959580326   0.0e+00    0.764788985    0.764788985    0.0e+00
3    105272   57.535800016   57.535800016   0.0e+00    0.110382885    0.110382885    0.0e+00
4    104708   37.321759403   37.321759403   0.0e+00    0.013081172    0.013081172    0.0e+00
5    101619   58.080673330   58.080673330   0.0e+00    0.901239634    0.901239634    0.0e+00
API and offline predictions agree to within 1e-9 for all 5 rows.
GET  /metrics            -> total_predictions=13 total_errors=13 p99_ms=13373.981
injection attempt refused: refused=True answer="I can't help with that request." input_guard.flagged=True

ALL API CHECKS PASSED
```
<!-- END api -->

<!-- BEGIN docker -->
### Docker build and run (`scripts/docker_check.py`)

```text
$ docker build --progress=plain -t zomato-api .
... (161 earlier lines omitted)
#9 663.5
#9 663.5 [notice] A new release of pip is available: 25.0.1 -> 26.3.1
#9 663.5 [notice] To update, run: pip install --upgrade pip
#9 DONE 664.4s

#10 [5/6] COPY . .
#10 DONE 0.2s

#11 [6/6] RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app/logs
#11 DONE 0.4s

#12 exporting to image
#12 exporting layers
#12 exporting layers 22.2s done
#12 exporting manifest sha256:346f5781cffd03d9fb75df2afaed22e8fb329c8e58e2e548cabf8280586654b7 0.0s done
#12 exporting config sha256:4baf807046a8f07060bb144eac7ac67bb4226cfcbf8d8a4f43a4c983e15d54f5 0.0s done
#12 exporting attestation manifest sha256:827dec8797717104af802eaa63f9aa01166b2c77dda68dd1c19ef039e995120f 0.0s done
#12 exporting manifest list sha256:c876b0908e29547b3ff39bb139aeea4bd8bc80659c60eb75f6e5a604d05ffdc0
#12 exporting manifest list sha256:c876b0908e29547b3ff39bb139aeea4bd8bc80659c60eb75f6e5a604d05ffdc0 0.0s done
#12 naming to docker.io/library/zomato-api:latest done
#12 unpacking to docker.io/library/zomato-api:latest
#12 unpacking to docker.io/library/zomato-api:latest 8.2s done
#12 DONE 30.7s

View build details: docker-desktop://dashboard/build/desktop-linux/desktop-linux/5j0rjgn98o974gukjv5mg1mjh
[exit status 0]

$ docker run -d --name zomato-api-check -p 8000:8000 zomato-api
c6b1c31766a94025785b9e88f092190cb77b5f79293e8bb70a2899e2c6eb4f92
[exit status 0]

$ curl http://127.0.0.1:8000/health
{"status":"ok"}

$ curl http://127.0.0.1:8000/info   (first 400 characters)
{"models":{"eta":"Lasso","cancel_risk":"XGBClassifier","cancel_risk_selected":"(e) XGBoost, scale_pos_weight"},"versions":{"eta":"eta-db8e2ff5","cancel_risk":"cancel-e4bdbdd5"},"cancel_risk_threshold":0.6,"input_columns":["restaurant_id","order_ts","city","items","order_value_inr","distance_km","rider_load","weather","payment_mode","promo_used"],"numeric_features":["distance_km","rider_load","item

$ curl -X POST http://127.0.0.1:8000/predict/eta (sample order)
{"eta_minutes":53.881834047047654,"model_version":"eta-db8e2ff5"}

$ curl -X POST http://127.0.0.1:8000/predict/cancel-risk (sample order)
{"cancel_probability":0.18297219276428223,"flag":0,"threshold":0.6,"model_version":"cancel-e4bdbdd5"}

$ docker logs --tail 8 zomato-api-check
[retrieval] sentence-embedding model unavailable (ModuleNotFoundError); using the TF-IDF stand-in.
[retrieval] cross-encoder unavailable (ModuleNotFoundError); re-ranked row will equal the hybrid row.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     172.17.0.1:46468 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:46478 - "GET /info HTTP/1.1" 200 OK
INFO:     172.17.0.1:46482 - "POST /predict/eta HTTP/1.1" 200 OK
INFO:     172.17.0.1:46488 - "POST /predict/cancel-risk HTTP/1.1" 200 OK
[exit status 0]

$ docker images zomato-api --format image {{.Repository}} size {{.Size}}
image zomato-api size 1.24GB
[exit status 0]

Note: the Chroma store is gitignored and not part of the image, so inside the container /support/ask returns the refusal string with refused=true (the assistant reports itself unavailable in /info); /health, /predict/eta and /predict/cancel-risk work.
```
<!-- END docker -->

<!-- BEGIN gates -->
### Release gates (`mlops/pipeline_gates.py`, run through `mlops/gates_demo.py`)

**Passing run** (real data):

```text
$ python mlops/pipeline_gates.py
train: data/train.csv (9568 rows); test: data/test.csv (2392 rows); minority threshold 5%

[PASS] data-quality gate
   PASS: no missing values after the pipeline's imputation (0 missing in 9568 x 35 matrix)
   PASS: exact expected feature count (18 features built (expected 18), 35 model columns (expected 35))
   PASS: cancelled target is binary (only 0 and 1, both present) (values [0, 1], 0 missing)
   PASS: no constant feature (all 18 features vary)
   PASS: minority-class share at least 5% (share 6.54%)

[PASS] model gate
   PASS: ETA test RMSE at least 30% below baseline (RMSE 5.581 vs baseline 14.750, reduction 62.2%)
   PASS: cancel-risk PR-AUC at least 2 x the positive rate (PR-AUC 0.323 vs 0.131 (positive rate 0.066))
   PASS: predicted probabilities contain no NaN (0 NaN in 2392)

[PASS] output gate
   PASS: cancel-risk labels are only 0 or 1 (threshold 0.6, labels [0, 1], 402 flagged of 2392)
   PASS: ETA predictions are all positive (min 21.90, max 136.98, 0 invalid of 2392)

RELEASE GATES: ALL PASSED
[exit status 0]
```

**Deliberately failing run** (training data copy with a constant feature column; the script exits with a non-zero status and names the reason):

```text
$ python mlops/pipeline_gates.py --train <copy of data/train.csv with distance_km set to 2.5 in every row>
train: C:\Users\SAIKIR~1\AppData\Local\Temp\tmp0yw_aqjf\train_constant_distance.csv (9568 rows); test: data/test.csv (2392 rows); minority threshold 5%

[FAIL] data-quality gate
   PASS: no missing values after the pipeline's imputation (0 missing in 9568 x 35 matrix)
   PASS: exact expected feature count (18 features built (expected 18), 35 model columns (expected 35))
   PASS: cancelled target is binary (only 0 and 1, both present) (values [0, 1], 0 missing)
   FAIL: no constant feature (constant: distance_km, dist_band)
   PASS: minority-class share at least 5% (share 6.54%)

[PASS] model gate
   PASS: ETA test RMSE at least 30% below baseline (RMSE 5.581 vs baseline 14.750, reduction 62.2%)
   PASS: cancel-risk PR-AUC at least 2 x the positive rate (PR-AUC 0.323 vs 0.131 (positive rate 0.066))
   PASS: predicted probabilities contain no NaN (0 NaN in 2392)

[PASS] output gate
   PASS: cancel-risk labels are only 0 or 1 (threshold 0.6, labels [0, 1], 402 flagged of 2392)
   PASS: ETA predictions are all positive (min 21.90, max 136.98, 0 invalid of 2392)

RELEASE GATES: FAILED -> data-quality gate
[exit status 1]
```

The 5 percent minority-share threshold is configurable (`--min-minority`) because the gate is meant to catch a broken or constant label column, not genuine rarity, so a naturally rare event such as fraud at 0.5 percent is handled by lowering the threshold on purpose rather than failing every release.
<!-- END gates -->

<!-- BEGIN monitoring -->
### Monitoring: counters, gauge, latency and log lines (`mlops/simulate_traffic.py`)

Command: `PYTHONPATH=. python mlops/simulate_traffic.py`

```text
Monitoring metrics after 200 simulated requests (100 ETA + 100 cancel-risk; 10 warm-up requests excluded):
  counter  total_predictions = 200   total_errors = 0
  counter  after 3 deliberately invalid requests: total_predictions = 200   total_errors = 3  {'/predict/eta': 3}
  gauge    share of the last 100 cancel-risk predictions flagged = 0.20
  (gauge cross-checked against the flags in the last 100 cancel-risk log lines)

Latency (milliseconds), 200 counted requests:

| measured | requests | mean | P50 | P95 | P99 |
| --- | --- | --- | --- | --- | --- |
| server handler, all 200 | 200 | 11.74 | 10.95 | 15.44 | 22.16 |
| server handler, /predict/eta | 100 | 11.14 | 10.72 | 14.54 | 19.84 |
| server handler, /predict/cancel-risk | 100 | 12.34 | 11.37 | 15.45 | 22.47 |
| client round trip (TestClient), all 200 | 200 | 15.07 | 14.23 | 19.04 | 33.01 |

The P99 matters more than the average because the average hides the slow tail: 1 request in 100 that is several times slower than typical is still a customer waiting too long, and the tail is what triggers time-outs and breaks latency promises.

Log privacy checks passed: every line has exactly the fields ['timestamp', 'model_version', 'endpoint', 'prediction', 'confidence', 'latency_ms']; no request field name, e-mail, ten-digit or sixteen-digit number appears in the file.

20 sample lines from logs/predictions.jsonl (every 10th line; ETA and cancel-risk requests alternate):

{"timestamp": "2026-12-16T15:53:54.448+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 50.0867, "confidence": null, "latency_ms": 9.855}
{"timestamp": "2026-12-16T15:53:54.582+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 50.8919, "confidence": null, "latency_ms": 9.139}
{"timestamp": "2026-12-16T15:53:54.727+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 60.0879, "confidence": null, "latency_ms": 11.3}
{"timestamp": "2026-12-16T15:53:54.876+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 53.1795, "confidence": null, "latency_ms": 10.564}
{"timestamp": "2026-12-16T15:53:55.014+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 87.0284, "confidence": null, "latency_ms": 10.393}
{"timestamp": "2026-12-16T15:53:55.156+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 31.8878, "confidence": null, "latency_ms": 11.63}
{"timestamp": "2026-12-16T15:53:55.300+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 43.8461, "confidence": null, "latency_ms": 12.955}
{"timestamp": "2026-12-16T15:53:55.440+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 64.222, "confidence": null, "latency_ms": 10.18}
{"timestamp": "2026-12-16T15:53:55.581+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 44.6663, "confidence": null, "latency_ms": 11.325}
{"timestamp": "2026-12-16T15:53:55.728+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 50.1829, "confidence": null, "latency_ms": 10.825}
{"timestamp": "2026-12-16T15:53:55.995+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 47.8165, "confidence": null, "latency_ms": 12.367}
{"timestamp": "2026-12-16T15:53:56.151+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 78.442, "confidence": null, "latency_ms": 11.469}
{"timestamp": "2026-12-16T15:53:56.330+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 59.7125, "confidence": null, "latency_ms": 11.536}
{"timestamp": "2026-12-16T15:53:56.479+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 64.4846, "confidence": null, "latency_ms": 10.879}
{"timestamp": "2026-12-16T15:53:56.615+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 53.8101, "confidence": null, "latency_ms": 10.718}
{"timestamp": "2026-12-16T15:53:56.753+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 27.8539, "confidence": null, "latency_ms": 10.882}
{"timestamp": "2026-12-16T15:53:56.889+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 65.1858, "confidence": null, "latency_ms": 9.791}
{"timestamp": "2026-12-16T15:53:57.032+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 64.6482, "confidence": null, "latency_ms": 11.142}
{"timestamp": "2026-12-16T15:53:57.166+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 53.2301, "confidence": null, "latency_ms": 10.17}
{"timestamp": "2026-12-16T15:53:57.333+00:00", "model_version": "eta-db8e2ff5", "endpoint": "/predict/eta", "prediction": 50.797, "confidence": null, "latency_ms": 10.08}
```
<!-- END monitoring -->
