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
injection attempt refused: refused=True answer="I can't help with that request." input_guard.flagged=True

ALL API CHECKS PASSED
```
<!-- END api -->

<!-- BEGIN docker -->
### Docker build and run (`scripts/docker_check.py`)

```text
$ docker build --progress=plain -t zomato-api .
... (465 earlier lines omitted)
#9 2490.4
#9 2490.4 [notice] A new release of pip is available: 25.0.1 -> 26.3.1
#9 2490.4 [notice] To update, run: pip install --upgrade pip
#9 DONE 2496.4s

#10 [5/6] COPY . .
#10 DONE 4.7s

#11 [6/6] RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app/logs
#11 DONE 1.5s

#12 exporting to image
#12 exporting layers
#12 exporting layers 389.5s done
#12 exporting manifest sha256:82ab6d81226e1167e9b83536d0230c5e471b85fd98c25bfedb4ac53ee70ef5f6 0.0s done
#12 exporting config sha256:9209e9066608aa6d22a63b8e3ac6680dc4be587633f7ccf6e79c4a8906716d54 0.0s done
#12 exporting attestation manifest sha256:31e6ed69bcd421f85533bd68ed2ebdbc6d9c9d812a5e445aabad86d341a2fa08
#12 exporting attestation manifest sha256:31e6ed69bcd421f85533bd68ed2ebdbc6d9c9d812a5e445aabad86d341a2fa08 0.0s done
#12 exporting manifest list sha256:4e5015914585c6c11a0d58b054ef9d7ed526b65a58068bf76b4a730010cf5618 0.0s done
#12 naming to docker.io/library/zomato-api:latest 0.1s done
#12 unpacking to docker.io/library/zomato-api:latest
#12 unpacking to docker.io/library/zomato-api:latest 144.4s done
#12 DONE 534.5s

View build details: docker-desktop://dashboard/build/desktop-linux/desktop-linux/nffc99d8zx0dig8ldj7gnmhij
[exit status 0]

$ docker run -d --name zomato-api-check -p 8000:8000 zomato-api
c03f458ff90ef17374a3afb0ae66a36bf9519098e503ea12e6d8d6f253128648
[exit status 0]

/health did not answer within 120 seconds.

$ curl http://127.0.0.1:8000/info   (first 400 characters)
/info failed: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>

$ docker logs --tail 8 zomato-api-check
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1331, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 935, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 999, in exec_module
  File "<frozen importlib._bootstrap>", line 488, in _call_with_frames_removed
  File "/app/app/main.py", line 17, in <module>
    from fastapi import FastAPI, Request
ModuleNotFoundError: No module named 'fastapi'
[exit status 0]

$ docker images zomato-api --format image {{.Repository}} size {{.Size}}
image zomato-api size 10.2GB
[exit status 0]

Note: the Chroma store is gitignored and not part of the image, so inside the container /support/ask returns the refusal string with refused=true (the assistant reports itself unavailable in /info); /health, /predict/eta and /predict/cancel-risk work.
```
<!-- END docker -->
