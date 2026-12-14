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
