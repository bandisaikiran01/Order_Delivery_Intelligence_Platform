"""FastAPI service (Part E, task 1).

Pipelines and the support assistant are loaded once at start-up. Both prediction pipelines start with
FunctionTransformer(build_features, kw_args={"freq_counts": ...}) from src/features.py, the same function used in
training, and the training-set restaurant counts live inside that step of the pickled pipeline, so serving never
recomputes anything from request data (no training-serving skew).

Run:  PYTHONPATH=. uvicorn app.main:app --port 8000
"""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

import src.features as F                        # noqa: F401  (importing registers build_features for unpickling)
from app.schemas import OrderRequest, SupportRequest
from mlops.monitoring import Monitor

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REFUSAL = "I don't have information about that. Please contact support."
PREDICTION_PATHS = {"/predict/eta", "/predict/cancel-risk", "/support/ask"}


def _version(path, name):
    """Model version = name plus the first 8 hex characters of the model file's SHA-256."""
    return f"{name}-{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]}"


def to_frame(order):
    """One validated request -> the raw-column DataFrame that the pipelines expect (FEATURE_INPUT_COLUMNS)."""
    row = order.model_dump()
    row["order_ts"] = pd.Timestamp(row["order_ts"])
    return pd.DataFrame([row])[F.FEATURE_INPUT_COLUMNS]


@asynccontextmanager
async def lifespan(app):
    eta_path, can_path = MODELS / "eta_pipeline.joblib", MODELS / "cancel_pipeline.joblib"
    app.state.monitor = Monitor()                  # counters, gauge, latency distribution and the JSON-lines prediction log
    app.state.eta = joblib.load(eta_path)
    app.state.cancel = joblib.load(can_path)
    for p in (app.state.eta, app.state.cancel):
        assert p.steps[0][0] == "features" and p.steps[0][1].func is F.build_features, "pipeline must start with build_features"
    thr = json.loads((MODELS / "cancel_threshold.json").read_text())
    app.state.threshold = float(thr["threshold"])
    app.state.versions = {"eta": _version(eta_path, "eta"), "cancel_risk": _version(can_path, "cancel")}
    app.state.model_names = {"eta": type(app.state.eta.steps[-1][1]).__name__, "cancel_risk": type(app.state.cancel.steps[-1][1]).__name__,
                             "cancel_risk_selected": thr.get("model", "")}
    try:                                           # the support assistant needs the Chroma store and model downloads
        from app.assistant import get_assistant
        app.state.assistant = get_assistant()
        app.state.assistant_error = None
    except Exception as e:                         # for example inside a container without the store: /support/ask then refuses
        app.state.assistant, app.state.assistant_error = None, f"{type(e).__name__}: {str(e)[:150]}"
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0", lifespan=lifespan)


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    s = request.app.state
    a = s.assistant
    return {"models": s.model_names, "versions": s.versions,
            "cancel_risk_threshold": s.threshold,
            "input_columns": F.FEATURE_INPUT_COLUMNS,
            "numeric_features": F.NUMERIC_FEATURES, "categorical_features": F.CATEGORICAL_FEATURES,
            "support_assistant": {"available": a is not None, "retriever": getattr(a, "retriever_name", None),
                                  "similarity_threshold": getattr(a, "threshold", None), "error": s.assistant_error}}


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    """A request rejected with 422 counts as an error on its endpoint; the body is not logged. The response is FastAPI's default 422."""
    if request.url.path in PREDICTION_PATHS and hasattr(request.app.state, "monitor"):
        request.app.state.monitor.record_error(request.url.path)
    return await request_validation_exception_handler(request, exc)


@app.get("/metrics")
def metrics(request: Request):
    """Counter, gauge and latency distribution kept by mlops/monitoring.py (in-process, reset at start-up)."""
    return request.app.state.monitor.snapshot()


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    s, ep, t0 = request.app.state, "/predict/eta", time.perf_counter()
    try:
        eta = float(s.eta.predict(to_frame(order))[0])
    except Exception:
        s.monitor.record_error(ep)
        raise
    # a point regression has no probability, so the confidence field is null for the ETA endpoint
    s.monitor.record(ep, s.versions["eta"], round(eta, 4), None, (time.perf_counter() - t0) * 1000)
    return {"eta_minutes": eta, "model_version": s.versions["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest, request: Request):
    s, ep, t0 = request.app.state, "/predict/cancel-risk", time.perf_counter()
    try:
        p = float(s.cancel.predict_proba(to_frame(order))[0, 1])
    except Exception:
        s.monitor.record_error(ep)
        raise
    flag = int(p >= s.threshold)
    # confidence = probability of the predicted class, max(p, 1 - p)
    s.monitor.record(ep, s.versions["cancel_risk"], {"flag": flag, "cancel_probability": round(p, 6)}, max(p, 1 - p),
                     (time.perf_counter() - t0) * 1000, flagged=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": s.threshold, "model_version": s.versions["cancel_risk"]}


@app.post("/support/ask")
def support_ask(body: SupportRequest, request: Request):
    s, ep, t0 = request.app.state, "/support/ask", time.perf_counter()
    if s.assistant is None:
        s.monitor.record(ep, "support-unavailable", {"refused": True, "sources": []}, None, (time.perf_counter() - t0) * 1000)
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "decisions": {"assistant": f"unavailable ({s.assistant_error})"}}
    try:
        res = s.assistant.ask(body.message)
    except Exception:
        s.monitor.record_error(ep)
        raise
    sim = res["decisions"].get("threshold_guard", {}).get("top_similarity")           # confidence = top retrieval similarity (None if blocked earlier)
    version = f"support-{s.assistant.retriever_name}-{s.assistant.llm.name}"
    # the message text and the answer text are NOT logged: only whether it was refused and which policy ids were used
    s.monitor.record(ep, version, {"refused": bool(res["refused"]), "sources": list(res["sources"])}, sim, (time.perf_counter() - t0) * 1000)
    return {"answer": res["answer"], "refused": bool(res["refused"]), "sources": list(res["sources"]), "decisions": res["decisions"]}