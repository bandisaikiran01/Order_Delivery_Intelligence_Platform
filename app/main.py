"""FastAPI service (Part E, task 1).

Pipelines and the support assistant are loaded once at start-up. Both prediction pipelines start with
FunctionTransformer(build_features, kw_args={"freq_counts": ...}) from src/features.py, the same function used in
training, and the training-set restaurant counts live inside that step of the pickled pipeline, so serving never
recomputes anything from request data (no training-serving skew).

Run:  PYTHONPATH=. uvicorn app.main:app --port 8000
"""
import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request

import src.features as F                        # noqa: F401  (importing registers build_features for unpickling)
from app.schemas import OrderRequest, SupportRequest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REFUSAL = "I don't have information about that. Please contact support."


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


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    s = request.app.state
    eta = float(s.eta.predict(to_frame(order))[0])
    return {"eta_minutes": eta, "model_version": s.versions["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest, request: Request):
    s = request.app.state
    p = float(s.cancel.predict_proba(to_frame(order))[0, 1])
    return {"cancel_probability": p, "flag": int(p >= s.threshold), "threshold": s.threshold,
            "model_version": s.versions["cancel_risk"]}


@app.post("/support/ask")
def support_ask(body: SupportRequest, request: Request):
    s = request.app.state
    if s.assistant is None:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "decisions": {"assistant": f"unavailable ({s.assistant_error})"}}
    res = s.assistant.ask(body.message)
    return {"answer": res["answer"], "refused": bool(res["refused"]), "sources": list(res["sources"]), "decisions": res["decisions"]}