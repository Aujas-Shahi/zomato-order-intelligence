"""FastAPI service for the ETA model, the cancel-risk model and the support assistant.

Run from the repository root:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both saved pipelines start with FunctionTransformer(build_features, ...), so the service runs the
exact training-time feature code (no training-serving skew) and never recomputes the training
restaurant frequency counts from request data.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mlops.monitoring import Monitor
from src.features import FEATURES, INPUT_COLUMNS, build_features
from src.reporting import sha256_file

STATE: dict = {}


def _version(path: str) -> str:
    return "sha256:" + sha256_file(path)[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every model once at start-up."""
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    STATE["threshold"] = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    STATE["eta_unc"] = json.load(open("models/eta_uncertainty.json"))
    STATE["eta_version"] = _version("models/eta_pipeline.joblib")
    STATE["cancel_version"] = _version("models/cancel_pipeline.joblib")
    for name in ("eta", "cancel"):
        assert STATE[name].steps[0][1].func is build_features, "pipeline must start with build_features"
    STATE["monitor"] = Monitor()
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


class Order(BaseModel):
    restaurant_id: int = Field(ge=1, description="joins restaurants.csv")
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$", examples=["2026-03-14 20:15"])
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


def _frame(order: Order) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])[INPUT_COLUMNS]


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    cfg = json.load(open("models/rag_config.json"))
    return {
        "eta_model": {"name": type(STATE["eta"].named_steps["model"]).__name__, "version": STATE["eta_version"],
                      "input_features": INPUT_COLUMNS, "engineered_features": FEATURES},
        "cancel_model": {"name": type(STATE["cancel"].named_steps["model"]).__name__, "version": STATE["cancel_version"],
                         "input_features": INPUT_COLUMNS, "engineered_features": FEATURES, "threshold": STATE["threshold"]},
        "support_assistant": {"retriever": cfg["retriever"], "similarity_threshold": cfg["threshold"],
                              "embedder": cfg["embedder"], "llm": cfg["llm"]},
        "metrics": STATE["monitor"].snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(order: Order):
    t0 = time.perf_counter()
    try:
        eta = float(STATE["eta"].predict(_frame(order))[0])
    except Exception as exc:  # pragma: no cover - defensive
        STATE["monitor"].record_error()
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    band = "short" if order.distance_km <= 3 else "medium" if order.distance_km <= 7 else "long"
    STATE["monitor"].log_prediction("/predict/eta", STATE["eta_version"], round(eta, 4),
                                    {"kind": "residual_std_min", "value": round(STATE["eta_unc"][band], 3)},
                                    (time.perf_counter() - t0) * 1000)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    t0 = time.perf_counter()
    try:
        p = float(STATE["cancel"].predict_proba(_frame(order))[0, 1])
    except Exception as exc:  # pragma: no cover - defensive
        STATE["monitor"].record_error()
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    flag = int(p >= STATE["threshold"])
    STATE["monitor"].log_prediction("/predict/cancel-risk", STATE["cancel_version"], {"probability": round(p, 6), "flag": flag},
                                    {"kind": "max_class_probability", "value": round(max(p, 1 - p), 4)},
                                    (time.perf_counter() - t0) * 1000, flagged=bool(flag))
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(q: Question):
    from app.assistant import REFUSAL, ask
    t0 = time.perf_counter()
    try:
        res = ask(q.message)
    except Exception:
        # e.g. the Chroma store has not been built (it is gitignored): refuse safely
        STATE["monitor"].record_error()
        res = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": {"error": "retrieval index unavailable"}}
    STATE["monitor"].log_prediction("/support/ask", "assistant:" + json.load(open("models/rag_config.json"))["llm"],
                                    {"refused": res["refused"], "sources": res["sources"]},
                                    {"kind": "top_similarity", "value": res["guardrails"].get("top_similarity")},
                                    (time.perf_counter() - t0) * 1000)
    return res
