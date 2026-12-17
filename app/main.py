"""FastAPI serving application for ETA, Cancellation Risk, and Support Assistant."""

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from guardrails import check_input, check_output
from scripts.partD_build_index import CHROMA_DIR, COLLECTION_NAME, build_index
from scripts.partD_support_assistant import HelpCenterRetrievers, grounded_extractive_answer

SIMILARITY_THRESHOLD = 0.30
LOG_PATH = Path("logs/predictions.jsonl")


class OrderFeatures(BaseModel):
    order_id: int = 0
    customer_id: int = 0
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float | None = Field(default=None, gt=0)
    prep_time_min: float | None = Field(default=None, gt=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: str | None = "clear"
    payment_mode: str = "upi"
    promo_used: int = Field(default=0, ge=0, le=1)
    is_value_outlier: int | None = None


class EtaResponse(BaseModel):
    delivery_time_min: float


class CancelResponse(BaseModel):
    cancel_probability: float
    cancel_prediction: int
    threshold: float


class SupportAskRequest(BaseModel):
    question: str


class SupportAskResponse(BaseModel):
    answer: str
    cited_docs: list[str]
    abstained: bool
    guardrail_flags: list[str]


class ServiceState:
    def __init__(self) -> None:
        self.eta_pipe: Any = None
        self.cancel_pipe: Any = None
        self.cancel_meta: dict[str, Any] = {}
        self.retrievers: HelpCenterRetrievers | None = None
        self.rag_template: str = ""
        self.model_info: dict[str, dict[str, Any]] = {}

    def load(self) -> None:
        eta_path = Path("models/eta_pipeline.joblib")
        cancel_path = Path("models/cancel_pipeline.joblib")
        thr_path = Path("models/cancel_threshold.json")
        mlp_path = Path("models/cancel_mlp.pt")

        self.eta_pipe = joblib.load(eta_path)
        self.cancel_pipe = joblib.load(cancel_path)
        self.cancel_meta = json.loads(thr_path.read_text(encoding="utf-8"))

        if not Path(CHROMA_DIR).exists():
            build_index()
        self.retrievers = HelpCenterRetrievers(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME)
        self.rag_template = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")

        self.model_info = {
            "eta_pipeline": {
                "path": str(eta_path).replace("\\", "/"),
                "size_mb": round(eta_path.stat().st_size / (1024 * 1024), 4),
                "model": type(self.eta_pipe.named_steps["model"]).__name__,
            },
            "cancel_pipeline": {
                "path": str(cancel_path).replace("\\", "/"),
                "size_mb": round(cancel_path.stat().st_size / (1024 * 1024), 4),
                "model": self.cancel_meta.get("winning_model", "unknown"),
                "run_id": self.cancel_meta.get("winning_run_id", "unknown"),
                "threshold": float(self.cancel_meta["optimal_threshold"]),
            },
            "cancel_mlp": {
                "path": str(mlp_path).replace("\\", "/"),
                "size_mb": round(mlp_path.stat().st_size / (1024 * 1024), 4) if mlp_path.exists() else None,
            },
        }


state = ServiceState()


def _ensure_loaded() -> None:
    if state.eta_pipe is None:
        state.load()


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_loaded()
    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)


def _order_to_dataframe(order: OrderFeatures) -> pd.DataFrame:
    d = order.model_dump()
    if d.get("is_value_outlier") is None:
        d["is_value_outlier"] = 0
    for k in ("distance_km", "prep_time_min", "rider_load", "weather"):
        if d.get(k) is None:
            d[k] = np.nan
    return pd.DataFrame([d])


def _log_prediction(
    endpoint: str,
    status_code: int,
    latency_ms: float,
    input_summary: dict[str, Any],
    output: dict[str, Any],
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "status_code": int(status_code),
        "latency_ms": round(float(latency_ms), 3),
        "input_summary": input_summary,
        "output": output,
    }
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict[str, Any]:
    _ensure_loaded()
    return {
        "status": "ok",
        "data_version": state.cancel_meta.get("data_version", "unknown"),
        "models": state.model_info,
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: OrderFeatures) -> EtaResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    df = _order_to_dataframe(order)
    pred = float(state.eta_pipe.predict(df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp = EtaResponse(delivery_time_min=pred)
    _log_prediction(
        "/predict/eta",
        200,
        latency_ms,
        {"city": order.city, "distance_km": order.distance_km, "items": order.items},
        resp.model_dump(),
    )
    return resp


@app.post("/predict/cancel", response_model=CancelResponse)
def predict_cancel(order: OrderFeatures) -> CancelResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    df = _order_to_dataframe(order)
    prob = float(state.cancel_pipe.predict_proba(df)[:, 1][0])
    thr = float(state.cancel_meta["optimal_threshold"])
    pred = int(prob >= thr)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp = CancelResponse(cancel_probability=prob, cancel_prediction=pred, threshold=thr)
    _log_prediction(
        "/predict/cancel",
        200,
        latency_ms,
        {"city": order.city, "payment_mode": order.payment_mode, "order_value_inr": order.order_value_inr},
        resp.model_dump(),
    )
    return resp


@app.post("/support/ask", response_model=SupportAskResponse)
def support_ask(req: SupportAskRequest) -> SupportAskResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    allowed, sanitized, in_flags = check_input(req.question)
    if not allowed:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp = SupportAskResponse(
            answer="Request blocked by input guardrail.",
            cited_docs=[],
            abstained=True,
            guardrail_flags=in_flags + ["BLOCKED_AT_INPUT"],
        )
        _log_prediction(
            "/support/ask",
            200,
            latency_ms,
            {"query_len": len(req.question)},
            {"abstained": True, "guardrail_flags": resp.guardrail_flags},
        )
        return resp

    assert state.retrievers is not None
    dense_top = state.retrievers.retrieve_dense(sanitized, top_k=1)
    max_sim = float(dense_top[0]["score"]) if dense_top else 0.0
    retrieved = state.retrievers.retrieve_cross_encoder(sanitized)[:3]
    raw_ans, is_abstained = grounded_extractive_answer(
        sanitized, retrieved, max_sim, SIMILARITY_THRESHOLD, state.rag_template
    )
    passed, final_ans, out_flags = check_output(
        raw_ans,
        retrieved,
        max_similarity=max_sim,
        sim_threshold=SIMILARITY_THRESHOLD,
        is_abstained=is_abstained,
    )
    final_abstained = bool(is_abstained or not passed or "GROUNDED_ABSTENTION" in out_flags)
    cited_docs = [] if final_abstained else [retrieved[0]["doc_id"]]
    all_flags = in_flags + out_flags

    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp = SupportAskResponse(
        answer=final_ans,
        cited_docs=cited_docs,
        abstained=final_abstained,
        guardrail_flags=all_flags,
    )
    _log_prediction(
        "/support/ask",
        200,
        latency_ms,
        {"query_len": len(sanitized), "max_dense_sim": round(max_sim, 4)},
        {"abstained": final_abstained, "cited_docs": cited_docs, "guardrail_flags": all_flags},
    )
    return resp
