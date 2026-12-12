"""FastAPI service: ``uvicorn churn_intel.serving.api:app``.

* ``GET  /health``         - process is alive
* ``GET  /ready``          - models loaded (503 until then; used by the Docker HEALTHCHECK)
* ``GET  /model-info``     - champion, features, training cutoffs, test metrics
* ``POST /predict``        - score 1..1000 customers from raw features (+ optional sequences)
* ``GET  /customers/{id}`` - score a customer from the latest snapshot bundled with the model
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_intel.config import ROOT, load_params
from churn_intel.evaluation.business import Economics
from churn_intel.serving.predictor import ChurnPredictor

log = logging.getLogger(__name__)
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
STATE: dict[str, Any] = {}


class Customer(BaseModel):
    features: dict[str, float | None] = Field(
        ..., description="Raw feature values by name (see /model-info). Missing ones are imputed."
    )
    sequence: list[list[float]] | None = Field(
        None,
        description="12 x 4 monthly activity, oldest first: [revenue, orders, quantity, returns]",
    )


class PredictRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


class Driver(BaseModel):
    feature: str
    value: float
    shap: float


class PredictionOut(BaseModel):
    churn_probability: float
    model: str
    expected_value_at_stake: float
    expected_campaign_profit: float
    recommend_contact: bool
    top_drivers: list[Driver]
    warnings: list[str]


class PredictResponse(BaseModel):
    predictions: list[PredictionOut]


def _load() -> None:
    params = load_params()
    STATE["predictor"] = ChurnPredictor(MODELS_DIR, Economics.from_cfg(params.business))
    metrics_path = MODELS_DIR / "metrics.json"
    STATE["metrics"] = json.loads(metrics_path.read_text("utf-8")) if metrics_path.exists() else {}
    snap = MODELS_DIR / "latest_snapshot.parquet"
    if snap.exists():
        STATE["snapshot"] = pd.read_parquet(snap).set_index("customer_id")
        STATE["snapshot_seq"] = np.load(MODELS_DIR / "latest_sequences.npz")["seq"]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        _load()
    except FileNotFoundError as exc:  # keep /health alive so the orchestrator sees *why*
        log.error("model artifacts missing: %s", exc)
    yield
    STATE.clear()


app = FastAPI(title="Customer Churn Intelligence API", version="1.0.0", lifespan=lifespan)


def _predictor() -> ChurnPredictor:
    if "predictor" not in STATE:
        raise HTTPException(503, "model not loaded")
    return STATE["predictor"]  # type: ignore[no-any-return]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    _predictor()
    return {"status": "ready"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    pred = _predictor()
    test = STATE["metrics"].get("test", {}).get(pred.champion, {})
    return {
        "champion": pred.champion,
        "features": pred.features,
        "sequence_shape": list(pred.seq_shape),
        "trained_on_cutoffs": pred.meta["trained_on_cutoffs"],
        "test_metrics": {k: test[k] for k in ("pr_auc", "roc_auc", "brier") if k in test},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    pred = _predictor()
    seqs = [c.sequence for c in req.customers]
    if any(s is None for s in seqs) and not all(s is None for s in seqs):
        raise HTTPException(422, "give a sequence for all customers in a batch or for none")
    try:
        out = pred.predict(
            [c.features for c in req.customers],
            None if seqs[0] is None else seqs,  # type: ignore[arg-type]
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return PredictResponse(predictions=[PredictionOut(**asdict(p)) for p in out])


@app.get("/customers/{customer_id}", response_model=PredictionOut)
def score_customer(customer_id: int) -> PredictionOut:
    pred = _predictor()
    snap: pd.DataFrame | None = STATE.get("snapshot")
    if snap is None or customer_id not in snap.index:
        raise HTTPException(404, "customer not in the latest snapshot")
    row = snap.loc[customer_id, pred.features].astype(float)
    pos = int(np.flatnonzero(snap.index == customer_id)[0])
    raw_seq = np.expm1(STATE["snapshot_seq"][pos : pos + 1])  # stored log1p -> raw
    record = {str(k): None if v != v else float(v) for k, v in row.to_dict().items()}  # NaN -> None
    p = pred.predict([record], raw_seq.tolist())[0]
    return PredictionOut(**asdict(p))
