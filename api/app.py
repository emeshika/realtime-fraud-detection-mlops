"""Fraud detection API (FastAPI).

Serves the 'champion' model from the MLflow model registry and picks up a new
champion automatically (no restart) by polling the registry.

Run from the repository root:
    uvicorn api.app:app --port 8000
"""
import logging
import os
from contextlib import asynccontextmanager
from secrets import compare_digest

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from api.model_manager import ModelManager, make_mlflow_backend

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("api")

# Settings come from environment variables (defaults match config/config.yaml).
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.environ.get("MODEL_NAME", "fraud-detector")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
POLL_SECONDS = float(os.environ.get("MODEL_POLL_SECONDS", "10"))
THRESHOLD = float(os.environ.get("FRAUD_THRESHOLD", "0.5"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_version, load = make_mlflow_backend(TRACKING_URI, MODEL_NAME, MODEL_ALIAS, THRESHOLD)
    manager = ModelManager(get_version, load, poll_seconds=POLL_SECONDS)
    app.state.manager = manager
    result = manager.refresh()  # try to load the champion at startup; never crash if missing
    logger.info("Initial model load: %s", result)
    manager.start()
    yield
    manager.stop()


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Scores transactions with the current champion model from the MLflow registry.",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionInput(BaseModel):
    amount: float = Field(gt=0, le=1_000_000)
    transaction_hour: int = Field(ge=0, le=23)
    merchant_category: str = Field(min_length=1)
    foreign_transaction: int = Field(ge=0, le=1)
    location_mismatch: int = Field(ge=0, le=1)
    device_trust_score: int = Field(ge=0, le=100)
    velocity_last_24h: int = Field(ge=0)
    cardholder_age: int = Field(ge=18, le=120)


@app.get("/health")
def health(request: Request):
    """Liveness: the API process is up. Also reports which model version is serving."""
    status = request.app.state.manager.status()
    status["model_name"] = status["model_name"] or MODEL_NAME
    return {"status": "ok", **status}


@app.get("/ready")
def ready(request: Request):
    """Readiness: 200 only when a model is loaded."""
    status = request.app.state.manager.status()
    if not status["model_loaded"]:
        raise HTTPException(status_code=503, detail="No model loaded yet.")
    return status


@app.post("/predict")
def predict(transaction: TransactionInput, request: Request):
    loaded = request.app.state.manager.current  # read once: stays consistent during a swap
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail="No model loaded yet. Train and register a champion model first.",
        )
    row = pd.DataFrame([transaction.model_dump()])
    try:
        probability = float(loaded.model.predict_proba(row)[0][1])
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.")
    return {
        "is_fraud": int(probability >= loaded.metadata.threshold),
        "fraud_probability": round(probability, 4),
        "threshold": loaded.metadata.threshold,
        "model_name": loaded.metadata.model_name,
        "model_version": loaded.version,
    }


@app.get("/model-info")
def model_info(request: Request):
    loaded = request.app.state.manager.current
    if loaded is None:
        raise HTTPException(status_code=503, detail="No model loaded yet.")
    return loaded.info()


@app.post("/reload")
def reload_model(request: Request):
    """Check the registry now instead of waiting for the next poll."""
    token = os.environ.get("RELOAD_TOKEN")
    supplied = request.headers.get("X-Reload-Token", "")
    if token and not compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Invalid reload token.")
    manager = request.app.state.manager
    result = manager.refresh()
    return {"result": result, **manager.status()}
