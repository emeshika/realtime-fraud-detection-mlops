import numpy as np
from fastapi.testclient import TestClient

from api.app import app
from api.model_manager import LoadedModel, ModelManager

VALID = {
    "amount": 250.0, "transaction_hour": 3, "merchant_category": "electronics",
    "foreign_transaction": 1, "location_mismatch": 1, "device_trust_score": 20,
    "velocity_last_24h": 5, "cardholder_age": 30,
}


class FakeModel:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, df):
        return np.array([[1 - self.p, self.p]] * len(df))


def client_with(model=None, version="7"):
    """TestClient without running the real lifespan (no MLflow needed)."""
    manager = ModelManager(lambda: None, lambda v: None)
    if model is not None:
        manager._current = LoadedModel(model=model, version=version, loaded_at=0.0)
    app.state.manager = manager
    return TestClient(app)


def test_health_is_up_even_without_model():
    r = client_with().get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


def test_ready_is_503_without_model():
    assert client_with().get("/ready").status_code == 503


def test_predict_is_503_without_model():
    assert client_with().post("/predict", json=VALID).status_code == 503


def test_predict_returns_score_and_model_version():
    r = client_with(FakeModel(0.9), version="3").post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["is_fraud"] == 1
    assert body["fraud_probability"] == 0.9
    assert body["model_version"] == "3"


def test_low_probability_is_not_fraud():
    body = client_with(FakeModel(0.1)).post("/predict", json=VALID).json()
    assert body["is_fraud"] == 0


def test_invalid_input_is_rejected():
    bad = dict(VALID, transaction_hour=25)
    assert client_with(FakeModel(0.9)).post("/predict", json=bad).status_code == 422
