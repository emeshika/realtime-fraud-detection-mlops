from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import MODEL_NAME, app
from api.model_manager import LoadedModel, ModelManager, ModelMetadata, make_mlflow_backend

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


def client_with(model=None, version="7", metadata=None, manager=None):
    """TestClient without running the real lifespan (no MLflow needed)."""
    manager = manager or ModelManager(lambda: None, lambda v: None)
    if model is not None:
        manager._current = LoadedModel(
            model=model, version=version, loaded_at=0.0,
            metadata=metadata or ModelMetadata(threshold=0.5, model_name=MODEL_NAME),
        )
    app.state.manager = manager
    return TestClient(app)


def test_health_is_up_even_without_model():
    r = client_with().get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False
    assert r.json()["model_name"] == MODEL_NAME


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
    assert body["model_name"] == MODEL_NAME


def test_low_probability_is_not_fraud():
    body = client_with(FakeModel(0.1)).post("/predict", json=VALID).json()
    assert body["is_fraud"] == 0


def test_invalid_input_is_rejected():
    bad = dict(VALID, transaction_hour=25)
    assert client_with(FakeModel(0.9)).post("/predict", json=bad).status_code == 422


def test_model_info_requires_loaded_model():
    assert client_with().get("/model-info").status_code == 503


def test_model_info_and_prediction_use_loaded_version_metadata():
    metadata = ModelMetadata(
        model_name="detector", run_id="run-7", alias="champion", threshold=0.8,
        train_data_sha256="fingerprint", val_pr_auc=0.71,
    )
    client = client_with(FakeModel(0.7), metadata=metadata)

    assert client.get("/model-info").json() == {
        "model_name": "detector", "model_version": "7", "run_id": "run-7",
        "alias": "champion", "threshold": 0.8, "train_data_sha256": "fingerprint",
        "val_pr_auc": 0.71, "loaded_at": "1970-01-01T00:00:00+00:00",
    }
    assert client.get("/health").json()["model_name"] == "detector"
    prediction = client.post("/predict", json=VALID).json()
    assert prediction["threshold"] == 0.8
    assert prediction["is_fraud"] == 0


@pytest.mark.parametrize("tags, threshold", [
    ({}, 0.65),
    ({"decision_threshold": "nan"}, 0.65),
    ({"decision_threshold": "0"}, 0.0),
])
def test_backend_threshold_fallback_and_missing_legacy_metadata(monkeypatch, tags, threshold):
    fake = SimpleNamespace(
        get_registered_model=lambda name: SimpleNamespace(aliases={"Champion": 7}),
        get_model_version=lambda name, version: SimpleNamespace(
            name=name, run_id=None, tags=tags,
        ),
    )
    monkeypatch.setattr("mlflow.set_tracking_uri", lambda uri: None)
    monkeypatch.setattr("mlflow.tracking.MlflowClient", lambda **kwargs: fake)
    monkeypatch.setattr("mlflow.sklearn.load_model", lambda uri: FakeModel(0.6))
    manager = ModelManager(*make_mlflow_backend("unused", "detector", "Champion", 0.65))
    assert manager.refresh() == "loaded"
    client = client_with(manager=manager)

    info = client.get("/model-info").json()
    assert info["alias"] == "Champion"
    assert info["threshold"] == threshold
    assert info["run_id"] is info["train_data_sha256"] is info["val_pr_auc"] is None
    prediction = client.post("/predict", json=VALID).json()
    assert prediction["threshold"] == threshold
    assert prediction["is_fraud"] == int(0.6 >= threshold)


def test_reload_token_protects_refresh(monkeypatch):
    client = client_with()
    monkeypatch.setenv("RELOAD_TOKEN", "test-value")
    assert client.post("/reload").status_code == 401
    assert client.post("/reload", headers={"X-Reload-Token": "wrong"}).status_code == 401
    assert app.state.manager.last_check is None
    authorized = client.post("/reload", headers={"X-Reload-Token": "test-value"})
    assert authorized.status_code == 200
    assert authorized.json()["result"] == "no_champion"


def test_reload_remains_open_when_token_unset(monkeypatch):
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    response = client_with().post("/reload")
    assert response.status_code == 200
    assert response.json()["result"] == "no_champion"
