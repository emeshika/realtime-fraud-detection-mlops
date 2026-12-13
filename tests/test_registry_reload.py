from concurrent.futures import ThreadPoolExecutor

import mlflow
import pandas as pd
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from api import app as api
from scripts.reload_check import SAMPLE
from src.train import build_preprocessor, load_config


def test_reload_swaps_models_from_a_real_registry(monkeypatch, tmp_path):
    tracking_uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.setattr(api, "TRACKING_URI", tracking_uri)
    monkeypatch.setattr(api, "POLL_SECONDS", 3600)
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment_id = client.create_experiment(
            "reload", artifact_location=(tmp_path / "artifacts").as_uri(),
        )
        features = pd.DataFrame([dict(SAMPLE, amount=n) for n in (10, 20, 100, 200)])
        cfg = load_config()
        versions = []
        for estimator, threshold in [(LogisticRegression(), 0.4), (DecisionTreeClassifier(), 0.8)]:
            model = Pipeline([("prep", build_preprocessor(cfg)), ("classifier", estimator)])
            model.fit(features, [0, 0, 1, 1])
            with mlflow.start_run(experiment_id=experiment_id):
                logged = mlflow.sklearn.log_model(
                    model, name="model", pip_requirements=[], serialization_format="cloudpickle",
                )
                version = mlflow.register_model(
                    logged.model_uri, api.MODEL_NAME, tags={"decision_threshold": str(threshold)},
                )
                versions.append(str(version.version))

        client.set_registered_model_alias(api.MODEL_NAME, api.MODEL_ALIAS, versions[0])
        with TestClient(api.app) as http, ThreadPoolExecutor(max_workers=3) as executor:
            first = http.post("/predict", json=SAMPLE)
            client.set_registered_model_alias(api.MODEL_NAME, api.MODEL_ALIAS, versions[1])
            requests = [executor.submit(http.post, "/predict", json=SAMPLE) for _ in range(8)]
            reload = http.post("/reload")
            assert reload.status_code == 200
            assert reload.json()["result"] == "loaded"
            assert http.get("/model-info").json()["model_version"] == versions[1]
            last = http.post("/predict", json=SAMPLE)

            assert first.json()["model_version"] == versions[0]
            assert last.json()["model_version"] == versions[1]
            expected = dict(zip(versions, (0.4, 0.8)))
            for response in [first, *(request.result() for request in requests), last]:
                assert response.status_code == 200
                prediction = response.json()
                assert prediction["threshold"] == expected[prediction["model_version"]]
    finally:
        mlflow.set_tracking_uri(previous_uri)
