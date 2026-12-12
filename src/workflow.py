"""File, registry, and HTTP operations shared by the retraining tasks."""
import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import mlflow
import pandas as pd
import requests
from mlflow.tracking import MlflowClient

from monitoring.validation import run_drift_check
from src.data_pipeline import clean_data, load_config, save_splits, split_data, validate_data
from src.generate_data import SEED, generate, generate_batch
from src.train import (
    TrainingOptions, configure_tracking, feature_columns, get_champion_version, promote_logged_candidate,
    registry_settings, train_candidate,
)

logger = logging.getLogger(__name__)


def pipeline_config():
    return load_config(os.environ.get("FRAUD_CONFIG_PATH", "config/config.yaml"))


def write_csv(frame, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        frame.to_csv(temporary, index=False)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def create_batch(run_id, seed, inject_drift):
    run_key = hashlib.sha256(run_id.encode()).hexdigest()
    if seed is None:
        seed = int(run_key[:8], 16) + SEED + 1
    root = Path(os.environ.get("FRAUD_DATA_DIR", "data/airflow"))
    path = root / "runs" / run_key / "batch.csv"
    batch = generate_batch(seed, inject_drift=inject_drift)
    if seed != SEED:
        batch["transaction_id"] = f"batch-{seed}-" + batch["transaction_id"]
    write_csv(batch, path)
    return {"path": str(path), "root": str(root), "run_id": run_id, "seed": seed}


def validate_batch(batch):
    validate_data(pd.read_csv(batch["path"]), pipeline_config())
    return batch


def check_batch(batch):
    cfg = pipeline_config()
    reference = Path(batch["root"]) / "reference.csv"
    if not reference.exists():
        initial = Path(cfg["data"]["raw_path"])
        frame = pd.read_csv(initial) if initial.is_file() else generate()
        validate_data(frame, cfg)
        reference_ids = pd.Series([f"reference-{i}" for i in range(len(frame))], index=frame.index)
        frame["transaction_id"] = frame.get("transaction_id", reference_ids).fillna(reference_ids)
        write_csv(frame, reference)

    result = run_drift_check(
        pd.read_csv(reference), pd.read_csv(batch["path"]), config=cfg,
        report_dir=os.environ.get("FRAUD_REPORT_DIR"),
    )
    return {
        **batch,
        "passed": result.passed,
        "failed_checks": json.loads(json.dumps([asdict(check) for check in result.failed_checks], default=str)),
        "report_path": str(result.report_path),
    }


def record_rejection(gate):
    logger.warning("Rejected batch seed %s. Checks: %s. Report: %s",
                   gate["seed"], gate["failed_checks"], gate["report_path"])
    cfg = pipeline_config()
    configure_tracking(cfg)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="rejected_batch", tags={
        "drift_gate": "rejected",
        "airflow_run_id": gate["run_id"],
    }):
        mlflow.log_param("batch_seed", gate["seed"])
        mlflow.set_tag("failed_checks", ", ".join(check["name"] for check in gate["failed_checks"]))
        mlflow.log_dict({"failed_checks": gate["failed_checks"]}, "failed-checks.json")
        mlflow.log_artifact(gate["report_path"], "drift")


def append_batch(gate):
    if not gate["passed"]:
        raise ValueError("Only accepted batches can enter the training pool")
    root = Path(gate["root"])
    snapshot = Path(gate["path"]).with_name("pool.csv")
    if not snapshot.exists():
        pool_path = root / "training_pool.csv"
        existing = pool_path if pool_path.exists() else root / "reference.csv"
        pool = pd.concat([pd.read_csv(existing), pd.read_csv(gate["path"])], ignore_index=True)
        pool = pool.drop_duplicates(subset="transaction_id", keep="first")
        write_csv(pool, pool_path)
        write_csv(pool, snapshot)
    return str(snapshot)


def split_pool(snapshot):
    cfg = pipeline_config()
    frame = clean_data(pd.read_csv(snapshot), cfg)
    directory = Path(snapshot).with_name("splits")
    save_splits(*split_data(frame, cfg), directory)
    return str(directory)


def fit_candidates(split_directory):
    cfg = pipeline_config()
    candidates = [
        train_candidate(TrainingOptions(model), cfg, split_directory)
        for model in ("random_forest", "logistic_regression")
    ]
    return {"split_directory": split_directory, "candidates": candidates}


def select_champion(trained):
    cfg = pipeline_config()
    best = max(trained["candidates"], key=lambda candidate: candidate["val_pr_auc"])
    decision, reason = promote_logged_candidate(best, cfg, trained["split_directory"])
    if decision == "error":
        raise RuntimeError(reason)
    client = MlflowClient()
    settings = registry_settings(cfg)
    name = settings["registered_model_name"]
    version = get_champion_version(client, name, settings["champion_alias"])
    if version is None:
        raise RuntimeError("No champion is registered for the API smoke test")
    return {"model_name": name, "model_version": version, "promotion": decision}


def api_request(method, path, **kwargs):
    base = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
    response = requests.request(method, f"{base}{path}", timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


def refresh_api(champion):
    token = os.environ.get("RELOAD_TOKEN")
    headers = {"X-Reload-Token": token} if token else {}
    result = api_request("POST", "/reload", headers=headers)
    if result["result"] not in {"loaded", "unchanged"}:
        raise RuntimeError(f"API reload failed: {result['result']}")
    if result["model_version"] != champion["model_version"]:
        raise RuntimeError("API did not load the expected champion version")
    return champion


def check_prediction(champion):
    info = api_request("GET", "/model-info")
    sample = generate(n_rows=1)[feature_columns(pipeline_config())].iloc[0].to_dict()
    prediction = api_request("POST", "/predict", json=sample)
    for payload in (info, prediction):
        if any(payload[field] != champion[field] for field in ("model_name", "model_version")):
            raise RuntimeError("API smoke test observed an unexpected champion")
    logger.info("Serving champion %s v%s. Sample fraud probability: %s",
                info["model_name"], info["model_version"], prediction["fraud_probability"])
    return prediction
