from pathlib import Path

import mlflow
import pandas as pd
import pytest

from src import workflow
from src.generate_data import generate_batch


def test_gate_bootstraps_reference_and_pool_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FRAUD_REPORT_DIR", str(tmp_path / "reports"))
    cfg = workflow.pipeline_config()
    cfg["data"]["raw_path"] = str(tmp_path / "missing.csv")
    monkeypatch.setattr(workflow, "pipeline_config", lambda: cfg)
    monkeypatch.setattr(workflow, "generate", lambda: generate_batch(42, n_rows=1500))
    monkeypatch.setattr(workflow, "generate_batch", lambda seed, **kwargs: generate_batch(
        seed, n_rows=1500, **kwargs
    ))
    good = workflow.check_batch(workflow.validate_batch(workflow.create_batch("clean", 43, False)))
    assert good["passed"]
    assert Path(good["report_path"]).is_file()
    first = workflow.append_batch(good)
    repeat = workflow.check_batch(workflow.validate_batch(workflow.create_batch("repeat", 43, False)))
    second = workflow.append_batch(repeat)
    assert len(pd.read_csv(first)) == len(pd.read_csv(second)) == 3000

    bad = workflow.check_batch(workflow.validate_batch(workflow.create_batch("drifted", 44, True)))
    assert not bad["passed"]
    assert Path(bad["report_path"]).is_file()
    with pytest.raises(ValueError, match="accepted batches"):
        workflow.append_batch(bad)
    assert len(pd.read_csv(Path(good["root"]) / "training_pool.csv")) == 3000


def test_rejection_logs_report_without_a_training_run(monkeypatch, tmp_path):
    tracking_uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workflow, "pipeline_config", lambda: {
        "mlflow": {"tracking_uri": tracking_uri, "experiment_name": "test-rejection"}
    })
    mlflow.tracking.MlflowClient(tracking_uri).create_experiment(
        "test-rejection", artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    report = tmp_path / "report.html"
    report.write_text("<html>drift</html>", encoding="utf-8")
    workflow.record_rejection({
        "seed": 43,
        "run_id": "drifted",
        "report_path": str(report),
        "failed_checks": [{"name": "Feature Drift", "values": {"amount": 0.7}}],
    })
    runs = mlflow.search_runs(experiment_names=["test-rejection"])
    assert runs["tags.mlflow.runName"].tolist() == ["rejected_batch"]
    assert runs["tags.drift_gate"].tolist() == ["rejected"]
    files = mlflow.tracking.MlflowClient().list_artifacts(runs.iloc[0].run_id, "drift")
    assert {file.path for file in files} == {"drift/report.html"}
