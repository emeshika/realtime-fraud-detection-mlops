import pytest

pytest.importorskip("airflow")

from dags.fraud_pipeline import dag


def test_weekly_dag_graph():
    assert dag.dag_id == "fraud_detection_pipeline"
    assert dag.timetable.summary in {"@weekly", "0 0 * * 0"}
    assert not dag.catchup
    assert dag.max_active_runs == 1
    assert dag.params["inject_drift"] is False
    assert dag.params["seed"] is None
    assert all(task.retries == 1 for task in dag.tasks)
    assert {task.task_id: task.downstream_task_ids for task in dag.tasks} == {
        "generate_batch": {"validate_schema"},
        "validate_schema": {"drift_gate"},
        "drift_gate": {"reject_batch", "append_to_training_pool"},
        "reject_batch": set(),
        "append_to_training_pool": {"prepare_splits"},
        "prepare_splits": {"train_candidates"},
        "train_candidates": {"promote_if_better"},
        "promote_if_better": {"reload_api"},
        "reload_api": {"smoke_test"},
        "smoke_test": set(),
    }
