"""Weekly synthetic fraud retraining with a Deepchecks branch."""
from datetime import datetime, timezone

from airflow.sdk import Param, dag, get_current_context, task


@dag(
    dag_id="fraud_detection_pipeline",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    params={
        "inject_drift": Param(False, type="boolean"),
        "seed": Param(None, type=["null", "integer"], minimum=0),
    },
)
def fraud_pipeline():
    @task
    def generate_batch():
        from src.workflow import create_batch

        context = get_current_context()
        params = context["params"]
        return create_batch(context["run_id"], params["seed"], params["inject_drift"])

    @task
    def validate_schema(batch):
        from src.workflow import validate_batch

        return validate_batch(batch)

    @task.branch
    def drift_gate(batch):
        from src.workflow import check_batch

        result = check_batch(batch)
        get_current_context()["ti"].xcom_push(key="gate_result", value=result)
        return "append_to_training_pool" if result["passed"] else "reject_batch"

    @task
    def reject_batch(gate):
        from src.workflow import record_rejection

        record_rejection(gate)

    @task
    def append_to_training_pool(gate):
        from src.workflow import append_batch

        return append_batch(gate)

    @task
    def prepare_splits(snapshot):
        from src.workflow import split_pool

        return split_pool(snapshot)

    @task
    def train_candidates(split_directory):
        from src.workflow import fit_candidates

        return fit_candidates(split_directory)

    @task
    def promote_if_better(trained):
        from src.workflow import select_champion

        return select_champion(trained)

    @task
    def reload_api(champion):
        from src.workflow import refresh_api

        return refresh_api(champion)

    @task
    def smoke_test(champion):
        from src.workflow import check_prediction

        return check_prediction(champion)

    branch = drift_gate(validate_schema(generate_batch()))
    gate = branch["gate_result"]
    reject_batch(gate)
    snapshot = append_to_training_pool(gate)
    candidates = train_candidates(prepare_splits(snapshot))
    smoke_test(reload_api(promote_if_better(candidates)))


dag = fraud_pipeline()
