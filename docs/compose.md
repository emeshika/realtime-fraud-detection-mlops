# Docker Compose demo

This stack runs MLflow, FastAPI, and Airflow on one machine. Airflow uses
its standalone mode with a SQLite metadata database and a local executor,
so the demo runs without a separate database or worker service. Its named
volume also holds the generated sign-in state. MLflow uses a separate SQLite
database and serves model artifacts over HTTP. The API and Airflow images
install the same Python requirements for training and serving.

## Start from PowerShell

Run Docker Desktop with Linux containers selected. Use a fresh PowerShell terminal from the repository root to avoid inheriting local-demo environment overrides. Then
run the following. The built-in settings are for a local demo. To change ports,
the Airflow username, or the reload token, copy `.env.example` to `.env` and edit it.

```powershell
docker version
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

Expected services are `mlflow`, `api`, and `airflow`, all marked healthy.
The API liveness check can pass before the first model is trained.
Use `/ready` to check that a champion has loaded.

| Service | Default local address |
| --- | --- |
| MLflow | http://127.0.0.1:5000 |
| FastAPI Swagger UI | http://127.0.0.1:8000/docs |
| Airflow | http://127.0.0.1:8080 |

Sign in to the Airflow UI as `admin` by default. Airflow generates the
password on first startup. If needed, read it locally from the container.

```powershell
docker compose exec airflow cat /var/lib/airflow/simple_auth_manager_passwords.json.generated
```

## Run both branches

In Airflow, open `fraud_detection_pipeline`, unpause it, and trigger a run
with `{"inject_drift": false, "seed": 43}`. Wait for the run to finish
before triggering another with `{"inject_drift": true, "seed": 43}`.

- The clean run should reach `smoke_test`. MLflow should show two candidate
  runs, and the API should return a model from `/model-info`.
- The drifted run should finish through `reject_batch`. Tasks on the training
  branch should be skipped. MLflow should show a `rejected_batch` run with its
  report artifact.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/model-info
New-Item -ItemType Directory -Force reports | Out-Null
docker compose cp airflow:/opt/fraud/reports/. ./reports/
docker compose run --rm --no-deps airflow bash -c "python -m pytest -q tests/test_dag.py"
docker compose down
```

`docker compose down` preserves named volumes. Each Airflow run stores its
reference, pool, and split files on the data volume and its HTML report on
the reports volume. Candidate runs and registered artifacts remain in
MLflow's volume.

For development without containers, use the [local drift demo](phase-3.md)
with a Python virtual environment. The MLflow server and FastAPI can still
run directly from PowerShell.
