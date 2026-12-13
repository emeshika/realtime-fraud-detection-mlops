# Credit card fraud detection MLOps demo

An MLOps prototype that trains classifiers on synthetic card transactions,
tracks them in MLflow, and serves the registered `champion` through FastAPI.
An Airflow DAG validates new batches weekly and retrains after the drift gate
passes. Model scores describe the simulator and its label generator.

## Architecture

```mermaid
flowchart TD
    G[generate_batch] --> V[validate_schema]
    V --> D{drift_gate}
    D -->|reject| R[reject_batch]
    D -->|accept| P[append_to_training_pool]
    P --> S[prepare_splits]
    S --> T[train_candidates]
    T --> M[promote_if_better]
    M --> L[reload_api]
    L --> X[smoke_test]
    R --> F[(MLflow tracking and registry)]
    T --> F
    M --> F
    F --> A[FastAPI champion]
    L --> A
    X --> A
    D --> H[Deepchecks HTML report]
```

## Data and results

The generator draws 10,000 transactions with seed 42. It samples amounts,
hours, merchant categories, device scores, transaction flags, and other
features. It draws each fraud label from a feature-dependent probability,
including noise. The resulting dataset has **395 frauds (3.95%)**. All
transactions are synthetic.

| Stratified split | Rows | Fraud rows |
| --- | ---: | ---: |
| Training | 7,200 | 284 |
| Validation | 800 | 32 |
| Test | 2,000 | 79 |

The fitted models are a class-weighted Random Forest and Logistic Regression.
Preprocessing is fitted on the training split and packaged with the classifier.
The dummy classifier always returns the training-set fraud rate. Each fitted
model uses the threshold that maximizes validation F1, choosing the highest
threshold on ties. The dummy row below uses a 0.5 cutoff.

Measured with the shared dependency pins on the seed-42 split.

| Model | Validation PR-AUC | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy prior | 0.0400 | 0.5000 | 0.9600 | 0.0000 | 0.0000 | 0.0000 |
| Random Forest | 0.2190 | 0.8203 | 0.9363 | 0.2791 | 0.3750 | 0.3200 |
| Logistic Regression | 0.2544 | 0.8274 | 0.9525 | 0.3846 | 0.3125 | 0.3448 |

| Model | Threshold | Test PR-AUC (95% CI) | Test recall (95% CI) | Precision | ROC-AUC | Accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy prior | 0.5000 | 0.0395 (0.0310–0.0480) | 0.0000 (0.0000–0.0000) | 0.0000 | 0.5000 | 0.9605 | 0.0000 |
| Random Forest | 0.5061 | 0.1691 (0.1215–0.2425) | 0.3038 (0.1999–0.4051) | 0.2667 | 0.8146 | 0.9395 | 0.2840 |
| Logistic Regression | 0.9054 | 0.3030 (0.2166–0.4052) | 0.3038 (0.2027–0.4085) | 0.3871 | 0.8860 | 0.9535 | 0.3404 |

Confidence intervals use 1,000 seeded bootstrap resamples of the 2,000 test
rows, holding the threshold fixed. There were 79 test frauds. The two fitted
models have overlapping PR-AUC intervals and substantially overlapping recall
intervals, so the relative performance remains uncertain on this split.

## Drift, promotion, and reload

- **Drift gate.** Deepchecks checks data integrity and feature drift without
  transaction IDs or fraud labels. A clean 10,000-row batch with seed 43
  passed. The shifted batch with the same seed was rejected on `amount`
  (KS 0.7008) and `merchant_category` (Cramér's V 0.7941). Both configured
  limits were 0.15. The reports are saved under `reports/`.
- **Promotion.** A candidate must beat the dummy baseline on validation
  PR-AUC. It must also exceed the current champion by more than the configured
  margin after the champion is rescored on the same validation split. Registry
  and model-loading errors stop promotion. On the seed-42 demo, Random Forest
  became v1 and Logistic Regression became v2 with a validation PR-AUC gain
  of about 0.0354 at a zero margin. Test results are reporting metrics.
- **Reload.** FastAPI polls the registry, loads the candidate alongside the
  active model, then swaps the model and threshold together. The local
  30-second HTTP demo saw v1 and v2, with **0 failed predictions out of 417**.
  The new version appeared in `/model-info` **8.708 seconds** after the alias
  update started, with the same Uvicorn PID and start time. See the
  [reload demo](docs/hot-reload.md) for replication.

Weekly retraining lives in `fraud_detection_pipeline` inside the Docker
Compose stack. A rejected batch logs a report to MLflow and skips training,
promotion, and reload.

## Run from a clean clone in PowerShell

### A. Local Python 3.12

In **Terminal 1**, clone the repo, install the requirements, and start MLflow.
Keep this terminal open after the server starts. Use Python 3.12. If it is
installed outside PATH, substitute the full executable path for the first
two Python commands, for example `& 'C:\Python312\python.exe' -m venv .venv-demo`.

```powershell
git clone https://github.com/emeshika/realtime-fraud-detection-mlops.git
cd realtime-fraud-detection-mlops
python --version
python -m venv .venv-demo
$python = ".\.venv-demo\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip check
New-Item -ItemType Directory -Force mlruns | Out-Null
& $python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns/local-demo.db --serve-artifacts --artifacts-destination ./mlruns/local-artifacts --workers 1
```

In **Terminal 2**, open the clone folder, train both models and start FastAPI.

```powershell
$python = ".\.venv-demo\Scripts\python.exe"
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:PYTHONIOENCODING = "utf-8"
& $python -m src.generate_data
& $python -m src.data_pipeline
& $python -m src.train --model random_forest
& $python -m src.train --model logistic_regression
& $python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open the [MLflow dashboard](http://127.0.0.1:5000/),
[Swagger UI](http://127.0.0.1:8000/docs), or
[model info](http://127.0.0.1:8000/model-info).
Use the sample below in Swagger under **POST /predict → Try it out**.

```json
{
  "amount": 250,
  "transaction_hour": 3,
  "merchant_category": "electronics",
  "foreign_transaction": 1,
  "location_mismatch": 1,
  "device_trust_score": 20,
  "velocity_last_24h": 5,
  "cardholder_age": 30
}
```

### B. Docker Compose

Stop the local MLflow and FastAPI servers before using the same ports.
Start Docker Desktop in Linux container mode. Open a fresh terminal in the
clone folder so it uses Compose's local demo defaults.

```powershell
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

Open [Airflow](http://127.0.0.1:8080/). The default user is `admin`. Retrieve
its generated password, unpause the DAG, and trigger clean and drifted runs
using the [Compose walkthrough](docs/compose.md). Airflow's standalone mode
uses a local executor and SQLite so it can run in a single container. MLflow,
Airflow state, transaction data, and reports have persistent named volumes.
Host ports bind to loopback. Use `.env.example` to see the available settings.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /docs` | Swagger UI with interactive API requests |
| `GET /health` | Process liveness and loaded model status |
| `GET /ready` | HTTP 200 when a model is loaded, otherwise 503 |
| `GET /model-info` | Model version, alias, run ID, load time, threshold, data hash, and validation PR-AUC |
| `POST /predict` | Fraud probability, threshold, predicted class, and model version |
| `POST /reload` | Check the registry immediately. When `RELOAD_TOKEN` is configured, supply the `X-Reload-Token` header |

## Tests

From the clone folder, prepare the data before running the tests.

```powershell
$python = ".\.venv-demo\Scripts\python.exe"
& $python -m src.generate_data
& $python -m src.data_pipeline
& $python -m pytest -q
```

The DAG test skips when Airflow is absent. To run it in the Airflow image:

```powershell
docker compose build airflow
docker compose run --rm --no-deps airflow bash -c "python -m pytest -q tests/test_dag.py"
```

GitHub Actions runs pytest on pushes and pull requests. It also validates the
Compose config, builds the service images, checks their health, and tests
the DAG with Airflow installed.

## Project structure

| Path | Contents |
| --- | --- |
| `src/` | Synthetic generator, preparation, training, registry promotion, and DAG task functions |
| `api/` | FastAPI service and model manager |
| `dags/fraud_pipeline.py` | Weekly workflow and drift branch |
| `monitoring/validation.py` | Deepchecks suite and HTML exporter |
| `scripts/` | Drift-batch generator and reload probe |
| `deployment/`, `compose.yaml` | Container builds and Compose services |
| `tests/` | Logic, data, API, DAG, and real-registry reload tests |

## Limitations

The dataset is synthetic and there are few fraud cases in the test split.
Real fraud would require representative data, delayed-label handling, and
evaluation under changing transaction patterns. The drift thresholds are
demo settings. SQLite, the standalone Airflow deployment, and a single API
process suit local testing. The reload result is a single local measurement.

## Screenshots

Save these screenshots under `docs/screenshots/`.

| File | Page or command |
| --- | --- |
| `airflow_graph.png` | Airflow → `fraud_detection_pipeline` → Graph |
| `airflow_run_success.png` | Airflow Grid for a clean run with `smoke_test` successful |
| `airflow_run_rejected.png` | Airflow Grid for an injected-drift run with `reject_batch` successful |
| `mlflow_runs.png` | MLflow Model training → `Credit_Card_Fraud_Detection` experiment |
| `mlflow_registry.png` | MLflow Models → `fraud-detector` showing `champion` |
| `drift_report.png` | Open the shifted batch's Deepchecks HTML report |
| `api_model_info.png` | Open `http://127.0.0.1:8000/model-info` |
| `hot_reload_demo.png` | Terminal summary from `scripts/demo_hot_reload.ps1` |
