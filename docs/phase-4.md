# Weekly retraining DAG

`fraud_detection_pipeline` runs weekly in UTC and allows one active run. Trigger
it manually with `{"inject_drift": false, "seed": 43}` for a clean batch, or
`{"inject_drift": true, "seed": 43}` to exercise rejection. An omitted seed
is derived from the run ID, so task retries can regenerate the same batch.

Tasks pass small dictionaries and paths through XCom. CSVs live under
`FRAUD_DATA_DIR` (default `data/airflow`) and Deepchecks HTML reports under
`FRAUD_REPORT_DIR` (default `reports`). The first gate run uses the initial
CSV as its reference, generating the seed-42 dataset if the CSV is absent.
Accepted rows go into the training pool by transaction ID. Each accepted run
uses its own snapshot and splits. A rejected run keeps its report and records
a rejection in MLflow. The downstream training and serving tasks are skipped.

Training stores both candidate artifacts and metrics in MLflow. The promotion
task evaluates the highest validation PR-AUC candidate against the baseline
and current champion. The reload and smoke-test tasks use `FRAUD_API_URL`
(default `http://127.0.0.1:8000`). When the API requires `RELOAD_TOKEN`, the
worker uses the same value for the reload header.

## Local workflow smoke test

A clean seed-43 batch passed the gate and combined with the reference for
20,000 rows. Both candidates trained. Logistic Regression was promoted as
champion v1, then the API loaded it and returned a prediction over HTTP. A
drifted seed-43 batch was rejected on `amount` and `merchant_category`.
The rejection added an MLflow report and no candidate runs.

The DAG import and dependency graph were tested with Apache Airflow 3.1.8.
The clean and drifted smoke checks called the workflow functions directly. The
container deployment will be used to verify scheduled execution.
