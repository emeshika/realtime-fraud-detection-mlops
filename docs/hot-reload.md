# Measure a champion reload

Follow the [local setup](../README.md#a-local-python-312) to create the
Python environment and run both services with the same registry. You need at
least two ready versions of the registered model. With a fresh local
registry and the shared requirements installed, run the generator, data
pipeline, and both trainers in order.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:PYTHONIOENCODING = "utf-8"
$python = ".\.venv-demo\Scripts\python.exe"
& $python -m src.generate_data
& $python -m src.data_pipeline
& $python -m src.train --model random_forest
& $python -m src.train --model logistic_regression
```

Run the demo from another PowerShell terminal while the API is serving.
Set `$apiProcessId` to the PID printed by Uvicorn in `Started server process`.
Use the same interpreter and registry URL that were used to train the models.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$python = ".\.venv-demo\Scripts\python.exe"
.\scripts\demo_hot_reload.ps1 -Python $python -ApiProcessId $apiProcessId
```

For a running Compose stack with two registered versions, the script checks
the API container's identity and start time.

```powershell
.\scripts\demo_hot_reload.ps1 -Compose -Python $python -TrackingUri http://127.0.0.1:5000
```

The probe sends predictions before, during, and after the change for 30
seconds by default. The script measures from the alias update request to
the first `/model-info` response with the target version. Select a target
with `-TargetVersion` or let the script choose the newest other ready version.
Run this against a local demo registry while other promotion jobs are paused.
The script restores the original registry alias and the API picks it up on
its next poll.

## Measured on December 13, 2026

The Windows demo used a local Uvicorn process and an HTTP MLflow server with
a separate SQLite registry. The API polled the registry every 10 seconds.
The prediction probe ran for 30 seconds.

| Check | Result |
| --- | --- |
| Versions observed in predictions | Random Forest v1, then Logistic Regression v2 |
| Prediction requests | 417 |
| Failed requests | 0 |
| Alias update to target version in `/model-info` | 8.708 s |
| Uvicorn process | Same PID and start time before and after |
| Registry alias after the probe | Restored to v1 |
