# Deepchecks drift gate

The gate checks mixed data types, duplicate feature rows, and drift across the
eight configured model features. It leaves transaction identifiers and fraud
labels out of the comparison. Limits are set in `config/config.yaml`. Each run
writes a Deepchecks HTML report under `reports/`.

## Local PowerShell demo

Create a separate Python 3.12 environment if you already have one from Phase 2.
Use the same pinned requirements for training and serving, and train fresh
models for the new environment. Use the full Python executable path if
Python 3.12 is installed outside PATH.

```powershell
python -m venv .venv-drift
$python = ".\.venv-drift\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m src.generate_data
& $python -m scripts.make_drifted_batch
& $python -m monitoring.validation data/raw/credit_card_fraud_10k.csv data/raw/clean_batch.csv
& $python -m monitoring.validation data/raw/credit_card_fraud_10k.csv data/raw/drifted_batch.csv
```

The CLI prints the report path. Exit code `0` means the batch passed and exit
code `1` means the gate rejected it.

## Measured result

The reference used seed 42 and both new batches used seed 43. Each dataset
contained 10,000 synthetic transactions. The clean batch passed. The shifted
batch was rejected on both intentionally changed features.

| Feature | Deepchecks statistic | Score | Configured limit |
| --- | --- | ---: | ---: |
| `amount` | Kolmogorov–Smirnov | 0.7008 | 0.15 |
| `merchant_category` | Cramér's V | 0.7941 | 0.15 |

Both classifiers trained successfully against a separate SQLite MLflow registry
using these pins. Logistic Regression was promoted to champion v2. The full
test suite passed after generating the data and splits.
