"""Simulate a broken deployment to test the API's failure handling.

    python scripts/simulate_bad_champion.py             # champion -> a version whose files do not exist
    python scripts/simulate_bad_champion.py --restore 3 # champion -> version 3 again
"""
import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "fraud-detector"
ALIAS = "champion"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", type=str, help="version to make champion again")
    args = parser.parse_args()

    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    if args.restore:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, args.restore)
        print(f"Champion restored to version {args.restore}.")
        return

    broken = client.create_model_version(MODEL_NAME, source="file:///does/not/exist")
    client.set_registered_model_alias(MODEL_NAME, ALIAS, broken.version)
    print(f"Champion now points to BROKEN version {broken.version} (its files do not exist).")


if __name__ == "__main__":
    main()
