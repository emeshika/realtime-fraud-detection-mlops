"""Train a fraud model, track it in MLflow and promote it to 'champion' only if it is better.

Examples (from the repository root):
    python src/train.py --model random_forest
    python src/train.py --model logistic_regression
    python src/train.py --model random_forest --n-estimators 300 --max-depth 14

Every run is logged to MLflow together with the metrics of a trivial baseline
(a model that always predicts the fraud rate). A model is registered only when it
beats that baseline AND beats the current champion on the validation metric.
"""
import argparse
import hashlib
import os
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Harmless MLflow hint about integer columns in the auto-inferred model signature.
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def feature_columns(cfg):
    f = cfg["features"]
    return f["numerical"] + f["categorical"] + f["binary"]


def load_split(processed_dir, name, cfg):
    df = pd.read_csv(os.path.join(processed_dir, f"{name}.csv"))
    return df[feature_columns(cfg)], df[cfg["features"]["target"]]


def build_preprocessor(cfg):
    """Scaling + encoding. Lives INSIDE the pipeline, so it is fitted on training data only."""
    f = cfg["features"]
    return ColumnTransformer([
        ("num", StandardScaler(), f["numerical"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), f["categorical"]),
        ("bin", "passthrough", f["binary"]),
    ])


def build_classifier(args, seed):
    if args.model == "random_forest":
        return RandomForestClassifier(
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        )
    if args.model == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    raise ValueError(f"Unknown model: {args.model}")


def evaluate(pipe, X, y, prefix, threshold):
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, pred, zero_division=0),
        f"{prefix}_f1": f1_score(y, pred, zero_division=0),
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
        f"{prefix}_pr_auc": average_precision_score(y, proba),
    }


def get_champion(client, model_name, alias, metric):
    """Return (version, metric_value) of the current champion, or (None, None)."""
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None, None
    value = client.get_run(mv.run_id).data.metrics.get(metric)
    return mv.version, value


def decide_registration(candidate, baseline, champion, min_improvement):
    """Pure decision rule. Returns (should_register, reason)."""
    if candidate <= baseline:
        return False, f"candidate ({candidate:.4f}) does not beat the baseline ({baseline:.4f})"
    if champion is None:
        return True, "no champion exists yet"
    if candidate > champion + min_improvement:
        return True, f"candidate ({candidate:.4f}) beats champion ({champion:.4f})"
    return False, f"candidate ({candidate:.4f}) does not beat champion ({champion:.4f})"


def file_hash(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


def parse_args():
    p = argparse.ArgumentParser(description="Train and (maybe) promote a fraud model.")
    p.add_argument("--model", choices=["random_forest", "logistic_regression"],
                   default="random_forest")
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    m = cfg["mlflow"]
    seed = cfg["data"]["random_state"]
    threshold = m["decision_threshold"]
    processed_dir = cfg["data"]["processed_dir"]

    X_train, y_train = load_split(processed_dir, "train", cfg)
    X_val, y_val = load_split(processed_dir, "val", cfg)
    X_test, y_test = load_split(processed_dir, "test", cfg)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", m["tracking_uri"]))
    mlflow.set_experiment(m["experiment_name"])
    client = MlflowClient()

    with mlflow.start_run(run_name=args.model) as run:
        params = {"model_type": args.model, "random_state": seed,
                  "decision_threshold": threshold,
                  "train_rows": len(X_train),
                  "train_data_sha256": file_hash(os.path.join(processed_dir, "train.csv"))}
        if args.model == "random_forest":
            params.update(n_estimators=args.n_estimators, max_depth=args.max_depth)
        mlflow.log_params(params)

        # Baseline: always predicts the training fraud rate (no learning at all).
        baseline = Pipeline([("clf", DummyClassifier(strategy="prior"))]).fit(X_train, y_train)
        metrics = {}
        metrics.update(evaluate(baseline, X_val, y_val, "baseline_val", threshold))
        metrics.update(evaluate(baseline, X_test, y_test, "baseline_test", threshold))

        # Candidate model: preprocessing + classifier as ONE pipeline.
        pipe = Pipeline([("prep", build_preprocessor(cfg)),
                         ("clf", build_classifier(args, seed))]).fit(X_train, y_train)
        metrics.update(evaluate(pipe, X_val, y_val, "val", threshold))
        metrics.update(evaluate(pipe, X_test, y_test, "test", threshold))
        mlflow.log_metrics(metrics)

        # Numeric columns as float64 so the saved schema accepts missing values at inference time.
        numeric_cols = cfg["features"]["numerical"] + cfg["features"]["binary"]
        input_example = X_train.head(3).astype({c: "float64" for c in numeric_cols})
        model_info = mlflow.sklearn.log_model(
            pipe, name="model", input_example=input_example,
            serialization_format="cloudpickle",
        )

        champ_version, champ_score = get_champion(
            client, m["registered_model_name"], m["champion_alias"], m["selection_metric"])
        register, reason = decide_registration(
            metrics[m["selection_metric"]], metrics["baseline_" + m["selection_metric"]],
            champ_score, m["min_improvement"])

        print(f"\n--- {args.model} ---")
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            print(f"{key:>10}: val={metrics['val_' + key]:.4f}  test={metrics['test_' + key]:.4f}"
                  f"  | baseline val={metrics['baseline_val_' + key]:.4f}")

        if register:
            mv = mlflow.register_model(model_info.model_uri, m["registered_model_name"])
            client.set_registered_model_alias(
                m["registered_model_name"], m["champion_alias"], mv.version)
            mlflow.set_tag("registration", f"registered_v{mv.version}_champion")
            print(f"\nRESULT: registered as version {mv.version} and promoted to "
                  f"'{m['champion_alias']}' ({reason}).")
        else:
            mlflow.set_tag("registration", "skipped")
            print(f"\nRESULT: NOT registered - {reason}. "
                  f"Champion stays at version {champ_version}.")
        print(f"MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
