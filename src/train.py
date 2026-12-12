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
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import numpy as np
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


def evaluate(y, proba, prefix, threshold):
    pred = (proba >= threshold).astype(int)
    metrics = {
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, pred, zero_division=0),
        f"{prefix}_f1": f1_score(y, pred, zero_division=0),
    }
    if np.any(y == 1):
        metrics[f"{prefix}_pr_auc"] = average_precision_score(y, proba)
    if len(np.unique(y)) == 2:
        metrics[f"{prefix}_roc_auc"] = roc_auc_score(y, proba)
    return metrics


def select_threshold(y, proba):
    """Maximise F1, choosing the highest threshold among ties."""
    y, proba = np.asarray(y), np.asarray(proba)
    order = np.argsort(-proba)
    scores = proba[order]
    # Check only the end of each score group, since prediction uses >=.
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    true_positives = np.cumsum(y[order] == 1)[ends]
    f1 = 2 * true_positives / (ends + 1 + np.count_nonzero(y == 1))
    return float(scores[ends[np.argmax(f1)]])


def bootstrap_test_intervals(y, proba, threshold, seed, n_resamples=1000):
    """Compute 95% percentile intervals from paired, row-level bootstrap samples."""
    y, proba = np.asarray(y), np.asarray(proba)
    rng = np.random.default_rng(seed)
    scores = {"pr_auc": [], "recall": []}
    for _ in range(n_resamples):
        rows = rng.integers(0, len(y), size=len(y))
        labels, probabilities = y[rows], proba[rows]
        fraud = labels == 1
        if fraud.any():
            scores["recall"].append(np.mean(probabilities[fraud] >= threshold))
            if not fraud.all():
                scores["pr_auc"].append(average_precision_score(labels, probabilities))

    metrics = {"test_fraud_count": np.count_nonzero(y == 1)}
    for metric, samples in scores.items():
        metrics[f"test_{metric}_bootstrap_valid"] = len(samples)
        if samples:
            low, high = np.percentile(samples, [2.5, 97.5])
            metrics[f"test_{metric}_ci_low"] = low
            metrics[f"test_{metric}_ci_high"] = high
    return metrics


def get_champion_version(client, model_name, alias):
    """Use the registered model's alias map to confirm absence."""
    try:
        model = client.get_registered_model(model_name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    version = model.aliases.get(alias)
    return str(version) if version is not None else None


def decide_registration(candidate, baseline, champion, min_improvement):
    """Pure decision rule. Returns (should_register, reason)."""
    scores = [candidate, baseline] if champion is None else [candidate, baseline, champion]
    if not np.isfinite(scores).all() or not np.isfinite(min_improvement) or min_improvement < 0:
        return False, "invalid validation score or min_improvement"
    if candidate <= baseline:
        return False, f"candidate ({candidate:.4f}) does not beat the baseline ({baseline:.4f})"
    if champion is None:
        return True, "no champion exists yet"
    if candidate > champion + min_improvement:
        return True, f"candidate ({candidate:.4f}) beats champion ({champion:.4f})"
    return False, (
        f"candidate ({candidate:.4f}) must exceed champion ({champion:.4f}) "
        f"plus min_improvement ({min_improvement:g})"
    )


def promote_candidate(client, cfg, model_uri, X_val, y_val, candidate, baseline, version_tags):
    """Return the promotion decision and reason, logging the rescored champion when available."""
    name, alias = cfg["registered_model_name"], cfg["champion_alias"]
    try:
        version = get_champion_version(client, name, alias)
    except Exception as exc:
        return "error", f"champion registry lookup failed: {exc}"

    champion = None
    if version is not None:
        try:
            pipe = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        except Exception as exc:
            return "error", f"champion v{version} load failed: {exc}"
        try:
            champion = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
        except Exception as exc:
            return "error", f"champion v{version} validation scoring failed: {exc}"
        mlflow.log_metric("champion_val_pr_auc", champion)
        mlflow.set_tag("compared_champion_version", version)

    promote, reason = decide_registration(candidate, baseline, champion, cfg["min_improvement"])
    if not promote:
        return "skipped", reason

    try:
        mv = mlflow.register_model(model_uri, name, tags=version_tags)
        if get_champion_version(client, name, alias) != version:
            return "skipped", "champion alias changed during promotion"
    except Exception as exc:
        return "error", f"registry preparation failed: {exc}"
    try:
        client.set_registered_model_alias(name, alias, mv.version)
    except Exception as exc:
        return "error", f"champion alias update could not be confirmed: {exc}"
    return "promoted", f"registered v{mv.version} as {alias}: {reason}"


def file_hash(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


@dataclass(frozen=True)
class TrainingOptions:
    model: str
    n_estimators: int = 100
    max_depth: int = 10


def parse_args():
    p = argparse.ArgumentParser(description="Train and (maybe) promote a fraud model.")
    p.add_argument("--model", choices=["random_forest", "logistic_regression"],
                   default="random_forest")
    p.add_argument("--n-estimators", type=int, default=TrainingOptions.n_estimators)
    p.add_argument("--max-depth", type=int, default=TrainingOptions.max_depth)
    return p.parse_args()


def configure_tracking(cfg):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))


def registry_settings(cfg):
    settings = cfg["mlflow"]
    return {
        **settings,
        "registered_model_name": os.environ.get("MODEL_NAME", settings["registered_model_name"]),
        "champion_alias": os.environ.get("MODEL_ALIAS", settings["champion_alias"]),
    }


def train_candidate(args, cfg, processed_dir):
    """Log a fitted candidate and its metrics without changing the champion."""
    seed = cfg["data"]["random_state"]
    X_train, y_train = load_split(processed_dir, "train", cfg)
    X_val, y_val = load_split(processed_dir, "val", cfg)
    X_test, y_test = load_split(processed_dir, "test", cfg)

    configure_tracking(cfg)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=args.model) as run:
        train_hash = file_hash(os.path.join(processed_dir, "train.csv"))
        params = {"model_type": args.model, "random_state": seed,
                  "train_rows": len(X_train), "train_data_sha256": train_hash}
        params["validation_data_sha256"] = file_hash(os.path.join(processed_dir, "val.csv"))
        if args.model == "random_forest":
            params.update(n_estimators=args.n_estimators, max_depth=args.max_depth)
        mlflow.log_params(params)

        pipe = Pipeline([("prep", build_preprocessor(cfg)),
                         ("clf", build_classifier(args, seed))]).fit(X_train, y_train)
        val_proba = pipe.predict_proba(X_val)[:, 1]
        threshold = select_threshold(y_val, val_proba)
        mlflow.log_param("decision_threshold", threshold)

        baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
        metrics = evaluate(y_val, val_proba, "val", threshold)
        metrics.update(evaluate(y_val, baseline.predict_proba(X_val)[:, 1],
                                "baseline_val", threshold))
        metrics.update(evaluate(y_test, baseline.predict_proba(X_test)[:, 1],
                                "baseline_test", threshold))
        test_proba = pipe.predict_proba(X_test)[:, 1]
        metrics.update(evaluate(y_test, test_proba, "test", threshold))
        metrics.update(bootstrap_test_intervals(y_test, test_proba, threshold, seed))
        mlflow.log_metrics(metrics)

        numeric_cols = cfg["features"]["numerical"] + cfg["features"]["binary"]
        input_example = X_train.head(3).astype({c: "float64" for c in numeric_cols})
        model_info = mlflow.sklearn.log_model(
            pipe, name="model", input_example=input_example,
            serialization_format="cloudpickle",
        )

    print(f"\n--- {args.model} ---")
    print(f"decision_threshold: {threshold:.6f}")
    for key, value in metrics.items():
        print(f"{key}: {value:.6g}")
    print(f"MLflow run id: {run.info.run_id}")
    return {"run_id": run.info.run_id, "model_uri": model_info.model_uri,
            "val_pr_auc": float(metrics.get("val_pr_auc", -1))}


def promote_logged_candidate(candidate, cfg, processed_dir):
    """Apply the registry gate to a candidate from a completed training run."""
    configure_tracking(cfg)
    client = MlflowClient()
    run_id = candidate["run_id"]
    run = client.get_run(run_id)
    metrics, params = run.data.metrics, run.data.params
    train_hash = file_hash(os.path.join(processed_dir, "train.csv"))
    validation_hash = file_hash(os.path.join(processed_dir, "val.csv"))
    if (train_hash != params["train_data_sha256"] or
            validation_hash != params["validation_data_sha256"]):
        raise ValueError("Training or validation split changed after candidate training")
    X_val, y_val = load_split(processed_dir, "val", cfg)
    with mlflow.start_run(run_id=run_id):
        decision, reason = promote_candidate(
            client, registry_settings(cfg), candidate["model_uri"], X_val, y_val,
            metrics.get("val_pr_auc", np.nan), metrics.get("baseline_val_pr_auc", np.nan),
            {"decision_threshold": params["decision_threshold"], "train_data_sha256": train_hash,
             "val_pr_auc": str(metrics.get("val_pr_auc", np.nan))},
        )
        mlflow.set_tags({"promotion_decision": decision, "promotion_reason": reason})
    print(f"\nPromotion {decision}: {reason}")
    return decision, reason


def main():
    args = parse_args()
    cfg = load_config()
    processed_dir = cfg["data"]["processed_dir"]
    candidate = train_candidate(args, cfg, processed_dir)
    promote_logged_candidate(candidate, cfg, processed_dir)


if __name__ == "__main__":
    main()
