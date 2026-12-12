"""Data pipeline: load raw CSV, validate, clean, split into train/val/test.

The split files keep RAW (unscaled, unencoded) feature values. All preprocessing
(scaling, encoding) lives inside the sklearn Pipeline built in train.py, so it is
fitted on training data only and travels together with the model.

Run from the repository root:
    python src/data_pipeline.py
"""
import os

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def load_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Raw data file not found at: {file_path}. "
            "Generate it first with: python src/generate_data.py"
        )
    df = pd.read_csv(file_path)
    print(f"Data loaded successfully. Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    return df


def validate_data(df, config):
    """Basic schema and value checks. Raises ValueError listing every problem found."""
    f = config["features"]
    required = f["numerical"] + f["categorical"] + f["binary"] + [f["target"]]
    problems = []

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in f["binary"] + [f["target"]]:
        bad = ~df[col].dropna().isin([0, 1])
        if bad.any():
            problems.append(f"{col}: {int(bad.sum())} values are not 0/1")
    if (df["amount"] <= 0).any():
        problems.append("amount: contains values <= 0")
    if not df["transaction_hour"].dropna().between(0, 23).all():
        problems.append("transaction_hour: values outside 0-23")
    if not df["device_trust_score"].dropna().between(0, 100).all():
        problems.append("device_trust_score: values outside 0-100")
    if (df["velocity_last_24h"] < 0).any():
        problems.append("velocity_last_24h: negative values")

    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))
    print("Data validation passed.")


def clean_data(df, config):
    f = config["features"]
    keep = f["numerical"] + f["categorical"] + f["binary"] + [f["target"]]
    df = df[keep]
    before = len(df)
    df = df.dropna()
    print(f"Rows dropped because of missing values: {before - len(df)}")
    return df


def split_data(df, config):
    """Stratified train / validation / test split (stratified = same fraud ratio in each)."""
    target = config["features"]["target"]
    seed = config["data"]["random_state"]
    train_val, test = train_test_split(
        df, test_size=config["data"]["test_size"], random_state=seed, stratify=df[target]
    )
    train, val = train_test_split(
        train_val, test_size=config["data"]["val_size"], random_state=seed,
        stratify=train_val[target],
    )
    return train, val, test


def save_splits(train, val, test, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print(f"Processed datasets saved to: {output_dir}")
    print(f"Dataset shapes -> Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")


if __name__ == "__main__":
    print("Execution started: data pipeline")
    cfg = load_config()
    raw_df = load_data(cfg["data"]["raw_path"])
    validate_data(raw_df, cfg)
    clean_df = clean_data(raw_df, cfg)
    train_df, val_df, test_df = split_data(clean_df, cfg)
    save_splits(train_df, val_df, test_df, cfg["data"]["processed_dir"])
    print("Execution completed: data pipeline finished successfully.")
