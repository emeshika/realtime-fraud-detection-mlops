"""Generate a reproducible SYNTHETIC credit-card transaction dataset.

IMPORTANT: this data is artificial. Fraud labels are produced by a probabilistic
formula (see `fraud_probability`), NOT by real fraud cases. It exists to
demonstrate the MLOps pipeline end to end, so model metrics computed on it say
nothing about real-world fraud-detection performance.

Usage (from the repository root):
    python src/generate_data.py
"""
import os

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 10_000
OUTPUT_PATH = "data/raw/credit_card_fraud_10k.csv"

CATEGORIES = [
    "grocery", "restaurant", "fuel", "health",
    "entertainment", "online_retail", "electronics", "travel",
]
CATEGORY_PROBS = [0.24, 0.18, 0.14, 0.10, 0.10, 0.12, 0.07, 0.05]
HOUR_WEIGHTS = np.array(
    [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 5, 5, 6, 5, 5, 5, 5, 6, 6, 6, 5, 4, 3, 2],
    dtype=float,
)
HIGH_RISK_CATEGORIES = {"online_retail", "electronics", "travel"}


def fraud_probability(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Logistic risk score built from the features, plus random noise."""
    night = df["transaction_hour"].between(0, 5).astype(float)
    high_risk = df["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(float)
    z = (
        -5.4
        + 0.9 * (np.log(df["amount"]) - 3.8)
        + 1.2 * night
        + 1.8 * df["foreign_transaction"]
        + 2.0 * df["location_mismatch"]
        - 0.05 * (df["device_trust_score"] - 70)
        + 0.5 * (df["velocity_last_24h"] - 2)
        + 1.2 * high_risk
        + rng.normal(0, 0.3, len(df))
    )
    return 1.0 / (1.0 + np.exp(-z))


def generate(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "transaction_id": [f"TXN{i:06d}" for i in range(1, n_rows + 1)],
        "amount": np.clip(rng.lognormal(3.8, 1.0, n_rows), 1, 5000).round(2),
        "transaction_hour": rng.choice(24, n_rows, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum()),
        "merchant_category": rng.choice(CATEGORIES, n_rows, p=CATEGORY_PROBS),
        "foreign_transaction": rng.binomial(1, 0.08, n_rows),
        "location_mismatch": rng.binomial(1, 0.10, n_rows),
        "device_trust_score": np.clip(rng.normal(70, 20, n_rows), 0, 100).round().astype(int),
        "velocity_last_24h": rng.poisson(2, n_rows),
        "cardholder_age": np.clip(rng.normal(42, 14, n_rows), 18, 85).round().astype(int),
    })
    df["is_fraud"] = rng.binomial(1, fraud_probability(df, rng))
    return df


def generate_batch(seed, *, inject_drift=False, n_rows=N_ROWS):
    batch = generate(n_rows=n_rows, seed=seed)
    if inject_drift:
        rng = np.random.default_rng(seed)
        batch["amount"] = (batch["amount"] * 8).round(2)
        replace = rng.random(len(batch)) < 0.85
        batch.loc[replace, "merchant_category"] = "electronics"
        batch["is_fraud"] = rng.binomial(1, fraud_probability(batch, rng))
    return batch


if __name__ == "__main__":
    data = generate()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(data)} rows to {OUTPUT_PATH}")
    print(f"Fraud rate: {data['is_fraud'].mean():.4f} ({int(data['is_fraud'].sum())} fraud rows)")
