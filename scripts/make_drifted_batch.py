"""Generate deterministic clean and shifted batches for the drift demo."""
import argparse
from pathlib import Path

import numpy as np

from src.generate_data import N_ROWS, SEED, fraud_probability, generate


def generate_batch(seed, *, inject_drift=False, n_rows=N_ROWS):
    batch = generate(n_rows=n_rows, seed=seed)
    if inject_drift:
        rng = np.random.default_rng(seed)
        batch["amount"] = (batch["amount"] * 8).round(2)
        replace = rng.random(len(batch)) < 0.85
        batch.loc[replace, "merchant_category"] = "electronics"
        batch["is_fraud"] = rng.binomial(1, fraud_probability(batch, rng))
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED + 1)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, inject_drift in (("clean_batch", False), ("drifted_batch", True)):
        path = args.output_dir / f"{name}.csv"
        generate_batch(args.seed, inject_drift=inject_drift).to_csv(path, index=False)
        print(path)


if __name__ == "__main__":
    main()
