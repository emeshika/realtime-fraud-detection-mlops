"""Generate deterministic clean and shifted batches for the drift demo."""
import argparse
from pathlib import Path

from src.generate_data import SEED, generate_batch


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
