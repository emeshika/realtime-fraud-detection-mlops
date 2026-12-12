"""Send prediction requests continuously and report failures and model-version changes.

Use it to prove that the API switches to a new model version WITHOUT restarting
and WITHOUT failed requests:

    python scripts/reload_check.py --seconds 60
    (while it runs, train and register a better model in another terminal)
"""
import argparse
import sys
import time
from collections import Counter

import requests

SAMPLE = {
    "amount": 250.0, "transaction_hour": 3, "merchant_category": "electronics",
    "foreign_transaction": 1, "location_mismatch": 1, "device_trust_score": 20,
    "velocity_last_24h": 5, "cardholder_age": 30,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--interval", type=float, default=0.1)
    args = parser.parse_args()

    session = requests.Session()
    statuses = Counter()
    versions = {}          # model_version -> seconds after start when first seen
    errors = []
    start = time.perf_counter()
    total = 0

    while time.perf_counter() - start < args.seconds:
        elapsed = time.perf_counter() - start
        try:
            r = session.post(f"{args.url}/predict", json=SAMPLE, timeout=5)
            statuses[r.status_code] += 1
            if r.status_code == 200:
                v = r.json()["model_version"]
                if v not in versions:
                    versions[v] = round(elapsed, 1)
                    print(f"[{elapsed:6.1f}s] now served by model version {v}")
            else:
                errors.append((round(elapsed, 1), r.status_code))
        except requests.RequestException as exc:
            statuses["connection_error"] += 1
            errors.append((round(elapsed, 1), type(exc).__name__))
        total += 1
        time.sleep(args.interval)

    print("\n--- summary ---")
    print(f"total requests : {total}")
    print(f"status counts  : {dict(statuses)}")
    print(f"versions seen  : {versions}")
    print(f"failed requests: {len(errors)}")
    if errors:
        print(f"first failures : {errors[:5]}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
