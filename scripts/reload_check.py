"""Probe the prediction API and optionally measure a champion alias switch."""
import argparse
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

SAMPLE = {
    "amount": 250.0, "transaction_hour": 3, "merchant_category": "electronics",
    "foreign_transaction": 1, "location_mismatch": 1, "device_trust_score": 20,
    "velocity_last_24h": 5, "cardholder_age": 30,
}


def probe_predictions(url, seconds, interval, on_version=None):
    statuses = Counter()
    versions = {}
    errors = []
    start = time.perf_counter()
    with requests.Session() as session:
        while (elapsed := time.perf_counter() - start) < seconds:
            try:
                response = session.post(f"{url}/predict", json=SAMPLE, timeout=5)
            except requests.RequestException as exc:
                statuses["connection_error"] += 1
                errors.append((round(elapsed, 3), type(exc).__name__))
            else:
                statuses[response.status_code] += 1
                if response.status_code != 200:
                    errors.append((round(elapsed, 3), response.status_code))
                else:
                    try:
                        version = str(response.json()["model_version"])
                    except (ValueError, KeyError, TypeError):
                        errors.append((round(elapsed, 3), "invalid prediction response"))
                    else:
                        if version not in versions:
                            versions[version] = round(elapsed, 3)
                            print(f"[{elapsed:7.3f}s] now served by model version {version}", flush=True)
                            if on_version is not None:
                                on_version(version)
            time.sleep(interval)

    print("\n--- summary ---")
    print(f"total requests : {sum(statuses.values())}")
    print(f"status counts  : {dict(statuses)}")
    print(f"versions seen  : {versions}")
    print(f"failed requests: {len(errors)}")
    if errors:
        print(f"first failures : {errors[:5]}")
    return versions, errors


def model_info(url):
    response = requests.get(f"{url}/model-info", timeout=5)
    response.raise_for_status()
    return response.json()


def measure_switch(args):
    from mlflow.tracking import MlflowClient

    before = model_info(args.url)
    name, alias = before["model_name"], before["alias"]
    original = str(before["model_version"])
    client = MlflowClient(tracking_uri=args.tracking_uri)
    if str(client.get_model_version_by_alias(name, alias).version) != original:
        raise RuntimeError("API and registry must agree on the initial champion")

    target = args.target_version
    if target is None:
        versions = client.search_model_versions(f"name = '{name}'")
        ready = [int(version.version) for version in versions
                 if str(version.version) != original and version.status == "READY"]
        if not ready:
            raise RuntimeError("Register a second model version before running this demo")
        target = str(max(ready))
    if target == original:
        raise ValueError("Target version must differ from the current champion")
    if client.get_model_version(name, target).status != "READY":
        raise ValueError("Target version must be ready")

    print(f"model-info before: {before}", flush=True)
    old_seen = threading.Event()

    def observe(version):
        if version == original:
            old_seen.set()

    attempted_switch = False
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            probe = executor.submit(probe_predictions, args.url, args.seconds, args.interval, observe)
            if not old_seen.wait(timeout=5):
                raise RuntimeError("Probe did not see the initial champion")
            time.sleep(1)
            if str(client.get_model_version_by_alias(name, alias).version) != original:
                raise RuntimeError("Champion changed before the demo could switch it")

            attempted_switch = True
            switch_started = time.perf_counter()
            client.set_registered_model_alias(name, alias, target)
            deadline = switch_started + min(25, args.seconds - 2)
            while time.perf_counter() < deadline:
                after = model_info(args.url)
                if str(after["model_version"]) == target:
                    elapsed = time.perf_counter() - switch_started
                    print(f"model-info after : {after}", flush=True)
                    print(f"swap duration    : {elapsed:.3f} s", flush=True)
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("API did not serve the target version within the measurement window")

            versions, errors = probe.result()
            if target not in versions:
                raise RuntimeError("Prediction probe never saw the target version")
            return 1 if errors else 0
    finally:
        if attempted_switch and str(client.get_model_version_by_alias(name, alias).version) == target:
            client.set_registered_model_alias(name, alias, original)
            print(f"restored registry alias to v{original}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument("--switch-champion", action="store_true")
    parser.add_argument("--target-version")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if args.seconds <= 0 or args.interval < 0:
        parser.error("--seconds must be positive and --interval must be nonnegative")
    if args.switch_champion:
        if args.seconds < 5:
            parser.error("allow at least five seconds for a switch")
        return measure_switch(args)
    _, errors = probe_predictions(args.url, args.seconds, args.interval)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
