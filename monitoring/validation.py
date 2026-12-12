"""Check batch integrity and feature drift before admitting training data."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pandas as pd
from deepchecks.core import CheckResult
from deepchecks.tabular import Dataset, Suite
from deepchecks.tabular.checks import DataDuplicates, FeatureDrift, MixedDataTypes

from src.data_pipeline import load_config


@dataclass(frozen=True)
class FailedCheck:
    name: str
    values: object
    details: str


@dataclass(frozen=True)
class DriftResult:
    passed: bool
    failed_checks: tuple[FailedCheck, ...]
    report_path: Path


def run_drift_check(reference_df, new_df, *, config=None, report_dir=None):
    """Compare feature columns only and save the full Deepchecks report."""
    if config is None:
        config = load_config()
    settings = config["monitoring"]
    features = config["features"]
    categorical = features["categorical"] + features["binary"]
    columns = features["numerical"] + categorical
    reference = Dataset(reference_df[columns].reset_index(drop=True), cat_features=categorical)
    batch = Dataset(new_df[columns].reset_index(drop=True), cat_features=categorical)

    numeric_limit = settings["max_numeric_drift"]
    categorical_limit = settings["max_categorical_drift"]
    duplicate_limit = settings["max_duplicate_ratio"]
    suite = Suite(
        "Fraud batch validation",
        MixedDataTypes().add_condition_rare_type_ratio_not_in_range(),
        DataDuplicates().add_condition(
            f"Duplicate ratio at most {duplicate_limit}",
            lambda ratio: ratio <= duplicate_limit,
        ),
        FeatureDrift(sort_feature_by="drift score").add_condition_drift_score_less_than(
            max_allowed_numeric_score=numeric_limit,
            max_allowed_categorical_score=categorical_limit,
        ),
    )
    result = suite.run(train_dataset=reference, test_dataset=batch)
    directory = Path(report_dir if report_dir is not None else settings["report_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / f"drift-{uuid4().hex}.html"
    result.save_as_html(str(report), as_widget=False)

    failures = []
    for check in result.results:
        if not isinstance(check, CheckResult):
            failures.append(FailedCheck(check.get_header(), None, str(check.exception)))
            continue
        details = [condition.details for condition in check.conditions_results if not condition.is_pass(True)]
        if isinstance(check.check, FeatureDrift):
            scores = {feature: value["Drift score"] for feature, value in check.value.items()}
            failed_features = {}
            for feature in columns:
                score = scores.get(feature)
                limit = categorical_limit if feature in categorical else numeric_limit
                if score is None or score > limit:
                    failed_features[feature] = score
            if failed_features or details:
                failures.append(FailedCheck(check.get_header(), failed_features or scores,
                                            "; ".join(details) or "Missing drift scores"))
        elif details:
            failures.append(FailedCheck(check.get_header(), check.value, "; ".join(details)))
    return DriftResult(not failures, tuple(failures), report)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    result = run_drift_check(pd.read_csv(args.reference), pd.read_csv(args.batch))
    print("PASS" if result.passed else "REJECT")
    for check in result.failed_checks:
        print(f"{check.name}: {check.values} ({check.details})")
    print(f"Report: {result.report_path}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
