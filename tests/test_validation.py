from dataclasses import asdict

import pytest

from monitoring.validation import run_drift_check
from scripts.make_drifted_batch import generate_batch
from src.generate_data import generate


@pytest.mark.parametrize("inject_drift", [False, True])
def test_gate_accepts_clean_batch_and_reports_shift(tmp_path, inject_drift):
    reference = generate(n_rows=1500).drop(columns="is_fraud")
    batch = generate_batch(43, inject_drift=inject_drift, n_rows=1500).drop(columns="is_fraud")

    result = run_drift_check(reference, batch, report_dir=tmp_path)

    assert result.report_path.is_file()
    assert result.report_path.stat().st_size > 0
    assert result.passed is not inject_drift
    if inject_drift:
        failures = [asdict(check) for check in result.failed_checks]
        drift = next(check["values"] for check in failures if "Feature Drift" in check["name"])
        assert {"amount", "merchant_category"} <= drift.keys()
    else:
        assert not result.failed_checks
