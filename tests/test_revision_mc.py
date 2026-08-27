"""Statistical protocol guards for the post-fix revision Monte Carlo."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = spec_from_file_location("revision_mc_run", ROOT / "experiments/revision_mc/run.py")
assert SPEC is not None and SPEC.loader is not None
run = module_from_spec(SPEC)
sys.modules[SPEC.name] = run
SPEC.loader.exec_module(run)

VERIFY_SPEC = spec_from_file_location(
    "revision_mc_verify", ROOT / "experiments/revision_mc/verify.py"
)
assert VERIFY_SPEC is not None and VERIFY_SPEC.loader is not None
verify = module_from_spec(VERIFY_SPEC)
sys.modules[VERIFY_SPEC.name] = verify
VERIFY_SPEC.loader.exec_module(verify)


def test_paired_degree_comparison_joins_on_replication_not_row_order():
    frame = pd.DataFrame(
        {
            "regime": ["t3"] * 6,
            "n": [256] * 6,
            "rep": [2, 0, 1, 1, 2, 0],
            "estimator": ["wpmm1_gaussian"] * 3 + ["wpmm3_gaussian"] * 3,
            "abs_error_combined": [3.0, 1.0, 2.0, 1.5, 2.5, 0.5],
        }
    )
    differences = run.paired_replication_differences(
        frame, "wpmm3_gaussian", "wpmm1_gaussian"
    )

    np.testing.assert_allclose(np.sort(differences), [-0.5, -0.5, -0.5])


def test_wilson_interval_contains_observed_rate():
    low, high = run.wilson_interval(7, 10)
    assert low < 0.7 < high


def test_verification_does_not_select_posthoc_window_or_estimator():
    summary = pd.DataFrame(
        {
            "regime": ["cauchy"] * 3,
            "n": [1024] * 3,
            "estimator": ["wpmm3_gaussian", "wpmm1_gaussian", "ols"],
            "mae_combined": [1.05, 1.0, 10.0],
            "success_rate": [1.0, 1.0, 1.0],
            "condition_p95": [20.0, np.nan, np.nan],
            "cat_fail_any": [0.0, 0.0, 0.5],
        }
    )
    report = run.evaluate_protocol(summary, primary="wpmm3_gaussian", max_ratio=1.10)

    assert report["primary"] == "wpmm3_gaussian"
    assert report["checks"]["degree3_competitive_with_degree1"] is True


def test_threshold_checks_accept_scientific_notation_loaded_as_text():
    report = {
        "checks": {},
        "min_degree3_success_rate": 1.0,
        "max_degree3_condition_p95": 1000.0,
        "max_degree3_catastrophic_rate": 0.0,
    }
    thresholds = {
        "min_degree3_success_rate": 0.99,
        "max_probe_condition_p95": "1.0e8",
        "max_degree3_catastrophic_rate": 0.05,
    }

    checked = verify.apply_threshold_checks(report, thresholds)

    assert checked["pass"] is True
    assert checked["checks"]["condition_threshold"] is True
