"""Guards for honest degree-specific reporting on the phones benchmark."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("real_data_phones_verify", ROOT / "experiments/real_data_phones/verify.py")
assert SPEC is not None and SPEC.loader is not None
verify = module_from_spec(SPEC)
sys.modules[SPEC.name] = verify
SPEC.loader.exec_module(verify)

RUN_SPEC = spec_from_file_location(
    "real_data_phones_run", ROOT / "experiments/real_data_phones/run.py"
)
assert RUN_SPEC is not None and RUN_SPEC.loader is not None
run = module_from_spec(RUN_SPEC)
sys.modules[RUN_SPEC.name] = run
RUN_SPEC.loader.exec_module(run)


def test_degree3_failure_cannot_be_hidden_by_a_successful_sweep_member():
    estimates = pd.DataFrame(
        {
            "estimator": ["wpmm3_gaussian", "wpmm3_gaussian", "wpmm1_gaussian"],
            "scale_mult": [1.0, 5.0, 1.0],
            "b1_hat": [2.1, 1.1, 1.1],
            "success": [False, True, True],
        }
    )
    gates = verify.degree_specific_gates(
        estimates,
        primary_degree1="wpmm1_gaussian",
        primary_degree3="wpmm3_gaussian",
        primary_scale=1.0,
        consensus_slope=1.1,
    )

    assert gates["degree1_gate"] == "PROCEED_VERTICAL_CONTAMINATION"
    assert gates["degree3_gate"] == "KILL_CONVERGENCE"
    assert gates["overall_verdict"] == "NARROW_DEGREE1_ONLY"


def test_inference_reference_is_derived_from_predeclared_primary():
    estimator, window, scale_mult = run.primary_degree1_settings(
        {"primary_degree1": "wpmm1_gaussian", "primary_scale_mult": 1.0}
    )

    assert estimator == "wpmm1_gaussian"
    assert window == "gaussian"
    assert scale_mult == 1.0
