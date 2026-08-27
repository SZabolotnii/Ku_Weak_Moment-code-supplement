"""Verify the predeclared revision Monte Carlo protocol."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import pandas as pd
import yaml


def apply_threshold_checks(report: dict, thresholds: dict) -> dict:
    """Add explicitly typed acceptance checks to a protocol report."""
    report["checks"]["degree3_success_threshold"] = (
        report["min_degree3_success_rate"]
        >= float(thresholds["min_degree3_success_rate"])
    )
    report["checks"]["condition_threshold"] = (
        report["max_degree3_condition_p95"]
        <= float(thresholds["max_probe_condition_p95"])
    )
    report["checks"]["catastrophic_threshold"] = (
        report["max_degree3_catastrophic_rate"]
        <= float(thresholds["max_degree3_catastrophic_rate"])
    )
    report["pass"] = bool(all(report["checks"].values()))
    return report


def main(results_dir: Path) -> int:
    root = Path(__file__).parent
    spec = spec_from_file_location("revision_mc_run_verify", root / "run.py")
    assert spec is not None and spec.loader is not None
    run = module_from_spec(spec)
    sys.modules[spec.name] = run
    spec.loader.exec_module(run)
    config = yaml.safe_load((root / "config.yaml").read_text())
    summary = pd.read_csv(results_dir / "summary.csv")
    report = run.evaluate_protocol(
        summary,
        primary=config["primary_estimator"],
        max_ratio=float(config["acceptance"]["max_degree3_to_degree1_mae_ratio"]),
    )
    thresholds = config["acceptance"]
    report = apply_threshold_checks(report, thresholds)
    report["paired_degree_comparisons"] = pd.read_csv(
        results_dir / "paired_degree_comparisons.csv"
    ).to_dict("records")
    (results_dir / "verify_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).parent / "results"))
