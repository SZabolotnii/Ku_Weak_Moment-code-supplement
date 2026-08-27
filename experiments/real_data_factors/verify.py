"""Independent gate for the ordered factor-data application."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import pandas as pd
import yaml


def load_run_module(path: Path):
    spec = spec_from_file_location("real_data_factors_run_verify", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(results_dir: Path) -> int:
    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    run = load_run_module(root / "run.py")
    summary = pd.read_csv(results_dir / "cv_summary.csv").set_index("estimator")
    mae = summary.mae.to_dict()
    success = summary.success_rate.to_dict()
    gate, reason, ratio = run.decide_gate(
        primary=config["primary_estimator"],
        mae=mae,
        success=success,
        baseline_names=run.BASELINES,
        max_ratio=config["acceptance"]["max_competitive_ratio"],
        min_success=config["acceptance"]["min_fit_success_rate"],
    )
    comparisons = pd.read_csv(results_dir / "paired_block_comparisons.csv")
    diagnostics = json.loads((results_dir / "diagnostics.json").read_text())
    report = {
        "gate": gate,
        "reason": reason,
        "primary_to_best_baseline_mae_ratio": ratio,
        "primary_estimator": config["primary_estimator"],
        "cv_summary": summary.reset_index().to_dict("records"),
        "paired_block_comparisons": comparisons.to_dict("records"),
        "dependence_diagnostics": diagnostics,
        "pass": gate == "PROCEED_COMPETITIVE",
    }
    (results_dir / "verify_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(f"GATE: {gate}")
    print(reason)
    print(f"primary/best-baseline MAE ratio: {ratio:.4f}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).parent / "results"))
