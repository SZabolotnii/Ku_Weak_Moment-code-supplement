"""Verification script for Engel real-data experiment.

Acceptance gates:
- PROCEED: residual t_df ≤ 5, Hill α ≤ 3, and at least one fixed weak estimator
  has CV MAE ≤ 1.10 × best LAD/Huber/Tukey/MM baseline.
- NARROW: ratio 1.10–1.25; Engel remains as stability case without superiority claim.
- KILL Engel: ratio > 1.25 or heavy-tail diagnostics not confirmed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"

BASELINE_ESTIMATORS = ("lad", "huber", "tukey_biweight", "mm_estimator")


def decide_gate(
    diagnostics: dict,
    cv_mae: dict[str, float],
    *,
    primary_estimator: str,
    max_competitive_ratio: float,
    max_stability_ratio: float,
    primary_fit_success_rate: float,
    min_fit_success_rate: float,
) -> dict:
    """Evaluate the pre-declared estimator without post-hoc model selection."""
    missing = [
        name for name in (*BASELINE_ESTIMATORS, primary_estimator) if name not in cv_mae
    ]
    if missing:
        raise ValueError(f"missing CV MAE for: {', '.join(missing)}")

    best_baseline = min(float(cv_mae[name]) for name in BASELINE_ESTIMATORS)
    primary_mae = float(cv_mae[primary_estimator])
    primary_ratio = primary_mae / best_baseline
    diagnostic_pass = (
        float(diagnostics["student_t_df"]) <= 5.0
        and float(diagnostics["hill_alpha"]) <= 3.0
    )

    if primary_fit_success_rate < min_fit_success_rate:
        gate = "KILL_CONVERGENCE"
        reason = "pre-declared estimator does not meet the solver-success gate"
    elif not diagnostic_pass:
        gate = "KILL_DATASET"
        reason = "heavy-tail diagnostics not confirmed"
    elif primary_ratio <= max_competitive_ratio:
        gate = "PROCEED_COMPETITIVE"
        reason = "pre-declared estimator is competitive with the best robust baseline"
    elif primary_ratio <= max_stability_ratio:
        gate = "NARROW_STABILITY"
        reason = "retain as a stability case without an accuracy claim"
    else:
        gate = "KILL_PRIMARY"
        reason = "pre-declared estimator exceeds the stability margin"

    return {
        "gate": gate,
        "reason": reason,
        "diagnostic_pass": diagnostic_pass,
        "primary_estimator": primary_estimator,
        "primary_mae": primary_mae,
        "best_baseline_mae": best_baseline,
        "primary_ratio": primary_ratio,
        "primary_fit_success_rate": float(primary_fit_success_rate),
    }


def main() -> int:
    import yaml

    cfg = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
    estimates = pd.read_csv(RESULTS / "estimates.csv")
    cv_results = pd.read_parquet(RESULTS / "cv_results.parquet")
    diagnostics = json.loads((RESULTS / "diagnostics.json").read_text())
    inference = pd.read_csv(RESULTS / "inference.csv")

    # Heavy-tail diagnostics
    t_df = diagnostics["ols_residual_student_t_df"]
    hill_alpha = diagnostics["ols_residual_hill_alpha"]
    exk = diagnostics["ols_residual_excess_kurtosis"]
    skew = diagnostics["ols_residual_skewness"]

    print("=== Heavy-tail diagnostics (OLS residuals) ===")
    print(f"  Student-t df: {t_df:.2f}")
    print(f"  Hill alpha:   {hill_alpha:.2f}")
    print(f"  Excess kurtosis: {exk:.2f}")
    print(f"  Skewness:     {skew:.2f}")

    # Check diagnostics
    diag_pass = (t_df <= 5.0) and (hill_alpha <= 3.0)
    print(f"\n  Diagnostics pass (t_df <= 5, Hill alpha <= 3): {diag_pass}")

    # CV MAE comparison
    cv = cv_results.set_index("estimator")
    baselines = list(BASELINE_ESTIMATORS)
    baseline_maes = {}
    for b in baselines:
        if b in cv.index:
            baseline_maes[b] = cv.loc[b, "cv_mean_mae"]
            print(f"  {b}: CV MAE = {baseline_maes[b]:.4f}")

    if not baseline_maes:
        print("  ERROR: No baseline estimators found in CV results")
        return 1

    best_baseline_mae = min(baseline_maes.values())
    print(f"\n  Best baseline (LAD/Huber/Tukey/MM) CV MAE: {best_baseline_mae:.4f}")

    # Report all fixed weak estimators, but gate only the pre-declared primary.
    weak_fixed = ["wpmm1_gaussian", "wpmm3_gaussian", "weak_cf"]
    ratios = {}
    for w in weak_fixed:
        if w in cv.index:
            mae = cv.loc[w, "cv_mean_mae"]
            ratio = mae / best_baseline_mae
            ratios[w] = ratio
            print(f"  {w}: CV MAE = {mae:.4f}, ratio = {ratio:.3f}")

    if not ratios:
        print("  ERROR: No weak estimators found in CV results")
        return 1

    gate_cfg = cfg["acceptance"]
    decision = decide_gate(
        {"student_t_df": t_df, "hill_alpha": hill_alpha},
        cv["cv_mean_mae"].to_dict(),
        primary_estimator=cfg["primary_estimator"],
        max_competitive_ratio=float(gate_cfg["max_competitive_ratio"]),
        max_stability_ratio=float(gate_cfg["max_stability_ratio"]),
        primary_fit_success_rate=float(
            cv.loc[cfg["primary_estimator"], "cv_fit_success_rate"]
        ),
        min_fit_success_rate=float(gate_cfg["min_fit_success_rate"]),
    )
    gate = decision["gate"]
    reason = decision["reason"]

    print(f"\n=== GATE: {gate} ===")
    print(f"Reason: {reason}")

    # Write verification report
    report = {
        "gate": gate,
        "reason": reason,
        "diagnostics": {
            "student_t_df": t_df,
            "hill_alpha": hill_alpha,
            "excess_kurtosis": exk,
            "skewness": skew,
            "diag_pass": diag_pass,
        },
        "baseline_maes": baseline_maes,
        "best_baseline_mae": best_baseline_mae,
        "weak_ratios": ratios,
        "primary_estimator": decision["primary_estimator"],
        "primary_mae": decision["primary_mae"],
        "primary_ratio": decision["primary_ratio"],
        "primary_fit_success_rate": decision["primary_fit_success_rate"],
        "paired_cv_comparisons": pd.read_csv(
            RESULTS / "cv_paired_comparisons.csv"
        ).to_dict(orient="records"),
    }
    with open(RESULTS / "verify_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nWrote verification report to {RESULTS / 'verify_report.json'}")
    return 0 if gate in ("PROCEED_COMPETITIVE", "NARROW_STABILITY") else 1


if __name__ == "__main__":
    sys.exit(main())
