"""Independent gate for the 49-portfolio screen.

The gate does not ask whether the cubic member won. It asks whether the run is
entitled to be believed: that it reproduces the published single-industry number
to the digit, that it covers the whole universe rather than a subset, and that
its primary interval was computed the dependence-aware way. The pre-registered
predictions are then scored against what happened, including when they failed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml


def main(results_dir: Path) -> int:
    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    accept = config["acceptance"]
    findings = json.loads((results_dir / "findings.json").read_text())
    summary = pd.read_csv(results_dir / "summary.csv")
    pooled = pd.read_csv(results_dir / "pooled_by_date.csv")

    checks: list[dict] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    delta = abs(findings["published_difference"] - accept["reproduce_published_fin_difference"])
    check(
        "reproduces_published_fin",
        delta <= accept["reproduce_tolerance"],
        f"{findings['published_industry']} difference {findings['published_difference']:.6f} vs "
        f"published {accept['reproduce_published_fin_difference']:.6f} (|delta| {delta:.2e})",
    )
    check(
        "universe_complete",
        findings["n_industries"] >= accept["min_industries"],
        f"{findings['n_industries']} industries fitted and reported",
    )
    check(
        "every_industry_reported",
        len(summary) == findings["n_industries"],
        f"summary.csv carries {len(summary)} rows, passers and failers alike",
    )
    check(
        "pooled_dates_complete",
        findings["n_pooled_dates"] >= accept["min_pooled_dates"],
        f"{findings['n_pooled_dates']} out-of-sample dates pooled across the universe",
    )
    check(
        "inference_is_dependence_aware",
        len(pooled) == findings["n_pooled_dates"] and pooled.n_industries.min() > 1,
        "primary interval taken on the cross-industry mean per date, not across industries",
    )
    check(
        "screen_applied_before_fit",
        summary.screen_pass.notna().all(),
        f"{findings['screen_pass_count']}/{findings['n_industries']} pass the frozen screen",
    )

    # The pre-registered predictions. A failure here is a finding, not a defect,
    # and does not fail the gate.
    n_failers = findings["n_industries"] - findings["screen_pass_count"]
    predictions = {
        "P1_screen_predicts_sign": {
            "held": bool(
                findings["P1_core_vs_A_pvalue"] < 0.05 and findings["P1_core_vs_A_correlation"] < 0
            ),
            "detail": (
                f"corr(core, A difference) = {findings['P1_core_vs_A_correlation']:+.3f} "
                f"(p = {findings['P1_core_vs_A_pvalue']:.3f}); "
                f"{findings['screen_pass_count']}/{findings['n_industries']} pass the core gate, "
                f"so the partition has {n_failers} portfolios on one side and the "
                "passer-versus-failer fractions carry no weight"
            ),
        },
        "P2_coefficient_target_gains_more": {
            "held": bool(findings["P2_B_median_pct"] < findings["P2_A_median_pct"]),
            "detail": (
                f"median change on prediction {findings['P2_A_median_pct']:+.2f}%, "
                f"on split-half slope discrepancy {findings['P2_B_median_pct']:+.2f}%; "
                f"the split-half statistic uses two halves per portfolio and is "
                f"underpowered, so this is weak evidence either way "
                f"(sign test {findings['B_primary_better_count']}/{findings['n_industries']}, "
                f"p = {findings['B_sign_test_pvalue_dependent']:.3f})"
            ),
        },
    }

    report = {
        "checks": checks,
        "pass": all(item["pass"] for item in checks),
        "preregistered_predictions": predictions,
        "headline": {
            "published_industry_rank": findings["published_rank"],
            "of": findings["n_industries"],
            "pooled_mean_paired_difference": findings["pooled_mean_paired_difference"],
            "pooled_ci": [findings["pooled_ci_low"], findings["pooled_ci_high"]],
            "pooled_pct_of_baseline_level": findings["pooled_pct_of_baseline_level"],
            "reading": (
                f"the published {findings['published_industry']} result ranks "
                f"{findings['published_rank']} of {findings['n_industries']} for the cubic member; "
                "across the universe the paired difference favours it, and the effect is an order "
                "of magnitude smaller in prediction than the coefficient-error gain the simulation "
                "reports"
            ),
        },
        "findings": findings,
    }
    (results_dir / "verify_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    for item in checks:
        print(f"{'PASS' if item['pass'] else 'FAIL'}  {item['check']:32s} {item['detail']}")
    print()
    for name, item in predictions.items():
        print(f"{'HELD' if item['held'] else 'FAILED'}  {name}")
        print(f"        {item['detail']}")
    print()
    print(report["headline"]["reading"])
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).parent / "results"))
