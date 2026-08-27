"""Where the published single-industry result sits in its own universe.

``real_data_factors`` reports that the degree-three member predicts worse than
degree one on one of 49 industry portfolios. This run applies the identical
protocol to all 49, partitions them on the frozen screen of
``PREREGISTRATION.md`` before any windowed fit, and reports every portfolio.

Two targets, because the manuscript's simulation and its real-data section do
not measure the same thing:

  A  out-of-sample prediction MAE over expanding annual folds  (the §5.2 metric)
  B  split-half slope discrepancy                              (what the Godambe
     criterion speaks to; needs no ground truth, since a more efficient
     estimator should return more reproducible slopes from disjoint halves)

The primary interval is computed per date on the cross-industry mean, not across
industries: the 49 series share three factors and the same market shocks, so an
across-industry sign test is not 49 independent tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from ku_weak_moment.inference import moving_block_mean_ci  # noqa: E402
from ku_weak_moment.linear_model import (  # noqa: E402
    lad_linear_model,
    ols_linear_model,
    weak_pmm3_linear_model,
    weak_pmm_linear_model,
)
from ku_weak_moment.simulation import start_manifest, write_manifest  # noqa: E402
from ku_weak_moment.windows import robust_scale_mad  # noqa: E402

GAUSSIAN_CONTRAST_REFERENCE = 3.822


def descriptors(residual: np.ndarray) -> dict[str, float]:
    """Quantile-based residual shape. No sample moments.

    The laws in play need not have a third or fourth moment, and judging a tail
    by sample kurtosis is the error the manuscript itself names. Every quantity
    below exists for every distribution.
    """
    r = np.asarray(residual, float)
    r = r[np.isfinite(r)]
    q = lambda p: float(np.quantile(r, p))  # noqa: E731
    median = q(0.50)
    iqr = q(0.75) - q(0.25)
    return {
        "bowley": (q(0.75) + q(0.25) - 2 * median) / iqr,
        "tail_sym": (q(0.99) + q(0.01) - 2 * median) / (q(0.99) - q(0.01)),
        "core": (q(0.90) - q(0.10)) / iqr,
        "contrast": (q(0.995) - q(0.005)) / iqr,
        "frac3": float(np.mean(np.abs(r - median) > 3 * iqr / 1.349)),
    }


def fit_panel(X: np.ndarray, y: np.ndarray, window: str, scale_mult: float):
    """The pilot, scale and estimator set of ``real_data_factors.fit_panel``."""
    lad = lad_linear_model(X, y)
    scale = robust_scale_mad(y - X @ lad.beta_hat)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.std(y - X @ lad.beta_hat)) or 1.0
    scale *= scale_mult
    return {
        "ols": ols_linear_model(X, y),
        "lad": lad,
        "wpmm1_gaussian": weak_pmm_linear_model(X, y, window, scale, beta0=lad.beta_hat),
        "wpmm3_gaussian": weak_pmm3_linear_model(X, y, window, scale, beta0=lad.beta_hat),
    }


def expanding_year_splits(years: np.ndarray, observed: np.ndarray, config: dict):
    """Expanding annual folds, restricted to the dates this portfolio observes."""
    cv = config["cv"]
    unique = np.unique(years)
    for cut in unique[cv["initial_train_years"] :]:
        train = observed & (years < cut)
        test = observed & (years == cut)
        if train.sum() < cv["min_train_observations"] or test.sum() < cv["min_test_observations"]:
            continue
        yield int(cut), train, test


def main(results_dir: Path) -> None:
    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    data_path = root / config["data_file"]
    source_path = root / config["source_file"]
    data = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    factors = config["factors"]
    industries = [c for c in data.columns if c not in {"date", *factors}]
    X = np.column_stack([np.ones(len(data)), data[factors].to_numpy(float)])
    years = data.date.dt.year.to_numpy()
    primary, baseline = config["primary_estimator"], config["baseline_estimator"]
    screen = config["screen"]

    manifest = start_manifest(
        "industry_screen", config, str(REPO), input_paths={"data": data_path, "source": source_path}
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    # Leverage is a property of the shared design, not of any portfolio.
    hat = np.einsum("ij,ji->i", X, np.linalg.pinv(X))

    rows: list[dict] = []
    per_date: dict[int, list[float]] = {}
    for name in industries:
        y = data[name].to_numpy(float)
        observed = np.isfinite(y)
        if observed.sum() < config["cv"]["min_train_observations"]:
            continue

        # --- screen: OLS residuals only, no windowed fit -----------------
        Xo, yo = X[observed], y[observed]
        residual = yo - Xo @ ols_linear_model(Xo, yo).beta_hat
        row = descriptors(residual)
        row["industry"] = name
        row["n"] = int(observed.sum())
        row["symmetry_gate"] = bool(
            abs(row["bowley"]) <= screen["max_abs_bowley"]
            and abs(row["tail_sym"]) <= screen["max_abs_tail_sym"]
        )
        row["core_gate"] = bool(row["core"] <= screen["max_core"])
        row["screen_pass"] = bool(row["symmetry_gate"] and row["core_gate"])

        # --- target A: expanding out-of-sample prediction -----------------
        errors: dict[str, list[np.ndarray]] = {}
        for _cut, train, test in expanding_year_splits(years, observed, config):
            panel = fit_panel(X[train], y[train], config["window"], config["scale_mult"])
            for key, estimate in panel.items():
                errors.setdefault(key, []).append(np.abs(y[test] - X[test] @ estimate.beta_hat))
            paired = np.abs(y[test] - X[test] @ panel[primary].beta_hat) - np.abs(
                y[test] - X[test] @ panel[baseline].beta_hat
            )
            for index, difference in zip(np.flatnonzero(test), paired):
                per_date.setdefault(int(index), []).append(float(difference))
        if not errors:
            continue
        for key, chunks in errors.items():
            row[f"A_{key}"] = float(np.mean(np.concatenate(chunks)))
        row["A_difference"] = row[f"A_{primary}"] - row[f"A_{baseline}"]
        row["A_pct"] = 100.0 * row["A_difference"] / row[f"A_{baseline}"]

        # --- target B: split-half slope discrepancy -----------------------
        index = np.flatnonzero(observed)
        half = len(index) // 2
        first, second = index[:half], index[half:]
        try:
            p1 = fit_panel(X[first], y[first], config["window"], config["scale_mult"])
            p2 = fit_panel(X[second], y[second], config["window"], config["scale_mult"])
            for key in p1:
                row[f"B_{key}"] = float(np.mean(np.abs(p1[key].beta_hat[1:] - p2[key].beta_hat[1:])))
            row["B_difference"] = row[f"B_{primary}"] - row[f"B_{baseline}"]
            row["B_pct"] = 100.0 * row["B_difference"] / row[f"B_{baseline}"]
        except Exception:  # a half that will not fit is recorded, not dropped
            for key in ("ols", "lad", primary, baseline):
                row[f"B_{key}"] = float("nan")
            row["B_difference"] = row["B_pct"] = float("nan")
        rows.append(row)
        print(f"  {name:8s} A {row['A_difference']:+.6f}  B {row['B_difference']:+.6f}", flush=True)

    summary = pd.DataFrame(rows).sort_values("core").reset_index(drop=True)
    summary.to_csv(results_dir / "summary.csv", index=False)

    # --- primary inference: per date, across the universe -----------------
    order = np.array(sorted(per_date))
    series = np.array([np.mean(per_date[i]) for i in order])
    boot = config["block_bootstrap"]
    ci_low, ci_high = moving_block_mean_ci(
        series,
        block_length=boot["block_length"],
        n_boot=boot["n_boot"],
        seed=boot["seed"],
        level=boot["level"],
    )
    pd.DataFrame(
        {
            "date": data.date.iloc[order].to_numpy(),
            "mean_paired_difference": series,
            "n_industries": [len(per_date[i]) for i in order],
        }
    ).to_csv(results_dir / "pooled_by_date.csv", index=False)

    # --- descriptive, secondary: across industries ------------------------
    a = summary.A_difference.to_numpy(float)
    b = summary.B_difference.to_numpy(float)
    b = b[np.isfinite(b)]
    published = summary.loc[summary.industry == config["published_industry"], "A_difference"]
    published_difference = float(published.iloc[0])
    passers, failers = summary[summary.screen_pass], summary[~summary.screen_pass]

    findings = {
        "n_industries": int(len(summary)),
        "n_pooled_dates": int(len(series)),
        "pooled_mean_paired_difference": float(series.mean()),
        "pooled_ci_low": ci_low,
        "pooled_ci_high": ci_high,
        "pooled_ci_excludes_zero": bool(ci_high < 0 or ci_low > 0),
        "pooled_pct_of_baseline_level": float(
            100.0 * series.mean() / summary[f"A_{baseline}"].mean()
        ),
        "published_industry": config["published_industry"],
        "published_difference": published_difference,
        "published_rank": int((a < published_difference).sum()) + 1,
        "A_primary_better_count": int((a < 0).sum()),
        "A_sign_test_pvalue_dependent": float(
            stats.binomtest(int((a < 0).sum()), len(a), 0.5).pvalue
        ),
        "B_primary_better_count": int((b < 0).sum()),
        "B_sign_test_pvalue_dependent": float(stats.binomtest(int((b < 0).sum()), len(b), 0.5).pvalue),
        "screen_pass_count": int(summary.screen_pass.sum()),
        "screen_symmetry_pass_count": int(summary.symmetry_gate.sum()),
        "screen_core_pass_count": int(summary.core_gate.sum()),
        "P1_passer_better_fraction": float((passers.A_difference < 0).mean()),
        "P1_failer_better_fraction": (
            float((failers.A_difference < 0).mean()) if len(failers) else None
        ),
        "P1_core_vs_A_correlation": float(stats.pearsonr(summary.core, summary.A_difference)[0]),
        "P1_core_vs_A_pvalue": float(stats.pearsonr(summary.core, summary.A_difference)[1]),
        "P2_A_median_pct": float(summary.A_pct.median()),
        "P2_B_median_pct": float(summary.B_pct.median()),
        "max_hat_value": float(hat.max()),
        "gaussian_core_reference": screen["gaussian_core_reference"],
        "gaussian_contrast_reference": GAUSSIAN_CONTRAST_REFERENCE,
    }
    (results_dir / "findings.json").write_text(json.dumps(findings, indent=2, sort_keys=True) + "\n")

    manifest.finished_at = time.time()
    write_manifest(results_dir / "manifest.json", manifest)
    print(json.dumps(findings, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(__file__).parent / "results")
