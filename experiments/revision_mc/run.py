"""Unified post-fix Monte Carlo evidence for the revised manuscript."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from ku_weak_moment.estimators import (  # noqa: E402
    cauchy_mle_regression,
    huber_regression,
    lad_regression,
    ols_regression,
    tukey_biweight_regression,
    weak_cf_regression,
    weak_pmm3_regression,
    weak_pmm_regression,
)
from ku_weak_moment.simulation import (  # noqa: E402
    make_seed_grid,
    sample_alpha_stable,
    sample_contaminated_gaussian,
    start_manifest,
    write_manifest,
)
from ku_weak_moment.windows import robust_scale_mad  # noqa: E402


def student_t_mle_regression(x: np.ndarray, y: np.ndarray, df: float, beta0: np.ndarray):
    X = np.column_stack([np.ones_like(x), x])

    def objective(beta: np.ndarray) -> float:
        residual = y - X @ beta
        return float(np.sum(np.log1p(residual**2 / df)))

    return minimize(
        objective,
        beta0,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 5000},
    )


def generate_errors(rng: np.random.Generator, regime: dict, n_obs: int) -> np.ndarray:
    kind = regime["kind"]
    if kind == "cauchy":
        return float(regime["gamma"]) * rng.standard_cauchy(n_obs)
    if kind == "t":
        return rng.standard_t(float(regime["df"]), size=n_obs)
    if kind == "contam":
        return sample_contaminated_gaussian(
            rng, n_obs, float(regime["eps"]), float(regime["scale_contam"])
        )
    if kind == "alpha_stable":
        return sample_alpha_stable(
            rng, n_obs, float(regime["alpha"]), float(regime["beta"])
        )
    raise ValueError(f"unknown regime kind {kind!r}")


def fit_estimators(x: np.ndarray, y: np.ndarray, regime: dict, config: dict):
    lad = lad_regression(x, y)
    scale = robust_scale_mad(y - (lad.beta_hat[0] + lad.beta_hat[1] * x))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    scale *= float(config["scale_mult"])
    estimates = {
        "ols": ols_regression(x, y),
        "lad": lad,
        "huber": huber_regression(x, y),
        "tukey_biweight": tukey_biweight_regression(x, y),
        "weak_cf": weak_cf_regression(
            x, y, n_freq=int(config["weak_cf_frequencies"]), beta0=lad.beta_hat
        ),
        "wpmm1_gaussian": weak_pmm_regression(
            x, y, config["window"], scale, beta0=lad.beta_hat
        ),
        "wpmm3_gaussian": weak_pmm3_regression(
            x, y, config["window"], scale, beta0=lad.beta_hat
        ),
    }
    if regime["oracle"] == "cauchy":
        estimates["matched_mle"] = cauchy_mle_regression(
            x, y, float(regime["gamma"]), beta0=lad.beta_hat
        )
    elif regime["oracle"] == "t":
        result = student_t_mle_regression(x, y, float(regime["df"]), lad.beta_hat)
        from ku_weak_moment.estimators import Estimate

        estimates["matched_mle"] = Estimate(
            beta_hat=result.x,
            success=bool(result.success),
            objective_value=float(result.fun),
            n_iter=int(result.nit),
            window_family="matched_mle",
        )
    return estimates


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("invalid binomial counts")
    rate = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (rate + z**2 / (2.0 * trials)) / denominator
    half_width = z * np.sqrt(rate * (1.0 - rate) / trials + z**2 / (4.0 * trials**2)) / denominator
    return float(center - half_width), float(center + half_width)


def paired_replication_differences(
    frame: pd.DataFrame, primary: str, comparator: str
) -> np.ndarray:
    pivot = frame.pivot(index="rep", columns="estimator", values="abs_error_combined")
    paired = pivot[[primary, comparator]].dropna().sort_index()
    return (paired[primary] - paired[comparator]).to_numpy(float)


def paired_bootstrap_interval(
    differences: np.ndarray, *, n_boot: int, seed: int, level: float
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sample = np.asarray(differences, dtype=float)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 200):
        size = min(200, n_boot - start)
        indices = rng.integers(0, len(sample), size=(size, len(sample)))
        means[start : start + size] = sample[indices].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _nan_quantile(values: pd.Series, probability: float) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.quantile(finite, probability)) if finite.size else float("nan")


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby(["regime", "n", "estimator"], dropna=False)
        .agg(
            mae_b0=("err0", lambda values: float(np.mean(np.abs(values)))),
            mae_b1=("err1", lambda values: float(np.mean(np.abs(values)))),
            bias_b0=("err0", "mean"),
            bias_b1=("err1", "mean"),
            median_abs_error=("abs_error_combined", "median"),
            cat_fail_any=("catastrophic", "mean"),
            success_rate=("success", "mean"),
            condition_median=("probe_condition_number", lambda values: _nan_quantile(values, 0.5)),
            condition_p95=("probe_condition_number", lambda values: _nan_quantile(values, 0.95)),
            n_reps=("rep", "size"),
        )
        .reset_index()
    )
    summary["mae_combined"] = (summary.mae_b0 + summary.mae_b1) / 2.0
    success_intervals = [wilson_interval(int(round(row.success_rate * row.n_reps)), int(row.n_reps)) for row in summary.itertuples()]
    summary["success_ci_low"] = [interval[0] for interval in success_intervals]
    summary["success_ci_high"] = [interval[1] for interval in success_intervals]
    return summary


def evaluate_protocol(summary: pd.DataFrame, *, primary: str, max_ratio: float) -> dict:
    degree3 = summary[summary.estimator == primary]
    degree1 = summary[summary.estimator == "wpmm1_gaussian"]
    paired = degree3.merge(degree1, on=["regime", "n"], suffixes=("_d3", "_d1"))
    ratios = paired.mae_combined_d3 / paired.mae_combined_d1
    conditions = degree3.condition_p95.dropna()
    checks = {
        "degree3_competitive_with_degree1": bool((ratios <= max_ratio).all()),
        "degree3_success_ge_0p99": bool((degree3.success_rate >= 0.99).all()),
        "degree3_condition_finite": bool(len(conditions) == len(degree3) and np.isfinite(conditions).all()),
        "degree3_no_catastrophic_explosion": bool((degree3.cat_fail_any < 0.05).all()),
    }
    return {
        "primary": primary,
        "checks": checks,
        "max_degree3_to_degree1_mae_ratio": float(ratios.max()),
        "min_degree3_success_rate": float(degree3.success_rate.min()),
        "max_degree3_condition_p95": float(conditions.max()) if len(conditions) else float("nan"),
        "max_degree3_catastrophic_rate": float(degree3.cat_fail_any.max()),
        "pass": bool(all(checks.values())),
    }


def main(results_dir: Path) -> None:
    config_path = Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = start_manifest("revision_mc", config, str(REPO))
    seeds = make_seed_grid(int(config["base_seed"]), int(config["replications"]))
    beta_true = np.asarray(config["beta_true"], dtype=float)
    rows = []
    for regime_index, regime in enumerate(config["regimes"]):
        for n_obs in config["sample_sizes"]:
            started = time.perf_counter()
            x = np.linspace(-1.0, 1.0, int(n_obs))
            for replication, seed in enumerate(seeds):
                rng = np.random.default_rng(seed + 1009 * regime_index + 17 * int(n_obs))
                errors = generate_errors(rng, regime, int(n_obs))
                y = beta_true[0] + beta_true[1] * x + errors
                for name, estimate in fit_estimators(x, y, regime, config).items():
                    error = np.asarray(estimate.beta_hat) - beta_true
                    combined = float(np.mean(np.abs(error)))
                    rows.append(
                        {
                            "regime": regime["name"],
                            "n": int(n_obs),
                            "rep": replication,
                            "estimator": name,
                            "b0_hat": float(estimate.beta_hat[0]),
                            "b1_hat": float(estimate.beta_hat[1]),
                            "err0": float(error[0]),
                            "err1": float(error[1]),
                            "abs_error_combined": combined,
                            "catastrophic": bool(np.max(np.abs(error)) > 5.0),
                            "success": bool(estimate.success),
                            "kappa_star": float(estimate.diagnostics.get("kappa_star", np.nan)),
                            "probe_condition_number": float(
                                estimate.diagnostics.get("probe_condition_number", np.nan)
                            ),
                        }
                    )
            print(
                f"{regime['name']} n={n_obs}: {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_parquet(results_dir / "results.parquet", index=False)
    summary = summarize(frame)
    summary.to_csv(results_dir / "summary.csv", index=False)

    bootstrap = config["bootstrap"]
    comparisons = []
    for (regime, n_obs), cell in frame.groupby(["regime", "n"]):
        differences = paired_replication_differences(
            cell, "wpmm3_gaussian", "wpmm1_gaussian"
        )
        low, high = paired_bootstrap_interval(
            differences,
            n_boot=int(bootstrap["n_boot"]),
            seed=int(bootstrap["seed"]) + int(n_obs),
            level=float(bootstrap["level"]),
        )
        comparisons.append(
            {
                "regime": regime,
                "n": int(n_obs),
                "primary": "wpmm3_gaussian",
                "comparator": "wpmm1_gaussian",
                "mean_mae_difference": float(differences.mean()),
                "ci_low": low,
                "ci_high": high,
                "n_pairs": int(len(differences)),
            }
        )
    pd.DataFrame(comparisons).to_csv(results_dir / "paired_degree_comparisons.csv", index=False)
    protocol = evaluate_protocol(
        summary,
        primary=config["primary_estimator"],
        max_ratio=float(config["acceptance"]["max_degree3_to_degree1_mae_ratio"]),
    )
    (results_dir / "protocol_summary.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )
    manifest.finished_at = time.time()
    write_manifest(results_dir / "manifest.json", manifest)
    print(f"wrote {len(frame)} rows; protocol pass={protocol['pass']}")


if __name__ == "__main__":
    main(Path(__file__).parent / "results")
