"""Ordered real-data benchmark on official daily Fama--French data."""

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

from ku_weak_moment.inference import (  # noqa: E402
    estimating_equation_hac_covariance,
    moving_block_mean_ci,
)
from ku_weak_moment.linear_model import (  # noqa: E402
    huber_linear_model,
    lad_linear_model,
    ols_linear_model,
    tukey_biweight_linear_model,
    weak_pmm3_linear_model,
    weak_pmm_linear_model,
)
from ku_weak_moment.simulation import start_manifest, write_manifest  # noqa: E402
from ku_weak_moment.windows import get_window, get_window_deriv, robust_scale_mad  # noqa: E402

BASELINES = ["ols", "lad", "huber", "tukey_biweight", "wpmm1_gaussian"]


def expanding_year_splits(
    dates: pd.DatetimeIndex | pd.Series, initial_train_years: int
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    ordered = pd.DatetimeIndex(dates)
    years = sorted(np.unique(ordered.year))
    if initial_train_years <= 0 or len(years) <= initial_train_years:
        raise ValueError("not enough calendar years for expanding splits")
    splits = []
    for test_year in years[initial_train_years:]:
        train = np.flatnonzero(ordered.year < test_year)
        test = np.flatnonzero(ordered.year == test_year)
        if train.size and test.size:
            splits.append((train, test, int(test_year)))
    return splits


def fit_panel(X: np.ndarray, y: np.ndarray, window: str, scale_mult: float):
    lad = lad_linear_model(X, y)
    scale = robust_scale_mad(y - X @ lad.beta_hat)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.std(y - X @ lad.beta_hat)) or 1.0
    scale *= scale_mult
    return {
        "ols": ols_linear_model(X, y),
        "lad": lad,
        "huber": huber_linear_model(X, y),
        "tukey_biweight": tukey_biweight_linear_model(X, y),
        "wpmm1_gaussian": weak_pmm_linear_model(X, y, window, scale, beta0=lad.beta_hat),
        "wpmm3_gaussian": weak_pmm3_linear_model(X, y, window, scale, beta0=lad.beta_hat),
    }


def decide_gate(
    *,
    primary: str,
    mae: dict[str, float],
    success: dict[str, float],
    baseline_names: list[str],
    max_ratio: float,
    min_success: float,
) -> tuple[str, str, float]:
    if primary not in mae or primary not in success:
        return "KILL_MISSING_PRIMARY", "predeclared estimator is absent", float("nan")
    if success[primary] < min_success:
        return "KILL_CONVERGENCE", "predeclared estimator misses the fit-success gate", float("nan")
    available = [mae[name] for name in baseline_names if name in mae and np.isfinite(mae[name])]
    if not available:
        return "KILL_MISSING_BASELINE", "no robust baseline is available", float("nan")
    ratio = mae[primary] / min(available)
    if ratio <= max_ratio:
        return "PROCEED_COMPETITIVE", "predeclared estimator is competitive out of sample", ratio
    return "NARROW_TIME_SERIES", "predeclared estimator is not competitive out of sample", ratio


def ljung_box(residual: np.ndarray, max_lag: int) -> tuple[float, float]:
    centered = residual - np.mean(residual)
    denominator = float(centered @ centered)
    autocorrelations = np.array(
        [float(centered[lag:] @ centered[:-lag] / denominator) for lag in range(1, max_lag + 1)]
    )
    n_obs = len(centered)
    statistic = n_obs * (n_obs + 2.0) * float(
        np.sum(autocorrelations**2 / (n_obs - np.arange(1, max_lag + 1)))
    )
    return statistic, float(stats.chi2.sf(statistic, max_lag))


def hac_components(name: str, estimate, X: np.ndarray, y: np.ndarray):
    residual = y - X @ estimate.beta_hat
    if name == "ols":
        return residual, np.ones_like(residual)
    if name == "huber":
        cutoff = estimate.window_scale
        return np.clip(residual, -cutoff, cutoff), (np.abs(residual) < cutoff).astype(float)
    if name in {"tukey_biweight", "wpmm1_gaussian"}:
        family = "tukey_compact" if name == "tukey_biweight" else "gaussian"
        weight = get_window(family)(residual, estimate.window_scale)
        derivative = get_window_deriv(family)(residual, estimate.window_scale)
        return weight * residual, weight + derivative * residual
    if name == "wpmm3_gaussian":
        kappa = float(estimate.diagnostics["kappa_star"])
        weight = get_window("gaussian")(residual, estimate.window_scale)
        derivative = get_window_deriv("gaussian")(residual, estimate.window_scale)
        polynomial = kappa * residual - residual**3
        return weight * polynomial, derivative * polynomial + weight * (kappa - 3.0 * residual**2)
    raise ValueError(f"HAC score not implemented for {name}")


def main(results_dir: Path) -> None:
    config_path = Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    data_path = Path(__file__).with_name(config["data_file"])
    source_path = Path(__file__).with_name(config["source_file"])
    data = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    factor_names = config["factors"]
    X = np.column_stack([np.ones(len(data)), data[factor_names].to_numpy(float)])
    y = data.industry_excess.to_numpy(float)
    coefficient_names = ["alpha", *factor_names]
    manifest = start_manifest(
        "real_data_factors",
        config,
        str(REPO),
        input_paths={"data": data_path, "source": source_path},
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    full_panel = fit_panel(X, y, config["window"], config["scale_mult"])
    estimate_rows = []
    for name, estimate in full_panel.items():
        for coefficient, value in zip(coefficient_names, estimate.beta_hat):
            estimate_rows.append(
                {
                    "estimator": name,
                    "coefficient": coefficient,
                    "estimate": float(value),
                    "success": bool(estimate.success),
                    "n_iter": int(estimate.n_iter),
                    "window_scale": float(estimate.window_scale),
                    "kappa_star": float(estimate.diagnostics.get("kappa_star", np.nan)),
                    "probe_condition_number": float(
                        estimate.diagnostics.get("probe_condition_number", np.nan)
                    ),
                }
            )
    pd.DataFrame(estimate_rows).to_csv(results_dir / "estimates.csv", index=False)

    folds = expanding_year_splits(data.date, config["cv"]["initial_train_years"])
    prediction_rows = []
    fold_rows = []
    for train, test, test_year in folds:
        panel = fit_panel(X[train], y[train], config["window"], config["scale_mult"])
        for name, estimate in panel.items():
            errors = np.abs(y[test] - X[test] @ estimate.beta_hat)
            fold_rows.append(
                {
                    "test_year": test_year,
                    "estimator": name,
                    "mae": float(errors.mean()),
                    "median_ae": float(np.median(errors)),
                    "success": bool(estimate.success),
                    "n_test": int(len(test)),
                }
            )
            prediction_rows.extend(
                {
                    "date": data.date.iloc[index],
                    "test_year": test_year,
                    "estimator": name,
                    "abs_error": float(error),
                    "success": bool(estimate.success),
                }
                for index, error in zip(test, errors)
            )
    folds_frame = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    folds_frame.to_csv(results_dir / "cv_folds.csv", index=False)
    predictions.to_parquet(results_dir / "cv_prediction_errors.parquet", index=False)
    cv_summary = (
        predictions.groupby("estimator")
        .agg(mae=("abs_error", "mean"), median_ae=("abs_error", "median"), success_rate=("success", "mean"), n_predictions=("abs_error", "size"))
        .reset_index()
    )
    cv_summary.to_csv(results_dir / "cv_summary.csv", index=False)

    primary = config["primary_estimator"]
    pivot = predictions.pivot(index="date", columns="estimator", values="abs_error")
    comparison_rows = []
    bootstrap = config["block_bootstrap"]
    for baseline in BASELINES:
        paired = pivot[[primary, baseline]].dropna()
        difference = (paired[primary] - paired[baseline]).to_numpy(float)
        low, high = moving_block_mean_ci(
            difference,
            block_length=bootstrap["block_length"],
            n_boot=bootstrap["n_boot"],
            seed=bootstrap["seed"],
            level=bootstrap["level"],
        )
        comparison_rows.append(
            {
                "primary": primary,
                "baseline": baseline,
                "mean_mae_difference": float(difference.mean()),
                "ci_low": low,
                "ci_high": high,
                "block_length": bootstrap["block_length"],
                "n_dates": int(len(difference)),
            }
        )
    pd.DataFrame(comparison_rows).to_csv(results_dir / "paired_block_comparisons.csv", index=False)

    inference_rows = []
    for name in ["ols", "huber", "tukey_biweight", "wpmm1_gaussian", "wpmm3_gaussian"]:
        estimate = full_panel[name]
        psi, psi_prime = hac_components(name, estimate, X, y)
        covariance = estimating_equation_hac_covariance(
            X, psi=psi, psi_prime=psi_prime, max_lag=config["hac"]["max_lag"]
        )
        standard_errors = np.sqrt(np.clip(np.diag(covariance), 0.0, np.inf))
        for coefficient, value, standard_error in zip(
            coefficient_names, estimate.beta_hat, standard_errors
        ):
            inference_rows.append(
                {
                    "estimator": name,
                    "coefficient": coefficient,
                    "estimate": float(value),
                    "hac_se": float(standard_error),
                    "ci_low": float(value - 1.96 * standard_error),
                    "ci_high": float(value + 1.96 * standard_error),
                    "max_lag": config["hac"]["max_lag"],
                }
            )
    pd.DataFrame(inference_rows).to_csv(results_dir / "hac_inference.csv", index=False)

    ols_residual = y - X @ full_panel["ols"].beta_hat
    lb_statistic, lb_pvalue = ljung_box(ols_residual, config["hac"]["max_lag"])
    diagnostics = {
        "n_observations": int(len(y)),
        "first_date": data.date.min().date().isoformat(),
        "last_date": data.date.max().date().isoformat(),
        "ols_residual_skewness": float(stats.skew(ols_residual, bias=False)),
        "ols_residual_excess_kurtosis": float(stats.kurtosis(ols_residual, fisher=True, bias=False)),
        "ols_residual_acf1": float(np.corrcoef(ols_residual[1:], ols_residual[:-1])[0, 1]),
        "ljung_box_lag": config["hac"]["max_lag"],
        "ljung_box_statistic": lb_statistic,
        "ljung_box_pvalue": lb_pvalue,
        "n_expanding_folds": len(folds),
    }
    (results_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n"
    )
    manifest.finished_at = time.time()
    write_manifest(results_dir / "manifest.json", manifest)
    print(cv_summary.to_string(index=False))
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main(Path(__file__).parent / "results")
