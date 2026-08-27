"""Real-data heavy-tail benchmark: Engel (1857) food expenditure vs household income.

Canonical quantile-regression dataset (Koenker & Bassett 1982; Koenker 2005).
n=235, one predictor. OLS residual Student-t df = 3.57, Hill alpha = 2.26,
placing it just above the infinite-variance boundary --- a genuine continuous
heavy tail, complementing the phones contamination case.

We fit OLS, LAD, Huber, Tukey, S, MM, plug-in Cauchy MLE, weak-PMM-1,
weak-PMM-3 and weak-CF. For degree-1 sweep: all four windows; for degree-3:
Gaussian, Tukey, Hann only (Cauchy-like excluded: insufficient decay for
finite windowed m6). Deployable default: Gaussian weak-PMM-1, scale_mult=1.0.
Weak-CF uses fixed frequency grid. Sweep shown separately as sensitivity
envelope.

Repeated 10x5-fold CV with train-only LAD initialization and MAD scale,
seed 2026082601; metrics: MAE and median absolute error.
Paired bootstrap B=2000, seed 2026082602; sandwich interval as secondary
fixed-scale diagnostic.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from ku_weak_moment.estimators import (
    cauchy_mle_regression, huber_regression, lad_regression,
    mm_estimator_regression, ols_regression, s_estimator_regression,
    tukey_biweight_regression, weak_cf_regression, weak_pmm3_regression,
    weak_pmm_regression,
)
from ku_weak_moment.inference import bootstrap_ci, weak_pmm1_sandwich
from ku_weak_moment.simulation import start_manifest, write_manifest
from ku_weak_moment.windows import robust_scale_mad

# The degree-1 weak-PMM member used for sandwich/bootstrap inference and as the
# residual reference: Gaussian window at one robust scale (deployable default).
REF_WINDOW = "gaussian"
REF_SCALE_MULT = 1.0


def fitted(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return beta[0] + beta[1] * x


def estimate_student_t_df(residuals: np.ndarray) -> float:
    """Fit a Student-t law and return its shape (degrees of freedom).

    ``scipy.stats.t.fit`` returns ``(df, loc, scale)``.  Keeping this unpacking
    behind a named function prevents the scale estimate from being reported as
    the tail parameter, which would make the heavy-tail gate meaningless.
    """
    df, _, _ = stats.t.fit(np.asarray(residuals, dtype=float))
    return float(df)


def beta_for_estimator(rows: list[dict], estimator: str) -> np.ndarray:
    """Return a coefficient vector by estimator identity, not panel position."""
    matches = [row for row in rows if row.get("estimator") == estimator]
    if len(matches) != 1:
        raise ValueError(
            f"expected one row for estimator {estimator!r}, found {len(matches)}"
        )
    return np.array([matches[0]["b0_hat"], matches[0]["b1_hat"]], dtype=float)


def flag_outliers(r: np.ndarray, thresh: float = 2.5) -> np.ndarray:
    """Outlier mask from standardized residuals using a robust residual scale."""
    s = robust_scale_mad(r)
    if s <= 0.0:
        s = float(np.std(r)) or 1.0
    return np.abs(r) > thresh * s


def cv_absolute_errors(
    x: np.ndarray,
    y: np.ndarray,
    fit_fn,
    n_folds: int = 5,
    n_repeats: int = 10,
    seed: int = 2026082601,
) -> pd.DataFrame:
    """Return observation-level absolute errors from repeated k-fold CV.

    Splits, LAD initialization, and all scale estimates are train-only.  Using
    ``array_split`` ensures that remainder observations are scored rather than
    silently dropped when ``n`` is not divisible by ``n_folds``.
    """
    n = len(y)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for repeat in range(n_repeats):
        folds = np.array_split(rng.permutation(n), n_folds)
        for fold, test_idx in enumerate(folds):
            train_mask = np.ones(n, dtype=bool)
            train_mask[test_idx] = False
            train_idx = np.flatnonzero(train_mask)
            if len(train_idx) < 5 or len(test_idx) < 2:
                continue
            x_tr, y_tr = x[train_idx], y[train_idx]
            x_te, y_te = x[test_idx], y[test_idx]

            b0 = lad_regression(x_tr, y_tr).beta_hat
            est = fit_fn(x_tr, y_tr, b0)
            y_pred = fitted(np.asarray(est.beta_hat, dtype=float), x_te)
            for observation, error in zip(test_idx, np.abs(y_te - y_pred)):
                rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "observation": int(observation),
                        "abs_error": float(error),
                        "fit_success": bool(getattr(est, "success", True)),
                    }
                )

    return pd.DataFrame(rows)


def cv_mae(x: np.ndarray, y: np.ndarray, fit_fn, n_folds: int = 5,
           n_repeats: int = 10, seed: int = 2026082601) -> tuple[float, float]:
    """Repeated k-fold CV returning observation-level mean and median AE."""
    errors = cv_absolute_errors(x, y, fit_fn, n_folds, n_repeats, seed)
    if errors.empty:
        return float("nan"), float("nan")
    return float(errors.abs_error.mean()), float(errors.abs_error.median())


def paired_error_bootstrap(
    observation_errors: pd.DataFrame,
    primary: str,
    baseline: str,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    """Bootstrap the paired observation-level difference primary - baseline."""
    pivot = observation_errors.pivot(
        index="observation", columns="estimator", values="mean_abs_error"
    )
    if primary not in pivot or baseline not in pivot:
        raise ValueError(f"missing paired errors for {primary!r} or {baseline!r}")
    paired = pivot[[primary, baseline]].dropna()
    diff = (paired[primary] - paired[baseline]).to_numpy(float)
    if diff.size == 0:
        raise ValueError("no complete paired observations")
    rng = np.random.default_rng(seed)
    draws = rng.choice(diff, size=(n_boot, diff.size), replace=True).mean(axis=1)
    return {
        "primary_estimator": primary,
        "baseline_estimator": baseline,
        "mean_difference": float(diff.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_observations": int(diff.size),
    }

def main(out_dir: Path) -> None:
    cfg = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(__file__).parent / cfg["data_file"]
    data = pd.read_csv(data_path)
    income = data[cfg["predictor"]].to_numpy(float)
    y = data[cfg["response"]].to_numpy(float)

    # Center and scale income: x = (income - median(income)) / 1000
    # so slope reads as change in expenditure per 1000 income units
    if cfg.get("center_income", True):
        x_raw = income - np.median(income)
    else:
        x_raw = income
    x = x_raw / cfg.get("income_scale", 1000.0)

    manifest = start_manifest(
        "real_data_engel", cfg, str(REPO), input_paths={"data": data_path}
    )

    # Robust scale from a LAD start drives the Cauchy gamma and the window scale.
    b_lad = lad_regression(x, y).beta_hat
    sc = robust_scale_mad(y - fitted(b_lad, x))
    if sc <= 0.0:
        sc = 1.0
    gamma = sc

    rows = []

    def record(name, fam, sm, est, t):
        b = np.asarray(est.beta_hat, float)
        rows.append({
            "estimator": name, "window_family": fam, "scale_mult": sm,
            "b0_hat": float(b[0]), "b1_hat": float(b[1]),
            "runtime_sec": float(t), "success": bool(est.success),
            "n_iter": int(est.n_iter), "objective_value": float(est.objective_value),
        })

    panel = [
        ("ols", "-", float("nan"), lambda: ols_regression(x, y)),
        ("lad", "-", float("nan"), lambda: lad_regression(x, y)),
        ("huber", "huber_1.345_MAD", float("nan"), lambda: huber_regression(x, y)),
        ("tukey_biweight", "tukey_compact_4.685_MAD", float("nan"),
         lambda: tukey_biweight_regression(x, y)),
        ("s_estimator", "s_tukey", float("nan"),
         lambda: s_estimator_regression(x, y, seed=cfg["bootstrap"]["seed"])),
        ("mm_estimator", "mm_tukey", float("nan"),
         lambda: mm_estimator_regression(x, y, seed=cfg["bootstrap"]["seed"])),
        ("cauchy_mle_plugin", "cauchy_mle", float(gamma),
         lambda: cauchy_mle_regression(x, y, gamma, beta0=b_lad)),
        ("weak_cf", "cf_symmetric", float("nan"),
         lambda: weak_cf_regression(x, y)),
    ]
    for name, fam, sm, fn in panel:
        t0 = time.perf_counter()
        est = fn()
        record(name, fam, sm, est, time.perf_counter() - t0)

    # weak-PMM degree 1 window/scale sweep (all four windows)
    for w in cfg["windows"]:
        for mult in w["scale_mults"]:
            scale = mult * sc
            t0 = time.perf_counter()
            est1 = weak_pmm_regression(x, y, w["family"], scale, beta0=b_lad)
            record(f"wpmm1_{w['family']}", w["family"], float(mult), est1,
                   time.perf_counter() - t0)

    # weak-PMM degree 3 window/scale sweep (fast-decay windows only)
    for w in cfg["degree3_windows"]:
        for mult in w["scale_mults"]:
            scale = mult * sc
            t0 = time.perf_counter()
            est3 = weak_pmm3_regression(x, y, w["family"], scale, beta0=b_lad)
            record(f"wpmm3_{w['family']}", w["family"], float(mult), est3,
                   time.perf_counter() - t0)

    estimates = pd.DataFrame(rows)
    # slope is per 1000 income units because x was scaled
    estimates["slope_per_1000_income"] = estimates["b1_hat"]
    estimates.to_csv(out_dir / "estimates.csv", index=False)

    # ---- Repeated CV for key estimators ----
    cv_error_frames = []

    def fit_wpmm1(xx, yy, b0):
        return weak_pmm_regression(xx, yy, REF_WINDOW, REF_SCALE_MULT * robust_scale_mad(yy - fitted(lad_regression(xx, yy).beta_hat, xx)), beta0=b0)

    def fit_wpmm3_gaussian(xx, yy, b0):
        sc_ = robust_scale_mad(yy - fitted(lad_regression(xx, yy).beta_hat, xx))
        return weak_pmm3_regression(xx, yy, "gaussian", REF_SCALE_MULT * sc_, beta0=b0)

    def fit_weak_cf(xx, yy, b0):
        return weak_cf_regression(xx, yy)

    cv_estimators = {
        "ols": lambda xx, yy, b0: ols_regression(xx, yy),
        "lad": lambda xx, yy, b0: lad_regression(xx, yy),
        "huber": lambda xx, yy, b0: huber_regression(xx, yy),
        "tukey_biweight": lambda xx, yy, b0: tukey_biweight_regression(xx, yy),
        "s_estimator": lambda xx, yy, b0: s_estimator_regression(xx, yy, seed=cfg["bootstrap"]["seed"]),
        "mm_estimator": lambda xx, yy, b0: mm_estimator_regression(xx, yy, seed=cfg["bootstrap"]["seed"]),
        "cauchy_mle_plugin": lambda xx, yy, b0: cauchy_mle_regression(xx, yy, robust_scale_mad(yy - fitted(lad_regression(xx, yy).beta_hat, xx)), beta0=b0),
        "weak_cf": fit_weak_cf,
        "wpmm1_gaussian": fit_wpmm1,
        "wpmm3_gaussian": fit_wpmm3_gaussian,
    }

    for name, fn in cv_estimators.items():
        errors = cv_absolute_errors(
            x, y, fn,
            n_folds=cfg["cv"]["n_folds"],
            n_repeats=cfg["cv"]["n_repeats"],
            seed=cfg["cv"]["seed"]
        )
        errors.insert(0, "estimator", name)
        cv_error_frames.append(errors)

    cv_errors = pd.concat(cv_error_frames, ignore_index=True)
    cv_df = (
        cv_errors.groupby("estimator", as_index=False)
        .agg(
            cv_mean_mae=("abs_error", "mean"),
            cv_median_mae=("abs_error", "median"),
            cv_fit_success_rate=("fit_success", "mean"),
        )
    )
    cv_df.to_parquet(out_dir / "cv_results.parquet")
    observation_errors = (
        cv_errors.groupby(["estimator", "observation"], as_index=False)
        .agg(mean_abs_error=("abs_error", "mean"))
    )
    observation_errors.to_parquet(out_dir / "cv_prediction_errors.parquet")

    primary = cfg["primary_estimator"]
    paired_rows = [
        paired_error_bootstrap(
            observation_errors,
            primary,
            baseline,
            n_boot=cfg["bootstrap"]["n_boot"],
            seed=cfg["bootstrap"]["seed"] + offset,
        )
        for offset, baseline in enumerate(
            ("lad", "huber", "tukey_biweight", "mm_estimator"), start=1
        )
    ]
    pd.DataFrame(paired_rows).to_csv(out_dir / "cv_paired_comparisons.csv", index=False)

    # ---- inference for the reference degree-1 weak-PMM member and OLS/MM ----
    ref_scale = REF_SCALE_MULT * sc
    beta_ref, _, se_ref = weak_pmm1_sandwich(x, y, REF_WINDOW, ref_scale)

    def fit_wpmm1_ref(xx, yy):
        b0_ = lad_regression(xx, yy).beta_hat
        return weak_pmm_regression(xx, yy, REF_WINDOW, ref_scale, beta0=b0_).beta_hat

    bcfg = cfg["bootstrap"]
    lo_w, hi_w, se_w = bootstrap_ci(x, y, fit_wpmm1_ref, level=bcfg["level"],
                                    n_boot=bcfg["n_boot"], seed=bcfg["seed"])
    lo_o, hi_o, se_o = bootstrap_ci(
        x, y, lambda xx, yy: ols_regression(xx, yy).beta_hat,
        level=bcfg["level"], n_boot=bcfg["n_boot"], seed=bcfg["seed"])
    lo_m, hi_m, se_m = bootstrap_ci(
        x, y, lambda xx, yy: mm_estimator_regression(xx, yy, seed=bcfg["seed"]).beta_hat,
        level=bcfg["level"], n_boot=bcfg["n_boot"], seed=bcfg["seed"])

    beta_mm = beta_for_estimator(rows, "mm_estimator")
    inference = pd.DataFrame([
        {"estimator": f"wpmm1_{REF_WINDOW}", "coef": "intercept",
         "estimate": float(beta_ref[0]), "sandwich_se": float(se_ref[0]),
         "boot_se": float(se_w[0]), "boot_lo": float(lo_w[0]), "boot_hi": float(hi_w[0])},
        {"estimator": f"wpmm1_{REF_WINDOW}", "coef": "slope",
         "estimate": float(beta_ref[1]), "sandwich_se": float(se_ref[1]),
         "boot_se": float(se_w[1]), "boot_lo": float(lo_w[1]), "boot_hi": float(hi_w[1])},
        {"estimator": "ols", "coef": "intercept",
         "estimate": float(rows[0]["b0_hat"]), "sandwich_se": float("nan"),
         "boot_se": float(se_o[0]), "boot_lo": float(lo_o[0]), "boot_hi": float(hi_o[0])},
        {"estimator": "ols", "coef": "slope",
         "estimate": float(rows[0]["b1_hat"]), "sandwich_se": float("nan"),
         "boot_se": float(se_o[1]), "boot_lo": float(lo_o[1]), "boot_hi": float(hi_o[1])},
        {"estimator": "mm_estimator", "coef": "intercept",
         "estimate": float(beta_mm[0]), "sandwich_se": float("nan"),
         "boot_se": float(se_m[0]), "boot_lo": float(lo_m[0]), "boot_hi": float(hi_m[0])},
        {"estimator": "mm_estimator", "coef": "slope",
         "estimate": float(beta_mm[1]), "sandwich_se": float("nan"),
         "boot_se": float(se_m[1]), "boot_lo": float(lo_m[1]), "boot_hi": float(hi_m[1])},
    ])
    inference.to_csv(out_dir / "inference.csv", index=False)

    # ---- residual diagnostics: robust (weak-PMM-1) reference vs OLS ----
    b_ols = np.array([rows[0]["b0_hat"], rows[0]["b1_hat"]])
    r_ref = y - fitted(beta_ref, x)
    r_ols = y - fitted(b_ols, x)
    resid = pd.DataFrame({
        "income": income,
        "foodexp": y,
        "fitted_wpmm1": fitted(beta_ref, x), "resid_wpmm1": r_ref,
        "fitted_ols": fitted(b_ols, x), "resid_ols": r_ols,
        "flagged_wpmm1": flag_outliers(r_ref),
        "flagged_ols": flag_outliers(r_ols),
    })
    resid.to_csv(out_dir / "residuals.csv", index=False)

    # ---- diagnostics JSON ----
    mad = robust_scale_mad(r_ols)
    exk = float(stats.kurtosis(r_ols, fisher=True, bias=False))
    sk = float(stats.skew(r_ols))
    hill_a = float(1.0 / np.mean(np.log(np.sort(np.abs(r_ols))[::-1][:max(int(len(r_ols)*0.1),5)] / np.sort(np.abs(r_ols))[::-1][max(int(len(r_ols)*0.1),5)])))
    t_df_est = estimate_student_t_df(r_ols / mad)

    diagnostics = {
        "ols_residual_excess_kurtosis": exk,
        "ols_residual_skewness": sk,
        "ols_residual_hill_alpha": hill_a,
        "ols_residual_student_t_df": float(t_df_est),
        "mad_scale": float(sc),
        "gamma": float(gamma),
        "ref_window": REF_WINDOW,
        "ref_scale_mult": REF_SCALE_MULT,
    }
    import json
    with open(out_dir / "diagnostics.json", "w") as f:
        json.dump(diagnostics, f, indent=2)

    manifest.finished_at = time.time()
    write_manifest(out_dir / "manifest.json", manifest)

    print(f"OLS slope              = {b_ols[1]:.3f}")
    print(f"weak-PMM-1 (Gaussian)  = {beta_ref[1]:.3f}  (sandwich SE {se_ref[1]:.3f})")
    print(f"flagged by weak-PMM-1: {sorted(resid.loc[resid.flagged_wpmm1, 'income'].tolist())}")
    print(f"flagged by OLS:        {sorted(resid.loc[resid.flagged_ols, 'income'].tolist())}")
    print(f"wrote estimates/inference/residuals/cv/diagnostics to {out_dir}")


if __name__ == "__main__":
    main(Path(__file__).parent / "results")
