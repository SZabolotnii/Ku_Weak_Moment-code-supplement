"""Robust and windowed estimators for an arbitrary linear-model design.

Unlike the historical ``*_regression`` wrappers, these functions accept a
complete ``n x p`` design matrix.  The caller is responsible for adding an
intercept column.  This keeps the original two-parameter API stable while
supporting the three-factor time-series application in the revision.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import minimize, root

from .estimators import Estimate, _weak_pmm3_kappa
from .windows import get_window, get_window_deriv, robust_scale_mad

_SCORE_TOL = 1e-7


def _validate_design(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.asarray(X, dtype=float)
    response = np.asarray(y, dtype=float)
    if design.ndim != 2 or response.ndim != 1 or design.shape[0] != response.size:
        raise ValueError("X must be n by p and y must contain n observations")
    if design.shape[0] == 0 or design.shape[1] == 0:
        raise ValueError("linear-model design must be non-empty")
    if not np.all(np.isfinite(design)) or not np.all(np.isfinite(response)):
        raise ValueError("X and y must be finite")
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("linear-model design must have full column rank")
    return design, response


def _irwls_linear_model(
    X: np.ndarray,
    y: np.ndarray,
    weight_fn: Callable[[np.ndarray], np.ndarray],
    beta0: np.ndarray,
    *,
    max_iter: int = 300,
    tol: float = 1e-9,
) -> tuple[np.ndarray, bool, int]:
    beta = np.asarray(beta0, dtype=float).copy()
    for iteration in range(max_iter):
        residual = y - X @ beta
        weights = np.asarray(weight_fn(residual), dtype=float)
        if weights.shape != residual.shape or not np.all(np.isfinite(weights)):
            return beta, False, iteration
        if float(weights.sum()) <= 0.0:
            return beta, False, iteration
        XtW = X.T * weights
        try:
            beta_new = np.linalg.solve(XtW @ X, XtW @ y)
        except np.linalg.LinAlgError:
            return beta, False, iteration
        if np.max(np.abs(beta_new - beta)) < tol:
            return beta_new, True, iteration + 1
        beta = beta_new
    return beta, False, max_iter


def ols_linear_model(X: np.ndarray, y: np.ndarray) -> Estimate:
    design, response = _validate_design(X, y)
    beta, *_ = np.linalg.lstsq(design, response, rcond=None)
    residual = response - design @ beta
    return Estimate(
        beta_hat=beta,
        success=True,
        objective_value=float(np.mean(residual**2)),
        window_family="ols",
    )


def lad_linear_model(
    X: np.ndarray, y: np.ndarray, beta0: np.ndarray | None = None
) -> Estimate:
    design, response = _validate_design(X, y)
    if beta0 is None:
        beta0 = np.linalg.lstsq(design, response, rcond=None)[0]
    start = np.asarray(beta0, dtype=float)
    if start.shape != (design.shape[1],):
        raise ValueError("beta0 dimension does not match X")

    result = minimize(
        lambda beta: float(np.sum(np.abs(response - design @ beta))),
        x0=start,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 10000},
    )
    return Estimate(
        beta_hat=result.x,
        success=bool(result.success),
        objective_value=float(result.fun),
        n_iter=int(result.nit),
        window_family="lad",
    )


def weak_pmm_linear_model(
    X: np.ndarray,
    y: np.ndarray,
    window: str,
    scale: float,
    beta0: np.ndarray | None = None,
) -> Estimate:
    design, response = _validate_design(X, y)
    start = lad_linear_model(design, response).beta_hat if beta0 is None else np.asarray(beta0, float)
    if start.shape != (design.shape[1],):
        raise ValueError("beta0 dimension does not match X")
    weight = get_window(window)
    beta, success, n_iter = _irwls_linear_model(
        design, response, lambda residual: weight(residual, scale), start
    )
    residual = response - design @ beta
    weights = weight(residual, scale)
    objective = (
        float(np.sum(weights * residual**2) / weights.sum())
        if float(weights.sum()) > 0.0
        else float("nan")
    )
    return Estimate(
        beta_hat=beta,
        success=success,
        objective_value=objective,
        n_iter=n_iter,
        window_family=window,
        window_scale=float(scale),
    )


def huber_linear_model(X: np.ndarray, y: np.ndarray, c_mult: float = 1.345) -> Estimate:
    design, response = _validate_design(X, y)
    start = lad_linear_model(design, response).beta_hat
    residual0 = response - design @ start
    scale = robust_scale_mad(residual0)
    if scale <= 0.0:
        return Estimate(beta_hat=start, success=True, window_family="huber", window_scale=0.0)
    cutoff = c_mult * scale

    def weights(residual: np.ndarray) -> np.ndarray:
        absolute = np.abs(residual)
        result = np.ones_like(residual)
        mask = absolute > cutoff
        result[mask] = cutoff / np.maximum(absolute[mask], 1e-15)
        return result

    beta, success, n_iter = _irwls_linear_model(design, response, weights, start)
    residual = response - design @ beta
    absolute = np.abs(residual)
    objective = float(
        np.sum(np.where(absolute <= cutoff, 0.5 * residual**2, cutoff * (absolute - 0.5 * cutoff)))
    )
    return Estimate(
        beta_hat=beta,
        success=success,
        objective_value=objective,
        n_iter=n_iter,
        window_family="huber",
        window_scale=float(cutoff),
    )


def tukey_biweight_linear_model(
    X: np.ndarray, y: np.ndarray, c_mult: float = 4.685
) -> Estimate:
    design, response = _validate_design(X, y)
    start = lad_linear_model(design, response).beta_hat
    scale = robust_scale_mad(response - design @ start)
    if scale <= 0.0:
        return Estimate(
            beta_hat=start, success=True, window_family="tukey_biweight", window_scale=0.0
        )
    estimate = weak_pmm_linear_model(
        design, response, "tukey_compact", c_mult * scale, beta0=start
    )
    estimate.window_family = "tukey_biweight"
    return estimate


def weak_pmm3_linear_model(
    X: np.ndarray,
    y: np.ndarray,
    window: str,
    scale: float,
    beta0: np.ndarray | None = None,
) -> Estimate:
    """Fixed-law degree-three estimator for a complete design matrix."""
    design, response = _validate_design(X, y)
    start = lad_linear_model(design, response).beta_hat if beta0 is None else np.asarray(beta0, float)
    if start.shape != (design.shape[1],):
        raise ValueError("beta0 dimension does not match X")
    weight = get_window(window)
    weight_derivative = get_window_deriv(window)
    residual0 = response - design @ start
    kappa, m2, denominator, condition = _weak_pmm3_kappa(residual0, window, scale)

    base_diagnostics = {
        "theory_mode": "fixed_law",
        "kappa_star": float(kappa),
        "m2_w_init": float(m2),
        "normal_system_denom_init": float(denominator),
        "probe_condition_number": float(condition),
    }
    if not np.isfinite(kappa):
        estimate = weak_pmm_linear_model(design, response, window, scale, beta0=start)
        estimate.diagnostics = {
            **base_diagnostics,
            "reduced_to_degree1": True,
            "fallback_reason": "normal_system_degenerate",
        }
        return estimate

    def score(beta: np.ndarray) -> np.ndarray:
        residual = response - design @ beta
        weights = weight(residual, scale)
        mass = float(weights.sum())
        if mass <= 0.0:
            return np.zeros(design.shape[1])
        return design.T @ (weights * (kappa * residual - residual**3)) / mass

    def jacobian(beta: np.ndarray) -> np.ndarray:
        residual = response - design @ beta
        weights = weight(residual, scale)
        derivative = weight_derivative(residual, scale)
        mass = float(weights.sum())
        if mass <= 0.0:
            return np.eye(design.shape[1])
        polynomial = kappa * residual - residual**3
        polynomial_derivative = kappa - 3.0 * residual**2
        numerator = design.T @ (weights * polynomial)
        mass_gradient = design.T @ derivative
        point_derivative = derivative * polynomial + weights * polynomial_derivative
        derivative_sum = design.T @ (point_derivative[:, None] * design)
        return -derivative_sum / mass + np.outer(numerator, mass_gradient) / mass**2

    solution = root(
        score,
        start,
        jac=jacobian,
        method="hybr",
        options={"xtol": 1e-10, "maxfev": 8000},
    )
    score_norm_raw = float(np.linalg.norm(score(solution.x)))
    score_norm = score_norm_raw / max(float(scale) ** 3, 1e-300)
    return Estimate(
        beta_hat=solution.x,
        success=bool(solution.success) and score_norm < _SCORE_TOL,
        objective_value=float(m2),
        n_iter=int(getattr(solution, "nfev", 0)),
        window_family=window,
        window_scale=float(scale),
        diagnostics={
            **base_diagnostics,
            "score_norm": score_norm,
            "score_norm_raw": score_norm_raw,
            "reduced_to_degree1": False,
        },
    )
