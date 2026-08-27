"""Inference for weak-moment regression estimators: sandwich SEs and bootstrap.

The sandwich covariance is the empirical plug-in of the asymptotic variance
A^{-1} B A^{-T} derived in the paper (Asymptotic theory section), with
  A = (1/n) sum psi'(r_i) X_i X_i^T,   B = (1/n) sum psi(r_i)^2 X_i X_i^T,
for the design-weighted score psi. For the degree-1 weak PMM, psi(r)=w(r) r and
psi'(r)=w(r)+w'(r) r. A nonparametric (pairs) bootstrap is provided for any
estimator returning beta_hat.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ku_weak_moment.windows import get_window, get_window_deriv


def newey_west_long_run_covariance(
    scores: np.ndarray, max_lag: int
) -> np.ndarray:
    """Bartlett-kernel estimate of the long-run covariance of ordered scores."""
    values = np.asarray(scores, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] < 2 or not np.all(np.isfinite(values)):
        raise ValueError("scores must be a finite n by p array with n >= 2")
    if max_lag < 0 or max_lag >= values.shape[0]:
        raise ValueError("max_lag must lie between zero and n - 1")

    centered = values - values.mean(axis=0)
    n_obs = centered.shape[0]
    covariance = centered.T @ centered / n_obs
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma = centered[lag:].T @ centered[:-lag] / n_obs
        covariance += weight * (gamma + gamma.T)
    return 0.5 * (covariance + covariance.T)


def estimating_equation_hac_covariance(
    X: np.ndarray,
    *,
    psi: np.ndarray,
    psi_prime: np.ndarray,
    max_lag: int,
) -> np.ndarray:
    """HAC sandwich covariance for ``sum X_i psi(r_i) = 0``.

    ``psi_prime`` is the derivative with respect to the residual.  The returned
    matrix is the covariance of the coefficient estimator, including the
    conventional ``1/n`` factor.
    """
    design = np.asarray(X, dtype=float)
    score = np.asarray(psi, dtype=float)
    derivative = np.asarray(psi_prime, dtype=float)
    if (
        design.ndim != 2
        or score.shape != (design.shape[0],)
        or derivative.shape != (design.shape[0],)
    ):
        raise ValueError("X, psi, and psi_prime have incompatible dimensions")
    if not np.all(np.isfinite(design)) or not np.all(np.isfinite(score)):
        raise ValueError("X and psi must be finite")
    if not np.all(np.isfinite(derivative)):
        raise ValueError("psi_prime must be finite")

    n_obs = design.shape[0]
    sensitivity = (design.T * derivative) @ design / n_obs
    long_run = newey_west_long_run_covariance(design * score[:, None], max_lag)
    try:
        inverse = np.linalg.inv(sensitivity)
    except np.linalg.LinAlgError:
        return np.full((design.shape[1], design.shape[1]), np.nan)
    covariance = inverse @ long_run @ inverse.T / n_obs
    return 0.5 * (covariance + covariance.T)


def moving_block_mean_ci(
    values: np.ndarray,
    *,
    block_length: int,
    n_boot: int,
    seed: int,
    level: float = 0.95,
) -> tuple[float, float]:
    """Circular moving-block bootstrap interval for an ordered sample mean."""
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or sample.size == 0 or not np.all(np.isfinite(sample)):
        raise ValueError("values must be a non-empty finite vector")
    if block_length <= 0 or block_length > sample.size:
        raise ValueError("block_length must lie between one and n")
    if n_boot < 2 or not 0.0 < level < 1.0:
        raise ValueError("n_boot must be at least two and level must lie in (0, 1)")

    rng = np.random.default_rng(seed)
    block_offsets = np.arange(block_length)
    n_blocks = int(np.ceil(sample.size / block_length))
    means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        starts = rng.integers(0, sample.size, size=n_blocks)
        draw_index = ((starts[:, None] + block_offsets) % sample.size).ravel()[: sample.size]
        means[index] = float(sample[draw_index].mean())
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def weak_pmm1_sandwich(x: np.ndarray, y: np.ndarray, window: str, scale: float,
                       beta: Optional[np.ndarray] = None
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sandwich covariance and SE for the degree-1 weak-PMM regression estimator.

    Returns (beta, cov, se). If `beta` is None, it is fit internally.
    """
    from ku_weak_moment.estimators import lad_regression, weak_pmm_regression
    X = np.column_stack([np.ones_like(x), x])
    if beta is None:
        b_lad = lad_regression(x, y).beta_hat
        beta = weak_pmm_regression(x, y, window, scale, beta0=b_lad).beta_hat
    beta = np.asarray(beta, float)
    r = y - X @ beta
    w = get_window(window)(r, scale)
    wp = get_window_deriv(window)(r, scale)
    psi = w * r
    psip = w + wp * r
    n = len(y)
    A = (X.T * psip) @ X / n
    B = (X.T * (psi ** 2)) @ X / n
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return beta, np.full((2, 2), np.nan), np.full(2, np.nan)
    cov = Ainv @ B @ Ainv.T / n
    se = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    return beta, cov, se


def bootstrap_ci(x: np.ndarray, y: np.ndarray,
                 fit_fn: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
                 level: float = 0.95, n_boot: int = 400, seed: int = 0
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nonparametric pairs bootstrap. `fit_fn(x,y) -> beta_hat (len-2) or None`.

    Returns (lo, hi, se) percentile CI endpoints and bootstrap SE per coefficient.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    betas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        b = fit_fn(x[idx], y[idx])
        if b is not None and np.all(np.isfinite(b)):
            betas.append(np.asarray(b, float))
    if len(betas) < 2:
        return np.full(2, np.nan), np.full(2, np.nan), np.full(2, np.nan)
    B = np.vstack(betas)
    a = (1.0 - level) / 2.0
    lo = np.quantile(B, a, axis=0)
    hi = np.quantile(B, 1.0 - a, axis=0)
    se = B.std(axis=0, ddof=1)
    return lo, hi, se
