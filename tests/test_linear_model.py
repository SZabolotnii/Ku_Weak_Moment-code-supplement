"""Generic-design regression tests used by the factor-data application."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ku_weak_moment.linear_model import (
    huber_linear_model,
    lad_linear_model,
    ols_linear_model,
    tukey_biweight_linear_model,
    weak_pmm3_linear_model,
    weak_pmm_linear_model,
)


def three_factor_sample(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(240, 3))
    X = np.column_stack([np.ones(len(factors)), factors])
    beta = np.array([0.2, 0.8, -0.35, 0.15])
    y = X @ beta + 0.05 * rng.standard_t(3, len(X))
    return X, y, beta


def test_generic_linear_estimators_return_one_coefficient_per_design_column():
    X, y, _ = three_factor_sample()
    b_lad = lad_linear_model(X, y).beta_hat
    scale = np.median(np.abs(y - X @ b_lad)) / 0.6745

    estimates = [
        ols_linear_model(X, y),
        lad_linear_model(X, y),
        huber_linear_model(X, y),
        tukey_biweight_linear_model(X, y),
        weak_pmm_linear_model(X, y, "gaussian", scale, beta0=b_lad),
        weak_pmm3_linear_model(X, y, "gaussian", scale, beta0=b_lad),
    ]

    assert all(est.beta_hat.shape == (X.shape[1],) for est in estimates)
    assert all(np.all(np.isfinite(est.beta_hat)) for est in estimates)


def test_generic_and_legacy_single_predictor_fits_agree():
    from ku_weak_moment.estimators import lad_regression, weak_pmm3_regression

    X, y, _ = three_factor_sample()
    x = X[:, 1]
    X1 = X[:, :2]
    b_lad = lad_linear_model(X1, y).beta_hat
    scale = np.median(np.abs(y - X1 @ b_lad)) / 0.6745

    np.testing.assert_allclose(
        lad_linear_model(X1, y).beta_hat,
        lad_regression(x, y).beta_hat,
        rtol=1e-8,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        weak_pmm3_linear_model(X1, y, "gaussian", scale, beta0=b_lad).beta_hat,
        weak_pmm3_regression(x, y, "gaussian", scale, beta0=b_lad).beta_hat,
        rtol=1e-8,
        atol=1e-8,
    )


def test_generic_degree3_success_is_response_scale_invariant():
    X, y, _ = three_factor_sample()
    b_lad = lad_linear_model(X, y).beta_hat
    scale = np.median(np.abs(y - X @ b_lad)) / 0.6745

    raw = weak_pmm3_linear_model(X, y, "gaussian", scale, beta0=b_lad)
    rescaled = weak_pmm3_linear_model(
        X, 1000.0 * y, "gaussian", 1000.0 * scale, beta0=1000.0 * b_lad
    )

    assert raw.success == rescaled.success
    np.testing.assert_allclose(rescaled.beta_hat / 1000.0, raw.beta_hat, rtol=1e-7)
