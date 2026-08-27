"""Tests for HAC and block-bootstrap inference on ordered observations."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ku_weak_moment.inference import (
    estimating_equation_hac_covariance,
    moving_block_mean_ci,
    newey_west_long_run_covariance,
)


def test_newey_west_covariance_is_symmetric_positive_semidefinite():
    rng = np.random.default_rng(18)
    innovations = rng.normal(size=(600, 2))
    scores = np.zeros_like(innovations)
    for index in range(1, len(scores)):
        scores[index] = 0.65 * scores[index - 1] + innovations[index]

    covariance = newey_west_long_run_covariance(scores, max_lag=8)

    np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() > -1e-10


def test_ols_hac_covariance_has_design_dimension_and_response_scaling():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(500, 2))
    X = np.column_stack([np.ones(len(z)), z])
    residual = rng.standard_t(4, len(X))

    covariance = estimating_equation_hac_covariance(
        X, psi=residual, psi_prime=np.ones(len(X)), max_lag=6
    )
    rescaled = estimating_equation_hac_covariance(
        X, psi=1000.0 * residual, psi_prime=np.ones(len(X)), max_lag=6
    )

    assert covariance.shape == (3, 3)
    np.testing.assert_allclose(rescaled, 1_000_000.0 * covariance, rtol=1e-10)


def test_moving_block_interval_is_reproducible_and_keeps_ordered_blocks():
    differences = np.linspace(-0.2, 0.4, 120)
    first = moving_block_mean_ci(differences, block_length=12, n_boot=500, seed=23)
    second = moving_block_mean_ci(differences, block_length=12, n_boot=500, seed=23)

    assert first == second
    assert first[0] < differences.mean() < first[1]
