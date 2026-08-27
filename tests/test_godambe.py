"""Tests for the fixed-law Godambe probe dictionary."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ku_weak_moment.godambe import fixed_law_probe_system


def test_probe_system_solves_f_k_equals_b_for_odd_dictionary():
    rng = np.random.default_rng(904)
    residuals = rng.standard_t(4, 5000)

    system = fixed_law_probe_system(
        residuals, "gaussian", scale=1.5, degrees=(1, 3)
    )

    np.testing.assert_allclose(system.F @ system.K, system.B, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(system.F, system.F.T, rtol=0.0, atol=1e-14)
    assert system.condition_number >= 1.0
    assert system.theory_mode == "fixed_law"


def test_cubic_kappa_star_is_coefficient_ratio_from_probe_system():
    rng = np.random.default_rng(417)
    residuals = rng.standard_t(3, 6000)
    system = fixed_law_probe_system(
        residuals, "hann_value", scale=3.0, degrees=(1, 3)
    )

    kappa_from_normal_system = -system.K[0] / system.K[1]
    M2, M4, M6 = system.F[0, 0], system.F[0, 1], system.F[1, 1]
    B1, B3 = system.B
    kappa_closed_form = (M6 * B1 - M4 * B3) / (M4 * B1 - M2 * B3)

    np.testing.assert_allclose(kappa_from_normal_system, kappa_closed_form, rtol=1e-10)


def test_probe_dictionary_rejects_duplicate_or_nonpositive_degrees():
    residuals = np.linspace(-2.0, 2.0, 21)

    for degrees in ((1, 1), (0, 1), ()):
        try:
            fixed_law_probe_system(residuals, "gaussian", 1.0, degrees=degrees)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid dictionary accepted: {degrees}")
