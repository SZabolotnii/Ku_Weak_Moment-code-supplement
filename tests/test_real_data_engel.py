"""Regression tests for the Engel real-data benchmark.

These tests protect the scientific contract of the benchmark rather than its
recorded output files.  In particular, diagnostics must report the Student-t
shape parameter, inference rows must be selected by estimator identity, and
the acceptance gate must evaluate the pre-declared estimator.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats


REPO = Path(__file__).resolve().parents[1]


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


engel_run = _load_script(
    "engel_run", REPO / "experiments" / "real_data_engel" / "run.py"
)
engel_verify = _load_script(
    "engel_verify", REPO / "experiments" / "real_data_engel" / "verify.py"
)


def test_student_t_diagnostic_returns_shape_not_fitted_scale():
    """Swapping scipy.stats.t.fit's df and scale must be detected."""
    residuals = stats.t.rvs(df=4.0, scale=7.0, size=20_000, random_state=2701)

    fitted_df = engel_run.estimate_student_t_df(residuals)

    assert 3.5 < fitted_df < 4.5


def test_estimate_lookup_uses_estimator_name_not_panel_position():
    """Reordering S/MM panel rows must not relabel the reported coefficient."""
    rows = [
        {"estimator": "mm_estimator", "b0_hat": 11.0, "b1_hat": 12.0},
        {"estimator": "s_estimator", "b0_hat": 21.0, "b1_hat": 22.0},
    ]

    beta = engel_run.beta_for_estimator(rows, "mm_estimator")

    np.testing.assert_allclose(beta, [11.0, 12.0])


def test_gate_uses_predeclared_primary_estimator_not_best_weak_result():
    """A post-hoc winning weak-CF result cannot rescue a failed PMM-3 primary."""
    diagnostics = {"student_t_df": 3.6, "hill_alpha": 2.3}
    cv_mae = {
        "lad": 1.00,
        "huber": 1.02,
        "tukey_biweight": 1.01,
        "mm_estimator": 1.03,
        "wpmm3_gaussian": 1.30,
        "weak_cf": 0.90,
    }

    decision = engel_verify.decide_gate(
        diagnostics,
        cv_mae,
        primary_estimator="wpmm3_gaussian",
        max_competitive_ratio=1.10,
        max_stability_ratio=1.25,
        primary_fit_success_rate=1.0,
        min_fit_success_rate=0.99,
    )

    assert decision["gate"] == "KILL_PRIMARY"
    assert decision["primary_estimator"] == "wpmm3_gaussian"
    assert decision["primary_ratio"] == 1.30


def test_gate_rejects_primary_with_unstable_solver():
    """A favorable error ratio cannot override failed optimization folds."""
    cv_mae = {
        "lad": 1.00,
        "huber": 1.02,
        "tukey_biweight": 1.01,
        "mm_estimator": 1.03,
        "wpmm3_gaussian": 0.95,
    }

    decision = engel_verify.decide_gate(
        {"student_t_df": 3.6, "hill_alpha": 2.3},
        cv_mae,
        primary_estimator="wpmm3_gaussian",
        max_competitive_ratio=1.10,
        max_stability_ratio=1.25,
        primary_fit_success_rate=0.90,
        min_fit_success_rate=0.99,
    )

    assert decision["gate"] == "KILL_CONVERGENCE"


def test_paired_cv_bootstrap_compares_same_observations():
    """The uncertainty calculation must preserve observation-level pairing."""
    errors = pd.DataFrame(
        {
            "estimator": ["primary"] * 4 + ["baseline"] * 4,
            "observation": [0, 1, 2, 3] * 2,
            "mean_abs_error": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    result = engel_run.paired_error_bootstrap(
        errors, "primary", "baseline", n_boot=200, seed=811
    )

    assert result["mean_difference"] == -1.0
    assert result["ci_low"] == -1.0
    assert result["ci_high"] == -1.0
    assert result["n_observations"] == 4


def test_repeated_cv_scores_every_observation_when_fold_sizes_are_unequal():
    """Remainder observations must not disappear when n is not divisible by k."""
    x = np.linspace(-1.0, 1.0, 11)
    y = 1.0 + 2.0 * x

    rows = engel_run.cv_absolute_errors(
        x,
        y,
        lambda xx, yy, beta0: SimpleNamespace(beta_hat=np.array([1.0, 2.0])),
        n_folds=5,
        n_repeats=2,
        seed=17,
    )

    counts = rows.groupby("observation").size().to_dict()
    assert counts == {index: 2 for index in range(11)}
    assert rows["abs_error"].max() < 1e-12


def test_wpmm3_success_is_invariant_to_response_units():
    """An absolute score tolerance must not fail only in Belgian-franc units."""
    data = pd.read_csv(REPO / "experiments" / "real_data_engel" / "data.csv")
    income = data["income"].to_numpy(float)
    x = (income - np.median(income)) / 1000.0
    y = data["foodexp"].to_numpy(float)

    rng = np.random.default_rng(2026082601)
    folds = None
    for _ in range(3):
        folds = np.array_split(rng.permutation(len(y)), 5)
    assert folds is not None
    test_idx = folds[4]
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[test_idx] = False

    fits = []
    for divisor in (1.0, 1000.0):
        xx = x[train_mask]
        yy = y[train_mask] / divisor
        start = engel_run.lad_regression(xx, yy).beta_hat
        scale = engel_run.robust_scale_mad(yy - engel_run.fitted(start, xx))
        fits.append(
            engel_run.weak_pmm3_regression(
                xx, yy, "gaussian", scale, beta0=start
            )
        )

    assert fits[0].success and fits[1].success
    np.testing.assert_allclose(fits[0].beta_hat / 1000.0, fits[1].beta_hat, rtol=1e-8)
