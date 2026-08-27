"""Fixed-law Godambe systems for windowed polynomial probe dictionaries.

For probes ``q_j(r) = w(r) r**j`` the empirical normal system is
``F K = B``, with ``F_jk = mean(q_j q_k)`` and ``B_j = mean(q_j')``.
The derivative retains both terms ``w' r**j + j w r**(j-1)``; the window is
not absorbed into a tilted measure, and ``F`` therefore contains ``w**2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .windows import get_window, get_window_deriv


@dataclass(frozen=True)
class FixedLawProbeSystem:
    degrees: tuple[int, ...]
    center: float
    F: np.ndarray
    B: np.ndarray
    K: np.ndarray
    condition_number: float
    theory_mode: str = "fixed_law"


def fixed_law_probe_system(
    residuals: np.ndarray,
    window: str,
    scale: float,
    *,
    degrees: Iterable[int],
) -> FixedLawProbeSystem:
    """Estimate the fixed-law normal system for a polynomial probe dictionary."""
    degree_tuple = tuple(int(degree) for degree in degrees)
    if (
        not degree_tuple
        or any(degree <= 0 for degree in degree_tuple)
        or len(set(degree_tuple)) != len(degree_tuple)
    ):
        raise ValueError("degrees must be distinct positive integers")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")

    r = np.asarray(residuals, dtype=float)
    if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)):
        raise ValueError("residuals must be a non-empty finite one-dimensional array")

    w_fn = get_window(window)
    wp_fn = get_window_deriv(window)
    initial_weights = w_fn(r, scale)
    weight_sum = float(initial_weights.sum())
    if weight_sum <= 0 or not np.isfinite(weight_sum):
        raise ValueError("window has zero or non-finite empirical mass")

    center = float(np.dot(initial_weights, r) / weight_sum)
    c = r - center
    w = w_fn(c, scale)
    wp = wp_fn(c, scale)
    q = np.column_stack([w * c**degree for degree in degree_tuple])
    dq = np.column_stack(
        [
            wp * c**degree + degree * w * c ** (degree - 1)
            for degree in degree_tuple
        ]
    )
    F = q.T @ q / r.size
    B = dq.mean(axis=0)
    try:
        K = np.linalg.solve(F, B)
    except np.linalg.LinAlgError as exc:
        raise ValueError("probe Gram matrix is singular") from exc

    return FixedLawProbeSystem(
        degrees=degree_tuple,
        center=center,
        F=F,
        B=B,
        K=K,
        condition_number=float(np.linalg.cond(F)),
    )
