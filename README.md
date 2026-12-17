# Godambe-Optimal Weak-Moment Probes — Code Supplement

[![Lean](https://github.com/SZabolotnii/Ku_Weak_Moment-code-supplement/actions/workflows/lean.yml/badge.svg)](https://github.com/SZabolotnii/Ku_Weak_Moment-code-supplement/actions/workflows/lean.yml)

Reproducibility code for the paper

> **Godambe-Optimal Weak-Moment Probes for Linear Regression under Symmetric
> Heavy-Tailed Errors**, S. Zabolotnii (2026).

This repository holds the Python implementation, the Monte Carlo and real-data
experiments, the unit tests and the Lean 4 verified backbone needed to
regenerate every number and figure in the paper.

## What the method is

The model is an ordinary **linear** regression, `y = xᵀβ + ε`, with errors that
are symmetric about zero and may be heavy-tailed to the point of having no mean
or variance. The polynomial is not in the covariate: it is in the *residual*.
Each raw polynomial probe `r^j` is multiplied by a decaying window in the value
domain,

```text
q_j(r) = w_s(r) · r^j ,          w_s(r) = exp(−r² / 2s²) ,
```

which makes every probe bounded and integrable under Cauchy and symmetric
stable laws, where the raw moments do not exist. This is the value-axis
counterpart of tapering in spectral estimation, and it takes the value-domain
idea from the weak-moment framework of Labouriau (2026a, 2026b).

### One thing to get right, because an earlier version of this README got it wrong

A *weak moment* in Labouriau's sense is the **normalized** functional

```text
E_w[g(X)] = E[g(X) w_s(X)] / E[w_s(X)] .
```

**This estimator does not use that normalization.** The probes `q_j` are used
directly as estimating functions under the **original, fixed** error law. The
distinction is the paper's main point and it is not cosmetic: for the odd
dictionary `{q₁, q₃}` the normal system of the estimator actually being solved
is

```text
F K = B ,      F = E[q qᵀ]  (carries w²) ,      B = E[q′]  (retains w′) ,
```

whereas absorbing one copy of `w_s` into a normalized tilted law drops the `w′`
term and returns the optimum of a criterion the estimator does not solve. The
analogy is taper-power normalization: a tapered periodogram is divided by
`Σ v[n]²`, not by `Σ v[n]`, because the taper enters the sampling distribution
of the statistic being computed rather than redefining the process.

So "weak-moment probe" here names the probe `w_s(r) r^j`, not the normalized
functional. `src/ku_weak_moment/godambe.py` implements the fixed-law system.

### Why the dictionary is odd

Under a symmetric error law every **even**-degree probe has sensitivity exactly
zero (`w_s` even ⇒ `w_s′` odd ⇒ both `w_s′(r) r^j` and `w_s(r) r^{j−1}` are odd
for even `j`), and is uncorrelated with the odd probes. The Godambe solution
`K = F⁻¹B` therefore gives it weight exactly zero: the degree-two member
collapses onto degree one identically. The odd dictionary is forced, not
chosen — which is also why the paper's scope is the symmetric case.

Under a skewed law that argument fails, and `experiments/asymmetric_regression/`
reports what happens: the degree-two member ties degree one on two of three
skewed regimes, is worse on the third, and leaves the intercept offset
essentially unchanged. That experiment is kept here as a **negative result**.

## Repository layout

```text
src/ku_weak_moment/   # core library
  windows.py            # windows (Gaussian, Cauchy-like, Tukey, Hann) + robust scale
  moments.py            # windowed moments and cumulants
  godambe.py            # the fixed-law normal system F K = B  (paper §3)
  linear_model.py       # the feasible frozen-pilot regression estimator
  estimators.py         # OLS, LAD, Huber, adaptive Huber, Catoni, Tukey, S/MM,
                        #   Cauchy MLE, windowed PMM (deg 1/2/3), weak-CF
  inference.py          # asymptotic variance, influence function
  simulation.py         # seed grids, samplers (Cauchy, contaminated Gaussian, stable)
  stable_competitor.py  # correctly specified alpha-stable MLE baseline
experiments/<name>/    # one directory per experiment
  config.yaml            # run manifest
  run.py                 # generates results/ + manifest.json
  verify.py              # acceptance criteria (pass/fail)
  plot.py                # paper figures
reports/               # Lean verification report (lemma <-> paper <-> test map)
tests/                 # pytest suite
Lean/                  # Lean 4 verified deterministic backbone
```

The five experiments the paper cites are `revision_mc` (the ten-cell paired
Monte Carlo), `real_data_engel`, `real_data_factors`, `real_data_phones` and
`industry_screen`. The last runs `real_data_factors`' protocol over all 49
industry portfolios instead of the one the paper reports, because a single
portfolio cannot say whether its verdict belongs to the estimator or to its own
residual law; it turns out the reported portfolio ranks 47th of 49. Its
thresholds and both of its predictions are frozen in its own
`PREREGISTRATION.md`, written before any fit outside that portfolio, and both
predictions failed --- `verify.py` prints them as failures rather than quietly
dropping them.
The others are supporting or referee-driven studies kept for transparency:
`modern_baselines` (adaptive Huber and Catoni, seed-matched),
`adversarial_leverage` (where redescending scores break against high-breakdown
S/MM), `recentering_ablation`, `asymmetric_regression` (negative, see above)
and `stable_competitor`.

## Installation

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .          # installs ku_weak_moment + runtime deps
pip install -e ".[dev]"   # adds pytest
```

The experiment scripts add `src/` to `sys.path` directly, so they also run
without an editable install when `requirements.txt` is satisfied.

## Reproducing the results

Generated `results/` and `figures/` are git-ignored by design — regenerate
them. Each experiment exposes the same three-step contract:

```bash
python experiments/revision_mc/run.py       # Monte Carlo -> results/
python experiments/revision_mc/verify.py    # acceptance criteria (pass/fail)
python experiments/revision_mc/plot.py      # figures/
```

The paper's headline table comes from `revision_mc`: 5000 replications in each
of ten heavy-tail by sample-size cells. Its gate requires a WPMM3/WPMM1 MAE
ratio no larger than 1.10 in every cell, at least 99% convergence, a 95th
percentile probe condition number below 1e8, and a catastrophic-failure rate no
larger than 0.05.

The test suite is self-contained — it exercises the estimators and the
experiments' protocol guards directly, so it runs on a fresh clone without
generating any results first:

```bash
python -m pytest tests/ -v      # 57 tests
```

### Data

`real_data_engel` and `real_data_phones` ship their data files: both are small,
long-standing public benchmarks. **`real_data_factors` and `industry_screen`
do not.** Their inputs are daily files from the Kenneth R. French data library,
which this repository does not redistribute; run

```bash
python experiments/real_data_factors/fetch_data.py
python experiments/industry_screen/fetch_data.py
```

which download them and check them against the SHA-256 digests, byte counts and
timestamps recorded in each experiment's `source.json`. Both read the same two
archives and share the same parser, so a column extracted by one and a column
extracted by the other cannot disagree.

### Monte Carlo discipline

- Under Cauchy the headline metrics are MAE, median absolute error, trimmed
  RMSE (90%) and catastrophic-failure rate — **not** RMSE, whose own Monte
  Carlo estimate is unstable there; it is reported only as a diagnostic.
- LAD and the matched likelihood are always included; OLS alone is not a
  baseline. The matched likelihood is an oracle: the windowed procedures are
  never told the true error family.
- The window scale is set from a robust initial residual scale
  (`MAD(r)/0.6745` from a LAD start, never OLS) and swept; the plateau is
  reported, not a single lucky value.
- Runs use a seed *grid*, and each manifest records the source revision, the
  configuration digest, the replication count, the seeds and the pass/fail
  table. Those identifiers live here, beside the runs they label, rather than
  in the paper.

## Lean verified backbone

`Lean/` formalizes the deterministic algebra: the adjugate solution of the
two-probe system, the identity `K₁ + κ*K₃ = 0`, the factorization of the
derivative of the variance ratio, and the special-case reduction to the
tilted-law coefficient. It does **not** prove a central limit theorem,
consistency of the pilot procedure, or any empirical claim.

```bash
lake exe cache get   # fetch prebuilt Mathlib oleans
lake build           # build the WeakMoment library
```

Lemma-to-paper-to-test map and build status (**0 `sorry`, 0 `axiom`**) are in
`reports/lean_theory_verification_report.md`.

## Citing

Please cite the paper and the originating references:

- S. Zabolotnii (2026), *Godambe-Optimal Weak-Moment Probes for Linear
  Regression under Symmetric Heavy-Tailed Errors.*
- R. Labouriau (2026a), *Weak Moment Methods for Statistical Inference with an
  Application to Robust Estimation*, arXiv:2604.23619.
- R. Labouriau (2026b), *Distributional Statistical Models: Weak Moments,
  Cumulants, and a Central Limit Theorem*, arXiv:2604.20634.
- R. Labouriau (2026c), *Weak Information Geometry: Riemannian Structures from
  Distributional Inference Functions and Stein Discrepancies*,
  arXiv:2607.11246.

See `CITATION.cff` for machine-readable metadata.

## License

MIT — see [LICENSE](LICENSE).
