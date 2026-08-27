# Pre-registration — industry screen for the cubic weak-moment member

Frozen **2026-08-27**, before any WPMM fit on any industry portfolio other than
`Fin`. The text below is the frozen version; nothing in it was revised after the
industry descriptors or the fits were seen. What the run found, including where
it contradicts this file, is in `README.md` and `results/verify_report.json`.

## Question

`real_data_factors` regresses one industry portfolio out of 49 on the three
Fama–French factors and reports that the degree-three member predicts worse than
degree one. Is that a property of the method, or of the residual law of that one
portfolio?

## Universe

All 49 portfolios in `49_Industry_Portfolios_Daily_CSV.zip`, sha256
`9b368230566fbf636b64b7a766a74b9a94a15dda5bb9101ff141670526dc1a34` —
byte-identical to the archive `real_data_factors` already uses. Same three
factors (Mkt-RF, SMB, HML), same window 2010-01-04 … 2026-06-30, same expanding
annual folds with five initial training years, same Gaussian window at one
LAD/MAD scale. No portfolio is added, dropped or substituted after this file is
written, and `Fin` is retained exactly as published rather than replaced.

## Descriptors

Computed on OLS residuals only; no WPMM fit enters the screen. Quantile-based,
because the laws in play need not have moments and judging a tail by sample
kurtosis is the error the manuscript itself names.

```
bowley   = (Q75 + Q25 - 2*Q50) / IQR
tail_sym = (Q99 + Q01 - 2*Q50) / (Q99 - Q01)
core     = (Q90 - Q10) / IQR                  Gaussian reference 1.900
contrast = (Q995 - Q005) / IQR                Gaussian reference 3.822
frac3    = P(|r - Q50| > 3 * IQR/1.349)
```

## Calibration

Simulation only, 4×10⁶ draws per law (2×10⁵ for the stable law), against the
paired gains measured in `revision_mc`:

| law | paired gain | core | contrast |
|---|---:|---:|---:|
| contaminated Gaussian | 10.8 % | 2.046 | 83.65 |
| Student $t_5$ | 6.8 % | 2.033 | 5.55 |
| symmetric stable 1.5 | 4.8 % | 2.124 | 12.07 |
| Student $t_3$ | 3.3 % | 2.139 | 7.63 |
| Cauchy | 0.0 % | 3.074 | 64.08 |

`contrast` does not separate: 83.65 for the best cell and 64.08 for the worst.
Neither does `frac3`. Overall tail heaviness is not the predictor; the shape of
the core is.

## Frozen hypotheses

**H1.** The cubic member gains where the residual core stays near-Gaussian,
however wild the far tail, and ties where the heaviness reaches into the core.
Screen: PASS iff `core <= 2.20`. The threshold sits above the four gaining laws
(max 2.139) and far below Cauchy (3.074). It is set from simulation alone and is
not revisited after the industry descriptors are seen.

**H2.** Symmetry is required by the parity theorem, not by H1, and is a separate
gate: `|bowley| <= 0.10` and `|tail_sym| <= 0.15`.

**H3.** The manuscript measures coefficient error against known truth in
simulation and out-of-sample prediction error on real data. These are different
targets, and the Godambe criterion speaks to the first. A second target is
therefore recorded: the split-half coefficient discrepancy, which needs no
ground truth — a more efficient estimator should return more reproducible slopes
from disjoint halves of the same series.

## Predictions, recorded in advance

- P1. Among industries passing both gates, the paired WPMM3-minus-WPMM1
  out-of-sample MAE difference is negative more often than among those failing
  the core gate.
- P2. The cubic advantage is larger on the coefficient target (H3) than on the
  prediction target.

The screen is calibrated on five points. It is a hypothesis to be tested on the
49, not an established rule.

## Reporting rule

All 49 are fitted and all 49 are reported, passers and failers alike. The
industry that wins is not selected: the screen partitions the universe before any
fit, and the whole partition is published. A screen that fails to predict is
reported as a screen that fails to predict, and `Fin` stays in the manuscript
whatever its rank turns out to be.

## Inference

The 49 series share the same three factors and largely the same market shocks,
so a sign test across industries is not 49 independent tests and its nominal
p-value is optimistic. The primary interval is therefore computed on the
cross-industry mean paired difference **per date**, with the circular
moving-block bootstrap already used by `real_data_factors` (block length 20,
2000 resamples, seed 2026082603). The across-industry sign test is reported as a
descriptive count, not as the primary evidence.
