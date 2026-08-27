# industry_screen — where the published factor result sits in its own universe

`real_data_factors` regresses **one** of 49 Fama–French industry portfolios on
the three factors and reports that the degree-three member predicts worse than
degree one. This run applies the identical protocol to **all 49** and reports
every one of them.

```bash
PY=../../.venv/bin/python
$PY fetch_data.py     # both archives, SHA-recorded; writes data.csv + source.json
$PY run.py            # ~11 s
$PY verify.py         # the gate; exit 0 on pass
$PY plot.py           # figures/industry_screen.png
```

The industry archive is byte-identical to the one `real_data_factors` already
uses (`sha256 9b368230…`), and the parser is the same code path, so a column
extracted here and a column extracted there cannot disagree.

## What it found

**The published portfolio ranks 47 of 49.** `Fin` is the third worst industry in
the universe for the cubic member. Its paired difference reproduces to
`+0.001857` against the published `+0.001857` (|Δ| = 1.7 × 10⁻⁷), so this is the
same protocol on the same data, not an approximation of it.

Across the universe the cubic member predicts **better**:

| quantity | value |
|---|---|
| cross-industry mean paired difference, per date | **−0.000927** |
| circular moving-block 95 % interval (L = 20, B = 2000, seed 2026082603) | **[−0.001160, −0.000698]** |
| as a fraction of the WPMM1 level | −0.130 % [−0.162, −0.098] |
| pooled out-of-sample dates | 2889 |
| industries where WPMM3 is better | 35 / 49 |

The interval is taken on the **cross-industry mean per date**, not across
industries. The 49 series share three factors and the same market shocks, so the
across-industry sign test (35/49, nominal p = 0.0038) is not 49 independent
tests and its p-value is optimistic. It is reported as a count, not as evidence.

Extremes: Oil −1.04 %, Paper −0.88 % at one end; Ships +0.30 %, Soda +0.30 %,
`Fin` +0.42 % at the other.

## What it refuted

Both pre-registered predictions failed, and `verify.py` prints them as failures.

**P1 — the screen does not predict.** `corr(core, paired difference) = −0.071`,
p = 0.63. 47 of 49 portfolios clear the core gate, so the partition puts two
portfolios on one side and the passer-versus-failer fractions carry no weight.
Worse for the hypothesis: `Fin` has `core = 1.994`, the third **lowest** of the
49 — by H1 it should have been close to an ideal target, and it is the third
worst outcome. Daily industry residuals are simply all alike on this descriptor
(1.96 … 2.32), so the universe cannot test the hypothesis even in principle. The
descriptor separates the five simulated laws cleanly; it does not separate
these data.

**P2 — the coefficient target does not gain more.** Split-half slope
discrepancy: WPMM3 better in 23/49, median **+1.58 %** against **−0.12 %** on
prediction, sign test p = 0.78. The statistic uses two halves per portfolio and
its spread runs from −22 % to +23 %, so it is underpowered; this is weak
evidence either way, not a demonstration that the target makes no difference.

## What it does not show

The effect is real and systematic in direction, and **an order of magnitude
smaller than the simulation gain**: −0.13 % here against 2.7–11.0 % for
coefficient error in `revision_mc`. Nothing in this run supports a claim that
WPMM3 is a better predictor in any practically useful sense. What it supports is
narrower and, for the manuscript, more useful: the published single-industry
negative is a rank-47-of-49 draw and does not characterise the method.

`Fin` is retained in the manuscript exactly as published. Replacing it with a
better-behaved portfolio after seeing the ranking would be the post-selection
rescue the protocol forbids elsewhere; the pre-registration says so in advance.

## Files

| File | Role |
|---|---|
| `PREREGISTRATION.md` | frozen before any fit outside `Fin`; the thresholds and both predictions |
| `config.yaml` | protocol, frozen screen thresholds, acceptance checks |
| `fetch_data.py` | both archives → `data.csv` (4147 dates × 49) + `source.json` |
| `run.py` | screen, both targets, per-date pooling and interval |
| `verify.py` | gate + scores the pre-registered predictions |
| `plot.py` | `figures/industry_screen.png` |
| `results/summary.csv` | one row per industry: descriptors, gates, both targets |
| `results/pooled_by_date.csv` | the 2889-date series the interval is computed on |
| `results/findings.json` | every number quoted above |
| `results/verify_report.json` | the gate's own record, including the two failures |
