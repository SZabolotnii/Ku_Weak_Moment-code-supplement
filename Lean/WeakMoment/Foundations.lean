/-
# κ⋆ optimality (first-order condition) and local identifiability

* `foc_kappaStar`: the implemented coupling coefficient solves the first-order
  stationarity condition of the degree-3 asymptotic-variance ratio for the
  FIXED-LAW estimator, whose score is `ψ_κ(r) = w(r)(κ r − r³)` with the window
  re-evaluated at the current residual. Writing `q_j(r) = w(r) r^j`,

      M_j = E[w² r^j],      B_j = E[q_j'] = E[w' r^j + j w r^(j−1)],
      V(κ) = (κ² M₂ − 2κ M₄ + M₆) / (κ B₁ − B₃)²,

  so `F` carries `w` SQUARED and `B` carries `w'`. The latter does not vanish by
  symmetry: `w'` is odd and `r^j` is odd for odd `j`, so `w' r^j` is even.
* `variance_deriv_num_factor`: the calculus step itself is now machine-checked
  rather than asserted — the numerator of `V'(κ)` factors as `2(κB₁ − B₃)·foc κ`,
  so `V'(κ) = 0 ⇔ foc κ = 0` away from the degenerate sensitivity `κB₁ = B₃`.
* `kappaStar_windowed_law`: substituting `B₁ = 1`, `B₃ = 3 m₂` and `M_j = m_j`
  recovers the superseded windowed-law expression `(m₆ − 3 m₂ m₄)/(m₄ − 3 m₂²)`,
  which is exactly what pins down the two omissions. Retained as the special
  case obtained by absorbing `w` into the measure and dropping `w'`.
* `ident_of_unit_det`: the linear-algebra core of local identifiability —
  a full-rank (invertible) moment-map Jacobian forces the linearized
  estimating equation to have only the trivial solution.

See `docs/reports/2026-08-01_prop_kappa_w_prime_defect.md`.
-/
import Mathlib

namespace WeakMoment

noncomputable section

/-- First-order stationarity residual of the fixed-law degree-3 variance ratio
`V(κ) = (κ² M₂ − 2κ M₄ + M₆)/(κ B₁ − B₃)²`. -/
def foc (M2 M4 M6 B1 B3 κ : ℝ) : ℝ :=
  κ * (M4 * B1 - M2 * B3) - (M6 * B1 - M4 * B3)

/-- The Godambe-optimal coupling coefficient over `span{q₁, q₃}`: solving the
normal system `F K = B` and taking `κ = −K₁/K₃` gives, via the adjugate, -/
def kappaStar (M2 M4 M6 B1 B3 : ℝ) : ℝ :=
  (M6 * B1 - M4 * B3) / (M4 * B1 - M2 * B3)

/-- Determinant of the two-probe Gram matrix
`F = [[M₂, M₄], [M₄, M₆]]`. -/
def probeGramDet (M2 M4 M6 : ℝ) : ℝ := M2 * M6 - M4 ^ 2

/-- First coefficient in the solution of `F K = B` for the probes `(q₁,q₃)`. -/
def probeK1 (M2 M4 M6 B1 B3 : ℝ) : ℝ :=
  (M6 * B1 - M4 * B3) / probeGramDet M2 M4 M6

/-- Second coefficient in the solution of `F K = B` for the probes `(q₁,q₃)`. -/
def probeK3 (M2 M4 M6 B1 B3 : ℝ) : ℝ :=
  (M2 * B3 - M4 * B1) / probeGramDet M2 M4 M6

/-- **The two-probe normal system.** If the empirical Gram determinant is
nonzero, the adjugate formula solves both rows of `F K = B`. -/
theorem probeK_solves_normal_system (M2 M4 M6 B1 B3 : ℝ)
    (hdet : probeGramDet M2 M4 M6 ≠ 0) :
    M2 * probeK1 M2 M4 M6 B1 B3 + M4 * probeK3 M2 M4 M6 B1 B3 = B1 ∧
    M4 * probeK1 M2 M4 M6 B1 B3 + M6 * probeK3 M2 M4 M6 B1 B3 = B3 := by
  constructor <;> unfold probeK1 probeK3 <;> field_simp [hdet] <;>
    unfold probeGramDet <;> ring

/-- The cubic coupling in `ψ(r)=w(r)(κr-r³)` gives the same direction as the
normal-system solution: `K₁ + κ⋆K₃ = 0`.  When `K₃ ≠ 0`, this is precisely the
ratio identity `κ⋆ = -K₁/K₃`, without introducing an unnecessary division into
the formal statement. -/
theorem probeK1_add_kappaStar_mul_probeK3_eq_zero (M2 M4 M6 B1 B3 : ℝ)
    (hdet : probeGramDet M2 M4 M6 ≠ 0)
    (hden : M4 * B1 - M2 * B3 ≠ 0) :
    probeK1 M2 M4 M6 B1 B3 +
      kappaStar M2 M4 M6 B1 B3 * probeK3 M2 M4 M6 B1 B3 = 0 := by
  unfold kappaStar probeK1 probeK3 probeGramDet at *
  have hdet' : M6 * M2 - M4 ^ 2 ≠ 0 := by simpa [mul_comm] using hdet
  have hden' : B1 * M4 - B3 * M2 ≠ 0 := by simpa [mul_comm] using hden
  field_simp [hdet', hden']
  ring

/-- **The calculus step, machine-checked.** The numerator of `V'(κ)` — that is
`N'(κ)D(κ) − N(κ)D'(κ)` for `N(κ) = κ²M₂ − 2κM₄ + M₆` and `D(κ) = (κB₁ − B₃)²` —
factors as `2(κB₁ − B₃) · foc κ`. Hence for a nondegenerate sensitivity
`κB₁ − B₃ ≠ 0` one has `V'(κ) = 0 ↔ foc κ = 0`. This replaces the previous
version's appeal to "the paper's calculus". -/
theorem variance_deriv_num_factor (M2 M4 M6 B1 B3 κ : ℝ) :
    (2 * κ * M2 - 2 * M4) * (κ * B1 - B3) ^ 2
      - (κ ^ 2 * M2 - 2 * κ * M4 + M6) * (2 * (κ * B1 - B3) * B1)
    = 2 * (κ * B1 - B3) * foc M2 M4 M6 B1 B3 κ := by
  unfold foc
  ring

/-- **κ⋆ solves the first-order stationarity condition.** With a nondegenerate
normal-system denominator, `κ⋆` is the root of `foc`, hence the stationary point
of the fixed-law asymptotic-variance ratio. -/
theorem foc_kappaStar (M2 M4 M6 B1 B3 : ℝ) (h : M4 * B1 - M2 * B3 ≠ 0) :
    foc M2 M4 M6 B1 B3 (kappaStar M2 M4 M6 B1 B3) = 0 := by
  unfold foc kappaStar
  rw [div_mul_cancel₀ _ h, sub_self]

/-- **The superseded formula is the windowed-law special case.** Absorbing `w`
into the measure sends `M_j ↦ m_j`, and dropping `w'` sends `B₁ ↦ 1`,
`B₃ ↦ 3 m₂` (since then `E_w[q₃'] = E_w[3r²] = 3m₂`). The result is the
published expression, which identifies precisely what had been omitted. -/
theorem kappaStar_windowed_law (m2 m4 m6 : ℝ) :
    kappaStar m2 m4 m6 1 (3 * m2) = (m6 - 3 * m2 * m4) / (m4 - 3 * m2 ^ 2) := by
  unfold kappaStar
  congr 1 <;> ring

/-- **Local identifiability (linear core).** If the moment-map Jacobian `G` is
invertible (full rank), the linearized estimating equation `G δ = 0` has only
`δ = 0`; this is the kernel-triviality behind local uniqueness of the root. -/
theorem ident_of_unit_det {n : ℕ} (G : Matrix (Fin n) (Fin n) ℝ)
    (hG : IsUnit G.det) (δ : Fin n → ℝ) (h : G.mulVec δ = 0) : δ = 0 := by
  have he : G⁻¹.mulVec (G.mulVec δ) = G⁻¹.mulVec 0 := by rw [h]
  rwa [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul G hG, Matrix.one_mulVec,
       Matrix.mulVec_zero] at he

end

end WeakMoment
