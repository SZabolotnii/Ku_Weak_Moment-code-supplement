/-
# Monotone efficiency (deterministic core)

* `norm_starProjection_mono`: for nested subspaces `K ≤ K'`, the orthogonal
  (star) projection norm is monotone, `‖K.starProjection x‖ ≤ ‖K'.starProjection x‖`.

This is the deterministic linear-algebra fact behind the Loewner monotonicity
`J(U) ⪯ J(U')` (manuscript Lemma "Monotone efficiency"): since the efficient
information in direction `a` equals `‖Π_{H(U)}(aᵀs)‖²`, enlarging the moment
span `H(U)` — by refining the frequency grid — cannot decrease it.  The
probabilistic content (the projection identity for the score, totality of the
characteristic system, the limit to the Fisher information) is classical and is
not part of this formalization.
-/
import Mathlib

namespace WeakMoment

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Monotone efficiency (deterministic core).** For nested subspaces
`K ≤ K'` with orthogonal projections, the projection norm is monotone:
`‖K.starProjection x‖ ≤ ‖K'.starProjection x‖`. -/
theorem norm_starProjection_mono
    {K K' : Submodule ℝ E} [K.HasOrthogonalProjection] [K'.HasOrthogonalProjection]
    (h : K ≤ K') (x : E) :
    ‖K.starProjection x‖ ≤ ‖K'.starProjection x‖ := by
  have key : K.starProjection ∘L K'.starProjection = K.starProjection :=
    Submodule.starProjection_comp_starProjection_of_le h
  calc ‖K.starProjection x‖
      = ‖(K.starProjection ∘L K'.starProjection) x‖ := by rw [key]
    _ = ‖K.starProjection (K'.starProjection x)‖ := by rw [ContinuousLinearMap.comp_apply]
    _ ≤ ‖K'.starProjection x‖ := K.norm_starProjection_apply_le _

end

end WeakMoment
