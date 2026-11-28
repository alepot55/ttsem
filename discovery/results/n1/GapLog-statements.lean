import Discovery.Approx
import Discovery.Blocked

/-! The lemma G ≤ ln n of the gap plan (`discovery/gaprun.py`). -/

namespace Discovery.FP.GapLog

open Discovery

/-- The softmax-weighted distance to the maximum, `Σ p_i (max − x_i)`,
`p = softmax x` (the fixed basis, `discovery/basis.py`). -/
noncomputable def gapG (X : List ℝ) : ℝ :=
  (X.map fun x => Real.exp x * (lmax X - x)).sum / (X.map Real.exp).sum

/-! ## The statement, fixed before any proof text -/

def fp_bound_statement : Prop :=
  ∀ (X : List ℝ), X ≠ [] →
    gapG X ≤ (Real.log (X.length : ℝ))

end Discovery.FP.GapLog
