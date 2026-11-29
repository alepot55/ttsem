import FPStatements

namespace Discovery.FP.VarianceWelford

open Discovery Discovery.Library.VarianceWelford

/-- The merge is exact for every centre `c`: with `n = nL + nR`, the merged mean and the merged
centred sum of squares satisfy `q + n·(μ − c)² = (qL + nL·(μL − c)²) + (qR + nR·(μR − c)²)`.
So `S(c) = q + n·(μ − c)²` adds along the tree, and equals `Σ (x − c)²` in exact arithmetic. -/
theorem merge_centre (nL nR mL mR qL qR c : ℝ) (hL : 0 < nL) (hR : 0 < nR) :
    (qL + qR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR))) +
        (nL + nR) * (mL + (mR - mL) * (nR / (nL + nR)) - c) ^ 2 =
      (qL + nL * (mL - c) ^ 2) + (qR + nR * (mR - c) ^ 2) := by
  have h : nL + nR ≠ 0 := by positivity
  field_simp
  ring

/-- `Σ (x − a)²` expanded. -/
theorem sum_sq_shift (X : List ℝ) (a : ℝ) :
    (X.map fun x => (x - a) ^ 2).sum =
      (X.map fun x => x ^ 2).sum - 2 * a * X.sum + (X.length : ℝ) * a ^ 2 := by
  induction X with
  | nil => simp
  | cons y ys ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ, ih]
    ring

/-- A block is exact for every centre `c` too: `Σ (x − c)² = Σ (x − m)² + n·(m − c)²`, `m` the
block's mean. -/
theorem block_centre (X : List ℝ) (c : ℝ) (hX : X ≠ []) :
    (X.map fun x => (x - c) ^ 2).sum =
      (X.map fun x => (x - amean X) ^ 2).sum + (X.length : ℝ) * (amean X - c) ^ 2 := by
  have hn : (X.length : ℝ) ≠ 0 := by
    have := List.length_pos_of_ne_nil hX
    positivity
  rw [sum_sq_shift X c, sum_sq_shift X (amean X)]
  unfold amean
  field_simp
  ring

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (F.u * ((max (D : ℝ) 2 + 2 * (t.depth : ℝ) + 4) * vr X + (2 * ((D : ℝ) + 1) * lmax (X.map abs) * bdev (amean X) t + (2 * lmax (X.map abs) + 6 * (lmax X - lmin X)) * idev (amean X) t) / (X.length : ℝ)) + 144 * ((t.depth : ℝ) + 1) ^ 3 * ((D : ℝ) + (t.depth : ℝ) + 2) ^ 2 * F.u ^ 2 * lmax (X.map abs) * lmax (X.map abs) + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η * lmax (X.map abs) * lmax (X.map abs)) := by
  sorry

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.VarianceWelford
