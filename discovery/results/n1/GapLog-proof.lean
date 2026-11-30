import FPStatements

namespace Discovery.FP.GapLog

open Discovery

-- helper lemmas here
theorem gap_aux (M c : ℝ) (X : List ℝ) :
    (X.map fun x => Real.exp x * (M - x)).sum ≤
      c * (X.map Real.exp).sum + (X.length : ℝ) * Real.exp (M - c) - (X.map Real.exp).sum := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have h1 : (M - a - c) + 1 ≤ Real.exp (M - a - c) := Real.add_one_le_exp _
    have h2 : Real.exp a * Real.exp (M - a - c) = Real.exp (M - c) := by
      rw [← Real.exp_add]; congr 1; ring
    have h3 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos a).le
    nlinarith

theorem gap_exp_le (X : List ℝ) (hX : X ≠ []) :
    Real.exp (lmax X) ≤ (X.map Real.exp).sum := by
  apply List.single_le_sum
  · intro x hx
    obtain ⟨y, -, rfl⟩ := List.mem_map.1 hx
    exact (Real.exp_pos y).le
  · exact List.mem_map.2 ⟨_, lmax_mem hX, rfl⟩

theorem fp_bound : ∀ (X : List ℝ), X ≠ [] →
    gapG X ≤ (Real.log (X.length : ℝ)) := by
  intro X hX
  have hn : (0 : ℝ) < (X.length : ℝ) := by
    have := List.length_pos_iff.2 hX
    exact_mod_cast this
  have hZ : 0 < (X.map Real.exp).sum :=
    lt_of_lt_of_le (Real.exp_pos _) (gap_exp_le X hX)
  have h := gap_aux (lmax X) (Real.log (X.length : ℝ)) X
  have h2 : (X.length : ℝ) * Real.exp (lmax X - Real.log (X.length : ℝ)) = Real.exp (lmax X) := by
    rw [Real.exp_sub, Real.exp_log hn]; field_simp
  rw [h2] at h
  have h3 := gap_exp_le X hX
  unfold gapG
  rw [div_le_iff₀ hZ]
  linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.GapLog
