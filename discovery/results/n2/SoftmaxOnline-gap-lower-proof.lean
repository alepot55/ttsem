import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- helper lemmas here
theorem fsum_exact {E : Type*} (F : Discovery.Rounding) (term : E → ℝ → Prop) (f : E → ℝ)
    (hf : ∀ x, term x (f x)) :
    ∀ (D : ℕ) (A : List E), A ≠ [] → A.length ≤ 2 ^ D →
      Discovery.fsum F D term A (A.map f).sum := by
  have single : ∀ (D : ℕ) (A : List E), A ≠ [] → A.length ≤ 1 →
      Discovery.fsum F D term A (A.map f).sum := by
    intro D A hA hl
    match A, hA, hl with
    | [x], _, _ =>
      refine ⟨Tree.leaf [x], rfl, ?_, Nat.zero_le _, ?_⟩
      · intro b hb
        simp [Tree.leaves] at hb
        exact ⟨x, hb⟩
      · exact Tree.FEval.leaf ⟨x, rfl, by simpa using hf x⟩
    | _ :: _ :: _, _, hl => simp at hl
  intro D
  induction D with
  | zero => intro A hA hl; exact single 0 A hA (by simpa using hl)
  | succ D ih =>
    intro A hA hl
    by_cases h1 : A.length ≤ 1
    · exact single _ A hA h1
    · have hp : 2 ^ (D + 1) = 2 * 2 ^ D := by ring
      rw [hp] at hl
      have hk1 : (A.take ((A.length + 1) / 2)).length ≤ 2 ^ D := by
        rw [List.length_take]; omega
      have hk2 : (A.drop ((A.length + 1) / 2)).length ≤ 2 ^ D := by
        rw [List.length_drop]; omega
      have hn1 : A.take ((A.length + 1) / 2) ≠ [] := by
        intro h
        have := congrArg List.length h
        simp only [List.length_take, List.length_nil] at this; omega
      have hn2 : A.drop ((A.length + 1) / 2) ≠ [] := by
        intro h
        have := congrArg List.length h
        simp only [List.length_drop, List.length_nil] at this; omega
      obtain ⟨t1, hf1, hl1, hd1, he1⟩ := ih _ hn1 hk1
      obtain ⟨t2, hf2, hl2, hd2, he2⟩ := ih _ hn2 hk2
      refine ⟨Tree.node t1 t2, ?_, ?_, ?_, ?_⟩
      · simp [Tree.flat, hf1, hf2]
      · intro b hb
        simp only [Tree.leaves, List.mem_append] at hb
        rcases hb with hb | hb
        · exact hl1 b hb
        · exact hl2 b hb
      · simp only [Tree.depth]; omega
      · refine Tree.FEval.node he1 he2 ⟨0, by simpa using F.hu, ?_⟩
        rw [← List.sum_append, ← List.map_append, List.take_append_drop]; ring

theorem key_ineq (u m c : ℝ) : ∀ X : List ℝ,
    Real.exp c * ((X.map Real.exp).sum + u * (X.map fun x => Real.exp x * (m - x)).sum
        - c * (X.map Real.exp).sum)
      ≤ Real.exp m * (X.map fun x => Real.exp ((x - m) * (1 + -u))).sum := by
  intro X
  induction X with
  | nil => simp
  | cons x X ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 : Real.exp m * Real.exp ((x - m) * (1 + -u))
        = Real.exp x * Real.exp c * Real.exp (u * (m - x) - c) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have h2 := Real.add_one_le_exp (u * (m - x) - c)
    have h3 : 0 < Real.exp x * Real.exp c := by positivity
    have h4 := mul_le_mul_of_nonneg_left h2 h3.le
    nlinarith [h4, ih, h1]

theorem sum_exp_pos : ∀ X : List ℝ, X ≠ [] → 0 < (X.map Real.exp).sum := by
  intro X
  induction X with
  | nil => intro h; exact absurd rfl h
  | cons x X ih =>
    intro _
    simp only [List.map_cons, List.sum_cons]
    by_cases hX : X = []
    · subst hX; simpa using Real.exp_pos x
    · have := ih hX; have := Real.exp_pos x; linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ), X ≠ [] → X.length ≤ 2 ^ D →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) (Discovery.Tree.leaf X) st ∧
      (F.u * (gapG X)) ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X hX hlen
  have hZ := sum_exp_pos X hX
  refine ⟨⟨lmax X, (X.map fun x => Real.exp ((x - lmax X) * (1 + -F.u))).sum⟩, ?_, ?_⟩
  · refine Tree.FEval.leaf ⟨_, _, _, _, rfl, rfl, ?_, rfl, rfl⟩
    refine fsum_exact F _ (fun x => Real.exp ((x - lmax X) * (1 + -F.u))) ?_ D X hX hlen
    intro x
    refine ⟨(x - lmax X) * (1 + -F.u), _, ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], rfl⟩,
      ⟨0, 0, by simpa using F.hue, by simpa using F.hηe, by simp, (Real.exp_pos _).le⟩, rfl⟩
  · have hk := key_ineq F.u (lmax X) (F.u * gapG X) X
    have hG : gapG X * (X.map Real.exp).sum
        = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
      unfold gapG; field_simp
    have hlhs : Real.exp (F.u * gapG X) * ((X.map Real.exp).sum
        + F.u * (X.map fun x => Real.exp x * (lmax X - x)).sum
        - F.u * gapG X * (X.map Real.exp).sum)
        = Real.exp (F.u * gapG X) * (X.map Real.exp).sum := by
      rw [← hG]; ring
    rw [hlhs] at hk
    have hzn : znorm ⟨lmax X, (X.map fun x => Real.exp ((x - lmax X) * (1 + -F.u))).sum⟩
        = Real.exp (lmax X) * (X.map fun x => Real.exp ((x - lmax X) * (1 + -F.u))).sum := by
      unfold znorm
      simp only [zero_sub, Real.exp_neg]
      rw [one_div, inv_div, div_eq_mul_inv, inv_inv, mul_comm]
    rw [hzn]
    have hpos : 0 < Real.exp (F.u * gapG X) * (X.map Real.exp).sum := by positivity
    have := Real.log_le_log hpos hk
    rw [Real.log_mul (Real.exp_pos _).ne' hZ.ne', Real.log_exp] at this
    linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
