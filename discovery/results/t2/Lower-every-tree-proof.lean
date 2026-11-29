import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

theorem h_fsum_exact (F : Discovery.Rounding) (term : ℝ → ℝ → Prop) (g : ℝ → ℝ)
    (hterm : ∀ x, term x (g x)) :
    ∀ (D : ℕ) (A : List ℝ), A ≠ [] → A.length ≤ 2 ^ D →
      ∃ t : Discovery.Tree ℝ, t.flat = A ∧ (∀ b ∈ t.leaves, ∃ x, b = [x]) ∧ t.depth ≤ D ∧
        Discovery.Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y)
          (fun a c y => F.add (a + c) y) t ((A.map g).sum) := by
  intro D
  induction D with
  | zero =>
    intro A hA hlen
    match A, hA, hlen with
    | [x], _, _ =>
      refine ⟨Discovery.Tree.leaf [x], rfl, ?_, le_refl _, ?_⟩
      · intro b hb
        simp [Discovery.Tree.leaves] at hb
        exact ⟨x, hb⟩
      · exact Discovery.Tree.FEval.leaf ⟨x, rfl, by simpa using hterm x⟩
    | _ :: _ :: _, _, h => simp at h
  | succ D ih =>
    intro A hA hlen
    by_cases h : A.length ≤ 2 ^ D
    · obtain ⟨t, h1, h2, h3, h4⟩ := ih A hA h
      exact ⟨t, h1, h2, Nat.le_succ_of_le h3, h4⟩
    · have h' : 2 ^ D < A.length := not_le.mp h
      have hpos : 0 < 2 ^ D := Nat.pos_of_ne_zero (by positivity)
      have hA1 : A.take (2 ^ D) ≠ [] := by
        intro hh
        have := congrArg List.length hh
        rw [List.length_take, List.length_nil] at this
        omega
      have hA2 : A.drop (2 ^ D) ≠ [] := by
        intro hh
        have := congrArg List.length hh
        simp at this
        omega
      have hl1 : (A.take (2 ^ D)).length ≤ 2 ^ D := by simp
      have hl2 : (A.drop (2 ^ D)).length ≤ 2 ^ D := by
        rw [List.length_drop]
        rw [pow_succ] at hlen
        omega
      obtain ⟨t1, a1, a2, a3, a4⟩ := ih _ hA1 hl1
      obtain ⟨t2, b1, b2, b3, b4⟩ := ih _ hA2 hl2
      refine ⟨Discovery.Tree.node t1 t2, ?_, ?_, ?_, ?_⟩
      · simp [Discovery.Tree.flat, a1, b1]
      · intro b hb
        simp only [Discovery.Tree.leaves, List.mem_append] at hb
        rcases hb with hb | hb
        · exact a2 b hb
        · exact b2 b hb
      · simp only [Discovery.Tree.depth]
        omega
      · refine Discovery.Tree.FEval.node a4 b4 ?_
        refine ⟨0, by simpa using F.hu, ?_⟩
        rw [← List.sum_append, ← List.map_append, List.take_append_drop]
        ring

theorem h_scale (u a m : ℝ) (A : List ℝ) :
    (A.map fun x => Real.exp ((x - a) * (1 - u))).sum * Real.exp ((a - m) * (1 - u)) =
      (A.map fun x => Real.exp ((x - m) * (1 - u))).sum := by
  induction A with
  | nil => simp
  | cons x A ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ih]
    rw [← Real.exp_add]
    congr 2
    ring

theorem h_tree (F : Discovery.Rounding) (D : ℕ) :
    ∀ (t : Discovery.Tree ℝ), (∀ b ∈ t.leaves, b ≠ [] ∧ b.length ≤ 2 ^ D) →
      ∃ st : State_a, Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
        t.flat ≠ [] ∧ st.m = lmax t.flat ∧
        st.d = (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum := by
  intro t
  induction t with
  | leaf b =>
    intro h
    obtain ⟨hb, hlen⟩ := h b (by simp [Discovery.Tree.leaves])
    refine ⟨⟨lmax b, (b.map fun x => Real.exp ((x - lmax b) * (1 - F.u))).sum⟩, ?_, hb, rfl, rfl⟩
    refine Discovery.Tree.FEval.leaf ?_
    refine ⟨_, _, _, _, rfl, rfl, ?_, rfl, rfl⟩
    obtain ⟨t, h1, h2, h3, h4⟩ := h_fsum_exact F
      (fun x y => ∃ q1 q2, F.add (x - lmax b) q1 ∧ F.exp q1 q2 ∧ y = q2)
      (fun x => Real.exp ((x - lmax b) * (1 - F.u)))
      (fun x => ⟨(x - lmax b) * (1 - F.u), _,
        ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], by ring⟩,
        ⟨0, 0, by simpa using F.hue, by simpa using F.hηe, by ring, (Real.exp_pos _).le⟩, rfl⟩)
      D b hb hlen
    exact ⟨t, h1, h2, h3, h4⟩
  | node l r ihl ihr =>
    intro h
    obtain ⟨L, hL, hLne, hLm, hLd⟩ := ihl (fun b hb => h b (by simp [Discovery.Tree.leaves, hb]))
    obtain ⟨R, hR, hRne, hRm, hRd⟩ := ihr (fun b hb => h b (by simp [Discovery.Tree.leaves, hb]))
    have hm : lmax (l.flat ++ r.flat) = max L.m R.m := by
      rw [lmax_append hLne hRne, hLm, hRm]
    refine ⟨⟨max L.m R.m,
      L.d * Real.exp ((L.m - max L.m R.m) * (1 - F.u)) +
        R.d * Real.exp ((R.m - max L.m R.m) * (1 - F.u))⟩, ?_, ?_, ?_, ?_⟩
    · refine Discovery.Tree.FEval.node hL hR ?_
      refine ⟨_, _, (L.m - max L.m R.m) * (1 - F.u), Real.exp ((L.m - max L.m R.m) * (1 - F.u)),
        L.d * Real.exp ((L.m - max L.m R.m) * (1 - F.u)),
        (R.m - max L.m R.m) * (1 - F.u), Real.exp ((R.m - max L.m R.m) * (1 - F.u)),
        R.d * Real.exp ((R.m - max L.m R.m) * (1 - F.u)), _, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rfl, rfl⟩
      · exact ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], by ring⟩
      · exact ⟨0, 0, by simpa using F.hue, by simpa using F.hηe, by ring, (Real.exp_pos _).le⟩
      · exact ⟨0, 0, by simpa using F.hu, by simpa using F.hη, by ring, mul_self_nonneg _⟩
      · exact ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], by ring⟩
      · exact ⟨0, 0, by simpa using F.hue, by simpa using F.hηe, by ring, (Real.exp_pos _).le⟩
      · exact ⟨0, 0, by simpa using F.hu, by simpa using F.hη, by ring, mul_self_nonneg _⟩
      · exact ⟨0, by simpa using F.hu, by ring⟩
    · simp [Discovery.Tree.flat, hLne]
    · exact hm.symm
    · simp only [Discovery.Tree.flat]
      rw [hm, List.map_append, List.sum_append, hLd, hRd, hLm, hRm, h_scale, h_scale,
        ← hLm, ← hRm]

theorem h_key (u m c : ℝ) (L : List ℝ) :
    Real.exp c * ((L.map Real.exp).sum + u * (L.map fun x => Real.exp x * (m - x)).sum
        - c * (L.map Real.exp).sum) ≤
      (L.map fun x => Real.exp ((x - m) * (1 - u))).sum * Real.exp m := by
  induction L with
  | nil => simp
  | cons x L ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 : Real.exp ((x - m) * (1 - u)) * Real.exp m
        = Real.exp x * (Real.exp c * Real.exp (u * (m - x) - c)) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
      congr 1
      ring
    have h2 := Real.add_one_le_exp (u * (m - x) - c)
    have h3 : Real.exp x * (Real.exp c * (u * (m - x) - c + 1)) ≤
        Real.exp x * (Real.exp c * Real.exp (u * (m - x) - c)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le)
        (Real.exp_pos _).le
    nlinarith [h3, ih, h1]

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → (∀ b ∈ t.leaves, b ≠ [] ∧ b.length ≤ 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      (F.u * (gapG X)) ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X t hflat hleaves
  obtain ⟨st, hst, hne, hm, hd⟩ := h_tree F D t hleaves
  rw [hflat] at hne hm hd
  refine ⟨st, hst, ?_⟩
  have hS : 0 < (X.map Real.exp).sum := by
    apply List.sum_pos
    · intro y hy
      simp only [List.mem_map] at hy
      obtain ⟨x, _, rfl⟩ := hy
      exact Real.exp_pos x
    · simpa using hne
  have hk := h_key F.u (lmax X) (F.u * gapG X) X
  have hG : gapG X * (X.map Real.exp).sum
      = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG
    field_simp
  have hk' : Real.exp (F.u * gapG X) * (X.map Real.exp).sum ≤ st.d * Real.exp st.m := by
    rw [hd, hm]
    refine le_trans (le_of_eq ?_) hk
    rw [← hG]
    ring
  have hz : znorm st = st.d * Real.exp st.m := by
    unfold znorm
    rw [zero_sub, Real.exp_neg]
    have := Real.exp_pos st.m
    field_simp
  rw [hz]
  have hpos : 0 < Real.exp (F.u * gapG X) * (X.map Real.exp).sum :=
    mul_pos (Real.exp_pos _) hS
  have hlog := Real.log_le_log hpos hk'
  rw [Real.log_mul (Real.exp_pos _).ne' hS.ne', Real.log_exp] at hlog
  linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
