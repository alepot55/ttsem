import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

theorem h_add_down (F : Discovery.Rounding) (x : ℝ) : F.add x (x * (1 - F.u)) :=
  ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], by ring⟩

theorem h_add_up (F : Discovery.Rounding) (x : ℝ) : F.add x ((1 + F.u) * x) :=
  ⟨F.u, (abs_of_nonneg F.hu).le, by ring⟩

theorem h_fexp0 (F : Discovery.Rounding) (q : ℝ) : fexp0 F q (Real.exp q) := by
  by_cases h : q = 0
  · left; exact ⟨h, by rw [h, Real.exp_zero]⟩
  · right
    exact ⟨h, 0, 0, by simpa using F.hue, by simpa using F.hηe, by simp, (Real.exp_pos q).le⟩

theorem h_fmul1 (F : Discovery.Rounding) (a b : ℝ) : fmul1 F a b (a * b) := by
  by_cases h : b = 1
  · left; exact ⟨h, by rw [h, mul_one]⟩
  · right
    exact ⟨h, 0, 0, by simpa using F.hu, by simpa using F.hη, by simp, mul_self_nonneg _⟩

theorem h_fsum_up (F : Discovery.Rounding) (term : ℝ → ℝ → Prop) (f : ℝ → ℝ) :
    ∀ (D : ℕ) (A : List ℝ), A.length = 2 ^ D → (∀ x ∈ A, term x (f x)) →
      Discovery.fsum F D term A ((1 + F.u) ^ D * (A.map f).sum) := by
  intro D
  induction D with
  | zero =>
    intro A hA hterm
    obtain ⟨x, rfl⟩ := List.length_eq_one_iff.mp (by simpa using hA)
    refine ⟨Tree.leaf [x], rfl, ?_, le_refl _, Tree.FEval.leaf ⟨x, rfl, ?_⟩⟩
    · intro b hb
      simp [Tree.leaves] at hb
      exact ⟨x, hb⟩
    · simpa using hterm x (by simp)
  | succ D ih =>
    intro A hA hterm
    have hsplit : A.take (2 ^ D) ++ A.drop (2 ^ D) = A := List.take_append_drop _ _
    have h1 : (A.take (2 ^ D)).length = 2 ^ D := by
      rw [List.length_take, hA, pow_succ]; omega
    have h2 : (A.drop (2 ^ D)).length = 2 ^ D := by
      rw [List.length_drop, hA, pow_succ]; omega
    obtain ⟨t1, f1, l1, d1, e1⟩ := ih _ h1 (fun x hx => hterm x (List.mem_of_mem_take hx))
    obtain ⟨t2, f2, l2, d2, e2⟩ := ih _ h2 (fun x hx => hterm x (List.mem_of_mem_drop hx))
    refine ⟨Tree.node t1 t2, ?_, ?_, ?_, ?_⟩
    · simp only [Tree.flat]; rw [f1, f2, hsplit]
    · intro b hb
      simp only [Tree.leaves, List.mem_append] at hb
      rcases hb with hb | hb
      · exact l1 b hb
      · exact l2 b hb
    · simp only [Tree.depth]; omega
    · refine Tree.FEval.node e1 e2 ?_
      have := h_add_up F ((1 + F.u) ^ D * ((A.take (2 ^ D)).map f).sum +
        (1 + F.u) ^ D * ((A.drop (2 ^ D)).map f).sum)
      have hs : (A.map f).sum = ((A.take (2 ^ D)).map f).sum + ((A.drop (2 ^ D)).map f).sum := by
        rw [← List.sum_append, ← List.map_append, hsplit]
      rw [hs]
      convert this using 1
      ring

theorem h_shift (l : List ℝ) (a m u : ℝ) :
    (l.map fun x => Real.exp ((x - a) * (1 - u))).sum * Real.exp ((a - m) * (1 - u))
      = (l.map fun x => Real.exp ((x - m) * (1 - u))).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ih]
    rw [← Real.exp_add]
    congr 2
    ring

theorem h_inv (F : Discovery.Rounding) (D : ℕ) :
    ∀ (t : Discovery.Tree ℝ), perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_e F D) (fmerge_e F) t st ∧
      st.m = lmax t.flat ∧
      st.d = (1 + F.u) ^ (D + t.depth) *
        (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum ∧
      t.flat ≠ [] := by
  intro t
  induction t with
  | leaf b =>
    intro _ hb
    have hlen : b.length = 2 ^ D := hb b (by simp [Tree.leaves])
    refine ⟨⟨lmax b, (1 + F.u) ^ D *
      (b.map fun x => Real.exp ((x - lmax b) * (1 - F.u))).sum⟩, ?_, rfl, ?_, ?_⟩
    · refine Tree.FEval.leaf ⟨lmax b, _, lmax b, _, rfl, rfl, ?_, rfl, rfl⟩
      exact h_fsum_up F _ (fun x => Real.exp ((x - lmax b) * (1 - F.u))) D b hlen
        (fun x _ => ⟨_, _, h_add_down F _, h_fexp0 F _, rfl⟩)
    · simp [Tree.depth, Tree.flat]
    · intro h
      simp only [Tree.flat] at h
      rw [h] at hlen
      simp only [List.length_nil] at hlen
      have := Nat.two_pow_pos D
      omega
  | node l r ihl ihr =>
    intro hp hb
    obtain ⟨pl, pr, hd⟩ := hp
    obtain ⟨sl, el, ml, dl, nl⟩ := ihl pl (fun b h => hb b (by simp [Tree.leaves, h]))
    obtain ⟨sr, er, mr, dr, nr⟩ := ihr pr (fun b h => hb b (by simp [Tree.leaves, h]))
    refine ⟨⟨max sl.m sr.m, (1 + F.u) *
      (sl.d * Real.exp ((sl.m - max sl.m sr.m) * (1 - F.u)) +
        sr.d * Real.exp ((sr.m - max sl.m sr.m) * (1 - F.u)))⟩, ?_, ?_, ?_, ?_⟩
    · exact Tree.FEval.node el er ⟨_, _, _, _, _, _, _, _, _, rfl, h_add_down F _, h_fexp0 F _,
        h_fmul1 F _ _, h_add_down F _, h_fexp0 F _, h_fmul1 F _ _, h_add_up F _, rfl, rfl⟩
    · show max sl.m sr.m = lmax (l.flat ++ r.flat)
      rw [lmax_append nl nr, ml, mr]
    · show (1 + F.u) * (sl.d * Real.exp ((sl.m - max sl.m sr.m) * (1 - F.u)) +
        sr.d * Real.exp ((sr.m - max sl.m sr.m) * (1 - F.u))) =
        (1 + F.u) ^ (D + (max l.depth r.depth + 1)) *
          ((l.flat ++ r.flat).map fun x =>
            Real.exp ((x - lmax (l.flat ++ r.flat)) * (1 - F.u))).sum
      have s1 := h_shift l.flat (lmax l.flat) (max (lmax l.flat) (lmax r.flat)) F.u
      have s2 := h_shift r.flat (lmax r.flat) (max (lmax l.flat) (lmax r.flat)) F.u
      rw [dl, dr, ml, mr, hd, max_self, lmax_append nl nr, List.map_append, List.sum_append,
        ← s1, ← s2]
      ring
    · show l.flat ++ r.flat ≠ []
      simp [nl]

theorem h_jensen_aux (m u c : ℝ) : ∀ L : List ℝ,
    Real.exp c * ((L.map Real.exp).sum + u * (L.map fun x => Real.exp x * (m - x)).sum
      - c * (L.map Real.exp).sum)
    ≤ (L.map fun x => Real.exp ((x - m) * (1 - u))).sum * Real.exp m := by
  intro L
  induction L with
  | nil => simp
  | cons x L ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 : Real.exp ((x - m) * (1 - u)) * Real.exp m
        = Real.exp x * Real.exp c * Real.exp (u * (m - x) - c) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have h2 : u * (m - x) - c + 1 ≤ Real.exp (u * (m - x) - c) := Real.add_one_le_exp _
    have h3 : 0 < Real.exp x * Real.exp c := by positivity
    have h4 := mul_le_mul_of_nonneg_left h2 h3.le
    rw [add_mul, h1]
    nlinarith [h4, ih]

theorem h_sum_pos (f : ℝ → ℝ) (hf : ∀ x, 0 < f x) : ∀ L : List ℝ, L ≠ [] → 0 < (L.map f).sum := by
  intro L
  induction L with
  | nil => intro h; exact absurd rfl h
  | cons x L ih =>
    intro _
    simp only [List.map_cons, List.sum_cons]
    by_cases hL : L = []
    · subst hL; simpa using hf x
    · linarith [hf x, ih hL]

theorem h_jensen (u : ℝ) (X : List ℝ) (hX : X ≠ []) :
    u * gapG X + Real.log ((X.map Real.exp).sum)
    ≤ Real.log ((X.map fun x => Real.exp ((x - lmax X) * (1 - u))).sum * Real.exp (lmax X)) := by
  have hZ : 0 < (X.map Real.exp).sum := h_sum_pos _ Real.exp_pos X hX
  have h := h_jensen_aux (lmax X) u (u * gapG X) X
  have hG : (X.map Real.exp).sum + u * (X.map fun x => Real.exp x * (lmax X - x)).sum
      - u * gapG X * (X.map Real.exp).sum = (X.map Real.exp).sum := by
    unfold gapG
    field_simp
    ring
  rw [hG] at h
  have hpos : 0 < Real.exp (u * gapG X) * (X.map Real.exp).sum := by positivity
  have := Real.log_le_log hpos h
  rwa [Real.log_mul (Real.exp_pos _).ne' hZ.ne', Real.log_exp] at this

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_e F D) (fmerge_e F) t st ∧
      ((F.u * (gapG X)) + (((D : ℝ) + (t.depth : ℝ)) * F.u)) - ((D : ℝ) + (t.depth : ℝ)) * F.u ^ 2 ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X t hX hp hb
  subst hX
  obtain ⟨st, he, hm, hd, hne⟩ := h_inv F D t hp hb
  refine ⟨st, he, ?_⟩
  have hu := F.hu
  have hu1 := F.hu1
  have hS : 0 < (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum :=
    h_sum_pos _ (fun _ => Real.exp_pos _) _ hne
  have hz : znorm st = (1 + F.u) ^ (D + t.depth) *
      ((t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum
        * Real.exp (lmax t.flat)) := by
    unfold znorm
    rw [hd, hm, zero_sub, Real.exp_neg, one_div, inv_div, div_inv_eq_mul]
    ring
  have hj := h_jensen F.u t.flat hne
  have h1u : (0 : ℝ) < 1 + F.u := by linarith
  rw [hz, Real.log_mul (pow_pos h1u _).ne' (mul_pos hS (Real.exp_pos _)).ne', Real.log_pow]
  have hlog : F.u - F.u ^ 2 ≤ Real.log (1 + F.u) := by
    have h := Real.one_sub_inv_le_log_of_pos h1u
    have h' : F.u - F.u ^ 2 ≤ 1 - (1 + F.u)⁻¹ := by
      rw [← sub_nonneg]
      have : 1 - (1 + F.u)⁻¹ - (F.u - F.u ^ 2) = F.u ^ 3 / (1 + F.u) := by
        field_simp
        ring
      rw [this]
      positivity
    linarith
  have hN : (0 : ℝ) ≤ ((D + t.depth : ℕ) : ℝ) := Nat.cast_nonneg _
  have := mul_le_mul_of_nonneg_left hlog hN
  push_cast at this ⊢
  nlinarith [this, hj]

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
