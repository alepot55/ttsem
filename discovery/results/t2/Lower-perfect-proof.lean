import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- helper lemmas here
theorem h_add_dn (F : Discovery.Rounding) (x : ℝ) : F.add x (x * (1 - F.u)) :=
  ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], by ring⟩

theorem h_add_up (F : Discovery.Rounding) (x : ℝ) : F.add x (x * (1 + F.u)) :=
  ⟨F.u, by rw [abs_of_nonneg F.hu], rfl⟩

theorem h_exp_up (F : Discovery.Rounding) (x : ℝ) : F.exp x (Real.exp x * (1 + F.ue)) :=
  ⟨F.ue, 0, by rw [abs_of_nonneg F.hue], by simpa using F.hηe, by ring, by
    have := F.hue
    positivity⟩

theorem h_mul_up (F : Discovery.Rounding) (x : ℝ) : F.mul x (x * (1 + F.u)) :=
  ⟨F.u, 0, by rw [abs_of_nonneg F.hu], by simpa using F.hη, by ring, by
    have := mul_nonneg (mul_self_nonneg x) (show (0 : ℝ) ≤ 1 + F.u by linarith [F.hu])
    nlinarith⟩

theorem fsum_mk (F : Discovery.Rounding) (term : ℝ → ℝ → Prop) (f : ℝ → ℝ)
    (hf : ∀ x, term x (f x)) :
    ∀ (D : ℕ) (A : List ℝ), A.length = 2 ^ D →
      Discovery.fsum F D term A ((1 + F.u) ^ D * (A.map f).sum) := by
  intro D
  induction D with
  | zero =>
    intro A hA
    obtain ⟨x, rfl⟩ := List.length_eq_one_iff.mp (by simpa using hA)
    refine ⟨Tree.leaf [x], rfl, ?_, le_refl _, ?_⟩
    · intro b hb
      simp [Tree.leaves] at hb
      exact ⟨x, hb⟩
    · have : (1 + F.u) ^ 0 * ([x].map f).sum = f x := by simp
      rw [this]
      exact Tree.FEval.leaf ⟨x, rfl, hf x⟩
  | succ D ih =>
    intro A hA
    have hA' : A.length = 2 ^ D * 2 := by rw [hA, pow_succ]
    have h1 : (A.take (2 ^ D)).length = 2 ^ D := by rw [List.length_take]; omega
    have h2 : (A.drop (2 ^ D)).length = 2 ^ D := by rw [List.length_drop]; omega
    obtain ⟨t1, hf1, hl1, hd1, he1⟩ := ih _ h1
    obtain ⟨t2, hf2, hl2, hd2, he2⟩ := ih _ h2
    refine ⟨Tree.node t1 t2, ?_, ?_, ?_, ?_⟩
    · simp [Tree.flat, hf1, hf2]
    · intro b hb
      simp only [Tree.leaves, List.mem_append] at hb
      rcases hb with hb | hb
      exacts [hl1 b hb, hl2 b hb]
    · simp only [Tree.depth]; omega
    · refine Tree.FEval.node he1 he2 ⟨F.u, ?_, ?_⟩
      · rw [abs_of_nonneg F.hu]
      · have : (A.map f).sum
            = ((A.take (2 ^ D)).map f).sum + ((A.drop (2 ^ D)).map f).sum := by
          rw [← List.sum_append, ← List.map_append, List.take_append_drop]
        rw [this]; ring

theorem fblock_mk (F : Discovery.Rounding) (D : ℕ) (A : List ℝ) (hA : A.length = 2 ^ D) :
    fblock_a F D A ⟨lmax A, (1 + F.u) ^ D *
      ((A.map fun x => Real.exp ((x - lmax A) * (1 - F.u))).sum * (1 + F.ue))⟩ := by
  refine ⟨lmax A, _, lmax A, _, rfl, rfl, ?_, rfl, rfl⟩
  have hf : ∀ x : ℝ, (fun x y => ∃ q1 q2, F.add (x - lmax A) q1 ∧ F.exp q1 q2 ∧ y = q2) x
      ((fun x => Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue)) x) := by
    intro x
    exact ⟨_, _, h_add_dn F _, h_exp_up F _, rfl⟩
  have := fsum_mk F (fun x y => ∃ q1 q2, F.add (x - lmax A) q1 ∧ F.exp q1 q2 ∧ y = q2)
    (fun x => Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue)) hf D A hA
  rw [List.sum_map_mul_right] at this
  exact this

theorem fmerge_mk (F : Discovery.Rounding) (L R : State_a) :
    fmerge_a F L R ⟨max L.m R.m,
      (L.d * (Real.exp ((L.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue)) * (1 + F.u)
        + R.d * (Real.exp ((R.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue)) * (1 + F.u))
        * (1 + F.u)⟩ :=
  ⟨_, _, _, _, _, _, _, _, _, rfl, h_add_dn F _, h_exp_up F _, h_mul_up F _,
    h_add_dn F _, h_exp_up F _, h_mul_up F _, h_add_up F _, rfl, rfl⟩

theorem h_shift (u a m : ℝ) (A : List ℝ) :
    (A.map fun x => Real.exp ((x - m) * (1 - u))).sum
      = (A.map fun x => Real.exp ((x - a) * (1 - u))).sum * Real.exp ((a - m) * (1 - u)) := by
  rw [← List.sum_map_mul_right]
  congr 1
  apply List.map_congr_left
  intro x _
  rw [← Real.exp_add]
  congr 1
  ring

theorem h_inv (F : Discovery.Rounding) (D : ℕ) : ∀ t : Discovery.Tree ℝ, perfect t →
    (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ st : State_a, Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧ t.flat ≠ [] ∧
      st.m = lmax t.flat ∧
      st.d = (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) *
        (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum := by
  intro t
  induction t with
  | leaf b =>
    intro _ hl
    have hb := hl b (by simp [Tree.leaves])
    refine ⟨_, Tree.FEval.leaf (fblock_mk F D b hb), ?_, rfl, ?_⟩
    · intro h
      have := Nat.two_pow_pos D
      simp only [Tree.flat] at h
      rw [h, List.length_nil] at hb
      omega
    · simp only [Tree.flat, Tree.depth]; ring
  | node l r ihl ihr =>
    intro hp hl
    obtain ⟨hpl, hpr, hd⟩ := hp
    obtain ⟨sl, hel, hnl, hml, hdl⟩ := ihl hpl (fun b hb => hl b (by simp [Tree.leaves, hb]))
    obtain ⟨sr, her, hnr, hmr, hdr⟩ := ihr hpr (fun b hb => hl b (by simp [Tree.leaves, hb]))
    refine ⟨_, Tree.FEval.node hel her (fmerge_mk F sl sr), ?_, ?_, ?_⟩
    · simp [Tree.flat, hnl]
    · simp only [Tree.flat]; rw [lmax_append hnl hnr, hml, hmr]
    · simp only [Tree.flat, Tree.depth]
      rw [lmax_append hnl hnr, List.map_append, List.sum_append, hdl, hdr, hml, hmr, hd,
        max_self,
        h_shift F.u (lmax l.flat) (max (lmax l.flat) (lmax r.flat)) l.flat,
        h_shift F.u (lmax r.flat) (max (lmax l.flat) (lmax r.flat)) r.flat]
      ring

theorem jensen_aux (m u c : ℝ) : ∀ X : List ℝ,
    Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum
      + u * (X.map fun x => Real.exp x * (m - x)).sum - c * (X.map Real.exp).sum)
      ≤ (X.map fun x => Real.exp ((x - m) * (1 - u))).sum := by
  intro X
  induction X with
  | nil => simp
  | cons a X ih =>
    simp only [List.map_cons, List.sum_cons]
    have h : Real.exp (-m) * Real.exp c * (Real.exp a * (1 + u * (m - a) - c))
        ≤ Real.exp ((a - m) * (1 - u)) := by
      have e : Real.exp ((a - m) * (1 - u))
          = Real.exp (-m) * Real.exp c * (Real.exp a * Real.exp (u * (m - a) - c)) := by
        rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
      rw [e]
      have := Real.add_one_le_exp (u * (m - a) - c)
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      linarith
    have e2 : Real.exp (-m) * Real.exp c * (Real.exp a + (X.map Real.exp).sum
        + u * (Real.exp a * (m - a) + (X.map fun x => Real.exp x * (m - x)).sum)
        - c * (Real.exp a + (X.map Real.exp).sum))
        = Real.exp (-m) * Real.exp c * (Real.exp a * (1 + u * (m - a) - c))
          + Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum
            + u * (X.map fun x => Real.exp x * (m - x)).sum - c * (X.map Real.exp).sum) := by
      ring
    rw [e2]
    exact add_le_add h ih

theorem jensen_fin (m u Z T S : ℝ) (hZ : 0 < Z)
    (h : ∀ c, Real.exp (-m) * Real.exp c * (Z + u * T - c * Z) ≤ S) :
    u * (T / Z) ≤ m + Real.log S - Real.log Z := by
  have h := h (u * (T / Z))
  have e : Z + u * T - u * (T / Z) * Z = Z := by
    rw [mul_assoc, div_mul_cancel₀ _ hZ.ne']; ring
  rw [e] at h
  have hpos : 0 < Real.exp (-m) * Real.exp (u * (T / Z)) * Z := by positivity
  have := Real.log_le_log hpos h
  rw [Real.log_mul (by positivity) hZ.ne',
    Real.log_mul (Real.exp_ne_zero _) (Real.exp_ne_zero _), Real.log_exp, Real.log_exp] at this
  linarith

theorem log_lb (u : ℝ) (hu : 0 ≤ u) : u - u ^ 2 ≤ Real.log (1 + u) := by
  have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + u by linarith)
  have e : 1 - (1 + u)⁻¹ - (u - u ^ 2) = u ^ 3 / (1 + u) := by
    field_simp
    ring
  have : 0 ≤ u ^ 3 / (1 + u) := by positivity
  linarith

theorem h_sum_pos (f : ℝ → ℝ) (hf : ∀ x, 0 < f x) (X : List ℝ) (hX : X ≠ []) :
    0 < (X.map f).sum := by
  apply List.sum_pos
  · intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨y, _, rfl⟩ := hx
    exact hf y
  · simpa using hX

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      ((F.u * (gapG X)) + (((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ))) * F.u) + (((t.depth : ℝ) + (1 : ℝ)) * F.ue)) - ((D : ℝ) + 2 * (t.depth : ℝ)) * F.u ^ 2 - ((t.depth : ℝ) + 1) * F.ue ^ 2 ≤
        Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X t hX hp hl
  obtain ⟨st, he, hne, hm, hd⟩ := h_inv F D t hp hl
  refine ⟨st, he, ?_⟩
  subst hX
  have hu := F.hu
  have hue := F.hue
  have hS : 0 < (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum :=
    h_sum_pos _ (fun x => Real.exp_pos _) _ hne
  have hZ : 0 < (t.flat.map Real.exp).sum := h_sum_pos _ (fun x => Real.exp_pos _) _ hne
  have hz : znorm st = st.d * Real.exp st.m := by
    unfold znorm
    rw [zero_sub, Real.exp_neg, one_div, inv_div, div_inv_eq_mul]
  have h1u : (0 : ℝ) < 1 + F.u := by linarith
  have h1ue : (0 : ℝ) < 1 + F.ue := by linarith
  have hlogd : Real.log st.d = ((D : ℝ) + 2 * (t.depth : ℝ)) * Real.log (1 + F.u)
      + ((t.depth : ℝ) + 1) * Real.log (1 + F.ue)
      + Real.log (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum := by
    rw [hd, Real.log_mul (by positivity) hS.ne', Real.log_mul (by positivity) (by positivity),
      Real.log_pow, Real.log_pow]
    push_cast
    ring
  have hdpos : 0 < st.d := by
    rw [hd]
    exact mul_pos (mul_pos (pow_pos h1u _) (pow_pos h1ue _)) hS
  have j := jensen_fin (lmax t.flat) F.u _ _ _ hZ (fun c => jensen_aux _ _ c t.flat)
  have l1 := log_lb F.u hu
  have l2 := log_lb F.ue hue
  have a1 := mul_le_mul_of_nonneg_left l1 (show 0 ≤ (D : ℝ) + 2 * (t.depth : ℝ) by positivity)
  have a2 := mul_le_mul_of_nonneg_left l2 (show 0 ≤ (t.depth : ℝ) + 1 by positivity)
  rw [hz, Real.log_mul hdpos.ne' (Real.exp_ne_zero _), Real.log_exp, hlogd, hm]
  unfold gapG
  linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
