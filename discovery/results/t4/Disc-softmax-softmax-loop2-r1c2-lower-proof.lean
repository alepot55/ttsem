import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

theorem h_add_dn (F : Discovery.Rounding) (x : ℝ) : F.add x (x * (1 - F.u)) :=
  ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], by ring⟩

theorem h_add_up (F : Discovery.Rounding) (x : ℝ) : F.add x (x * (1 + F.u)) :=
  ⟨F.u, by rw [abs_of_nonneg F.hu], rfl⟩

theorem h_exp_up (F : Discovery.Rounding) (x : ℝ) : F.exp x (Real.exp x * (1 + F.ue)) :=
  ⟨F.ue, 0, by rw [abs_of_nonneg F.hue], by simpa using F.hηe, by ring,
    mul_nonneg (Real.exp_pos _).le (by linarith [F.hue])⟩

theorem h_mul_up (F : Discovery.Rounding) (x : ℝ) : F.mul x (x * (1 + F.u)) :=
  ⟨F.u, 0, by rw [abs_of_nonneg F.hu], by simpa using F.hη, by ring, by
    have : x * (x * (1 + F.u)) = (x * x) * (1 + F.u) := by ring
    rw [this]
    exact mul_nonneg (mul_self_nonneg x) (by linarith [F.hu])⟩

theorem h_fsum (F : Discovery.Rounding) (term : ℝ → ℝ → Prop) (f : ℝ → ℝ)
    (hf : ∀ x, term x (f x)) : ∀ (D : ℕ) (A : List ℝ), A.length = 2 ^ D →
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
    · refine Tree.FEval.leaf ⟨x, rfl, ?_⟩
      simpa using hf x
  | succ D ih =>
    intro A hA
    have hp : 2 ^ (D + 1) = 2 ^ D + 2 ^ D := by rw [pow_succ]; omega
    rw [hp] at hA
    have h1 : (A.take (2 ^ D)).length = 2 ^ D := by
      rw [List.length_take, hA]; omega
    have h2 : (A.drop (2 ^ D)).length = 2 ^ D := by
      rw [List.length_drop, hA]; omega
    obtain ⟨t1, hf1, hl1, hd1, he1⟩ := ih _ h1
    obtain ⟨t2, hf2, hl2, hd2, he2⟩ := ih _ h2
    refine ⟨Tree.node t1 t2, ?_, ?_, ?_, ?_⟩
    · simp [Tree.flat, hf1, hf2]
    · intro b hb
      simp only [Tree.leaves, List.mem_append] at hb
      rcases hb with hb | hb
      · exact hl1 b hb
      · exact hl2 b hb
    · simp only [Tree.depth]; omega
    · refine Tree.FEval.node he1 he2 ⟨F.u, ?_, ?_⟩
      · rw [abs_of_nonneg F.hu]
      · conv_lhs => rw [← List.take_append_drop (2 ^ D) A]
        rw [List.map_append, List.sum_append]; ring

theorem h_flat_ne (D : ℕ) : ∀ t : Discovery.Tree ℝ,
    (∀ b ∈ t.leaves, b.length = 2 ^ D) → t.flat ≠ []
  | Tree.leaf b, h => by
    have := h b (by simp [Tree.leaves])
    intro hb
    simp only [Tree.flat] at hb
    rw [hb, List.length_nil] at this
    have := Nat.two_pow_pos D
    omega
  | Tree.node l r, h => by
    simp only [Tree.flat]
    exact List.append_ne_nil_of_left_ne_nil
      (h_flat_ne D l (fun b hb => h b (by simp [Tree.leaves, hb]))) _

theorem h_shift (A : List ℝ) (a b c : ℝ) :
    (A.map fun x => Real.exp ((x - a) * c)).sum * Real.exp ((a - b) * c) =
      (A.map fun x => Real.exp ((x - b) * c)).sum := by
  rw [← List.sum_map_mul_right]
  congr 1
  apply List.map_congr_left
  intro x _
  rw [← Real.exp_add]; congr 1; ring

theorem h_tree (F : Discovery.Rounding) (D : ℕ) : ∀ t : Discovery.Tree ℝ, perfect t →
    (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ st : State_a, Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      st.m = lmax t.flat ∧
      st.d = (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) *
        (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum := by
  intro t
  induction t with
  | leaf b =>
    intro _ hl
    have hb : b.length = 2 ^ D := hl b (by simp [Tree.leaves])
    refine ⟨⟨lmax b, (1 + F.u) ^ D *
      (b.map fun x => Real.exp ((x - lmax b) * (1 - F.u)) * (1 + F.ue)).sum⟩, ?_, rfl, ?_⟩
    · refine Tree.FEval.leaf ⟨lmax b, _, lmax b, _, rfl, rfl, ?_, rfl, rfl⟩
      apply h_fsum F _ (fun x => Real.exp ((x - lmax b) * (1 - F.u)) * (1 + F.ue)) _ D b hb
      intro x
      exact ⟨(x - lmax b) * (1 - F.u), _, h_add_dn F _, h_exp_up F _, rfl⟩
    · simp only [Tree.depth, Tree.flat, List.sum_map_mul_right]; ring
  | node l r ihl ihr =>
    intro hp hl
    obtain ⟨hpl, hpr, hd⟩ := hp
    have hll : ∀ b ∈ l.leaves, b.length = 2 ^ D :=
      fun b hb => hl b (by simp [Tree.leaves, hb])
    have hlr : ∀ b ∈ r.leaves, b.length = 2 ^ D :=
      fun b hb => hl b (by simp [Tree.leaves, hb])
    obtain ⟨L, hLe, hLm, hLd⟩ := ihl hpl hll
    obtain ⟨R, hRe, hRm, hRd⟩ := ihr hpr hlr
    have hm : lmax (l.flat ++ r.flat) = max L.m R.m := by
      rw [hLm, hRm]; exact lmax_append (h_flat_ne D l hll) (h_flat_ne D r hlr)
    refine ⟨⟨max L.m R.m,
      ((L.d * (Real.exp ((L.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue))) * (1 + F.u) +
        (R.d * (Real.exp ((R.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue))) * (1 + F.u)) *
          (1 + F.u)⟩, ?_, hm.symm, ?_⟩
    · exact Tree.FEval.node hLe hRe ⟨_, _, (L.m - max L.m R.m) * (1 - F.u),
        Real.exp ((L.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue),
        (L.d * (Real.exp ((L.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue))) * (1 + F.u),
        (R.m - max L.m R.m) * (1 - F.u),
        Real.exp ((R.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue),
        (R.d * (Real.exp ((R.m - max L.m R.m) * (1 - F.u)) * (1 + F.ue))) * (1 + F.u),
        _, rfl, h_add_dn F _, h_exp_up F _, h_mul_up F _, h_add_dn F _, h_exp_up F _,
        h_mul_up F _, h_add_up F _, rfl, rfl⟩
    · simp only [Tree.depth, Tree.flat]
      rw [hm, List.map_append, List.sum_append,
        ← h_shift l.flat (lmax l.flat) (max L.m R.m),
        ← h_shift r.flat (lmax r.flat) (max L.m R.m)]
      rw [hLd, hRd, hLm, hRm, hd, max_self]
      ring

theorem h_lin (X : List ℝ) (m u K c : ℝ) (hS : (X.map Real.exp).sum ≠ 0) : ∀ L : List ℝ,
    (L.map fun x => Real.exp x * (K * (1 + u * |x - m| - c))).sum =
      K * ((L.map Real.exp).sum + u * (X.map Real.exp).sum *
        (L.map fun x => pw X x ^ 1 * |x - m| ^ 1).sum - c * (L.map Real.exp).sum) := by
  intro L
  induction L with
  | nil => simp
  | cons a L ih =>
    simp only [List.map_cons, List.sum_cons, ih, pw, pow_one]
    field_simp
    ring

theorem h_jensen (X : List ℝ) (m u : ℝ) (hS : 0 < (X.map Real.exp).sum) :
    (X.map Real.exp).sum * Real.exp (u * wmom 1 1 m X) ≤
      (X.map fun x => Real.exp x * Real.exp (u * |x - m|)).sum := by
  have h := h_lin X m u (Real.exp (u * wmom 1 1 m X)) (u * wmom 1 1 m X) hS.ne' X
  have h2 : (X.map fun x => Real.exp x * (Real.exp (u * wmom 1 1 m X) *
      (1 + u * |x - m| - u * wmom 1 1 m X))).sum ≤
      (X.map fun x => Real.exp x * Real.exp (u * |x - m|)).sum := by
    apply List.sum_le_sum
    intro x _
    apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
    have := Real.add_one_le_exp (u * |x - m| - u * wmom 1 1 m X)
    have h3 : Real.exp (u * |x - m|) = Real.exp (u * wmom 1 1 m X) *
        Real.exp (u * |x - m| - u * wmom 1 1 m X) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h3]
    apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
    linarith
  rw [h] at h2
  have h4 : (X.map fun x => pw X x ^ 1 * |x - m| ^ 1).sum = wmom 1 1 m X := rfl
  rw [h4] at h2
  calc _ = _ := by ring
    _ ≤ _ := h2

theorem h_sum_pos (X : List ℝ) (hX : X ≠ []) : 0 < (X.map Real.exp).sum := by
  cases X with
  | nil => exact absurd rfl hX
  | cons a L =>
    rw [List.map_cons, List.sum_cons]
    apply add_pos_of_pos_of_nonneg (Real.exp_pos _)
    apply List.sum_nonneg
    intro y hy
    rw [List.mem_map] at hy
    obtain ⟨x, _, rfl⟩ := hy
    exact (Real.exp_pos _).le

theorem h_log (v : ℝ) (hv : 0 ≤ v) : v - v ^ 2 ≤ Real.log (1 + v) := by
  have h1 : (0 : ℝ) < 1 + v := by linarith
  have h := Real.one_sub_inv_le_log_of_pos h1
  have hi : (1 + v)⁻¹ * (1 + v) = 1 := inv_mul_cancel₀ h1.ne'
  have hip : 0 < (1 + v)⁻¹ := inv_pos.mpr h1
  have : (1 + v)⁻¹ ≤ 1 - v + v ^ 2 := by
    have e : 1 - v + v ^ 2 - (1 + v)⁻¹ = (1 + v)⁻¹ * v ^ 3 := by
      linear_combination (-(1 - v + v ^ 2)) * hi
    have := mul_nonneg hip.le (pow_nonneg hv 3)
    linarith
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) → small F →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      ((((101 : ℝ) / 100) * ((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ))) * F.u) + (((101 : ℝ) / 100) * (t.depth : ℝ) * F.ue) + (((101 : ℝ) / 100) * F.ue) + (((101 : ℝ) / 100) * (wmom 1 1 (lmax X) X) * F.u)) / 2 - ((D : ℝ) + 2 * (t.depth : ℝ)) * F.u ^ 2 - ((t.depth : ℝ) + 1) * F.ue ^ 2 -
        (X.length : ℝ) * (F.η + F.ηe) ≤
        Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X t hflat hperf hleaves _
  obtain ⟨st, hE, hm, hd⟩ := h_tree F D t hperf hleaves
  refine ⟨st, hE, ?_⟩
  have hne : X ≠ [] := hflat ▸ h_flat_ne D t hleaves
  rw [hflat] at hm hd
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hS : 0 < (X.map Real.exp).sum := h_sum_pos X hne
  have hT : (X.map fun x => Real.exp ((x - lmax X) * (1 - F.u))).sum =
      Real.exp (-lmax X) *
        (X.map fun x => Real.exp x * Real.exp (F.u * |x - lmax X|)).sum := by
    rw [← List.sum_map_mul_left]
    congr 1
    apply List.map_congr_left
    intro x hx
    have := le_lmax hx
    rw [abs_of_nonpos (by linarith), ← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have hJ := h_jensen X (lmax X) F.u hS
  have hz : znorm st = st.d * Real.exp st.m := by
    unfold znorm; rw [zero_sub, Real.exp_neg, one_div, inv_div, div_inv_eq_mul]
  have hW : 0 ≤ wmom 1 1 (lmax X) X := by
    unfold wmom
    apply List.sum_nonneg
    intro y hy
    rw [List.mem_map] at hy
    obtain ⟨x, _, rfl⟩ := hy
    exact mul_nonneg (pow_nonneg (div_nonneg (Real.exp_pos _).le hS.le) _)
      (pow_nonneg (abs_nonneg _) _)
  have h1 : (0 : ℝ) < 1 + F.u := by linarith
  have h2 : (0 : ℝ) < 1 + F.ue := by linarith
  have hC : 0 < (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) :=
    mul_pos (pow_pos h1 _) (pow_pos h2 _)
  have hSE : 0 < (X.map Real.exp).sum * Real.exp (F.u * wmom 1 1 (lmax X) X) :=
    mul_pos hS (Real.exp_pos _)
  have hlow : (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) *
      ((X.map Real.exp).sum * Real.exp (F.u * wmom 1 1 (lmax X) X)) ≤ znorm st := by
    rw [hz, hd, hm, hT]
    have hee : Real.exp (-lmax X) * Real.exp (lmax X) = 1 := by
      rw [← Real.exp_add]; simp
    calc _ ≤ (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) *
          (X.map fun x => Real.exp x * Real.exp (F.u * |x - lmax X|)).sum :=
          mul_le_mul_of_nonneg_left hJ hC.le
      _ = _ := by
        linear_combination (-((1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) *
          (X.map fun x => Real.exp x * Real.exp (F.u * |x - lmax X|)).sum)) * hee
  have hlog := Real.log_le_log (mul_pos hC hSE) hlow
  rw [Real.log_mul hC.ne' hSE.ne', Real.log_mul (pow_pos h1 _).ne' (pow_pos h2 _).ne',
    Real.log_mul hS.ne' (Real.exp_pos _).ne', Real.log_pow, Real.log_pow, Real.log_exp] at hlog
  push_cast at hlog
  have hl1 := h_log F.u hu
  have hl2 := h_log F.ue hue
  have hk : (0 : ℝ) ≤ (t.depth : ℝ) := Nat.cast_nonneg _
  have hD : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hn : (0 : ℝ) ≤ (X.length : ℝ) := Nat.cast_nonneg _
  have p1 := mul_nonneg (by linarith : (0 : ℝ) ≤ (D : ℝ) + 2 * (t.depth : ℝ))
    (sub_nonneg.mpr hl1)
  have p2 := mul_nonneg (by linarith : (0 : ℝ) ≤ (t.depth : ℝ) + 1) (sub_nonneg.mpr hl2)
  have p3 := mul_nonneg hu hW
  have p4 := mul_nonneg hn (by linarith : (0 : ℝ) ≤ F.η + F.ηe)
  have p5 := mul_nonneg (by linarith : (0 : ℝ) ≤ (D : ℝ) + 2 * (t.depth : ℝ)) hu
  have p6 := mul_nonneg (by linarith : (0 : ℝ) ≤ (t.depth : ℝ) + 1) hue
  nlinarith [p1, p2, p3, p4, p5, p6, hlog]

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
