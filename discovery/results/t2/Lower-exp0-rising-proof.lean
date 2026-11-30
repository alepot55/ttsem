import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- helper lemmas here

theorem exp_sub_sq_lt (v : ℝ) (hv : 0 < v) : Real.exp (v - v ^ 2) < 1 + v := by
  have h := Real.add_one_le_exp (-(v - v ^ 2))
  rw [Real.exp_neg] at h
  have he : 0 < Real.exp (v - v ^ 2) := Real.exp_pos _
  have hpos : 0 < 1 - v + v ^ 2 := by nlinarith [sq_nonneg (v - 1 / 2)]
  have h1 : Real.exp (v - v ^ 2) * (1 - v + v ^ 2) ≤ 1 := by
    have := mul_le_mul_of_nonneg_left h he.le
    rw [mul_inv_cancel₀ he.ne'] at this
    linarith
  by_contra hcon
  rw [not_lt] at hcon
  have h2 := mul_le_mul_of_nonneg_right hcon hpos.le
  have h3 : (1 + v) * (1 - v + v ^ 2) = 1 + v ^ 3 := by ring
  have h4 : 0 < v ^ 3 := by positivity
  linarith

theorem exp_sub_sq_le (v : ℝ) (hv : 0 ≤ v) : Real.exp (v - v ^ 2) ≤ 1 + v := by
  rcases hv.eq_or_lt with h | h
  · subst h; simp
  · exact (exp_sub_sq_lt v h).le

theorem fsum_exact (F : Discovery.Rounding) (term : ℝ → ℝ → Prop) (g : ℝ → ℝ)
    (hg : ∀ x, term x (g x)) :
    ∀ (D : ℕ) (A : List ℝ), A.length = 2 ^ D →
      Discovery.fsum F D term A ((1 + F.u) ^ D * (A.map g).sum) := by
  intro D
  induction D with
  | zero =>
    intro A hA
    obtain ⟨x, rfl⟩ := List.length_eq_one_iff.mp (by simpa using hA)
    refine ⟨Discovery.Tree.leaf [x], rfl, ?_, ?_, ?_⟩
    · intro b hb
      simp [Discovery.Tree.leaves] at hb
      exact ⟨x, hb⟩
    · simp [Discovery.Tree.depth]
    · exact Discovery.Tree.FEval.leaf ⟨x, rfl, by simpa using hg x⟩
  | succ D ih =>
    intro A hA
    have hp : 2 ^ (D + 1) = 2 * 2 ^ D := by ring
    rw [hp] at hA
    have h1 : (A.take (2 ^ D)).length = 2 ^ D := by
      rw [List.length_take]; generalize 2 ^ D = n at *; omega
    have h2 : (A.drop (2 ^ D)).length = 2 ^ D := by
      rw [List.length_drop]; generalize 2 ^ D = n at *; omega
    obtain ⟨t1, hf1, hl1, hd1, he1⟩ := ih _ h1
    obtain ⟨t2, hf2, hl2, hd2, he2⟩ := ih _ h2
    refine ⟨Discovery.Tree.node t1 t2, ?_, ?_, ?_, ?_⟩
    · simp [Discovery.Tree.flat, hf1, hf2]
    · intro b hb
      simp only [Discovery.Tree.leaves, List.mem_append] at hb
      rcases hb with hb | hb
      exacts [hl1 b hb, hl2 b hb]
    · simp only [Discovery.Tree.depth]; omega
    · refine Discovery.Tree.FEval.node he1 he2 ⟨F.u, ?_, ?_⟩
      · rw [abs_of_nonneg F.hu]
      · have : (A.map g).sum = ((A.take (2 ^ D)).map g).sum + ((A.drop (2 ^ D)).map g).sum := by
          rw [← List.sum_append, ← List.map_append, List.take_append_drop]
        rw [this]; ring

theorem leaves_ne_nil (t : Discovery.Tree ℝ) : t.leaves ≠ [] := by
  induction t with
  | leaf b => simp [Discovery.Tree.leaves]
  | node l r ihl ihr => simp [Discovery.Tree.leaves, ihl]

theorem head_node (l r : Discovery.Tree ℝ) :
    (Discovery.Tree.node l r).leaves.headD [] = l.leaves.headD [] := by
  have := leaves_ne_nil l
  simp only [Discovery.Tree.leaves]
  cases hl : l.leaves with
  | nil => exact absurd hl this
  | cons a as => simp

theorem flat_head (t : Discovery.Tree ℝ) : ∃ R, t.flat = t.leaves.headD [] ++ R := by
  induction t with
  | leaf b => exact ⟨[], by simp [Discovery.Tree.flat, Discovery.Tree.leaves]⟩
  | node l r ihl ihr =>
    obtain ⟨R, hR⟩ := ihl
    refine ⟨R ++ r.flat, ?_⟩
    rw [head_node]
    simp only [Discovery.Tree.flat]
    rw [hR, List.append_assoc]

theorem mono_sub (H R : List ℝ) (p : ℝ → Bool) (f g : ℝ → ℝ) (h : ∀ x, f x ≤ g x) :
    ((H ++ R).map f).sum - ((H.filter p).map f).sum
      ≤ ((H ++ R).map g).sum - ((H.filter p).map g).sum := by
  induction H with
  | nil =>
    simp only [List.nil_append, List.filter_nil, List.map_nil, List.sum_nil, sub_zero]
    induction R with
    | nil => simp
    | cons x R ih => simp only [List.map_cons, List.sum_cons]; linarith [h x]
  | cons x H ih =>
    by_cases hp : p x = true
    · simp only [List.cons_append, List.map_cons, List.sum_cons, List.filter_cons, hp, ite_true]
      linarith
    · simp only [List.cons_append, List.map_cons, List.sum_cons, List.filter_cons, hp]
      simp only [Bool.false_eq_true, ite_false]
      linarith [h x]

theorem sum_lin (l : List ℝ) (f g : ℝ → ℝ) (α β : ℝ) :
    (l.map fun x => α * f x + β * g x).sum = α * (l.map f).sum + β * (l.map g).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

theorem sum_scal (l : List ℝ) (f : ℝ → ℝ) (α : ℝ) :
    (l.map fun x => α * f x).sum = α * (l.map f).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

theorem sum_le_of_le (l : List ℝ) (f g : ℝ → ℝ) (h : ∀ x, f x ≤ g x) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons]; linarith [h x]

theorem sum_nonneg' (l : List ℝ) (f : ℝ → ℝ) (h : ∀ x, 0 ≤ f x) :
    0 ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons]; linarith [h x]

theorem head_filter_le (t : Discovery.Tree ℝ) (p : ℝ → Bool) (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) :
    (((t.leaves.headD []).filter p).map f).sum ≤ (t.flat.map f).sum := by
  obtain ⟨R, hR⟩ := flat_head t
  rw [hR]
  have h := mono_sub (t.leaves.headD []) R p (fun _ => 0) f hf
  have z1 := sum_scal (t.leaves.headD [] ++ R) (fun _ => (0:ℝ)) 0
  have z2 := sum_scal ((t.leaves.headD []).filter p) (fun _ => (0:ℝ)) 0
  simp only [mul_zero] at z1 z2
  rw [z1, z2] at h
  linarith

theorem lmax_flat_mem (t : Discovery.Tree ℝ) (h : ∀ b ∈ t.leaves, b ≠ []) :
    t.flat ≠ [] ∧ ∃ b ∈ t.leaves, lmax t.flat = lmax b := by
  induction t with
  | leaf b =>
    refine ⟨h b (by simp [Discovery.Tree.leaves]), b, by simp [Discovery.Tree.leaves], rfl⟩
  | node l r ihl ihr =>
    have hl : ∀ b ∈ l.leaves, b ≠ [] := fun b hb =>
      h b (by simp [Discovery.Tree.leaves, hb])
    have hr : ∀ b ∈ r.leaves, b ≠ [] := fun b hb =>
      h b (by simp [Discovery.Tree.leaves, hb])
    obtain ⟨nl, bl, hbl, el⟩ := ihl hl
    obtain ⟨nr, br, hbr, er⟩ := ihr hr
    refine ⟨by simp [Discovery.Tree.flat, nl], ?_⟩
    simp only [Discovery.Tree.flat, Discovery.Tree.leaves, List.mem_append]
    rw [lmax_append nl nr]
    rcases max_choice (lmax l.flat) (lmax r.flat) with hm | hm
    · exact ⟨bl, Or.inl hbl, by rw [hm, el]⟩
    · exact ⟨br, Or.inr hbr, by rw [hm, er]⟩

theorem leaf_sum (u ue m : ℝ) (hue : 0 ≤ ue) : ∀ l : List ℝ,
    (l.map fun x => Real.exp (x * (1 - u))).sum
      - ((l.filter (fun x => x < m)).map fun x => Real.exp (x * (1 - u))).sum
      + Real.exp (ue - ue ^ 2) * ((l.filter (fun x => x < m)).map fun x => Real.exp (x * (1 - u))).sum
    ≤ (l.map fun x => if x = m then 1 else Real.exp ((x - m) * (1 - u)) * (1 + ue)).sum
        * Real.exp (m * (1 - u)) := by
  intro l
  induction l with
  | nil => simp
  | cons x l ih =>
    have key : Real.exp ((x - m) * (1 - u)) * Real.exp (m * (1 - u)) = Real.exp (x * (1 - u)) := by
      rw [← Real.exp_add]; congr 1; ring
    have hE := exp_sub_sq_le ue hue
    have ha : 0 < Real.exp (x * (1 - u)) := Real.exp_pos _
    by_cases hx : x < m
    · have hne : x ≠ m := hx.ne
      simp only [List.map_cons, List.sum_cons, List.filter_cons, hx, decide_true, ite_true,
        hne, ite_false]
      have h1 : Real.exp (x * (1 - u)) * Real.exp (ue - ue ^ 2)
          ≤ Real.exp (x * (1 - u)) * (1 + ue) := mul_le_mul_of_nonneg_left hE ha.le
      have e1 : (Real.exp ((x - m) * (1 - u)) * (1 + ue) +
          (l.map fun x => if x = m then 1 else Real.exp ((x - m) * (1 - u)) * (1 + ue)).sum)
            * Real.exp (m * (1 - u))
          = Real.exp (x * (1 - u)) * (1 + ue) +
            (l.map fun x => if x = m then 1 else Real.exp ((x - m) * (1 - u)) * (1 + ue)).sum
              * Real.exp (m * (1 - u)) := by
        rw [← key]; ring
      rw [e1]
      linarith
    · by_cases hxm : x = m
      · subst hxm
        simp only [List.map_cons, List.sum_cons, List.filter_cons, hx, decide_false, ite_true]
        simp only [Bool.false_eq_true, ite_false]
        linarith
      · simp only [List.map_cons, List.sum_cons, List.filter_cons, hx, decide_false, hxm,
          ite_false]
        simp only [Bool.false_eq_true, ite_false]
        have e1 : (Real.exp ((x - m) * (1 - u)) * (1 + ue) +
            (l.map fun x => if x = m then 1 else Real.exp ((x - m) * (1 - u)) * (1 + ue)).sum)
              * Real.exp (m * (1 - u))
            = Real.exp (x * (1 - u)) * (1 + ue) +
              (l.map fun x => if x = m then 1 else Real.exp ((x - m) * (1 - u)) * (1 + ue)).sum
                * Real.exp (m * (1 - u)) := by
          rw [← key]; ring
        rw [e1]
        nlinarith [mul_nonneg ha.le hue]

theorem choose_delta (ue r1 : ℝ) (hue : 0 ≤ ue) (hue1 : ue < 1) (hr : r1 ≠ 0) :
    ∃ δ, |δ| ≤ ue ∧ Real.exp r1 * (1 + δ) ≠ 1 ∧ Real.exp (ue - ue ^ 2) ≤ 1 + δ := by
  by_cases h : Real.exp r1 * (1 + ue) = 1
  · have hpos : 0 < ue := by
      rcases hue.eq_or_lt with h0 | h0
      · exfalso
        rw [← h0] at h
        simp at h
        exact hr h
      · exact h0
    have hlt := exp_sub_sq_lt ue hpos
    have hge := Real.add_one_le_exp (ue - ue ^ 2)
    refine ⟨Real.exp (ue - ue ^ 2) - 1, ?_, ?_, by linarith⟩
    · rw [abs_le]; constructor
      · nlinarith
      · linarith
    · intro h2
      have h3 : Real.exp r1 * (1 + (Real.exp (ue - ue ^ 2) - 1)) < Real.exp r1 * (1 + ue) :=
        mul_lt_mul_of_pos_left (by linarith) (Real.exp_pos _)
      linarith
  · exact ⟨ue, by rw [abs_of_nonneg hue], h, exp_sub_sq_le ue hue⟩

theorem node_arith (P Sl Tl Sr Tr c K κ x y u : ℝ) (hP : 0 ≤ P) (hTl : 0 ≤ Tl) (hTlS : Tl ≤ Sl)
    (hTr : 0 ≤ Tr) (hc : 1 ≤ c) (hK : 1 ≤ K) (hκ : K ≤ κ) (hu : 0 ≤ u)
    (hx : P * (Sl - Tl + c * Tl) ≤ x) (hy : P * (Sr - Tr + c * Tr) ≤ y) :
    P * (1 + u) * (Sl + Sr - Tl + c * K * Tl) ≤ (x * κ + y) * (1 + u) := by
  have hA : 0 ≤ Sl - Tl + c * Tl := by nlinarith
  have h1 : P * (Sl - Tl + c * K * Tl) ≤ x * κ := by
    calc P * (Sl - Tl + c * K * Tl) ≤ P * ((Sl - Tl + c * Tl) * K) :=
          mul_le_mul_of_nonneg_left
            (by nlinarith [mul_nonneg (sub_nonneg.2 hTlS) (sub_nonneg.2 hK)]) hP
      _ = (P * (Sl - Tl + c * Tl)) * K := by ring
      _ ≤ x * K := mul_le_mul_of_nonneg_right hx (by linarith)
      _ ≤ x * κ := mul_le_mul_of_nonneg_left hκ (le_trans (mul_nonneg hP hA) hx)
  have h2 : P * Sr ≤ y :=
    le_trans (mul_le_mul_of_nonneg_left (by nlinarith [mul_nonneg (sub_nonneg.2 hc) hTr]) hP) hy
  have h3 := mul_le_mul_of_nonneg_right (add_le_add h1 h2) (by linarith : (0:ℝ) ≤ 1 + u)
  have e : P * (1 + u) * (Sl + Sr - Tl + c * K * Tl)
      = (P * (Sl - Tl + c * K * Tl) + P * Sr) * (1 + u) := by ring
  rw [e]; exact h3

theorem inv (F : Discovery.Rounding) (D : ℕ) : ∀ t : Discovery.Tree ℝ, perfect t →
    (∀ b ∈ t.leaves, b.length = 2 ^ D) → (t.leaves.map lmax).Pairwise (· < ·) →
    ∃ st : State_a, Discovery.Tree.FEval (fblock_e F D) (fmerge_e F) t st ∧
      st.m = lmax t.flat ∧
      (1 + F.u) ^ (D + t.depth) *
        ((t.flat.map fun x => Real.exp (x * (1 - F.u))).sum
          - (((t.leaves.headD []).filter (fun x => x < lmax (t.leaves.headD []))).map
              fun x => Real.exp (x * (1 - F.u))).sum
          + Real.exp (F.ue - F.ue ^ 2) ^ (t.depth + 1) * (1 + F.u) ^ t.depth *
            (((t.leaves.headD []).filter (fun x => x < lmax (t.leaves.headD []))).map
              fun x => Real.exp (x * (1 - F.u))).sum)
        ≤ st.d * Real.exp (lmax t.flat * (1 - F.u)) := by
  intro t
  induction t with
  | leaf b =>
    intro _ hlen _
    have hb : b.length = 2 ^ D := hlen b (by simp [Discovery.Tree.leaves])
    have hu1 : (1 : ℝ) - F.u ≠ 0 := by have := F.hu1; intro h; linarith
    have hfs := fsum_exact F
      (fun x y => ∃ q1 q2, F.add (x - lmax b) q1 ∧ fexp0 F q1 q2 ∧ y = q2)
      (fun x => if x = lmax b then 1 else Real.exp ((x - lmax b) * (1 - F.u)) * (1 + F.ue))
      (by
        intro x
        by_cases hx : x = lmax b
        · refine ⟨0, 1, ⟨0, by simpa using F.hu, by simp [hx]⟩, Or.inl ⟨rfl, rfl⟩, by simp [hx]⟩
        · refine ⟨(x - lmax b) * (1 + -F.u), Real.exp ((x - lmax b) * (1 + -F.u)) * (1 + F.ue) + 0,
            ⟨-F.u, by rw [abs_neg, abs_of_nonneg F.hu], rfl⟩, Or.inr ⟨?_, F.ue, 0, ?_, ?_, rfl, ?_⟩, ?_⟩
          · have : (1 : ℝ) + -F.u ≠ 0 := by rw [← sub_eq_add_neg]; exact hu1
            exact mul_ne_zero (sub_ne_zero.2 hx) this
          · rw [abs_of_nonneg F.hue]
          · simpa using F.hηe
          · have := F.hue
            have := Real.exp_pos ((x - lmax b) * (1 + -F.u))
            positivity
          · simp only [hx, ite_false, add_zero]
            rw [sub_eq_add_neg 1 F.u])
      D b hb
    refine ⟨⟨lmax b, _⟩, Discovery.Tree.FEval.leaf ⟨lmax b, _, lmax b, _, rfl, rfl, hfs, rfl, rfl⟩,
      rfl, ?_⟩
    have hls := leaf_sum F.u F.ue (lmax b) F.hue b
    have hP : (0:ℝ) ≤ (1 + F.u) ^ D := by have := F.hu; positivity
    have := mul_le_mul_of_nonneg_left hls hP
    simp only [Discovery.Tree.flat, Discovery.Tree.leaves, Discovery.Tree.depth, List.headD_cons,
      add_zero, pow_zero, mul_one, zero_add, pow_one]
    rw [mul_assoc]
    exact this
  | node l r ihl ihr =>
    intro hp hlen hpw
    obtain ⟨pl, pr, hd⟩ := hp
    have hlenl : ∀ b ∈ l.leaves, b.length = 2 ^ D := fun b hb =>
      hlen b (by simp [Discovery.Tree.leaves, hb])
    have hlenr : ∀ b ∈ r.leaves, b.length = 2 ^ D := fun b hb =>
      hlen b (by simp [Discovery.Tree.leaves, hb])
    simp only [Discovery.Tree.leaves, List.map_append, List.pairwise_append] at hpw
    obtain ⟨hpl, hpr, hcross⟩ := hpw
    obtain ⟨L, hLe, hLm, hLd⟩ := ihl pl hlenl hpl
    obtain ⟨R, hRe, hRm, hRd⟩ := ihr pr hlenr hpr
    have hnel : ∀ b ∈ l.leaves, b ≠ [] := fun b hb h0 => by
      have := hlenl b hb; rw [h0] at this; exact absurd this.symm (by positivity)
    have hner : ∀ b ∈ r.leaves, b ≠ [] := fun b hb h0 => by
      have := hlenr b hb; rw [h0] at this; exact absurd this.symm (by positivity)
    obtain ⟨nl, bl, hbl, el⟩ := lmax_flat_mem l hnel
    obtain ⟨nr, br, hbr, er⟩ := lmax_flat_mem r hner
    have hlt : lmax l.flat < lmax r.flat := by
      rw [el, er]
      exact hcross _ (List.mem_map_of_mem hbl) _ (List.mem_map_of_mem hbr)
    have hmaxflat : lmax (l.flat ++ r.flat) = lmax r.flat := by
      rw [lmax_append nl nr]; exact max_eq_right hlt.le
    have hmax : max L.m R.m = R.m := by rw [hLm, hRm]; exact max_eq_right hlt.le
    have hu := F.hu
    have hu1 : (1 : ℝ) + -F.u ≠ 0 := by have := F.hu1; intro h; linarith
    have hr1 : (lmax l.flat - lmax r.flat) * (1 + -F.u) ≠ 0 :=
      mul_ne_zero (sub_ne_zero.2 hlt.ne) hu1
    obtain ⟨δ, hδ, hδne, hδE⟩ := choose_delta F.ue _ F.hue F.hue1 hr1
    have hEpos : 0 < Real.exp (F.ue - F.ue ^ 2) := Real.exp_pos _
    have hE1 : 1 ≤ Real.exp (F.ue - F.ue ^ 2) := by
      apply Real.one_le_exp
      nlinarith [F.hue, F.hue1]
    refine ⟨⟨R.m, (L.d * (Real.exp ((lmax l.flat - lmax r.flat) * (1 + -F.u)) * (1 + δ) + 0)
        * (1 + F.u) + 0 + R.d) * (1 + F.u)⟩, ?_, ?_, ?_⟩
    · refine Discovery.Tree.FEval.node hLe hRe
        ⟨R.m, _, (lmax l.flat - lmax r.flat) * (1 + -F.u),
          Real.exp ((lmax l.flat - lmax r.flat) * (1 + -F.u)) * (1 + δ) + 0,
          L.d * (Real.exp ((lmax l.flat - lmax r.flat) * (1 + -F.u)) * (1 + δ) + 0)
            * (1 + F.u) + 0, 0, 1, R.d, _, hmax.symm, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rfl, rfl⟩
      · exact ⟨-F.u, by rw [abs_neg, abs_of_nonneg hu], by rw [hLm, hRm]⟩
      · refine Or.inr ⟨hr1, δ, 0, hδ, by simpa using F.hηe, rfl, ?_⟩
        have h1 : 0 ≤ 1 + δ := le_trans hEpos.le hδE
        have := Real.exp_pos ((lmax l.flat - lmax r.flat) * (1 + -F.u))
        positivity
      · refine Or.inr ⟨by simpa using hδne, F.u, 0, by rw [abs_of_nonneg hu], by simpa using F.hη,
          rfl, ?_⟩
        have e : ∀ z : ℝ, z * (z * (1 + F.u) + 0) = z ^ 2 * (1 + F.u) := fun z => by ring
        rw [e]
        exact mul_nonneg (sq_nonneg _) (by linarith)
      · exact ⟨0, by simpa using hu, by simp⟩
      · exact Or.inl ⟨rfl, rfl⟩
      · exact Or.inl ⟨rfl, rfl⟩
      · exact ⟨F.u, by rw [abs_of_nonneg hu], rfl⟩
    · show R.m = lmax (l.flat ++ r.flat)
      rw [hmaxflat, hRm]
    · have hdep : (Discovery.Tree.node l r).depth = l.depth + 1 := by
        simp [Discovery.Tree.depth, hd]
      rw [hdep, head_node]
      rw [← hd] at hRd
      simp only [Discovery.Tree.flat, List.map_append, List.sum_append]
      rw [hmaxflat]
      have hTl0 := sum_nonneg' ((l.leaves.headD []).filter (fun x => x < lmax (l.leaves.headD [])))
        (fun x => Real.exp (x * (1 - F.u))) (fun x => (Real.exp_pos _).le)
      have hTr0 := sum_nonneg' ((r.leaves.headD []).filter (fun x => x < lmax (r.leaves.headD [])))
        (fun x => Real.exp (x * (1 - F.u))) (fun x => (Real.exp_pos _).le)
      have hTlS := head_filter_le l (fun x => x < lmax (l.leaves.headD []))
        (fun x => Real.exp (x * (1 - F.u))) (fun x => (Real.exp_pos _).le)
      have hc : 1 ≤ Real.exp (F.ue - F.ue ^ 2) ^ (l.depth + 1) * (1 + F.u) ^ l.depth :=
        one_le_mul_of_one_le_of_one_le (one_le_pow₀ hE1) (one_le_pow₀ (by linarith))
      have hK : 1 ≤ Real.exp (F.ue - F.ue ^ 2) * (1 + F.u) :=
        one_le_mul_of_one_le_of_one_le hE1 (by linarith)
      have hκ : Real.exp (F.ue - F.ue ^ 2) * (1 + F.u) ≤ (1 + δ) * (1 + F.u) :=
        mul_le_mul_of_nonneg_right hδE (by linarith)
      have hP : (0:ℝ) ≤ (1 + F.u) ^ (D + l.depth) := by positivity
      have key := node_arith _ _ _ _ _ _ _ _ _ _ F.u hP hTl0 hTlS hTr0 hc hK hκ hu hLd hRd
      have hG : Real.exp (lmax l.flat * (1 - F.u))
          = Real.exp ((lmax l.flat - lmax r.flat) * (1 + -F.u))
            * Real.exp (lmax r.flat * (1 - F.u)) := by
        rw [← Real.exp_add]; congr 1; ring
      refine le_of_eq_of_le (by ring) (le_of_le_of_eq key ?_)
      rw [hG]; ring

theorem final (u ue : ℝ) (hu : 0 ≤ u) (D h : ℕ) (X Tl : List ℝ) (M d : ℝ) (hXne : X ≠ [])
    (hmono : ∀ f g : ℝ → ℝ, (∀ x, f x ≤ g x) →
      (X.map f).sum - (Tl.map f).sum ≤ (X.map g).sum - (Tl.map g).sum)
    (hd : (1 + u) ^ (D + h) *
        ((X.map fun x => Real.exp (x * (1 - u))).sum
          - (Tl.map fun x => Real.exp (x * (1 - u))).sum
          + Real.exp (ue - ue ^ 2) ^ (h + 1) * (1 + u) ^ h *
            (Tl.map fun x => Real.exp (x * (1 - u))).sum)
        ≤ d * Real.exp (M * (1 - u))) :
    u * ((X.map fun x => Real.exp x * (M - x)).sum / (X.map Real.exp).sum)
      + ((D : ℝ) + (h : ℝ)) * u
      + (Tl.map Real.exp).sum / (X.map Real.exp).sum * (ue + (h : ℝ) * (u + ue))
      - ((D : ℝ) + 2 * (h : ℝ)) * u ^ 2 - ((h : ℝ) + 1) * ue ^ 2
    ≤ Real.log (1 / (Real.exp ((0 : ℝ) - M) / d)) - Real.log ((X.map Real.exp).sum) := by
  have hZ : 0 < (X.map Real.exp).sum := by
    cases X with
    | nil => exact absurd rfl hXne
    | cons x X =>
      simp only [List.map_cons, List.sum_cons]
      have := sum_nonneg' X Real.exp (fun x => (Real.exp_pos x).le)
      linarith [Real.exp_pos x]
  have hW0 : 0 ≤ (Tl.map Real.exp).sum := sum_nonneg' Tl Real.exp (fun x => (Real.exp_pos x).le)
  have hWZ : (Tl.map Real.exp).sum ≤ (X.map Real.exp).sum := by
    have h := hmono (fun _ => 0) Real.exp (fun x => (Real.exp_pos x).le)
    have z1 := sum_scal X (fun _ => (0:ℝ)) 0
    have z2 := sum_scal Tl (fun _ => (0:ℝ)) 0
    simp only [mul_zero] at z1 z2
    rw [z1, z2] at h
    linarith
  have h1u : 0 < 1 + u := by linarith
  have hcpos : 0 < Real.exp (ue - ue ^ 2) ^ (h + 1) * (1 + u) ^ h := by positivity
  have hLc : Real.log (Real.exp (ue - ue ^ 2) ^ (h + 1) * (1 + u) ^ h)
      = ((h : ℝ) + 1) * (ue - ue ^ 2) + (h : ℝ) * Real.log (1 + u) := by
    rw [Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow, Real.log_exp]
    push_cast; ring
  generalize hcdef : Real.exp (ue - ue ^ 2) ^ (h + 1) * (1 + u) ^ h = c at *
  generalize hZdef : (X.map Real.exp).sum = Z at *
  generalize hWdef : (Tl.map Real.exp).sum = W at *
  generalize hGsdef : (X.map fun x => Real.exp x * (M - x)).sum = Gs at *
  generalize hSXdef : (X.map fun x => Real.exp (x * (1 - u))).sum = SX at *
  generalize hSTdef : (Tl.map fun x => Real.exp (x * (1 - u))).sum = ST at *
  have hy0 : ∃ y0, y0 = u * (Gs / Z) + W / Z * Real.log c := ⟨_, rfl⟩
  obtain ⟨y0, hy0⟩ := hy0
  have hy0Z : y0 * Z = u * Gs + W * Real.log c := by
    rw [hy0]; field_simp
  have hey : 0 < Real.exp y0 := Real.exp_pos _
  have ha : ∀ x : ℝ, Real.exp (x * (1 - u)) * Real.exp (u * M)
      = Real.exp x * Real.exp (u * (M - x) - y0) * Real.exp y0 := by
    intro x
    rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have t1 : ∀ x : ℝ, (Real.exp y0 * (1 - y0)) * Real.exp x + (Real.exp y0 * u) * (Real.exp x * (M - x))
      ≤ Real.exp (u * M) * Real.exp (x * (1 - u)) := by
    intro x
    rw [mul_comm (Real.exp (u * M)), ha]
    have h1 := Real.add_one_le_exp (u * (M - x) - y0)
    have h2 := mul_le_mul_of_nonneg_left h1 (mul_pos (Real.exp_pos x) hey).le
    nlinarith
  have t2 : ∀ x : ℝ, (Real.exp y0 * (1 - y0) + Real.exp y0 * Real.log c) * Real.exp x
        + (Real.exp y0 * u) * (Real.exp x * (M - x))
      ≤ (c * Real.exp (u * M)) * Real.exp (x * (1 - u)) := by
    intro x
    have hc' : c = Real.exp (Real.log c) := (Real.exp_log hcpos).symm
    have e : (c * Real.exp (u * M)) * Real.exp (x * (1 - u))
        = Real.exp x * Real.exp (u * (M - x) + Real.log c - y0) * Real.exp y0 := by
      conv_lhs => rw [hc']
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [e]
    have h1 := Real.add_one_le_exp (u * (M - x) + Real.log c - y0)
    have h2 := mul_le_mul_of_nonneg_left h1 (mul_pos (Real.exp_pos x) hey).le
    nlinarith
  have m1 := hmono _ _ t1
  have m2 := sum_le_of_le Tl _ _ t2
  rw [sum_lin, sum_lin, sum_scal, sum_scal, hZdef, hWdef, hGsdef, hSXdef, hSTdef] at m1
  rw [sum_lin, sum_scal, hWdef, hSTdef] at m2
  have hmain : Real.exp y0 * Z ≤ (SX - ST + c * ST) * Real.exp (u * M) := by
    have : Real.exp y0 * Z = Real.exp y0 * (Z - y0 * Z + u * Gs + W * Real.log c) := by
      rw [hy0Z]; ring
    rw [this]
    nlinarith
  have hP : (0:ℝ) < (1 + u) ^ (D + h) := by positivity
  have hdM : (1 + u) ^ (D + h) * (Real.exp y0 * Z) ≤ d * Real.exp M := by
    have e : d * Real.exp M = d * Real.exp (M * (1 - u)) * Real.exp (u * M) := by
      rw [mul_assoc, ← Real.exp_add]; congr 2; ring
    rw [e]
    calc (1 + u) ^ (D + h) * (Real.exp y0 * Z)
        ≤ (1 + u) ^ (D + h) * ((SX - ST + c * ST) * Real.exp (u * M)) :=
          mul_le_mul_of_nonneg_left hmain hP.le
      _ = ((1 + u) ^ (D + h) * (SX - ST + c * ST)) * Real.exp (u * M) := by ring
      _ ≤ d * Real.exp (M * (1 - u)) * Real.exp (u * M) :=
          mul_le_mul_of_nonneg_right hd (Real.exp_pos _).le
  have hzn : (1 : ℝ) / (Real.exp ((0 : ℝ) - M) / d) = d * Real.exp M := by
    rw [one_div_div, zero_sub, Real.exp_neg, div_inv_eq_mul]
  rw [hzn]
  have hlog := Real.log_le_log (by positivity) hdM
  rw [Real.log_mul hP.ne' (by positivity), Real.log_mul hey.ne' hZ.ne', Real.log_pow,
    Real.log_exp] at hlog
  push_cast at hlog
  have hL : u - u ^ 2 ≤ Real.log (1 + u) := by
    rw [Real.le_log_iff_exp_le h1u]; exact exp_sub_sq_le u hu
  have hw0 : 0 ≤ W / Z := div_nonneg hW0 hZ.le
  have hw1 : W / Z ≤ 1 := by rw [div_le_one hZ]; exact hWZ
  rw [hLc] at hy0
  generalize Real.log (1 + u) = Lg at *
  generalize W / Z = w at *
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hh : (0:ℝ) ≤ h := Nat.cast_nonneg h
  have p1 := mul_nonneg (add_nonneg hD hh) (sub_nonneg.2 hL)
  have p2 := mul_nonneg (mul_nonneg hw0 hh) (sub_nonneg.2 hL)
  have p3 := mul_nonneg (mul_nonneg hh (sq_nonneg u)) (sub_nonneg.2 hw1)
  have p4 := mul_nonneg (mul_nonneg (add_nonneg hh zero_le_one) (sq_nonneg ue)) (sub_nonneg.2 hw1)
  rw [hy0] at hlog
  nlinarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    (t.leaves.map lmax).Pairwise (· < ·) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_e F D) (fmerge_e F) t st ∧
      ((F.u * (gapG X)) + (((D : ℝ) + (t.depth : ℝ)) * F.u)) + wfirst t X * (F.ue + (t.depth : ℝ) * (F.u + F.ue)) -
          ((D : ℝ) + 2 * (t.depth : ℝ)) * F.u ^ 2 - ((t.depth : ℝ) + 1) * F.ue ^ 2 ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X t hX hp hlen hpw
  obtain ⟨st, hE, hm, hd⟩ := inv F D t hp hlen hpw
  refine ⟨st, hE, ?_⟩
  subst hX
  have hne : ∀ b ∈ t.leaves, b ≠ [] := fun b hb h0 => by
    have := hlen b hb; rw [h0] at this; exact absurd this.symm (by positivity)
  obtain ⟨nf, -⟩ := lmax_flat_mem t hne
  obtain ⟨R, hR⟩ := flat_head t
  have hmono : ∀ f g : ℝ → ℝ, (∀ x, f x ≤ g x) →
      (t.flat.map f).sum
        - (((t.leaves.headD []).filter (fun x => x < lmax (t.leaves.headD []))).map f).sum
      ≤ (t.flat.map g).sum
        - (((t.leaves.headD []).filter (fun x => x < lmax (t.leaves.headD []))).map g).sum := by
    intro f g hfg
    rw [hR]
    exact mono_sub _ R _ f g hfg
  have := final F.u F.ue F.hu D t.depth t.flat _ (lmax t.flat) st.d nf hmono hd
  unfold gapG wfirst znorm
  rw [hm]
  exact this

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
