import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- Hand-written (29-30 Nov 2026, night), no model: the run that rounds every addition, product and
-- exp up and every subtraction toward zero, on any merge tree of blocks of exactly 2^D; each
-- element's factor carries its own block's depth, and Jensen's inequality is applied per element.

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

theorem dmass_succ : ∀ (t : Discovery.Tree ℝ) (k : ℕ),
    dmass t (k + 1) = dmass t k + (t.flat.map Real.exp).sum := by
  intro t
  induction t with
  | leaf b =>
    intro k
    simp only [dmass, Tree.flat]
    push_cast
    ring
  | node l r ihl ihr =>
    intro k
    simp only [dmass, Tree.flat, List.map_append, List.sum_append]
    rw [ihl (k + 1), ihr (k + 1)]
    ring

theorem dmass_nonneg : ∀ (t : Discovery.Tree ℝ) (k : ℕ), 0 ≤ dmass t k := by
  intro t
  induction t with
  | leaf b =>
    intro k
    simp only [dmass]
    apply mul_nonneg (Nat.cast_nonneg k)
    apply List.sum_nonneg
    intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨y, _, rfl⟩ := hx
    exact (Real.exp_pos y).le
  | node l r ihl ihr =>
    intro k
    simp only [dmass]
    exact add_nonneg (ihl _) (ihr _)

theorem T_shift (a m : ℝ) (X : List ℝ) :
    (X.map fun x => Real.exp x * (m - x)).sum
      = (X.map fun x => Real.exp x * (a - x)).sum + (m - a) * (X.map Real.exp).sum := by
  induction X with
  | nil => simp
  | cons y X ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    ring

theorem leaf_lb (m u K c : ℝ) (X : List ℝ) :
    Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum * (1 + K - c)
      + u * (X.map fun x => Real.exp x * (m - x)).sum)
      ≤ Real.exp K * (X.map fun x => Real.exp ((x - m) * (1 - u))).sum := by
  have h := jensen_aux m u (c - K) X
  have e : Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum * (1 + K - c)
      + u * (X.map fun x => Real.exp x * (m - x)).sum)
      = Real.exp K * (Real.exp (-m) * Real.exp (c - K) * ((X.map Real.exp).sum
      + u * (X.map fun x => Real.exp x * (m - x)).sum - (c - K) * (X.map Real.exp).sum)) := by
    have ec : Real.exp c = Real.exp K * Real.exp (c - K) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [ec]
    ring
  rw [e]
  exact mul_le_mul_of_nonneg_left h (Real.exp_pos K).le

theorem side_lb (F : Discovery.Rounding) (D : ℕ) (s : State_a) (u0 : Discovery.Tree ℝ) (m c : ℝ)
    (hs : ∀ c', Real.exp (-s.m) * Real.exp c' *
      ((u0.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue) - c')
        + F.u * (u0.flat.map fun x => Real.exp x * (s.m - x)).sum
        + (2 * Real.log (1 + F.u) + Real.log (1 + F.ue)) * dmass u0 0) ≤ s.d) :
    Real.exp (-m) * Real.exp c *
      ((u0.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue) - c)
        + F.u * (u0.flat.map fun x => Real.exp x * (m - x)).sum
        + (2 * Real.log (1 + F.u) + Real.log (1 + F.ue))
          * (dmass u0 0 + (u0.flat.map Real.exp).sum))
      ≤ s.d * (Real.exp ((s.m - m) * (1 - F.u)) * (1 + F.ue)) * (1 + F.u) * (1 + F.u) := by
  have hu := F.hu
  have hue := F.hue
  have h1u : (0 : ℝ) < 1 + F.u := by linarith
  have h1ue : (0 : ℝ) < 1 + F.ue := by linarith
  have h3 : (1 + F.ue) * (1 + F.u) * (1 + F.u)
      = Real.exp (2 * Real.log (1 + F.u) + Real.log (1 + F.ue)) := by
    rw [Real.exp_add, two_mul, Real.exp_add, Real.exp_log h1u, Real.exp_log h1ue]
    ring
  have hc := hs (c - 2 * Real.log (1 + F.u) - Real.log (1 + F.ue) - F.u * (m - s.m))
  have hP : 0 ≤ Real.exp ((s.m - m) * (1 - F.u)) * ((1 + F.ue) * (1 + F.u) * (1 + F.u)) :=
    mul_nonneg (Real.exp_pos _).le (mul_pos (mul_pos h1ue h1u) h1u).le
  have key := mul_le_mul_of_nonneg_left hc hP
  have eT := T_shift s.m m u0.flat
  have ee : Real.exp (-m) * Real.exp c = Real.exp ((s.m - m) * (1 - F.u)) *
      ((1 + F.ue) * (1 + F.u) * (1 + F.u)) *
      (Real.exp (-s.m) *
        Real.exp (c - 2 * Real.log (1 + F.u) - Real.log (1 + F.ue) - F.u * (m - s.m))) := by
    rw [h3]
    simp only [← Real.exp_add]
    congr 1
    ring
  calc Real.exp (-m) * Real.exp c *
      ((u0.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue) - c)
        + F.u * (u0.flat.map fun x => Real.exp x * (m - x)).sum
        + (2 * Real.log (1 + F.u) + Real.log (1 + F.ue))
          * (dmass u0 0 + (u0.flat.map Real.exp).sum))
      = Real.exp ((s.m - m) * (1 - F.u)) * ((1 + F.ue) * (1 + F.u) * (1 + F.u)) *
        (Real.exp (-s.m) *
          Real.exp (c - 2 * Real.log (1 + F.u) - Real.log (1 + F.ue) - F.u * (m - s.m)) *
          ((u0.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue)
            - (c - 2 * Real.log (1 + F.u) - Real.log (1 + F.ue) - F.u * (m - s.m)))
            + F.u * (u0.flat.map fun x => Real.exp x * (s.m - x)).sum
            + (2 * Real.log (1 + F.u) + Real.log (1 + F.ue)) * dmass u0 0)) := by
        rw [eT, ee]
        ring
    _ ≤ Real.exp ((s.m - m) * (1 - F.u)) * ((1 + F.ue) * (1 + F.u) * (1 + F.u)) * s.d := key
    _ = s.d * (Real.exp ((s.m - m) * (1 - F.u)) * (1 + F.ue)) * (1 + F.u) * (1 + F.u) := by ring

theorem h_inv (F : Discovery.Rounding) (D : ℕ) : ∀ t : Discovery.Tree ℝ,
    (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ st : State_a, Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧ t.flat ≠ [] ∧
      st.m = lmax t.flat ∧ 0 < st.d ∧
      ∀ c : ℝ, Real.exp (-st.m) * Real.exp c *
        ((t.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue) - c)
          + F.u * (t.flat.map fun x => Real.exp x * (st.m - x)).sum
          + (2 * Real.log (1 + F.u) + Real.log (1 + F.ue)) * dmass t 0) ≤ st.d := by
  have hu := F.hu
  have hue := F.hue
  have h1u : (0 : ℝ) < 1 + F.u := by linarith
  have h1ue : (0 : ℝ) < 1 + F.ue := by linarith
  intro t
  induction t with
  | leaf b =>
    intro hl
    have hb := hl b (by simp [Tree.leaves])
    have hne : b ≠ [] := by
      intro h
      have := Nat.two_pow_pos D
      rw [h, List.length_nil] at hb
      omega
    have hS : 0 < (b.map fun x => Real.exp ((x - lmax b) * (1 - F.u))).sum :=
      h_sum_pos _ (fun x => Real.exp_pos _) _ hne
    refine ⟨_, Tree.FEval.leaf (fblock_mk F D b hb), hne, rfl, ?_, ?_⟩
    · exact mul_pos (pow_pos h1u _) (mul_pos hS h1ue)
    · intro c
      dsimp only
      have hK : Real.exp ((D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue))
          = (1 + F.u) ^ D * (1 + F.ue) := by
        rw [Real.exp_add, Real.exp_nat_mul, Real.exp_log h1u, Real.exp_log h1ue]
      have key := leaf_lb (lmax b) F.u ((D : ℝ) * Real.log (1 + F.u) + Real.log (1 + F.ue)) c b
      rw [hK] at key
      have e0 : dmass (Discovery.Tree.leaf b) 0 = 0 := by simp [dmass]
      simp only [Tree.flat]
      rw [e0]
      convert key using 1 <;> ring
  | node l r ihl ihr =>
    intro hl
    obtain ⟨sl, hel, hnl, hml, hdl, hil⟩ := ihl (fun b hb => hl b (by simp [Tree.leaves, hb]))
    obtain ⟨sr, her, hnr, hmr, hdr, hir⟩ := ihr (fun b hb => hl b (by simp [Tree.leaves, hb]))
    refine ⟨_, Tree.FEval.node hel her (fmerge_mk F sl sr), ?_, ?_, ?_, ?_⟩
    · simp [Tree.flat, hnl]
    · simp only [Tree.flat]; rw [lmax_append hnl hnr, hml, hmr]
    · dsimp only
      exact mul_pos (add_pos (mul_pos (mul_pos hdl (mul_pos (Real.exp_pos _) h1ue)) h1u)
        (mul_pos (mul_pos hdr (mul_pos (Real.exp_pos _) h1ue)) h1u)) h1u
    · intro c
      dsimp only
      have il := side_lb F D sl l (max sl.m sr.m) c hil
      have ir := side_lb F D sr r (max sl.m sr.m) c hir
      have hdl1 : dmass l 1 = dmass l 0 + (l.flat.map Real.exp).sum := dmass_succ l 0
      have hdr1 : dmass r 1 = dmass r 0 + (r.flat.map Real.exp).sum := dmass_succ r 0
      have hdn : dmass (Discovery.Tree.node l r) 0 = dmass l 1 + dmass r 1 := rfl
      rw [hdn, hdl1, hdr1]
      simp only [Tree.flat, List.map_append, List.sum_append]
      have h := add_le_add il ir
      convert h using 1 <;> ring

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      (F.u * gapG X + ((D : ℝ) + 2 * pathw t X) * (F.u - F.u ^ 2) + (1 + pathw t X) * (F.ue - F.ue ^ 2)) ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  intro F D X t hX hl
  obtain ⟨st, he, hne, hm, hdpos, hinv⟩ := h_inv F D t hl
  refine ⟨st, he, ?_⟩
  subst hX
  have hu := F.hu
  have hue := F.hue
  have hZ : 0 < (t.flat.map Real.exp).sum := h_sum_pos _ (fun x => Real.exp_pos _) _ hne
  have hz : znorm st = st.d * Real.exp st.m := by
    unfold znorm
    rw [zero_sub, Real.exp_neg, one_div, inv_div, div_inv_eq_mul]
  have hG : gapG t.flat
      = (t.flat.map fun x => Real.exp x * (st.m - x)).sum / (t.flat.map Real.exp).sum := by
    unfold gapG
    rw [hm]
  have hPW : pathw t t.flat = dmass t 0 / (t.flat.map Real.exp).sum := rfl
  rw [hz, Real.log_mul hdpos.ne' (Real.exp_ne_zero _), Real.log_exp, hG, hPW]
  set Z := (t.flat.map Real.exp).sum with hZdef
  set T := (t.flat.map fun x => Real.exp x * (st.m - x)).sum with hTdef
  set lu := Real.log (1 + F.u) with hlu
  set lue := Real.log (1 + F.ue) with hlue
  set dm := dmass t 0 with hdm
  have hPWnn : 0 ≤ dm / Z := div_nonneg (dmass_nonneg t 0) hZ.le
  set c := F.u * (T / Z) + (D : ℝ) * lu + lue + (2 * lu + lue) * (dm / Z) with hc
  have key := hinv c
  have e1 : Z * (1 + (D : ℝ) * lu + lue - c) + F.u * T + (2 * lu + lue) * dm = Z := by
    rw [hc]
    field_simp
    ring
  rw [e1] at key
  have hpos : 0 < Real.exp (-st.m) * Real.exp c * Z :=
    mul_pos (mul_pos (Real.exp_pos _) (Real.exp_pos _)) hZ
  have hlog := Real.log_le_log hpos key
  rw [Real.log_mul (by positivity) hZ.ne', Real.log_mul (Real.exp_ne_zero _) (Real.exp_ne_zero _),
    Real.log_exp, Real.log_exp] at hlog
  have l1 := log_lb F.u hu
  have l2 := log_lb F.ue hue
  have a1 := mul_le_mul_of_nonneg_left l1
    (show (0 : ℝ) ≤ (D : ℝ) + 2 * (dm / Z) from
      add_nonneg (Nat.cast_nonneg D) (mul_nonneg zero_le_two hPWnn))
  have a2 := mul_le_mul_of_nonneg_left l2 (show (0 : ℝ) ≤ 1 + dm / Z from add_nonneg zero_le_one hPWnn)
  have hfin : F.u * (T / Z) + ((D : ℝ) + 2 * (dm / Z)) * (F.u - F.u ^ 2)
      + (1 + dm / Z) * (F.ue - F.ue ^ 2) ≤ c := by
    have e : c = F.u * (T / Z) + ((D : ℝ) + 2 * (dm / Z)) * lu + (1 + dm / Z) * lue := by
      rw [hc]; ring
    rw [e]
    linarith [a1, a2]
  linarith [hlog, hfin]

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
