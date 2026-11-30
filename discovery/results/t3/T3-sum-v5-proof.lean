import FPStatements

namespace Discovery.FP.FoldSumV5

open Discovery

-- helper lemmas here
theorem h_scale {x Y δ u : ℝ} (hxy : x ≤ Y) (hY : 0 ≤ Y) (hδ : |δ| ≤ u) (hu1 : u < 1) :
    x * (1 + δ) ≤ Y * (1 + u) := by
  have h := abs_le.mp hδ
  have h1 : 0 ≤ 1 + δ := by linarith
  calc x * (1 + δ) ≤ Y * (1 + δ) := mul_le_mul_of_nonneg_right hxy h1
    _ ≤ Y * (1 + u) := mul_le_mul_of_nonneg_left (by linarith) hY

theorem term_bound (F : Discovery.Rounding) {tau x r q1 q2 : ℝ} (htau : 0 ≤ tau)
    (hx : x - r ≤ tau) (h1 : F.add (x - r) q1) (h2 : F.exp q1 q2) :
    0 ≤ q2 ∧ q2 ≤ Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe := by
  obtain ⟨δ, hδ, rfl⟩ := h1
  have hq1 : (x - r) * (1 + δ) ≤ tau * (1 + F.u) := h_scale hx htau hδ F.hu1
  obtain ⟨_, hup, h0⟩ := F.exp_bounds h2
  refine ⟨h0, hup.trans ?_⟩
  have := Real.exp_le_exp.mpr hq1
  have hue := F.hue
  nlinarith [mul_le_mul_of_nonneg_right this (by linarith : (0:ℝ) ≤ 1 + F.ue)]

theorem block_bound (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (A : List ℝ) (r w : ℝ)
    (htau : 0 ≤ tau) (hA : ∀ x ∈ A, x - r ≤ tau)
    (h : Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    w ≤ (1 + F.u) ^ D *
      ((A.length : ℝ) * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe)) := by
  have hb := fsum_bounds F D _ (fun _ => (0:ℝ))
    (fun x => Real.exp (max (x - r) 0 * (1 + F.u)) * (1 + F.ue) + F.ηe)
    (fun _ => le_refl _)
    (by
      rintro x y ⟨q1, q2, h1, h2, rfl⟩
      exact term_bound F (le_max_right _ _) (le_max_left _ _) h1 h2) A w h
  refine hb.2.trans ?_
  have hu := F.hu
  have hue := F.hue
  have hP : (0:ℝ) ≤ (1 + F.u) ^ D := by positivity
  refine mul_le_mul_of_nonneg_left ?_ hP
  have hs := List.sum_le_length_nsmul
    (A.map (fun x => Real.exp (max (x - r) 0 * (1 + F.u)) * (1 + F.ue) + F.ηe))
    (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe)
    (by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      have hm : max (x - r) 0 ≤ tau := max_le (hA x hx) htau
      have h1 : max (x - r) 0 * (1 + F.u) ≤ tau * (1 + F.u) :=
        mul_le_mul_of_nonneg_right hm (by linarith)
      have := Real.exp_le_exp.mpr h1
      nlinarith [mul_le_mul_of_nonneg_right this (by linarith : (0:ℝ) ≤ 1 + F.ue)])
  rw [List.length_map, nsmul_eq_mul] at hs
  exact hs

theorem step_arith (u c B S aL x : ℝ) (hu : 0 ≤ u) (hc : 1 ≤ c) (_hB : 0 ≤ B) (hS : 0 ≤ S)
    (haL : 1 ≤ aL) (hx : x ≤ (B * c * (1 + u) + S) * (1 + u)) :
    x ≤ ((1 + u) ^ 2 * c) * B + ((1 + u) ^ 2 * c) * aL * S := by
  have h1 : 1 ≤ c * aL := one_le_mul_of_one_le_of_one_le hc haL
  have h2 : (1 + u) ≤ (1 + u) ^ 2 * c * aL := by
    have : (1 + u) * 1 ≤ (1 + u) * ((1 + u) * (c * aL)) := by
      apply mul_le_mul_of_nonneg_left _ (by linarith)
      nlinarith
    nlinarith
  have h3 : S * (1 + u) ≤ S * ((1 + u) ^ 2 * c * aL) := mul_le_mul_of_nonneg_left h2 hS
  nlinarith

theorem inv (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (htau : 0 ≤ tau) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st → (∀ b ∈ Bs, b ≠ []) →
      st.d ≤ ((1 + F.u) ^ 2 * (1 + F.ue + F.ηe)) ^ Bs.length *
        ((Bs.flatten.length : ℝ) *
            ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe))
          + (Bs.length : ℝ) * F.η) := by
  intro Bs st hf
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hc : 1 ≤ 1 + F.ue + F.ηe := by linarith
  have ha : 1 ≤ (1 + F.u) ^ 2 * (1 + F.ue + F.ηe) := by
    have : (1:ℝ) ≤ (1 + F.u) ^ 2 := by nlinarith
    exact one_le_mul_of_one_le_of_one_le this hc
  have hT : 0 ≤ (1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe) := by
    have := Real.exp_pos (tau * (1 + F.u))
    positivity
  induction hf with
  | @first A st h =>
    intro _
    obtain ⟨hm, hs⟩ := h
    have hw := block_bound F D tau A st.m st.d htau
      (by intro x hx; have := le_lmax hx; rw [hm]; linarith) hs
    simp only [List.length_singleton, pow_one, List.flatten_singleton, Nat.cast_one, one_mul]
    have h0 : 0 ≤ (A.length : ℝ) *
        ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe)) + F.η := by
      positivity
    have h1 : st.d ≤ (A.length : ℝ) *
        ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe)) + F.η := by
      nlinarith
    nlinarith [mul_le_mul_of_nonneg_right ha h0]
  | @step Bs A s st _ hstep ih =>
    intro hne
    have ih := ih (fun b hb => hne b (List.mem_append_left _ hb))
    obtain ⟨r, d1, w, hcase, hsum, hadd, hm⟩ := hstep
    have hB0 : 0 ≤ ((1 + F.u) ^ 2 * (1 + F.ue + F.ηe)) ^ Bs.length *
        ((Bs.flatten.length : ℝ) *
            ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe))
          + (Bs.length : ℝ) * F.η) := by positivity
    have haL : 1 ≤ ((1 + F.u) ^ 2 * (1 + F.ue + F.ηe)) ^ Bs.length := one_le_pow₀ ha
    generalize hBdef : ((1 + F.u) ^ 2 * (1 + F.ue + F.ηe)) ^ Bs.length *
        ((Bs.flatten.length : ℝ) *
            ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe))
          + (Bs.length : ℝ) * F.η) = B at ih hB0
    have hBc : 0 ≤ B * (1 + F.ue + F.ηe) := by positivity
    have hd1 : d1 ≤ B * (1 + F.ue + F.ηe) * (1 + F.u) + F.η := by
      rcases hcase with ⟨hlt, _, q1, q2, h1, h2, h3⟩ | ⟨_, _, rfl⟩
      · have hq := term_bound F (le_refl (0:ℝ)) (by linarith) h1 h2
        simp only [zero_mul, Real.exp_zero, one_mul] at hq
        obtain ⟨δ, e, hδ, he, rfl, _⟩ := h3
        have hx : s.d * q2 ≤ B * (1 + F.ue + F.ηe) := by
          calc s.d * q2 ≤ B * q2 := mul_le_mul_of_nonneg_right ih hq.1
            _ ≤ B * (1 + F.ue + F.ηe) := mul_le_mul_of_nonneg_left hq.2 hB0
        have := h_scale hx hBc hδ F.hu1
        have := (abs_le.mp he).2
        linarith
      · have : B ≤ B * (1 + F.ue + F.ηe) * (1 + F.u) := by
          have : B * 1 ≤ B * ((1 + F.ue + F.ηe) * (1 + F.u)) :=
            mul_le_mul_of_nonneg_left (by nlinarith) hB0
          linarith
        linarith
    have hr : ∀ x ∈ A, x - r ≤ tau := by
      intro x hx
      have := le_lmax hx
      rcases hcase with ⟨_, rfl, _⟩ | ⟨h, rfl, _⟩ <;> linarith
    have hw := block_bound F D tau A r w htau hr hsum
    obtain ⟨δ, hδ, hst⟩ := hadd
    have hS0 : 0 ≤ (A.length : ℝ) *
        ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe)) + F.η := by
      positivity
    have hsum' : d1 + w ≤ B * (1 + F.ue + F.ηe) * (1 + F.u) +
        ((A.length : ℝ) *
          ((1 + F.u) ^ D * (Real.exp (tau * (1 + F.u)) * (1 + F.ue) + F.ηe)) + F.η) := by
      linarith
    have hfin := h_scale hsum' (by positivity) hδ F.hu1
    rw [← hst] at hfin
    have := step_arith F.u (1 + F.ue + F.ηe) B _ _ st.d hu hc hB0 hS0 haL hfin
    refine this.trans (le_of_eq ?_)
    rw [← hBdef]
    simp only [List.length_append, List.flatten_append, List.length_singleton,
      List.flatten_singleton, pow_succ]
    push_cast
    ring

theorem len_le_flatten : ∀ (Bs : List (List ℝ)), (∀ b ∈ Bs, b ≠ []) →
    Bs.length ≤ Bs.flatten.length := by
  intro Bs
  induction Bs with
  | nil => intro _; simp
  | cons b Bs ih =>
    intro h
    have h1 := ih (fun c hc => h c (List.mem_cons_of_mem _ hc))
    have h2 : 0 < b.length := List.length_pos_of_ne_nil (h b List.mem_cons_self)
    simp only [List.length_cons, List.flatten_cons, List.length_append]
    omega

theorem final_arith (u ue ul η ηe tau : ℝ) (L n D : ℕ)
    (hu : 0 ≤ u) (hu16 : u ≤ 1 / 16) (hue : 0 ≤ ue) (hul : 0 ≤ ul) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (htau : 0 ≤ tau) (hut : u * tau ≤ 1 / 16) (hL : 1 ≤ L) (hLn : L ≤ n)
    (habs : (n : ℝ) * Real.exp tau * (η + ηe) ≤ u)
    (hrel : ((L : ℝ) + D) * (u + ue + ul) ≤ 1 / 4) :
    ((1 + u) ^ 2 * (1 + ue + ηe)) ^ L *
        ((n : ℝ) * ((1 + u) ^ D * (Real.exp (tau * (1 + u)) * (1 + ue) + ηe)) + (L : ℝ) * η)
      ≤ 2 * (n : ℝ) * Real.exp tau := by
  have hE : 1 ≤ Real.exp tau := Real.one_le_exp htau
  have hL' : (1:ℝ) ≤ L := by exact_mod_cast hL
  have hLn' : (L:ℝ) ≤ n := by exact_mod_cast hLn
  have hD' : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hn : (1:ℝ) ≤ n := le_trans hL' hLn'
  have h3 : Real.exp (tau * (1 + u)) ≤ Real.exp tau * Real.exp (1 / 16) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have : tau * (1 + u) = tau + u * tau := by ring
    linarith
  have hG : 1 ≤ Real.exp (1 / 16) := Real.one_le_exp (by norm_num)
  have hfinal : Real.exp ((L:ℝ) * (2 * u + ue + ηe) + (D:ℝ) * u + 1 / 16 + (ue + u)) ≤ 2 := by
    have hk : Real.exp (11 / 16) ≤ 2 := by
      have k1 : Real.exp (11 / 1024) ≤ 1024 / 1013 := by
        have h := Real.add_one_le_exp (-(11 / 1024 : ℝ))
        rw [Real.exp_neg] at h
        have hp := Real.exp_pos (11 / 1024 : ℝ)
        rw [le_div_iff₀ (by norm_num)]
        have := mul_le_mul_of_nonneg_left h hp.le
        rw [mul_inv_cancel₀ hp.ne'] at this
        linarith
      have k2 : Real.exp (11 / 16) = Real.exp (11 / 1024) ^ 64 := by
        rw [← Real.exp_nat_mul]; norm_num
      rw [k2]
      calc _ ≤ (1024 / 1013 : ℝ) ^ 64 := pow_le_pow_left₀ (Real.exp_pos _).le k1 64
        _ ≤ 2 := by norm_num
    have hLηe : (L:ℝ) * ηe ≤ u := by
      have h1 : (L:ℝ) * ηe ≤ n * ηe := mul_le_mul_of_nonneg_right hLn' hηe
      have h2 : (n:ℝ) * ηe ≤ n * Real.exp tau * ηe :=
        mul_le_mul_of_nonneg_right (by nlinarith) hηe
      have h4 : (0:ℝ) ≤ n * Real.exp tau * η := by positivity
      linarith
    have e1 : (0:ℝ) ≤ (L - 1) * ue := mul_nonneg (by linarith) hue
    have e2 : (0:ℝ) ≤ D * u := mul_nonneg hD' hu
    have e3 : (0:ℝ) ≤ D * ue := mul_nonneg hD' hue
    have e4 : (0:ℝ) ≤ (L + D) * ul := mul_nonneg (by linarith) hul
    have hexp : (L:ℝ) * (2 * u + ue + ηe) + (D:ℝ) * u + 1 / 16 + (ue + u) ≤ 11 / 16 := by
      nlinarith
    exact (Real.exp_le_exp.mpr hexp).trans hk
  rw [Real.exp_add, Real.exp_add, Real.exp_add] at hfinal
  have hE20 : 0 ≤ Real.exp (tau * (1 + u)) := (Real.exp_pos _).le
  generalize Real.exp (tau * (1 + u)) = E2 at h3 hE20 ⊢
  generalize Real.exp (1 / 16) = G at h3 hG hfinal
  generalize Real.exp tau = E at hE habs h3 ⊢
  have hnE : (n:ℝ) ≤ n * E := by nlinarith
  have hnEη : (n:ℝ) * (η + ηe) ≤ u := by
    have : (n:ℝ) * (η + ηe) ≤ n * E * (η + ηe) :=
      mul_le_mul_of_nonneg_right hnE (by linarith)
    linarith
  have hLηe : (L:ℝ) * ηe ≤ u := by
    have h1 : (L:ℝ) * ηe ≤ n * ηe := mul_le_mul_of_nonneg_right hLn' hηe
    have h2 : (0:ℝ) ≤ n * η := by positivity
    linarith
  have hu' : 1 + u ≤ Real.exp u := by linarith [Real.add_one_le_exp u]
  have hc' : 1 + ue + ηe ≤ Real.exp (ue + ηe) := by linarith [Real.add_one_le_exp (ue + ηe)]
  have ha : (1 + u) ^ 2 * (1 + ue + ηe) ≤ Real.exp (2 * u + ue + ηe) := by
    have : Real.exp (2 * u + ue + ηe) = Real.exp u * Real.exp u * Real.exp (ue + ηe) := by
      rw [← Real.exp_add, ← Real.exp_add]; ring_nf
    rw [this, pow_two]
    gcongr
  have h1 : ((1 + u) ^ 2 * (1 + ue + ηe)) ^ L ≤ Real.exp ((L:ℝ) * (2 * u + ue + ηe)) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by positivity) ha L
  have hP1 : (1:ℝ) ≤ (1 + u) ^ D := one_le_pow₀ (by linarith)
  have h2 : (1 + u) ^ D ≤ Real.exp ((D:ℝ) * u) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by positivity) hu' D
  have hE0 : 0 ≤ E := by linarith
  have hG0 : 0 ≤ G := by linarith
  have hM : (1:ℝ) ≤ n * E * G := by
    have : (1:ℝ) ≤ n * E := by linarith
    exact one_le_mul_of_one_le_of_one_le this hG
  have hx : 1 + ue + u ≤ Real.exp (ue + u) := by linarith [Real.add_one_le_exp (ue + u)]
  have hb : (n:ℝ) * E * G * (1 + ue) + n * (η + ηe) ≤ n * E * G * Real.exp (ue + u) := by
    have t1 : u * 1 ≤ u * ((n:ℝ) * E * G) := mul_le_mul_of_nonneg_left hM hu
    have t2 := mul_le_mul_of_nonneg_left hx (by linarith : (0:ℝ) ≤ n * E * G)
    nlinarith
  have hA : (n : ℝ) * ((1 + u) ^ D * (E2 * (1 + ue) + ηe)) + (L : ℝ) * η ≤
      (1 + u) ^ D * ((n:ℝ) * E * G * (1 + ue) + n * (η + ηe)) := by
    have hP0 : (0:ℝ) ≤ (1 + u) ^ D := by linarith
    have s1 : E2 * (1 + ue) ≤ E * G * (1 + ue) := mul_le_mul_of_nonneg_right h3 (by linarith)
    have s2 : (n:ℝ) * ((1 + u) ^ D * (E2 * (1 + ue))) ≤ n * ((1 + u) ^ D * (E * G * (1 + ue))) := by
      gcongr
    have s3 : (L:ℝ) * η ≤ n * η := mul_le_mul_of_nonneg_right hLn' hη
    have s4 : 1 * ((n:ℝ) * η) ≤ (1 + u) ^ D * (n * η) :=
      mul_le_mul_of_nonneg_right hP1 (by positivity)
    generalize (1 + u) ^ D = P at *
    nlinarith
  have hinner0 : (0:ℝ) ≤ (n:ℝ) * E * G * (1 + ue) + n * (η + ηe) := by positivity
  have hQ0 : (0:ℝ) ≤ (n : ℝ) * ((1 + u) ^ D * (E2 * (1 + ue) + ηe)) + (L : ℝ) * η := by
    positivity
  calc ((1 + u) ^ 2 * (1 + ue + ηe)) ^ L *
        ((n : ℝ) * ((1 + u) ^ D * (E2 * (1 + ue) + ηe)) + (L : ℝ) * η)
      ≤ Real.exp ((L:ℝ) * (2 * u + ue + ηe)) *
        (Real.exp ((D:ℝ) * u) * ((n:ℝ) * E * G * Real.exp (ue + u))) := by
        apply mul_le_mul h1 _ hQ0 (Real.exp_pos _).le
        refine hA.trans ?_
        exact mul_le_mul h2 hb hinner0 (Real.exp_pos _).le
    _ = (Real.exp ((L:ℝ) * (2 * u + ue + ηe)) * Real.exp ((D:ℝ) * u) * G * Real.exp (ue + u)) *
          ((n:ℝ) * E) := by ring
    _ ≤ 2 * ((n:ℝ) * E) := mul_le_mul_of_nonneg_right hfinal (by positivity)
    _ = 2 * (n : ℝ) * E := by ring

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 4 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      st.d ≤ 2 * (X.length : ℝ) * Real.exp tau := by
  intro F D tau Bs X htau hut hne hall hX hsmall habs hrel st hf
  subst hX
  have h := inv F D tau htau Bs st hf hall
  refine h.trans ?_
  have hL : 1 ≤ Bs.length := List.length_pos_of_ne_nil hne
  exact final_arith F.u F.ue F.ul F.η F.ηe tau Bs.length Bs.flatten.length D F.hu hsmall.1
    F.hue F.hul F.hη F.hηe htau hut hL (len_le_flatten Bs hall) habs hrel

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FoldSumV5
