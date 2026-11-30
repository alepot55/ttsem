import FPStatements

namespace Discovery.FP.FA4Loop

open Discovery

-- helper lemmas here
theorem exp_mul_one_sub_le (x : ℝ) : Real.exp x * (1 - x) ≤ 1 := by
  have h := Real.add_one_le_exp (-x)
  have h2 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  nlinarith [Real.exp_pos x]

theorem elem_bound (F : Discovery.Rounding) (tau r x q1 q2 : ℝ) (ht : 0 ≤ tau)
    (hut : F.u * tau ≤ 1 / 16) (hs : small F) (hx : x - r ≤ tau)
    (h1 : F.add (x - r) q1) (h2 : F.exp q1 q2) : q2 ≤ 109 / 100 * Real.exp tau := by
  obtain ⟨δ, hδ, rfl⟩ := h1
  obtain ⟨_, hhi, _⟩ := F.exp_bounds h2
  obtain ⟨_, hue, _, _, hηe⟩ := hs
  have hd := abs_le.mp hδ
  have hu := F.hu
  have hu1 := F.hu1
  have hq : (x - r) * (1 + δ) ≤ tau + 1 / 16 := by
    by_cases hneg : x - r ≤ 0
    · have : (x - r) * (1 + δ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hneg (by linarith)
      linarith
    · have hpos : 0 ≤ x - r := by linarith
      have h1 : (x - r) * (1 + δ) ≤ (x - r) * (1 + F.u) :=
        mul_le_mul_of_nonneg_left (by linarith) hpos
      have h2 : (x - r) * (1 + F.u) ≤ tau * (1 + F.u) :=
        mul_le_mul_of_nonneg_right hx (by linarith)
      linarith
  have h16 : Real.exp (1 / 16) ≤ 16 / 15 := by
    have := exp_mul_one_sub_le (1 / 16)
    linarith
  have he : Real.exp ((x - r) * (1 + δ)) ≤ Real.exp tau * (16 / 15) := by
    calc Real.exp ((x - r) * (1 + δ)) ≤ Real.exp (tau + 1 / 16) := Real.exp_le_exp.mpr hq
      _ = Real.exp tau * Real.exp (1 / 16) := Real.exp_add _ _
      _ ≤ Real.exp tau * (16 / 15) := mul_le_mul_of_nonneg_left h16 (Real.exp_pos _).le
  have het : 1 ≤ Real.exp tau := Real.one_le_exp ht
  have hep := Real.exp_pos ((x - r) * (1 + δ))
  have h3 : Real.exp ((x - r) * (1 + δ)) * (1 + F.ue) ≤ Real.exp tau * (16 / 15) * (65 / 64) :=
    mul_le_mul he (by linarith) (by linarith [F.hue]) (by positivity)
  have h100 : (1 : ℝ) / 2 ^ 100 ≤ 1 / 1000 := by norm_num
  linarith

theorem block_bound (F : Discovery.Rounding) (D : ℕ) (tau r : ℝ) (A : List ℝ) (w : ℝ)
    (ht : 0 ≤ tau) (hut : F.u * tau ≤ 1 / 16) (hs : small F) (hA : ∀ x ∈ A, x - r ≤ tau)
    (h : Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    0 ≤ w ∧ w ≤ (1 + F.u) ^ D * ((A.length : ℝ) * (109 / 100 * Real.exp tau)) := by
  have hb := Discovery.fsum_bounds F D _ (fun _ => (0 : ℝ))
    (fun x => if x - r ≤ tau then 109 / 100 * Real.exp tau
      else Real.exp ((x - r) * (1 + F.u)) * (1 + F.ue) + F.ηe)
    (fun _ => le_refl _)
    (by
      rintro x y ⟨q1, q2, h1, h2, rfl⟩
      refine ⟨(F.exp_bounds h2).2.2, ?_⟩
      by_cases hx : x - r ≤ tau
      · simp only [hx, ite_true]
        exact elem_bound F tau r x q1 y ht hut hs hx h1 h2
      · simp only [hx, ite_false]
        obtain ⟨δ, hδ, rfl⟩ := h1
        have hd := abs_le.mp hδ
        have hpos : 0 ≤ x - r := by linarith
        have h1 : (x - r) * (1 + δ) ≤ (x - r) * (1 + F.u) :=
          mul_le_mul_of_nonneg_left (by linarith) hpos
        have h3 := (F.exp_bounds h2).2.1
        have h4 : Real.exp ((x - r) * (1 + δ)) * (1 + F.ue)
            ≤ Real.exp ((x - r) * (1 + F.u)) * (1 + F.ue) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr h1) (by linarith [F.hue])
        linarith) A w h
  have hz : (A.map (fun _ => (0 : ℝ))).sum = 0 := by simp
  have hsum : (A.map (fun x => if x - r ≤ tau then 109 / 100 * Real.exp tau
      else Real.exp ((x - r) * (1 + F.u)) * (1 + F.ue) + F.ηe)).sum
      = (A.length : ℝ) * (109 / 100 * Real.exp tau) := by
    have : A.map (fun x => if x - r ≤ tau then 109 / 100 * Real.exp tau
        else Real.exp ((x - r) * (1 + F.u)) * (1 + F.ue) + F.ηe)
        = A.map (fun _ => 109 / 100 * Real.exp tau) := by
      apply List.map_congr_left
      intro x hx
      simp [hA x hx]
    rw [this]
    simp
  rw [hz, hsum] at hb
  exact ⟨by linarith [hb.1], hb.2⟩

theorem inv_bound (F : Discovery.Rounding) (D : ℕ) (tau : ℝ)
    (ht : 0 ≤ tau) (hut : F.u * tau ≤ 1 / 16) (hs : small F) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st → (∀ b ∈ Bs, b ≠ []) →
      st.d ≤ ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length *
        ((1 + F.u) ^ D * ((Bs.flatten.length : ℝ) * (109 / 100 * Real.exp tau))
          + (Bs.flatten.length : ℝ) * F.η) := by
  intro Bs st h
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have ha1 : 1 ≤ 1 + F.u := by linarith
  have hc1 : 1 ≤ 1 + F.ue + F.ηe := by linarith
  have haD : 1 ≤ (1 + F.u) ^ D := one_le_pow₀ ha1
  have hG1 : 1 ≤ (1 + F.ue + F.ηe) * (1 + F.u) ^ 2 := by nlinarith
  have hGa : 1 + F.u ≤ (1 + F.ue + F.ηe) * (1 + F.u) ^ 2 := by nlinarith
  have hT : 0 ≤ 109 / 100 * Real.exp tau := by positivity
  induction h with
  | @first A st hf =>
    intro _
    obtain ⟨hm, hsum⟩ := hf
    have hb := block_bound F D tau st.m A st.d ht hut hs
      (fun x hx => by rw [hm]; linarith [le_lmax hx]) hsum
    simp only [List.length_singleton, pow_one, List.flatten_singleton]
    have hn : (0 : ℝ) ≤ A.length := Nat.cast_nonneg _
    have hW : 0 ≤ (1 + F.u) ^ D * ((A.length : ℝ) * (109 / 100 * Real.exp tau)) := by positivity
    have hE : 0 ≤ (A.length : ℝ) * F.η := by positivity
    nlinarith [hb.2]
  | @step Bs A s st hfold hstep ih =>
    intro hne
    have ih := ih (fun b hb => hne b (List.mem_append_left _ hb))
    have hAne : A ≠ [] := hne A (by simp)
    have hlen : (1 : ℝ) ≤ A.length := by
      have : 0 < A.length := List.length_pos_iff.mpr hAne
      exact_mod_cast this
    obtain ⟨r, d1, w, hcase, hsum, hadd, hm⟩ := hstep
    have hn : (0 : ℝ) ≤ Bs.flatten.length := Nat.cast_nonneg _
    have hGk : 1 ≤ ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length := one_le_pow₀ hG1
    generalize hBdef : ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length *
        ((1 + F.u) ^ D * ((Bs.flatten.length : ℝ) * (109 / 100 * Real.exp tau))
          + (Bs.flatten.length : ℝ) * F.η) = B at ih
    have hB0 : 0 ≤ B := by rw [← hBdef]; positivity
    have hca1 : 1 ≤ (1 + F.ue + F.ηe) * (1 + F.u) := by nlinarith
    -- bound on d1 and elements
    have hd1 : d1 ≤ B * ((1 + F.ue + F.ηe) * (1 + F.u)) + F.η ∧ ∀ x ∈ A, x - r ≤ tau := by
      rcases hcase with ⟨hgt, hr, q1, q2, hq1, hq2, hmul⟩ | ⟨hle, hr, hd⟩
      · refine ⟨?_, fun x hx => by rw [hr]; linarith [le_lmax hx]⟩
        obtain ⟨δ, hδ, rfl⟩ := hq1
        obtain ⟨_, hhi, hq0⟩ := F.exp_bounds hq2
        have hd := abs_le.mp hδ
        have hneg : (s.m - lmax A) * (1 + δ) ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith [F.hu1])
        have hexp : Real.exp ((s.m - lmax A) * (1 + δ)) ≤ 1 := Real.exp_le_one_iff.mpr hneg
        have hq2c : q2 ≤ 1 + F.ue + F.ηe := by
          have hep := Real.exp_pos ((s.m - lmax A) * (1 + δ))
          nlinarith
        obtain ⟨δ', e, hδ', he, hv, _⟩ := hmul
        have hd' := abs_le.mp hδ'
        have he' := abs_le.mp he
        have hx : s.d * q2 ≤ B * (1 + F.ue + F.ηe) := by
          by_cases hsd : 0 ≤ s.d
          · exact mul_le_mul ih hq2c hq0 hB0
          · have : s.d * q2 ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) hq0
            have : 0 ≤ B * (1 + F.ue + F.ηe) := by positivity
            linarith
        have hBc : 0 ≤ B * (1 + F.ue + F.ηe) := by positivity
        have hprod : s.d * q2 * (1 + δ') ≤ B * (1 + F.ue + F.ηe) * (1 + F.u) := by
          by_cases hxx : 0 ≤ s.d * q2
          · exact mul_le_mul hx (by linarith) (by linarith [F.hu1]) hBc
          · have : s.d * q2 * (1 + δ') ≤ 0 :=
              mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith [F.hu1])
            have : 0 ≤ B * (1 + F.ue + F.ηe) * (1 + F.u) := by positivity
            linarith
        rw [hv]
        linarith
      · refine ⟨?_, fun x hx => by rw [hr]; linarith [le_lmax hx]⟩
        rw [hd]
        have : B * 1 ≤ B * ((1 + F.ue + F.ηe) * (1 + F.u)) :=
          mul_le_mul_of_nonneg_left hca1 hB0
        linarith
    obtain ⟨hd1, hel⟩ := hd1
    obtain ⟨hw0, hwW⟩ := block_bound F D tau r A w ht hut hs hel hsum
    generalize hWdef : (1 + F.u) ^ D * ((A.length : ℝ) * (109 / 100 * Real.exp tau)) = W at hwW
    have hW0 : 0 ≤ W := le_trans hw0 hwW
    obtain ⟨δ, hδ, hv⟩ := hadd
    have hd := abs_le.mp hδ
    have hS0 : 0 ≤ B * ((1 + F.ue + F.ηe) * (1 + F.u)) + F.η + W := by positivity
    have hst : st.d ≤ (B * ((1 + F.ue + F.ηe) * (1 + F.u)) + F.η + W) * (1 + F.u) := by
      rw [hv]
      by_cases hp : 0 ≤ d1 + w
      · exact mul_le_mul (by linarith) (by linarith) (by linarith [F.hu1]) hS0
      · have : (d1 + w) * (1 + δ) ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith [F.hu1])
        have : 0 ≤ (B * ((1 + F.ue + F.ηe) * (1 + F.u)) + F.η + W) * (1 + F.u) := by positivity
        linarith
    have hGk1 : 1 + F.u ≤ ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) := by
      rw [pow_succ]
      calc 1 + F.u ≤ 1 * ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) := by linarith
        _ ≤ _ := mul_le_mul_of_nonneg_right hGk (by linarith)
    have e1 : F.η * (1 + F.u) ≤
        ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) * ((A.length : ℝ) * F.η) := by
      have h1 : F.η * (1 + F.u) ≤ F.η * ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) :=
        mul_le_mul_of_nonneg_left hGk1 hη
      have h2 : ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) * (1 * F.η) ≤
          ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) * ((A.length : ℝ) * F.η) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hlen hη) (by positivity)
      linarith
    have e2 : W * (1 + F.u) ≤ ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) * W := by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_right hGk1 hW0
    have e3 : ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ ((Bs ++ [A]).length) *
        ((1 + F.u) ^ D * (((Bs ++ [A]).flatten.length : ℝ) * (109 / 100 * Real.exp tau))
          + ((Bs ++ [A]).flatten.length : ℝ) * F.η)
        = ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) * B
          + ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) * W
          + ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ (Bs.length + 1) * ((A.length : ℝ) * F.η) := by
      rw [← hBdef, ← hWdef]
      simp only [List.length_append, List.length_singleton, List.flatten_append,
        List.flatten_singleton, Nat.cast_add]
      ring
    rw [e3]
    nlinarith [e1, e2, hst]

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      st.d ≤ 2 * (X.length : ℝ) * Real.exp tau := by
  intro F D tau Bs X ht hut hBs hne hX hs hund hLD st hfold
  have hinv := inv_bound F D tau ht hut hs Bs st hfold hne
  rw [hX] at hinv
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have hul := F.hul
  have het : 1 ≤ Real.exp tau := Real.one_le_exp ht
  have hn1 : (1 : ℝ) ≤ X.length := by
    have : 0 < X.length := by
      rw [← hX]
      cases Bs with
      | nil => exact absurd rfl hBs
      | cons b bs =>
        have : 0 < b.length := List.length_pos_iff.mpr (hne b (by simp))
        simp only [List.flatten_cons, List.length_append]
        omega
    exact_mod_cast this
  have hηeu : F.ηe ≤ F.u := by
    have h1 : 1 * 1 ≤ (X.length : ℝ) * Real.exp tau := mul_le_mul hn1 het (by norm_num) (by linarith)
    have h2 : 1 * (F.η + F.ηe) ≤ (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) :=
      mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    linarith
  have hG : (1 + F.ue + F.ηe) * (1 + F.u) ^ 2 ≤ Real.exp (F.ue + 3 * F.u) := by
    have h1 : 1 + F.ue + F.ηe ≤ Real.exp (F.ue + F.u) := by
      linarith [Real.add_one_le_exp (F.ue + F.u)]
    have h2 : 1 + F.u ≤ Real.exp F.u := by linarith [Real.add_one_le_exp F.u]
    have h3 : (1 + F.u) ^ 2 ≤ Real.exp F.u ^ 2 := pow_le_pow_left₀ (by linarith) h2 2
    have h4 : Real.exp (F.ue + 3 * F.u) = Real.exp (F.ue + F.u) * Real.exp F.u ^ 2 := by
      rw [← Real.exp_nat_mul, ← Real.exp_add]; congr 1; push_cast; ring
    rw [h4]
    exact mul_le_mul h1 h3 (by positivity) (by positivity)
  have hGL : ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length
      ≤ Real.exp ((Bs.length : ℝ) * (F.ue + 3 * F.u)) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by positivity) hG _
  have haD : (1 + F.u) ^ D ≤ Real.exp ((D : ℝ) * F.u) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp F.u]) _
  have haD1 : 1 ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith)
  have hL : (0 : ℝ) ≤ Bs.length := Nat.cast_nonneg _
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have hexp : (Bs.length : ℝ) * (F.ue + 3 * F.u) + (D : ℝ) * F.u ≤ 3 / 16 := by
    nlinarith [mul_nonneg hL hue, mul_nonneg hL hul, mul_nonneg hD hu, mul_nonneg hD hue,
      mul_nonneg hD hul, mul_nonneg hL hu]
  have hprod : ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length * (1 + F.u) ^ D ≤ 16 / 13 := by
    have h1 : ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length * (1 + F.u) ^ D
        ≤ Real.exp ((Bs.length : ℝ) * (F.ue + 3 * F.u)) * Real.exp ((D : ℝ) * F.u) :=
      mul_le_mul hGL haD (by positivity) (by positivity)
    rw [← Real.exp_add] at h1
    have h2 : Real.exp ((Bs.length : ℝ) * (F.ue + 3 * F.u) + (D : ℝ) * F.u) ≤ Real.exp (3 / 16) :=
      Real.exp_le_exp.mpr hexp
    have h3 := exp_mul_one_sub_le (3 / 16)
    linarith
  obtain ⟨_, _, _, hη100, _⟩ := hs
  have h100 : (1 : ℝ) / 2 ^ 100 ≤ 1 / 1000 := by norm_num
  have hGL0 : 0 ≤ ((1 + F.ue + F.ηe) * (1 + F.u) ^ 2) ^ Bs.length := by positivity
  have hn0 : (0 : ℝ) ≤ X.length := by linarith
  have hXe : (X.length : ℝ) * F.η ≤ (X.length : ℝ) * (1 / 1000 * Real.exp tau) :=
    mul_le_mul_of_nonneg_left (by linarith) hn0
  have hstep1 : (1 + F.u) ^ D * ((X.length : ℝ) * (109 / 100 * Real.exp tau)) + (X.length : ℝ) * F.η
      ≤ (1 + F.u) ^ D * ((X.length : ℝ) * (1091 / 1000 * Real.exp tau)) := by
    have : (X.length : ℝ) * (1 / 1000 * Real.exp tau)
        ≤ (1 + F.u) ^ D * ((X.length : ℝ) * (1 / 1000 * Real.exp tau)) :=
      le_mul_of_one_le_left (by positivity) haD1
    linarith
  have hstep2 := mul_le_mul_of_nonneg_left hstep1 hGL0
  have hne0 : 0 ≤ (X.length : ℝ) * (1091 / 1000 * Real.exp tau) := by positivity
  have hstep3 := mul_le_mul_of_nonneg_right hprod hne0
  have : (16 : ℝ) / 13 * ((X.length : ℝ) * (1091 / 1000 * Real.exp tau))
      ≤ 2 * (X.length : ℝ) * Real.exp tau := by
    have : 0 ≤ (X.length : ℝ) * Real.exp tau := by positivity
    linarith
  linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FA4Loop
