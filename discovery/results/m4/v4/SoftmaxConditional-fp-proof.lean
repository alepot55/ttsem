import FPStatements

namespace Discovery.FP.SoftmaxConditionalFp

open Discovery

theorem e_low {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/10) : Real.exp (-(11/10*x)) ≤ 1 - x := by
  have h := Real.quadratic_le_exp_of_nonneg (x := 11/10*x) (by positivity)
  have h2 : 1 ≤ (1 - x) * Real.exp (11/10*x) := by nlinarith [mul_nonneg h0 h0, mul_nonneg (mul_nonneg h0 h0) h0]
  have h3 : Real.exp (-(11/10*x)) * Real.exp (11/10*x) = 1 := by rw [← Real.exp_add]; simp
  have h4 := Real.exp_pos (-(11/10*x))
  nlinarith

theorem pow_low {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/10) (k : ℕ) :
    Real.exp (-(11/10*x*k)) ≤ (1 - x)^k := by
  have := pow_le_pow_left₀ (Real.exp_pos _).le (e_low h0 h1) k
  rw [← Real.exp_nat_mul] at this
  convert this using 2; ring

theorem pow_up {x : ℝ} (h0 : 0 ≤ x) (k : ℕ) : (1 + x)^k ≤ Real.exp (x*k) := by
  have := pow_le_pow_left₀ (by linarith) (Real.add_one_le_exp x) k
  rw [← Real.exp_nat_mul] at this
  convert this using 2 <;> ring

theorem exp_le_two {x : ℝ} (h : x ≤ 1/2) : Real.exp x ≤ 2 := by
  have h1 := Real.add_one_le_exp (-x)
  have h3 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  have h4 := Real.exp_pos x
  nlinarith

theorem exp_dev {g v u δ : ℝ} (hδ : |δ| ≤ u) (hv : v = g * (1 + δ)) :
    Real.exp g * Real.exp (-(u * |g|)) ≤ Real.exp v ∧ Real.exp v ≤ Real.exp g * Real.exp (u * |g|) := by
  have h1 : |v - g| ≤ u * |g| := by
    have : v - g = g * δ := by rw [hv]; ring
    rw [this, abs_mul]; nlinarith [abs_nonneg g]
  have h2 := abs_le.mp h1
  constructor
  · rw [← Real.exp_add]; apply Real.exp_le_exp.mpr; linarith
  · rw [← Real.exp_add]; apply Real.exp_le_exp.mpr; linarith

theorem sum_aff (l : List ℝ) (f : ℝ → ℝ) (K c : ℝ) :
    (l.map fun x => K * f x + c).sum = K * (l.map f).sum + l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih => simp [List.sum_cons, ih]; ring

theorem sum_le_const (l : List ℝ) (f : ℝ → ℝ) (c : ℝ) (h : ∀ x ∈ l, f x ≤ c) :
    (l.map f).sum ≤ l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    push_cast; nlinarith

theorem le_sum_of_mem {l : List ℝ} {f : ℝ → ℝ} (hf : ∀ x ∈ l, 0 ≤ f x) {a : ℝ} (ha : a ∈ l) :
    f a ≤ (l.map f).sum := by
  induction l with
  | nil => simp at ha
  | cons b l ih =>
    simp only [List.map_cons, List.sum_cons]
    have hb := hf b (by simp)
    have hl : 0 ≤ (l.map f).sum := by
      apply List.sum_nonneg
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      exact hf x (by simp [hx])
    rcases List.mem_cons.mp ha with rfl | h
    · linarith
    · have := ih (fun x hx => hf x (by simp [hx])) h
      linarith

theorem term_bounds (F : Rounding) {x m q1 q2 : ℝ} (h1 : F.add (x - m) q1) (h2 : F.exp q1 q2) :
    Real.exp ((x - m) - F.u * |x - m|) * (1 - F.ue) - F.ηe ≤ q2 ∧
    q2 ≤ Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe ∧ 0 ≤ q2 ∧
    (x = m → 1 - F.ue - F.ηe ≤ q2) := by
  obtain ⟨δ, hδ, hq⟩ := h1
  obtain ⟨b1, b2, b3⟩ := F.exp_bounds h2
  obtain ⟨d1, d2⟩ := exp_dev hδ hq
  have hue := F.hue
  have h1ue : 0 ≤ 1 - F.ue := by linarith [F.hue1]
  refine ⟨?_, ?_, b3, ?_⟩
  · have : Real.exp ((x-m) - F.u*|x-m|) ≤ Real.exp q1 := by
      rw [sub_eq_add_neg, Real.exp_add]; exact d1
    have := mul_le_mul_of_nonneg_right this h1ue
    linarith
  · have : Real.exp q1 ≤ Real.exp ((x-m) + F.u*|x-m|) := by rw [Real.exp_add]; exact d2
    have := mul_le_mul_of_nonneg_right this (by linarith : (0:ℝ) ≤ 1 + F.ue)
    linarith
  · intro hx
    have : q1 = 0 := by rw [hq, hx]; ring
    rw [this, Real.exp_zero] at b1; linarith

set_option maxHeartbeats 4000000 in
theorem leaf_inv (F : Rounding) (D : ℕ) (τ lo hi : ℝ) (A : List ℝ) (hA : A ≠ [])
    (hr : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) (hs : small F) (hh : F.η + F.ηe ≤ F.u)
    (hD : (D:ℝ) * F.u ≤ 1/16) (st : State_a) (h : fblock_a F D τ A st) :
    st.m ∈ A ∧
    st.d ≤ Real.exp (11/10*(F.u*D + F.ue) + F.u*(st.m - lo)) * (A.map fun x => Real.exp (x - st.m)).sum
      + 2*A.length*(F.η+F.ηe) ∧
    Real.exp (-(11/10*(F.u*D + F.ue) + F.u*(st.m - lo))) * (A.map fun x => Real.exp (x - st.m)).sum
      - 2*A.length*(F.η+F.ηe) ≤ st.d ∧
    Real.exp (-(11/10*(F.u*D+F.ue+F.u))) ≤ st.d ∧
    st.d ≤ A.length * Real.exp (F.u*D+F.ue+F.u) := by
  obtain ⟨vm, vd, r1, r2, h1, hvm, hfs, hvd, hst⟩ := h
  have hm : st.m = lmax A := by rw [hst]; show vm = lmax A; rw [hvm, h1]
  have hd : st.d = r2 := by rw [hst]; show vd = r2; exact hvd
  have hvm' : vm = lmax A := by rw [hvm, h1]
  rw [hvm'] at hfs
  have hmem : lmax A ∈ A := lmax_mem hA
  rw [hm, hd]
  refine ⟨hmem, ?_⟩
  obtain ⟨hs1, hs2, hs3, hs4, hs5⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hηu : F.ηe ≤ F.u := by linarith
  have hle : ∀ x ∈ A, x ≤ lmax A := fun x hx => le_lmax hx
  generalize lmax A = m at *
  have hlom : lo ≤ m := (hr m hmem).1
  have hU : 0 ≤ F.u * (m - lo) := mul_nonneg hu (by linarith)
  have hD0 : 0 ≤ (D:ℝ) * F.u := by positivity
  have hS : 0 ≤ (A.map fun x => Real.exp (x - m)).sum :=
    List.sum_nonneg (by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      exact (Real.exp_pos _).le)
  have h1ue : 0 ≤ 1 - F.ue := by linarith [F.hue1]
  have hn : (0:ℝ) ≤ A.length := by positivity
  -- term bounds
  have hlo0 : ∀ x : ℝ, 0 ≤ max 0 (Real.exp ((x - m) - F.u * |x - m|) * (1 - F.ue) - F.ηe) :=
    fun x => le_max_left _ _
  have hterm : ∀ (x y : ℝ), (∃ q1 q2, F.add (x - m) q1 ∧ F.exp q1 q2 ∧ y = q2) →
      max 0 (Real.exp ((x - m) - F.u * |x - m|) * (1 - F.ue) - F.ηe) ≤ y ∧
      y ≤ Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe := by
    rintro x y ⟨q1, q2, ha, he, rfl⟩
    obtain ⟨t1, t2, t3, t4⟩ := term_bounds F ha he
    exact ⟨max_le t3 t1, t2⟩
  have hlo4 : ∀ x : ℝ, 0 ≤ (if x = m then 1 - F.ue - F.ηe else 0) := by
    intro x
    split_ifs
    · have : F.ηe ≤ 1/2^100 := hs5
      have : F.ue ≤ 1/64 := hs2
      norm_num at *; linarith
    · exact le_refl _
  have hterm4 : ∀ (x y : ℝ), (∃ q1 q2, F.add (x - m) q1 ∧ F.exp q1 q2 ∧ y = q2) →
      (if x = m then 1 - F.ue - F.ηe else 0) ≤ y ∧
      y ≤ Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe := by
    rintro x y ⟨q1, q2, ha, he, rfl⟩
    obtain ⟨t1, t2, t3, t4⟩ := term_bounds F ha he
    refine ⟨?_, t2⟩
    split_ifs with hx
    · exact t4 hx
    · exact t3
  obtain ⟨hb1l, hb1u⟩ := fsum_bounds F D _ _ _ hlo0 hterm A r2 hfs
  obtain ⟨hb2l, -⟩ := fsum_bounds F D _ _ _ hlo4 hterm4 A r2 hfs
  have hpu : (1 + F.u)^D ≤ Real.exp (F.u * D) := pow_up hu D
  have hpu2 : (1 + F.u)^D ≤ 2 := le_trans hpu (exp_le_two (by linarith))
  have hpl : Real.exp (-(11/10*F.u*D)) ≤ (1 - F.u)^D := pow_low hu (by linarith) D
  have hpl0 : 0 ≤ (1 - F.u)^D := pow_nonneg (by linarith) D
  have hpu0 : 0 ≤ (1 + F.u)^D := pow_nonneg (by linarith) D
  have hpl1 : (1 - F.u)^D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  -- pointwise bounds on A
  have hhi : ∀ x ∈ A, Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe ≤
      ((1 + F.ue) * Real.exp (F.u * (m - lo))) * Real.exp (x - m) + F.ηe := by
    intro x hx
    obtain ⟨hlx, -⟩ := hr x hx
    have hxm := hle x hx
    have e2 : Real.exp ((x - m) + F.u * |x - m|) = Real.exp (x - m) * Real.exp (F.u * (m - x)) := by
      rw [← Real.exp_add]; congr 1; rw [abs_of_nonpos (by linarith)]; ring
    rw [e2]
    have : Real.exp (F.u * (m - x)) ≤ Real.exp (F.u * (m - lo)) :=
      Real.exp_le_exp.mpr (by nlinarith)
    have h2 : 0 ≤ Real.exp (x - m) * (1 + F.ue) := by positivity
    nlinarith
  have hlow : ∀ x ∈ A, ((1 - F.ue) * Real.exp (-(F.u * (m - lo)))) * Real.exp (x - m) + (-F.ηe) ≤
      max 0 (Real.exp ((x - m) - F.u * |x - m|) * (1 - F.ue) - F.ηe) := by
    intro x hx
    obtain ⟨hlx, -⟩ := hr x hx
    have hxm := hle x hx
    refine le_trans ?_ (le_max_right _ _)
    have e1 : Real.exp ((x - m) - F.u * |x - m|) = Real.exp (x - m) * Real.exp (-(F.u * (m - x))) := by
      rw [← Real.exp_add]; congr 1; rw [abs_of_nonpos (by linarith)]; ring
    rw [e1]
    have : Real.exp (-(F.u * (m - lo))) ≤ Real.exp (-(F.u * (m - x))) :=
      Real.exp_le_exp.mpr (by nlinarith)
    have h2 : 0 ≤ Real.exp (x - m) * (1 - F.ue) := by positivity
    nlinarith
  have hcon : ∀ x ∈ A, Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe ≤ 1 + F.ue + F.ηe := by
    intro x hx
    have hxm := hle x hx
    have : Real.exp ((x - m) + F.u * |x - m|) ≤ 1 := by
      rw [Real.exp_le_one_iff, abs_of_nonpos (by linarith)]
      nlinarith [F.hu1]
    have := mul_le_mul_of_nonneg_right this (by linarith : (0:ℝ) ≤ 1 + F.ue)
    linarith
  have hsumhi := List.sum_le_sum (l := A)
    (f := fun x => Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe)
    (g := fun x => ((1 + F.ue) * Real.exp (F.u * (m - lo))) * Real.exp (x - m) + F.ηe) hhi
  rw [sum_aff A (fun x => Real.exp (x - m))] at hsumhi
  have hsumlo := List.sum_le_sum (l := A)
    (f := fun x => ((1 - F.ue) * Real.exp (-(F.u * (m - lo)))) * Real.exp (x - m) + (-F.ηe))
    (g := fun x => max 0 (Real.exp ((x - m) - F.u * |x - m|) * (1 - F.ue) - F.ηe)) hlow
  rw [sum_aff A (fun x => Real.exp (x - m))] at hsumlo
  have hsumc := sum_le_const A (fun x => Real.exp ((x - m) + F.u * |x - m|) * (1 + F.ue) + F.ηe)
    (1 + F.ue + F.ηe) hcon
  have hsum4 := le_sum_of_mem (l := A) (f := fun x => if x = m then 1 - F.ue - F.ηe else 0)
    (fun x _ => hlo4 x) hmem
  simp only [if_true] at hsum4
  set S := (A.map fun x => Real.exp (x - m)).sum with hSdef
  set n : ℝ := (A.length : ℝ) with hndef
  have hηn : 0 ≤ n * F.ηe := mul_nonneg hn hηe
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- upper
    have hK : (1 + F.u)^D * ((1 + F.ue) * Real.exp (F.u * (m - lo))) ≤
        Real.exp (11/10*(F.u*D + F.ue) + F.u*(m - lo)) := by
      calc (1 + F.u)^D * ((1 + F.ue) * Real.exp (F.u * (m - lo)))
          ≤ Real.exp (F.u * D) * (Real.exp F.ue * Real.exp (F.u * (m - lo))) := by
            apply mul_le_mul hpu _ (by positivity) (Real.exp_pos _).le
            exact mul_le_mul_of_nonneg_right (by linarith [Real.add_one_le_exp F.ue]) (Real.exp_pos _).le
        _ = Real.exp (F.u * D + F.ue + F.u * (m - lo)) := by
            rw [← Real.exp_add, ← Real.exp_add]; ring_nf
        _ ≤ _ := Real.exp_le_exp.mpr (by nlinarith)
    have h1 : r2 ≤ (1 + F.u)^D * (((1 + F.ue) * Real.exp (F.u * (m - lo))) * S + n * F.ηe) :=
      le_trans hb1u (mul_le_mul_of_nonneg_left hsumhi hpu0)
    have h2 := mul_le_mul_of_nonneg_right hK hS
    have h3 : (1 + F.u)^D * (n * F.ηe) ≤ 2 * (n * F.ηe) := mul_le_mul_of_nonneg_right hpu2 hηn
    have h4 : (1 + F.u)^D * (((1 + F.ue) * Real.exp (F.u * (m - lo))) * S + n * F.ηe) =
        ((1 + F.u)^D * ((1 + F.ue) * Real.exp (F.u * (m - lo)))) * S + (1 + F.u)^D * (n * F.ηe) := by ring
    have hnη : 0 ≤ n * F.η := mul_nonneg hn hη
    nlinarith
  · -- lower
    have hK : Real.exp (-(11/10*(F.u*D + F.ue) + F.u*(m - lo))) ≤
        (1 - F.u)^D * ((1 - F.ue) * Real.exp (-(F.u * (m - lo)))) := by
      calc Real.exp (-(11/10*(F.u*D + F.ue) + F.u*(m - lo)))
          = Real.exp (-(11/10*F.u*D)) * (Real.exp (-(11/10*F.ue)) * Real.exp (-(F.u * (m - lo)))) := by
            rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        _ ≤ (1 - F.u)^D * ((1 - F.ue) * Real.exp (-(F.u * (m - lo)))) := by
            apply mul_le_mul hpl _ (by positivity) hpl0
            exact mul_le_mul_of_nonneg_right (e_low hue (by linarith)) (Real.exp_pos _).le
    have h1 : (1 - F.u)^D * (((1 - F.ue) * Real.exp (-(F.u * (m - lo)))) * S + n * (-F.ηe)) ≤ r2 :=
      le_trans (mul_le_mul_of_nonneg_left hsumlo hpl0) hb1l
    have h2 := mul_le_mul_of_nonneg_right hK hS
    have h3 : (1 - F.u)^D * (n * F.ηe) ≤ 1 * (n * F.ηe) := mul_le_mul_of_nonneg_right hpl1 hηn
    have h4 : (1 - F.u)^D * (((1 - F.ue) * Real.exp (-(F.u * (m - lo)))) * S + n * (-F.ηe)) =
        ((1 - F.u)^D * ((1 - F.ue) * Real.exp (-(F.u * (m - lo))))) * S - (1 - F.u)^D * (n * F.ηe) := by ring
    have hnη : 0 ≤ n * F.η := mul_nonneg hn hη
    nlinarith
  · -- positivity
    have h1 : (1 - F.u)^D * (1 - F.ue - F.ηe) ≤ r2 := by
      refine le_trans (mul_le_mul_of_nonneg_left hsum4 hpl0) hb2l
    have h2 : Real.exp (-(11/10*(F.ue + F.u))) ≤ 1 - F.ue - F.ηe := by
      have := e_low (x := F.ue + F.u) (by linarith) (by linarith)
      linarith
    have h3 : Real.exp (-(11/10*(F.u*D + F.ue + F.u))) =
        Real.exp (-(11/10*F.u*D)) * Real.exp (-(11/10*(F.ue + F.u))) := by
      rw [← Real.exp_add]; congr 1; ring
    have h4 : Real.exp (-(11/10*F.u*D)) * Real.exp (-(11/10*(F.ue + F.u))) ≤
        (1 - F.u)^D * (1 - F.ue - F.ηe) :=
      mul_le_mul hpl h2 (Real.exp_pos _).le hpl0
    linarith
  · -- Q
    have h1 : r2 ≤ (1 + F.u)^D * (n * (1 + F.ue + F.ηe)) :=
      le_trans hb1u (mul_le_mul_of_nonneg_left hsumc hpu0)
    have h2 : 1 + F.ue + F.ηe ≤ Real.exp (F.ue + F.u) := by
      linarith [Real.add_one_le_exp (F.ue + F.u)]
    have h3 : (1 + F.u)^D * (1 + F.ue + F.ηe) ≤ Real.exp (F.u * D) * Real.exp (F.ue + F.u) :=
      mul_le_mul hpu h2 (by linarith) (Real.exp_pos _).le
    have h4 : Real.exp (F.u * D) * Real.exp (F.ue + F.u) = Real.exp (F.u * D + F.ue + F.u) := by
      rw [← Real.exp_add]; ring_nf
    have h5 : (1 + F.u)^D * (n * (1 + F.ue + F.ηe)) = n * ((1 + F.u)^D * (1 + F.ue + F.ηe)) := by ring
    rw [h5] at h1
    have := mul_le_mul_of_nonneg_left h3 hn
    rw [h4] at this
    linarith
theorem merge_core (F : Rounding) (τ : ℝ) (hτ : 0 ≤ τ) (hu : F.u ≤ 1/256) (a c st : State_a)
    (hm : fmerge_a F τ a c st) :
    ∃ r2 r3 r4 r5 r6 r7 r8 : ℝ,
      F.exp r2 r3 ∧ F.mul (a.d * r3) r4 ∧ F.exp r5 r6 ∧ F.mul (c.d * r6) r7 ∧
      F.add (r4 + r7) r8 ∧ st.d = r8 ∧ (st.m = a.m ∨ st.m = c.m) ∧
      a.m ≤ st.m ∧
      Real.exp r2 ≤ 1 ∧
      Real.exp r2 ≤ Real.exp (a.m - st.m) * Real.exp (F.u * (st.m - a.m)) ∧
      Real.exp (a.m - st.m) * Real.exp (-(F.u * (st.m - a.m))) ≤ Real.exp r2 ∧
      Real.exp r5 ≤ Real.exp (τ * (1 + 21/10 * F.u)) ∧
      Real.exp r5 ≤ Real.exp (c.m - st.m) * Real.exp (F.u * |c.m - st.m|) ∧
      Real.exp (c.m - st.m) * Real.exp (-(F.u * |c.m - st.m|)) ≤ Real.exp r5 ∧
      F.u * (c.m - st.m + |c.m - st.m|) ≤ 21/10 * F.u * τ ∧
      ((r2 = 0 ∧ st.m = a.m) ∨ (r5 = 0 ∧ st.m = c.m)) := by
  obtain ⟨vm, vd, r1, r2, r3, r4, r5, r6, r7, r8, h1, hvm, h2, h3, h4, h5, h6, h7, h8, hvd, hst⟩ := hm
  have hstm : st.m = vm := by rw [hst]
  have hstd : st.d = r8 := by rw [hst, hvd]
  have hu0 := F.hu
  obtain ⟨δ1, hδ1, hr1⟩ := h1
  obtain ⟨δ2, hδ2, hr2⟩ := h2
  obtain ⟨δ5, hδ5, hr5⟩ := h5
  have hd1 := abs_le.mp hδ1
  have hd2 := abs_le.mp hδ2
  have hd5 := abs_le.mp hδ5
  refine ⟨r2, r3, r4, r5, r6, r7, r8, h3, h4, h6, h7, h8, hstd, ?_⟩
  by_cases hc : r1 > τ
  · rw [if_pos hc] at hvm
    -- m = c.m, c.m - a.m > 0
    have hpos : 0 < c.m - a.m := by
      by_contra hneg
      push_neg at hneg
      have : (c.m - a.m) * (1 + δ1) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hneg (by linarith)
      linarith
    have hm' : st.m = c.m := by rw [hstm, hvm]
    have hr5' : r5 = 0 := by rw [hr5, hvm]; ring
    have hr2' : r2 = (a.m - st.m) * (1 + δ2) := by rw [hr2, hstm, hvm]
    have hdev := exp_dev hδ2 hr2'
    have hab : |a.m - st.m| = st.m - a.m := by
      rw [abs_of_nonpos (by linarith)]; ring
    rw [hab] at hdev
    have hr2le : r2 ≤ 0 := by
      rw [hr2']; exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    refine ⟨Or.inr hm', by linarith, Real.exp_le_one_iff.mpr hr2le, hdev.2, hdev.1, ?_, ?_, ?_, ?_, Or.inr ⟨hr5', hm'⟩⟩
    · rw [hr5', Real.exp_zero]; exact Real.one_le_exp (by positivity)
    · rw [hr5', hm']; simp
    · rw [hr5', hm']; simp
    · rw [hm']; simp; positivity
  · rw [if_neg hc] at hvm
    push_neg at hc
    have hm' : st.m = a.m := by rw [hstm, hvm]
    have hr2' : r2 = 0 := by rw [hr2, hvm]; ring
    have hr5' : r5 = (c.m - st.m) * (1 + δ5) := by rw [hr5, hstm, hvm]
    have hdev := exp_dev hδ5 hr5'
    -- bound on g = c.m - a.m
    have hg : c.m - st.m ≤ τ * (1 + 101/100 * F.u) := by
      rw [hm']
      by_cases hg0 : c.m - a.m ≤ 0
      · nlinarith [mul_nonneg hτ hu0]
      · push_neg at hg0
        have h1' : (c.m - a.m) * (1 - F.u) ≤ τ := by
          have : (c.m - a.m) * (1 - F.u) ≤ (c.m - a.m) * (1 + δ1) :=
            mul_le_mul_of_nonneg_left (by linarith) hg0.le
          have hr1' : r1 = (c.m - a.m) * (1 + δ1) := hr1
          linarith
        nlinarith [mul_nonneg hτ hu0, mul_nonneg hu0 hu0]
    have hr5le : r5 ≤ τ * (1 + 21/10 * F.u) := by
      by_cases hg0 : c.m - st.m ≤ 0
      · have : r5 ≤ 0 := by
          rw [hr5']; exact mul_nonpos_of_nonpos_of_nonneg hg0 (by linarith)
        nlinarith [mul_nonneg hτ hu0]
      · push_neg at hg0
        have : r5 ≤ (c.m - st.m) * (1 + F.u) := by
          rw [hr5']; exact mul_le_mul_of_nonneg_left (by linarith) hg0.le
        have h3' : (c.m - st.m) * (1 + F.u) ≤ τ * (1 + 101/100 * F.u) * (1 + F.u) :=
          mul_le_mul_of_nonneg_right hg (by linarith)
        nlinarith [mul_nonneg hτ hu0, mul_nonneg hu0 hu0, mul_nonneg (mul_nonneg hτ hu0) hu0]
    refine ⟨Or.inl hm', by linarith, ?_, ?_, ?_, Real.exp_le_exp.mpr hr5le, hdev.2, hdev.1, ?_, Or.inl ⟨hr2', hm'⟩⟩
    · rw [hr2']; simp
    · rw [hr2', hm']; simp
    · rw [hr2', hm']; simp
    · by_cases hg0 : c.m - st.m ≤ 0
      · rw [abs_of_nonpos hg0]; nlinarith [mul_nonneg hτ hu0]
      · push_neg at hg0
        rw [abs_of_pos hg0]
        nlinarith [mul_nonneg hτ hu0, mul_nonneg hu0 hu0, mul_nonneg (mul_nonneg hτ hu0) hu0]
theorem up_side (F : Rounding) {dc P b q ex Θ r3 r4 : ℝ} (hd0 : 0 ≤ dc) (hdP : dc ≤ P + b)
    (hdq : dc ≤ q) (hex : 0 ≤ ex) (hexΘ : ex ≤ Θ) (hr3 : 0 ≤ r3)
    (hr3u : r3 ≤ ex * (1 + F.ue) + F.ηe) (hP : 0 ≤ P) (hb : 0 ≤ b)
    (hmul : F.mul (dc * r3) r4) :
    r4 ≤ (1 + F.u) * (1 + F.ue) * ex * P +
      ((1 + F.u) * ((1 + F.ue) * Θ * b + q * F.ηe) + F.η) := by
  obtain ⟨δ, e, hδ, he, hv, hs⟩ := hmul
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hx0 : 0 ≤ dc * r3 := mul_nonneg hd0 hr3
  have h1 : dc * r3 ≤ dc * (ex * (1 + F.ue) + F.ηe) := mul_le_mul_of_nonneg_left hr3u hd0
  have h2 : dc * (ex * (1 + F.ue)) ≤ (P + b) * (ex * (1 + F.ue)) :=
    mul_le_mul_of_nonneg_right hdP (by positivity)
  have h3 : dc * F.ηe ≤ q * F.ηe := mul_le_mul_of_nonneg_right hdq hηe
  have h4 : (P + b) * (ex * (1 + F.ue)) = (1 + F.ue) * ex * P + (1 + F.ue) * ex * b := by ring
  have h5 : (1 + F.ue) * ex * b ≤ (1 + F.ue) * Θ * b := by
    apply mul_le_mul_of_nonneg_right _ hb
    exact mul_le_mul_of_nonneg_left hexΘ (by linarith)
  have hx : dc * r3 ≤ (1 + F.ue) * ex * P + ((1 + F.ue) * Θ * b + q * F.ηe) := by
    nlinarith
  have hδ' := abs_le.mp hδ
  have he' := abs_le.mp he
  have h6 : dc * r3 * (1 + δ) ≤ dc * r3 * (1 + F.u) :=
    mul_le_mul_of_nonneg_left (by linarith) hx0
  have hP' : 0 ≤ (1 + F.ue) * ex * P := by positivity
  have h7 : dc * r3 * (1 + F.u) ≤ (1 + F.u) * ((1 + F.ue) * ex * P + ((1 + F.ue) * Θ * b + q * F.ηe)) := by
    rw [mul_comm]; exact mul_le_mul_of_nonneg_left hx (by linarith)
  nlinarith

theorem low_side (F : Rounding) {dc M b q ex exm Θ r3 r4 : ℝ} (hd0 : 0 ≤ dc) (hdM : M - b ≤ dc)
    (hdq : dc ≤ q) (hexm : 0 ≤ exm) (hex : exm ≤ ex) (hexΘ : ex ≤ Θ) (hr3 : 0 ≤ r3)
    (hr3l : ex * (1 - F.ue) - F.ηe ≤ r3) (hM : 0 ≤ M) (hb : 0 ≤ b)
    (hmul : F.mul (dc * r3) r4) :
    (1 - F.u) * (1 - F.ue) * exm * M -
      ((1 - F.u) * (Θ * b + q * F.ηe) + F.η) ≤ r4 := by
  obtain ⟨δ, e, hδ, he, hv, hs⟩ := hmul
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hx0 : 0 ≤ dc * r3 := mul_nonneg hd0 hr3
  have hex0 : 0 ≤ ex := le_trans hexm hex
  have h1 : dc * (ex * (1 - F.ue) - F.ηe) ≤ dc * r3 := mul_le_mul_of_nonneg_left hr3l hd0
  have h2 : (M - b) * (ex * (1 - F.ue)) ≤ dc * (ex * (1 - F.ue)) :=
    mul_le_mul_of_nonneg_right hdM (by have := mul_nonneg hex0 (by linarith : (0:ℝ) ≤ 1 - F.ue); linarith)
  have h3 : dc * F.ηe ≤ q * F.ηe := mul_le_mul_of_nonneg_right hdq hηe
  have h5 : b * (ex * (1 - F.ue)) ≤ b * Θ := by
    apply mul_le_mul_of_nonneg_left _ hb
    nlinarith
  have h6 : exm * (1 - F.ue) * M ≤ ex * (1 - F.ue) * M := by
    apply mul_le_mul_of_nonneg_right _ hM
    exact mul_le_mul_of_nonneg_right hex (by linarith)
  have hx : (1 - F.ue) * exm * M - (Θ * b + q * F.ηe) ≤ dc * r3 := by
    nlinarith
  have hδ' := abs_le.mp hδ
  have he' := abs_le.mp he
  have h7 : dc * r3 * (1 - F.u) ≤ dc * r3 * (1 + δ) :=
    mul_le_mul_of_nonneg_left (by linarith) hx0
  have h8 : (1 - F.u) * ((1 - F.ue) * exm * M - (Θ * b + q * F.ηe)) ≤ (1 - F.u) * (dc * r3) :=
    mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  nlinarith
theorem add_up (F : Rounding) {x v T : ℝ} (h : F.add x v) (hx : x ≤ T) (hT : 0 ≤ T) :
    v ≤ (1 + F.u) * T := by
  obtain ⟨δ, hδ, hv⟩ := h
  have hδ' := abs_le.mp hδ
  have hu := F.hu
  have hu1 := F.hu1
  obtain ⟨hd1, hd2⟩ := hδ'
  rw [hv]
  by_cases hx0 : 0 ≤ x
  · have : x * (1 + δ) ≤ x * (1 + F.u) := mul_le_mul_of_nonneg_left (by linarith) hx0
    have : x * (1 + F.u) ≤ T * (1 + F.u) := mul_le_mul_of_nonneg_right hx (by linarith)
    nlinarith
  · push Not at hx0
    have : x * (1 + δ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hx0.le (by linarith)
    have : 0 ≤ (1 + F.u) * T := mul_nonneg (by linarith) hT
    linarith

theorem add_low (F : Rounding) {x v L : ℝ} (h : F.add x v) (hL : 0 ≤ L) (hx : L ≤ x) :
    (1 - F.u) * L ≤ v := by
  obtain ⟨δ, hδ, hv⟩ := h
  have hδ' := abs_le.mp hδ
  have hu := F.hu
  rw [hv]
  have hx0 : 0 ≤ x := le_trans hL hx
  have : x * (1 - F.u) ≤ x * (1 + δ) := mul_le_mul_of_nonneg_left (by linarith) hx0
  have : L * (1 - F.u) ≤ x * (1 - F.u) := mul_le_mul_of_nonneg_right hx (by linarith [F.hu1])
  nlinarith

theorem self_low (F : Rounding) {dc r3 r4 : ℝ} (hd0 : 0 ≤ dc) (h3 : F.exp 0 r3)
    (hmul : F.mul (dc * r3) r4) :
    (1 - F.u) * ((1 - F.ue - F.ηe) * dc) - F.η ≤ r4 := by
  obtain ⟨δ, e, hδ, he, hv, hs⟩ := hmul
  obtain ⟨b1, b2, b3⟩ := F.exp_bounds h3
  rw [Real.exp_zero] at b1
  have hu := F.hu
  have hu1 := F.hu1
  have hδ' := abs_le.mp hδ
  have he' := abs_le.mp he
  have hx : (1 - F.ue - F.ηe) * dc ≤ dc * r3 := by nlinarith
  have hx0 : 0 ≤ dc * r3 := mul_nonneg hd0 b3
  have h1 : dc * r3 * (1 - F.u) ≤ dc * r3 * (1 + δ) := mul_le_mul_of_nonneg_left (by linarith) hx0
  have h2 : (1 - F.u) * ((1 - F.ue - F.ηe) * dc) ≤ (1 - F.u) * (dc * r3) :=
    mul_le_mul_of_nonneg_left hx (by linarith)
  nlinarith

theorem nonneg_low (F : Rounding) {dc r r3 r4 : ℝ} (hd0 : 0 ≤ dc) (h3 : F.exp r r3)
    (hmul : F.mul (dc * r3) r4) : -F.η ≤ r4 := by
  obtain ⟨δ, e, hδ, he, hv, hs⟩ := hmul
  obtain ⟨b1, b2, b3⟩ := F.exp_bounds h3
  have hu := F.hu
  have hu1 := F.hu1
  have hδ' := abs_le.mp hδ
  have he' := abs_le.mp he
  have hx0 : 0 ≤ dc * r3 := mul_nonneg hd0 b3
  have h1 : 0 ≤ dc * r3 * (1 + δ) := mul_nonneg hx0 (by linarith [hδ'.1])
  nlinarith
theorem nodeC2 (F : Rounding) (τ lo : ℝ) (hτ : 0 ≤ τ) (hu : F.u ≤ 1/256) (a c st : State_a)
    (hm : fmerge_a F τ a c st) {AL AR An ω SA SB bL bR bn qL qR : ℝ}
    (hd0L : 0 ≤ a.d) (hd0R : 0 ≤ c.d)
    (hLU : a.d ≤ Real.exp (AL + F.u * (a.m - lo)) * SA + bL)
    (hRU : c.d ≤ Real.exp (AR + F.u * (c.m - lo)) * SB + bR)
    (hLq : a.d ≤ qL) (hRq : c.d ≤ qR) (hSA : 0 ≤ SA) (hSB : 0 ≤ SB) (hbL : 0 ≤ bL) (hbR : 0 ≤ bR)
    (hAL : AL + ω ≤ An) (hAR : AR + 21/10 * F.u * τ + ω ≤ An) (hω : 2 * F.u + F.ue ≤ ω)
    (hb : (1 + F.u)^2 * (1 + F.ue) * (bL + Real.exp (τ * (1 + 21/10 * F.u)) * bR)
        + (1 + F.u)^2 * (qL + qR) * F.ηe + 2 * (1 + F.u) * F.η ≤ bn) :
    st.d ≤ Real.exp (An + F.u * (st.m - lo)) *
      (Real.exp (a.m - st.m) * SA + Real.exp (c.m - st.m) * SB) + bn := by
  obtain ⟨r2, r3, r4, r5, r6, r7, r8, h3, h4, h6, h7, h8, hd, -, hamst, hx1, hx2, hx3, hy1, hy2, hy3,
    hpot, -⟩ := merge_core F τ hτ hu a c st hm
  have hu0 := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨e3a, e3b, e3c⟩ := F.exp_bounds h3
  obtain ⟨e6a, e6b, e6c⟩ := F.exp_bounds h6
  have hPL : 0 ≤ Real.exp (AL + F.u * (a.m - lo)) * SA := by positivity
  have hPR : 0 ≤ Real.exp (AR + F.u * (c.m - lo)) * SB := by positivity
  have uL := up_side F hd0L hLU hLq (Real.exp_pos r2).le hx1 e3c e3b hPL hbL h4
  have uR := up_side F hd0R hRU hRq (Real.exp_pos r5).le hy1 e6c e6b hPR hbR h7
  generalize st.m = m at *
  have hPL' : Real.exp r2 * (Real.exp (AL + F.u * (a.m - lo)) * SA) ≤
      Real.exp (An - ω + F.u * (m - lo)) * (Real.exp (a.m - m) * SA) := by
    calc Real.exp r2 * (Real.exp (AL + F.u * (a.m - lo)) * SA)
        ≤ (Real.exp (a.m - m) * Real.exp (F.u * (m - a.m))) *
            (Real.exp (AL + F.u * (a.m - lo)) * SA) := mul_le_mul_of_nonneg_right hx2 hPL
      _ = Real.exp (AL + F.u * (m - lo)) * (Real.exp (a.m - m) * SA) := by
          have : Real.exp (F.u * (m - a.m)) * Real.exp (AL + F.u * (a.m - lo)) =
              Real.exp (AL + F.u * (m - lo)) := by
            rw [← Real.exp_add]; congr 1; ring
          calc _ = (Real.exp (F.u * (m - a.m)) * Real.exp (AL + F.u * (a.m - lo))) *
                (Real.exp (a.m - m) * SA) := by ring
            _ = _ := by rw [this]
      _ ≤ _ := mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith)) (by positivity)
  have hPR' : Real.exp r5 * (Real.exp (AR + F.u * (c.m - lo)) * SB) ≤
      Real.exp (An - ω + F.u * (m - lo)) * (Real.exp (c.m - m) * SB) := by
    calc Real.exp r5 * (Real.exp (AR + F.u * (c.m - lo)) * SB)
        ≤ (Real.exp (c.m - m) * Real.exp (F.u * |c.m - m|)) *
            (Real.exp (AR + F.u * (c.m - lo)) * SB) := mul_le_mul_of_nonneg_right hy2 hPR
      _ = Real.exp (AR + F.u * (c.m - lo) + F.u * |c.m - m|) * (Real.exp (c.m - m) * SB) := by
          have : Real.exp (F.u * |c.m - m|) * Real.exp (AR + F.u * (c.m - lo)) =
              Real.exp (AR + F.u * (c.m - lo) + F.u * |c.m - m|) := by
            rw [← Real.exp_add]; congr 1; ring
          calc _ = (Real.exp (F.u * |c.m - m|) * Real.exp (AR + F.u * (c.m - lo))) *
                (Real.exp (c.m - m) * SB) := by ring
            _ = _ := by rw [this]
      _ ≤ _ := by
          apply mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr _) (by positivity)
          nlinarith
  set σe := Real.exp (τ * (1 + 21/10 * F.u)) with hσe
  set X := Real.exp (An - ω + F.u * (m - lo)) * (Real.exp (a.m - m) * SA + Real.exp (c.m - m) * SB)
    with hX
  have hX0 : 0 ≤ X := by positivity
  have hq0L : 0 ≤ qL := le_trans hd0L hLq
  have hq0R : 0 ≤ qR := le_trans hd0R hRq
  have hsum : r4 + r7 ≤ (1 + F.u) * (1 + F.ue) * X +
      (((1 + F.u) * ((1 + F.ue) * 1 * bL + qL * F.ηe) + F.η) +
       ((1 + F.u) * ((1 + F.ue) * σe * bR + qR * F.ηe) + F.η)) := by
    have k : (1 + F.u) * (1 + F.ue) * (Real.exp r2 * (Real.exp (AL + F.u * (a.m - lo)) * SA)
        + Real.exp r5 * (Real.exp (AR + F.u * (c.m - lo)) * SB)) ≤ (1 + F.u) * (1 + F.ue) * X := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      rw [hX]; linarith [hPL', hPR']
    linarith [uL, uR, k]
  have hT0 : 0 ≤ (1 + F.u) * (1 + F.ue) * X +
      (((1 + F.u) * ((1 + F.ue) * 1 * bL + qL * F.ηe) + F.η) +
       ((1 + F.u) * ((1 + F.ue) * σe * bR + qR * F.ηe) + F.η)) := by
    have : 0 ≤ σe := (Real.exp_pos _).le
    positivity
  have hd1 := add_up F h8 hsum hT0
  have hC : (1 + F.u)^2 * (1 + F.ue) ≤ Real.exp ω := by
    have h1 : 1 + F.u ≤ Real.exp F.u := by linarith [Real.add_one_le_exp F.u]
    have h2 : 1 + F.ue ≤ Real.exp F.ue := by linarith [Real.add_one_le_exp F.ue]
    calc (1 + F.u)^2 * (1 + F.ue) ≤ Real.exp F.u ^ 2 * Real.exp F.ue := by
          apply mul_le_mul (pow_le_pow_left₀ (by linarith) h1 2) h2 (by linarith) (by positivity)
      _ = Real.exp (2 * F.u + F.ue) := by
          rw [← Real.exp_nat_mul, ← Real.exp_add]; push_cast; ring_nf
      _ ≤ Real.exp ω := Real.exp_le_exp.mpr hω
  have hCX : (1 + F.u)^2 * (1 + F.ue) * X ≤ Real.exp (An + F.u * (m - lo)) *
      (Real.exp (a.m - m) * SA + Real.exp (c.m - m) * SB) := by
    calc (1 + F.u)^2 * (1 + F.ue) * X ≤ Real.exp ω * X := mul_le_mul_of_nonneg_right hC hX0
      _ = _ := by
          rw [hX]
          have : Real.exp ω * Real.exp (An - ω + F.u * (m - lo)) = Real.exp (An + F.u * (m - lo)) := by
            rw [← Real.exp_add]; congr 1; ring
          calc _ = (Real.exp ω * Real.exp (An - ω + F.u * (m - lo))) *
                (Real.exp (a.m - m) * SA + Real.exp (c.m - m) * SB) := by ring
            _ = _ := by rw [this]
  rw [hd]
  linarith [hd1, hCX, hb]

theorem nodeC5 (F : Rounding) (τ : ℝ) (hτ : 0 ≤ τ) (hu : F.u ≤ 1/256) (a c st : State_a)
    (hm : fmerge_a F τ a c st) {qL qR qn : ℝ}
    (hd0L : 0 ≤ a.d) (hd0R : 0 ≤ c.d) (hLq : a.d ≤ qL) (hRq : c.d ≤ qR)
    (hqn : (1 + F.u)^2 * (1 + F.ue + F.ηe) * (qL + Real.exp (τ * (1 + 21/10 * F.u)) * qR)
        + 2 * (1 + F.u) * F.η ≤ qn) : st.d ≤ qn := by
  obtain ⟨r2, r3, r4, r5, r6, r7, r8, h3, h4, h6, h7, h8, hd, -, hamst, hx1, hx2, hx3, hy1, hy2, hy3,
    hpot, -⟩ := merge_core F τ hτ hu a c st hm
  have hu0 := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨e3a, e3b, e3c⟩ := F.exp_bounds h3
  obtain ⟨e6a, e6b, e6c⟩ := F.exp_bounds h6
  have hq0L : 0 ≤ qL := le_trans hd0L hLq
  have hq0R : 0 ≤ qR := le_trans hd0R hRq
  have uL := up_side F hd0L (by simpa using hLq : a.d ≤ 0 + qL) hLq (Real.exp_pos r2).le hx1 e3c e3b
    le_rfl hq0L h4
  have uR := up_side F hd0R (by simpa using hRq : c.d ≤ 0 + qR) hRq (Real.exp_pos r5).le hy1 e6c e6b
    le_rfl hq0R h7
  have hσ1 : 1 ≤ Real.exp (τ * (1 + 21/10 * F.u)) := Real.one_le_exp (by positivity)
  set σe := Real.exp (τ * (1 + 21/10 * F.u)) with hσe
  have hsum : r4 + r7 ≤ (1 + F.u) * ((1 + F.ue + F.ηe) * qL + σe * (1 + F.ue + F.ηe) * qR) + 2 * F.η := by
    have h1 : (1 + F.ue) * σe * qR + qR * F.ηe ≤ σe * (1 + F.ue + F.ηe) * qR := by
      nlinarith [mul_nonneg hηe hq0R]
    have h2 : (1 + F.u) * ((1 + F.ue) * σe * qR + qR * F.ηe) ≤
        (1 + F.u) * (σe * (1 + F.ue + F.ηe) * qR) := mul_le_mul_of_nonneg_left h1 (by linarith)
    linarith [uL, uR, h2]
  have hT0 : 0 ≤ (1 + F.u) * ((1 + F.ue + F.ηe) * qL + σe * (1 + F.ue + F.ηe) * qR) + 2 * F.η := by
    have : 0 ≤ σe := (Real.exp_pos _).le
    positivity
  have hd1 := add_up F h8 hsum hT0
  rw [hd]
  linarith [hd1, hqn]

theorem nodeC3 (F : Rounding) (τ lo : ℝ) (hτ : 0 ≤ τ) (hu : F.u ≤ 1/256) (a c st : State_a)
    (hm : fmerge_a F τ a c st) {AL AR An ω SA SB bL bR bn qL qR : ℝ}
    (hd0L : 0 ≤ a.d) (hd0R : 0 ≤ c.d) (hdn : 0 ≤ st.d)
    (hLL : Real.exp (-(AL + F.u * (a.m - lo))) * SA - bL ≤ a.d)
    (hRL : Real.exp (-(AR + F.u * (c.m - lo))) * SB - bR ≤ c.d)
    (hLq : a.d ≤ qL) (hRq : c.d ≤ qR) (hSA : 0 ≤ SA) (hSB : 0 ≤ SB) (hbL : 0 ≤ bL) (hbR : 0 ≤ bR)
    (hAL : AL + ω ≤ An) (hAR : AR + 21/10 * F.u * τ + ω ≤ An)
    (hω : Real.exp (-ω) ≤ (1 - F.u)^2 * (1 - F.ue))
    (hb : (1 + F.u)^2 * (1 + F.ue) * (bL + Real.exp (τ * (1 + 21/10 * F.u)) * bR)
        + (1 + F.u)^2 * (qL + qR) * F.ηe + 2 * (1 + F.u) * F.η ≤ bn) :
    Real.exp (-(An + F.u * (st.m - lo))) *
      (Real.exp (a.m - st.m) * SA + Real.exp (c.m - st.m) * SB) - bn ≤ st.d := by
  obtain ⟨r2, r3, r4, r5, r6, r7, r8, h3, h4, h6, h7, h8, hd, -, hamst, hx1, hx2, hx3, hy1, hy2, hy3,
    hpot, -⟩ := merge_core F τ hτ hu a c st hm
  have hu0 := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨e3a, e3b, e3c⟩ := F.exp_bounds h3
  obtain ⟨e6a, e6b, e6c⟩ := F.exp_bounds h6
  have hML : 0 ≤ Real.exp (-(AL + F.u * (a.m - lo))) * SA := by positivity
  have hMR : 0 ≤ Real.exp (-(AR + F.u * (c.m - lo))) * SB := by positivity
  have hq0L : 0 ≤ qL := le_trans hd0L hLq
  have hq0R : 0 ≤ qR := le_trans hd0R hRq
  have lL := low_side F hd0L (by linarith : _ - bL ≤ a.d) hLq
    (by positivity : 0 ≤ Real.exp (a.m - st.m) * Real.exp (-(F.u * (st.m - a.m)))) hx3
    hx1 e3c e3a hML hbL h4
  have lR := low_side F hd0R (by linarith : _ - bR ≤ c.d) hRq
    (by positivity : 0 ≤ Real.exp (c.m - st.m) * Real.exp (-(F.u * |c.m - st.m|))) hy3
    hy1 e6c e6a hMR hbR h7
  rw [hd]
  generalize st.m = m at *
  have hL' : Real.exp (-(An - ω + F.u * (m - lo))) * (Real.exp (a.m - m) * SA) ≤
      (Real.exp (a.m - m) * Real.exp (-(F.u * (m - a.m)))) *
        (Real.exp (-(AL + F.u * (a.m - lo))) * SA) := by
    have : Real.exp (-(F.u * (m - a.m))) * Real.exp (-(AL + F.u * (a.m - lo))) =
        Real.exp (-(AL + F.u * (m - lo))) := by
      rw [← Real.exp_add]; congr 1; ring
    calc Real.exp (-(An - ω + F.u * (m - lo))) * (Real.exp (a.m - m) * SA)
        ≤ Real.exp (-(AL + F.u * (m - lo))) * (Real.exp (a.m - m) * SA) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith)) (by positivity)
      _ = _ := by
          calc _ = (Real.exp (-(F.u * (m - a.m))) * Real.exp (-(AL + F.u * (a.m - lo)))) *
                (Real.exp (a.m - m) * SA) := by rw [this]
            _ = _ := by ring
  have hR' : Real.exp (-(An - ω + F.u * (m - lo))) * (Real.exp (c.m - m) * SB) ≤
      (Real.exp (c.m - m) * Real.exp (-(F.u * |c.m - m|))) *
        (Real.exp (-(AR + F.u * (c.m - lo))) * SB) := by
    have : Real.exp (-(F.u * |c.m - m|)) * Real.exp (-(AR + F.u * (c.m - lo))) =
        Real.exp (-(AR + F.u * (c.m - lo) + F.u * |c.m - m|)) := by
      rw [← Real.exp_add]; congr 1; ring
    calc Real.exp (-(An - ω + F.u * (m - lo))) * (Real.exp (c.m - m) * SB)
        ≤ Real.exp (-(AR + F.u * (c.m - lo) + F.u * |c.m - m|)) * (Real.exp (c.m - m) * SB) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by nlinarith)) (by positivity)
      _ = _ := by
          calc _ = (Real.exp (-(F.u * |c.m - m|)) * Real.exp (-(AR + F.u * (c.m - lo)))) *
                (Real.exp (c.m - m) * SB) := by rw [this]
            _ = _ := by ring
  set σe := Real.exp (τ * (1 + 21/10 * F.u)) with hσe
  have hσ1 : 1 ≤ σe := Real.one_le_exp (by positivity)
  set Y := Real.exp (-(An - ω + F.u * (m - lo))) * (Real.exp (a.m - m) * SA + Real.exp (c.m - m) * SB)
    with hY
  have hY0 : 0 ≤ Y := by positivity
  set El := (1 - F.u) * (1 * bL + qL * F.ηe) + F.η with hEl
  set Er := (1 - F.u) * (σe * bR + qR * F.ηe) + F.η with hEr
  have hf0 : 0 ≤ (1 - F.u) * (1 - F.ue) := mul_nonneg (by linarith) (by linarith)
  have hsum : (1 - F.u) * (1 - F.ue) * (Y) - (El + Er) ≤ r4 + r7 := by
    have k1 : (1 - F.u) * (1 - F.ue) * Y ≤ (1 - F.u) * (1 - F.ue) *
        ((Real.exp (a.m - m) * Real.exp (-(F.u * (m - a.m)))) *
          (Real.exp (-(AL + F.u * (a.m - lo))) * SA) +
        (Real.exp (c.m - m) * Real.exp (-(F.u * |c.m - m|))) *
          (Real.exp (-(AR + F.u * (c.m - lo))) * SB)) := by
      apply mul_le_mul_of_nonneg_left _ hf0
      rw [hY]; linarith [hL', hR']
    linarith [lL, lR, k1]
  have hdd : (1 - F.u) * ((1 - F.u) * (1 - F.ue) * Y - (El + Er)) ≤ r8 := by
    by_cases hc : 0 ≤ (1 - F.u) * (1 - F.ue) * Y - (El + Er)
    · exact add_low F h8 hc hsum
    · push Not at hc
      have : (1 - F.u) * ((1 - F.u) * (1 - F.ue) * Y - (El + Er)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by linarith) hc.le
      have : 0 ≤ r8 := by rw [← hd]; exact hdn
      linarith
  have hω' : Real.exp (-ω) * Y ≤ (1 - F.u)^2 * (1 - F.ue) * Y := mul_le_mul_of_nonneg_right hω hY0
  have hexpY : Real.exp (-ω) * Y = Real.exp (-(An + F.u * (m - lo))) *
      (Real.exp (a.m - m) * SA + Real.exp (c.m - m) * SB) := by
    rw [hY]
    have : Real.exp (-ω) * Real.exp (-(An - ω + F.u * (m - lo))) = Real.exp (-(An + F.u * (m - lo))) := by
      rw [← Real.exp_add]; congr 1; ring
    calc _ = (Real.exp (-ω) * Real.exp (-(An - ω + F.u * (m - lo)))) *
          (Real.exp (a.m - m) * SA + Real.exp (c.m - m) * SB) := by ring
      _ = _ := by rw [this]
  -- extras
  have hqq : 0 ≤ qL + qR := by linarith
  have hbb : 0 ≤ bL + σe * bR := by positivity
  have c2 : (1 - F.u)^2 ≤ (1 + F.u)^2 := by nlinarith only [hu0]
  have c1 : (1 - F.u)^2 ≤ (1 + F.u)^2 * (1 + F.ue) :=
    le_trans c2 (le_mul_of_one_le_right (sq_nonneg _) (by linarith))
  have k1 := mul_le_mul_of_nonneg_right c1 hbb
  have k2 := mul_le_mul_of_nonneg_right c2 (mul_nonneg hqq hηe)
  have k3 : 2 * (1 - F.u) * F.η ≤ 2 * (1 + F.u) * F.η := by nlinarith only [mul_nonneg hu0 hη]
  have hE : (1 - F.u) * (El + Er) ≤ bn := by
    rw [hEl, hEr]
    linarith [k1, k2, k3, hb]
  linarith [hdd, hω', hexpY, hE]
theorem omega_le (F : Rounding) (hs : small F) (hh2 : 2 * (F.η + F.ηe) ≤ F.u) :
    Real.exp (-(3 * F.u + 3/2 * F.ue)) ≤ (1 - F.u)^2 * (1 - F.ue - F.ηe) := by
  obtain ⟨hs1, hs2, hs3, hs4, hs5⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  set ω := 3 * F.u + 3/2 * F.ue with hω
  have hω0 : 0 ≤ ω := by positivity
  have h1 : 1 + ω ≤ Real.exp ω := by linarith [Real.add_one_le_exp ω]
  have h2 : Real.exp (-ω) * Real.exp ω = 1 := by rw [← Real.exp_add]; simp
  have h3 := Real.exp_pos (-ω)
  have hf : 1 - 2 * F.u - F.ue - F.ηe ≤ (1 - F.u)^2 * (1 - F.ue - F.ηe) := by
    have : 0 ≤ 1 - F.ue - F.ηe := by
      have : F.ηe ≤ 1/2^100 := hs5
      norm_num at this; linarith
    nlinarith [mul_nonneg hu hu, mul_nonneg (mul_nonneg hu hu) this, mul_nonneg hu this]
  have hω1 : ω ≤ 3/10 := by rw [hω]; linarith
  have key : 1 ≤ (1 - 2 * F.u - F.ue - F.ηe) * (1 + ω) := by
    rw [hω]; nlinarith [mul_nonneg hu hue, mul_nonneg hu hu, mul_nonneg hue hue,
      mul_nonneg hu hη, mul_nonneg hue hη, mul_nonneg hu hηe, mul_nonneg hue hηe]
  have : 0 ≤ 1 + ω := by linarith
  have hf1 : Real.exp (-ω) * (1 + ω) ≤ 1 := by nlinarith
  by_contra hcon
  push Not at hcon
  have : 1 - 2 * F.u - F.ue - F.ηe < Real.exp (-ω) := lt_of_le_of_lt hf hcon
  have hpos : 0 < 1 + ω := by linarith
  nlinarith [mul_lt_mul_of_pos_right this hpos]

theorem P_core (F : Rounding) (hs : small F) (hh2 : 2 * (F.η + F.ηe) ≤ F.u)
    {dc rs ro r8 Bc Bn ω dcn dn : ℝ}
    (hadd : F.add (rs + ro) r8)
    (hrs : (1 - F.u) * ((1 - F.ue - F.ηe) * dc) - F.η ≤ rs) (hro : -F.η ≤ ro)
    (hp : Real.exp (-Bc) - 3 * F.η * dcn ≤ dc) (hB : 3/4 ≤ Real.exp (-Bc))
    (h3 : 3 * F.η * dcn ≤ 1/16) (hdcn : 0 ≤ dcn)
    (hBn : Bc + ω ≤ Bn) (hdn : dcn + 1 ≤ dn)
    (hω : Real.exp (-ω) ≤ (1 - F.u)^2 * (1 - F.ue - F.ηe)) :
    Real.exp (-Bn) - 3 * F.η * dn ≤ r8 := by
  obtain ⟨hs1, hs2, hs3, hs4, hs5⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hη' : F.η ≤ 1/2^100 := hs4
  have hηe' : F.ηe ≤ 1/2^100 := hs5
  norm_num at hη' hηe'
  have hdc : 11/16 ≤ dc := by linarith
  have hq0 : (1 - F.u) * (1 - F.ue - F.ηe) ≥ 1 - F.u - (F.ue + F.ηe) := by
    nlinarith only [mul_nonneg hu (add_nonneg hue hηe)]
  have hq : 19/20 ≤ (1 - F.u) * (1 - F.ue - F.ηe) := by linarith
  have hq' : 19/20 * dc ≤ (1 - F.u) * (1 - F.ue - F.ηe) * dc := mul_le_mul_of_nonneg_right hq (by linarith)
  have hL : 0 ≤ (1 - F.u) * ((1 - F.ue - F.ηe) * dc) - F.η - F.η := by linarith
  have hx : (1 - F.u) * ((1 - F.ue - F.ηe) * dc) - F.η - F.η ≤ rs + ro := by linarith
  have h1 := add_low F hadd hL hx
  have hf0 : 0 ≤ (1 - F.u)^2 * (1 - F.ue - F.ηe) := le_trans (Real.exp_pos _).le hω
  have hf1 : (1 - F.u)^2 * (1 - F.ue - F.ηe) ≤ 1 := by
    have : (1 - F.u)^2 ≤ 1 := by nlinarith [F.hu1]
    have h2 : 1 - F.ue - F.ηe ≤ 1 := by linarith
    have h3 : 0 ≤ 1 - F.ue - F.ηe := by linarith
    calc (1 - F.u)^2 * (1 - F.ue - F.ηe) ≤ 1 * 1 := mul_le_mul this h2 h3 (by norm_num)
      _ = 1 := by norm_num
  set f := (1 - F.u)^2 * (1 - F.ue - F.ηe) with hfdef
  have h4 : f * (Real.exp (-Bc) - 3 * F.η * dcn) ≤ f * dc := mul_le_mul_of_nonneg_left hp hf0
  have h5 : f * Real.exp (-Bc) ≥ Real.exp (-ω) * Real.exp (-Bc) :=
    mul_le_mul_of_nonneg_right hω (Real.exp_pos _).le
  have h6 : Real.exp (-ω) * Real.exp (-Bc) = Real.exp (-(ω + Bc)) := by
    rw [← Real.exp_add]; congr 1; ring
  have h7 : Real.exp (-Bn) ≤ Real.exp (-(ω + Bc)) := Real.exp_le_exp.mpr (by linarith)
  have h8 : f * (3 * F.η * dcn) ≤ 1 * (3 * F.η * dcn) :=
    mul_le_mul_of_nonneg_right hf1 (by positivity)
  have h9 : (1 - F.u) * ((1 - F.u) * ((1 - F.ue - F.ηe) * dc)) = f * dc := by rw [hfdef]; ring
  have h10 : (1 - F.u) * (((1 - F.u) * ((1 - F.ue - F.ηe) * dc) - F.η - F.η)) =
      f * dc - 2 * (1 - F.u) * F.η := by rw [hfdef]; ring
  have h11 : 2 * (1 - F.u) * F.η ≤ 2 * F.η := by nlinarith only [mul_nonneg hu hη]
  have h12 : 3 * F.η * dn ≥ 3 * F.η * (dcn + 1) := by
    have := mul_le_mul_of_nonneg_left hdn (by positivity : 0 ≤ 3 * F.η)
    linarith
  linarith [h1, h4, h5, h6, h7, h8, h10, h11, h12, hη]

theorem nodeC4 (F : Rounding) (τ : ℝ) (hτ : 0 ≤ τ) (hs : small F) (hh2 : 2 * (F.η + F.ηe) ≤ F.u)
    (a c st : State_a) (hm : fmerge_a F τ a c st) {BL BR Bn ω dl dr dn : ℝ}
    (hd0L : 0 ≤ a.d) (hd0R : 0 ≤ c.d)
    (hpL : Real.exp (-BL) - 3 * F.η * dl ≤ a.d) (hpR : Real.exp (-BR) - 3 * F.η * dr ≤ c.d)
    (hBL : 3/4 ≤ Real.exp (-BL)) (hBR : 3/4 ≤ Real.exp (-BR))
    (h3L : 3 * F.η * dl ≤ 1/16) (h3R : 3 * F.η * dr ≤ 1/16) (hdl : 0 ≤ dl) (hdr : 0 ≤ dr)
    (hBnL : BL + ω ≤ Bn) (hBnR : BR + ω ≤ Bn) (hdnL : dl + 1 ≤ dn) (hdnR : dr + 1 ≤ dn)
    (hω : Real.exp (-ω) ≤ (1 - F.u)^2 * (1 - F.ue - F.ηe)) :
    Real.exp (-Bn) - 3 * F.η * dn ≤ st.d := by
  obtain ⟨r2, r3, r4, r5, r6, r7, r8, h3, h4, h6, h7, h8, hd, -, -, -, -, -, -, -, -, -, hself⟩ :=
    merge_core F τ hτ hs.1 a c st hm
  rw [hd]
  rcases hself with ⟨hr2, _⟩ | ⟨hr5, _⟩
  · rw [hr2] at h3
    exact P_core F hs hh2 h8 (self_low F hd0L h3 h4) (nonneg_low F hd0R h6 h7) hpL hBL h3L hdl
      hBnL hdnL hω
  · rw [hr5] at h6
    have h8' : F.add (r7 + r4) r8 := by rw [add_comm]; exact h8
    exact P_core F hs hh2 h8' (self_low F hd0R h6 h7) (nonneg_low F hd0L h3 h4) hpR hBR h3R hdr
      hBnR hdnR hω
theorem exp_le_43 {x : ℝ} (h : x ≤ 1/4) : Real.exp x ≤ 4/3 := by
  have h1 := Real.add_one_le_exp (-x)
  have h3 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  have h4 := Real.exp_pos x
  nlinarith

theorem b_book {u ue η ηe σ nL nR dl dr dm rl rr rn G0 ΔG : ℝ}
    (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hue : 0 ≤ ue) (hue1 : ue ≤ 1/64) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (hσ : 0 ≤ σ) (hnL : 1 ≤ nL) (hnR : 1 ≤ nR) (hdl : 0 ≤ dl) (hdr : 0 ≤ dr)
    (hdlm : dl ≤ dm) (hdrm : dr ≤ dm) (hrl : rl ≤ rn) (hrr : rr + 1 ≤ rn) (hrr0 : 0 ≤ rr) (hrl0 : 0 ≤ rl)
    (hG0 : 0 ≤ G0) (hΔ : 0 ≤ ΔG) (hG : G0 + ΔG * dm ≤ 1/4)
    (hdep : (u + ue) * (dm + 1) ≤ 1/16) :
    (1 + u)^2 * (1 + ue) * (2 * (dl + 1) * nL * Real.exp (σ * rl) * (η + ηe)
        + Real.exp σ * (2 * (dr + 1) * nR * Real.exp (σ * rr) * (η + ηe)))
      + (1 + u)^2 * (nL * Real.exp (σ * rl + (G0 + ΔG * dl)) + nR * Real.exp (σ * rr + (G0 + ΔG * dr))) * ηe
      + 2 * (1 + u) * η ≤ 2 * (dm + 1 + 1) * (nL + nR) * Real.exp (σ * rn) * (η + ηe) := by
  have hdm : 0 ≤ dm := le_trans hdl hdlm
  have hnL0 : 0 ≤ nL := by linarith
  have hnR0 : 0 ≤ nR := by linarith
  set E := Real.exp (σ * rn) with hE
  have hrn0 : 0 ≤ rn := by linarith
  have hE1 : 1 ≤ E := Real.one_le_exp (mul_nonneg hσ hrn0)
  have hE0 : 0 < E := by positivity
  have hbL : 2 * (dl + 1) * nL * Real.exp (σ * rl) * (η + ηe) ≤ 2 * (dm + 1) * nL * E * (η + ηe) := by
    have : Real.exp (σ * rl) ≤ E := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hrl hσ)
    have h1 : 2 * (dl + 1) * nL * Real.exp (σ * rl) ≤ 2 * (dm + 1) * nL * E := by
      apply mul_le_mul _ this (by positivity) (by positivity)
      apply mul_le_mul_of_nonneg_right _ hnL0
      linarith
    exact mul_le_mul_of_nonneg_right h1 (by positivity)
  have hbR : Real.exp σ * (2 * (dr + 1) * nR * Real.exp (σ * rr) * (η + ηe)) ≤
      2 * (dm + 1) * nR * E * (η + ηe) := by
    have : Real.exp σ * Real.exp (σ * rr) ≤ E := by
      rw [← Real.exp_add]
      exact Real.exp_le_exp.mpr (by have := mul_le_mul_of_nonneg_left hrr hσ; linarith)
    have h1 : 2 * (dr + 1) * nR * (Real.exp σ * Real.exp (σ * rr)) ≤ 2 * (dm + 1) * nR * E := by
      apply mul_le_mul _ this (by positivity) (by positivity)
      apply mul_le_mul_of_nonneg_right _ hnR0
      linarith
    have h2 := mul_le_mul_of_nonneg_right h1 (by positivity : 0 ≤ η + ηe)
    calc _ = 2 * (dr + 1) * nR * (Real.exp σ * Real.exp (σ * rr)) * (η + ηe) := by ring
      _ ≤ _ := h2
  have hqL : nL * Real.exp (σ * rl + (G0 + ΔG * dl)) ≤ nL * E * (4/3) := by
    have h1 : Real.exp (σ * rl + (G0 + ΔG * dl)) = Real.exp (σ * rl) * Real.exp (G0 + ΔG * dl) := by
      rw [Real.exp_add]
    have h2 : Real.exp (G0 + ΔG * dl) ≤ 4/3 :=
      exp_le_43 (by nlinarith [mul_le_mul_of_nonneg_left hdlm hΔ])
    have h3 : Real.exp (σ * rl) ≤ E := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hrl hσ)
    rw [h1]
    have : Real.exp (σ * rl) * Real.exp (G0 + ΔG * dl) ≤ E * (4/3) :=
      mul_le_mul h3 h2 (Real.exp_pos _).le hE0.le
    calc _ ≤ nL * (E * (4/3)) := mul_le_mul_of_nonneg_left this hnL0
      _ = _ := by ring
  have hqR : nR * Real.exp (σ * rr + (G0 + ΔG * dr)) ≤ nR * E * (4/3) := by
    have h1 : Real.exp (σ * rr + (G0 + ΔG * dr)) = Real.exp (σ * rr) * Real.exp (G0 + ΔG * dr) := by
      rw [Real.exp_add]
    have h2 : Real.exp (G0 + ΔG * dr) ≤ 4/3 :=
      exp_le_43 (by nlinarith [mul_le_mul_of_nonneg_left hdrm hΔ])
    have h3 : Real.exp (σ * rr) ≤ E := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (by linarith) hσ)
    rw [h1]
    have : Real.exp (σ * rr) * Real.exp (G0 + ΔG * dr) ≤ E * (4/3) :=
      mul_le_mul h3 h2 (Real.exp_pos _).le hE0.le
    calc _ ≤ nR * (E * (4/3)) := mul_le_mul_of_nonneg_left this hnR0
      _ = _ := by ring
  have hC : (1 + u)^2 * (1 + ue) ≤ 1 + 21/10 * (u + ue) := by
    have a1 : (1 + u)^2 ≤ 1 + 2.01 * u := by nlinarith only [mul_le_mul_of_nonneg_left hu1 hu]
    have a2 : (1 + u)^2 * (1 + ue) ≤ (1 + 2.01 * u) * (1 + ue) :=
      mul_le_mul_of_nonneg_right a1 (by linarith)
    have a3 : u * ue ≤ u * (1/64) := mul_le_mul_of_nonneg_left hue1 hu
    nlinarith only [a2, a3, hu, hue]
  have hC0 : 0 ≤ (1 + u)^2 * (1 + ue) := by positivity
  have hnn : 2 ≤ nL + nR := by linarith
  set h := η + ηe with hh
  have hh0 : 0 ≤ h := by positivity
  set N := (nL + nR) * E with hN
  have hN2 : 2 ≤ N := by
    rw [hN]
    have := mul_le_mul hnn hE1 (by norm_num) (by linarith)
    linarith
  have hN0 : 0 ≤ N := by linarith
  have hNh : 0 ≤ N * h := mul_nonneg hN0 hh0
  have t1 : (1 + u)^2 * (1 + ue) * (2 * (dl + 1) * nL * Real.exp (σ * rl) * h
        + Real.exp σ * (2 * (dr + 1) * nR * Real.exp (σ * rr) * h)) ≤
      (1 + 21/10 * (u + ue)) * (2 * (dm + 1) * (N * h)) := by
    have : 2 * (dl + 1) * nL * Real.exp (σ * rl) * h
        + Real.exp σ * (2 * (dr + 1) * nR * Real.exp (σ * rr) * h) ≤
        2 * (dm + 1) * (N * h) := by
      rw [hN]; linarith [hbL, hbR]
    calc _ ≤ (1 + u)^2 * (1 + ue) * (2 * (dm + 1) * (N * h)) :=
          mul_le_mul_of_nonneg_left this hC0
      _ ≤ _ := mul_le_mul_of_nonneg_right hC (by positivity)
  have hu2 : (1 + u)^2 ≤ 1.01 := by nlinarith only [hu, hu1]
  have t2 : (1 + u)^2 * (nL * Real.exp (σ * rl + (G0 + ΔG * dl))
      + nR * Real.exp (σ * rr + (G0 + ΔG * dr))) * ηe ≤ 1.01 * (N * (4/3)) * ηe := by
    have h1 : nL * Real.exp (σ * rl + (G0 + ΔG * dl)) + nR * Real.exp (σ * rr + (G0 + ΔG * dr)) ≤
        N * (4/3) := by rw [hN]; linarith [hqL, hqR]
    have h2 : (1 + u)^2 * (nL * Real.exp (σ * rl + (G0 + ΔG * dl))
        + nR * Real.exp (σ * rr + (G0 + ΔG * dr))) ≤ 1.01 * (N * (4/3)) :=
      mul_le_mul hu2 h1 (by positivity) (by norm_num)
    exact mul_le_mul_of_nonneg_right h2 hηe
  have t3 : 2 * (1 + u) * η ≤ 1.01 * N * η := by
    have h2 : 2 * (1 + u) ≤ 1.01 * N := by linarith
    exact mul_le_mul_of_nonneg_right h2 hη
  have t23 : 1.01 * (N * (4/3)) * ηe + 1.01 * N * η ≤ 1.35 * (N * h) := by
    rw [hh]; linarith [mul_nonneg hN0 hη, mul_nonneg hN0 hηe]
  have s : 21/10 * (u + ue) * (2 * (dm + 1)) ≤ 21/10 * (1/8) := by
    have : 21/10 * (u + ue) * (2 * (dm + 1)) = 21/5 * ((u + ue) * (dm + 1)) := by ring
    rw [this]; linarith
  have fin : (1 + 21/10 * (u + ue)) * (2 * (dm + 1)) + 1.35 ≤ 2 * (dm + 1 + 1) := by
    linarith [s]
  have fin2 := mul_le_mul_of_nonneg_right fin hNh
  have e1 : (1 + 21/10 * (u + ue)) * (2 * (dm + 1) * (N * h)) =
      (1 + 21/10 * (u + ue)) * (2 * (dm + 1)) * (N * h) := by ring
  have e2 : 2 * (dm + 1 + 1) * (nL + nR) * E * h = 2 * (dm + 1 + 1) * (N * h) := by rw [hN]; ring
  rw [e2]
  linarith [fin2, t1, t2, t3, t23, e1]
theorem q_book {u ue η ηe σ nL nR dl dr dm rl rr rn G0 : ℝ}
    (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hue : 0 ≤ ue) (hue1 : ue ≤ 1/64) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (hh2 : 2 * (η + ηe) ≤ u)
    (hσ : 0 ≤ σ) (hnL : 1 ≤ nL) (hnR : 1 ≤ nR) (hdl : 0 ≤ dl) (hdr : 0 ≤ dr)
    (hdlm : dl ≤ dm) (hdrm : dr ≤ dm) (hrl : rl ≤ rn) (hrr : rr + 1 ≤ rn)
    (hrl0 : 0 ≤ rl) (hG0 : 0 ≤ G0) :
    (1 + u)^2 * (1 + ue + ηe) * (nL * Real.exp (σ * rl + (G0 + (4 * u + 2 * ue) * dl))
      + Real.exp σ * (nR * Real.exp (σ * rr + (G0 + (4 * u + 2 * ue) * dr)))) + 2 * (1 + u) * η
      ≤ (nL + nR) * Real.exp (σ * rn + (G0 + (4 * u + 2 * ue) * (dm + 1))) := by
  have hdm : 0 ≤ dm := le_trans hdl hdlm
  have hnL0 : 0 ≤ nL := by linarith
  have hnR0 : 0 ≤ nR := by linarith
  have hΔ : 0 ≤ 4 * u + 2 * ue := by positivity
  have hrn0 : 0 ≤ rn := by linarith
  set W := Real.exp (σ * rn + (G0 + (4 * u + 2 * ue) * dm)) with hW
  have hW1 : 1 ≤ W := Real.one_le_exp (by
    have := mul_nonneg hσ hrn0
    have := mul_nonneg hΔ hdm
    linarith)
  have hqL : nL * Real.exp (σ * rl + (G0 + (4 * u + 2 * ue) * dl)) ≤ nL * W := by
    apply mul_le_mul_of_nonneg_left _ hnL0
    apply Real.exp_le_exp.mpr
    have := mul_le_mul_of_nonneg_left hrl hσ
    have := mul_le_mul_of_nonneg_left hdlm hΔ
    linarith
  have hqR : Real.exp σ * (nR * Real.exp (σ * rr + (G0 + (4 * u + 2 * ue) * dr))) ≤ nR * W := by
    have h1 : Real.exp σ * Real.exp (σ * rr + (G0 + (4 * u + 2 * ue) * dr)) ≤ W := by
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      have := mul_le_mul_of_nonneg_left hrr hσ
      have := mul_le_mul_of_nonneg_left hdrm hΔ
      linarith
    calc _ = nR * (Real.exp σ * Real.exp (σ * rr + (G0 + (4 * u + 2 * ue) * dr))) := by ring
      _ ≤ nR * W := mul_le_mul_of_nonneg_left h1 hnR0
  have hnn : 2 ≤ nL + nR := by linarith
  set N := (nL + nR) * W with hN
  have hN2 : 2 ≤ N := by
    rw [hN]
    have := mul_le_mul hnn hW1 (by norm_num) (by linarith)
    linarith
  have hN0 : 0 ≤ N := by linarith
  have hsum : nL * Real.exp (σ * rl + (G0 + (4 * u + 2 * ue) * dl))
      + Real.exp σ * (nR * Real.exp (σ * rr + (G0 + (4 * u + 2 * ue) * dr))) ≤ N := by
    rw [hN]; linarith
  have hu2 : (1 + u)^2 ≤ 1 + 2.01 * u := by nlinarith only [mul_le_mul_of_nonneg_left hu1 hu]
  have h1 : (1 + u)^2 * (1 + ue + ηe) * (nL * Real.exp (σ * rl + (G0 + (4 * u + 2 * ue) * dl))
      + Real.exp σ * (nR * Real.exp (σ * rr + (G0 + (4 * u + 2 * ue) * dr)))) ≤
      (1 + u)^2 * (1 + ue + ηe) * N :=
    mul_le_mul_of_nonneg_left hsum (by positivity)
  have h2 : 2 * (1 + u) * η ≤ (1 + u) * η * N := by
    have : 2 * ((1 + u) * η) ≤ N * ((1 + u) * η) := mul_le_mul_of_nonneg_right hN2 (by positivity)
    linarith
  have h3 : (1 + u)^2 * (1 + ue + ηe) + (1 + u) * η ≤ 1 + (4 * u + 2 * ue) := by
    have a1 : (1 + u)^2 * (1 + ue + ηe) ≤ (1 + 2.01 * u) * (1 + ue + ηe) :=
      mul_le_mul_of_nonneg_right hu2 (by positivity)
    have a3 : u * (ue + ηe) ≤ u * (1/64 + 1/256) := by
      apply mul_le_mul_of_nonneg_left _ hu
      have : ηe ≤ 1/256 := by linarith
      linarith
    have a4 : u * η ≤ u * (1/256) := by
      apply mul_le_mul_of_nonneg_left _ hu
      linarith
    nlinarith only [a1, a3, a4, hh2, hu, hue, hη, hηe]
  have hexp : 1 + (4 * u + 2 * ue) ≤ Real.exp (4 * u + 2 * ue) := by
    linarith [Real.add_one_le_exp (4 * u + 2 * ue)]
  have hex : Real.exp (σ * rn + (G0 + (4 * u + 2 * ue) * (dm + 1))) = W * Real.exp (4 * u + 2 * ue) := by
    rw [hW, ← Real.exp_add]; congr 1; ring
  rw [hex]
  have h4 : (1 + (4 * u + 2 * ue)) * N ≤ Real.exp (4 * u + 2 * ue) * N :=
    mul_le_mul_of_nonneg_right hexp hN0
  have h5 : ((1 + u)^2 * (1 + ue + ηe) + (1 + u) * η) * N ≤ (1 + (4 * u + 2 * ue)) * N :=
    mul_le_mul_of_nonneg_right h3 hN0
  have h6 : (nL + nR) * (W * Real.exp (4 * u + 2 * ue)) = Real.exp (4 * u + 2 * ue) * N := by
    rw [hN]; ring
  rw [h6]
  linarith [h1, h2, h4, h5]
theorem num_facts {u ue ul x D : ℝ} (hu : 0 ≤ u) (hue : 0 ≤ ue) (hul : 0 ≤ ul) (hx : 0 ≤ x)
    (hD : 0 ≤ D) (h : (x + D + 1) * (u + ue + ul) ≤ 1/16) :
    (u + ue) * (x + 1) ≤ 1/16 ∧ 11/10 * (u * D + ue + u) + (3 * u + 3/2 * ue) * x ≤ 3/16 ∧
    (u * D + ue + u) + (4 * u + 2 * ue) * x ≤ 1/4 ∧ D * u ≤ 1/16 := by
  have p1 := mul_nonneg hx hu
  have p2 := mul_nonneg hx hue
  have p3 := mul_nonneg hx hul
  have p4 := mul_nonneg hD hu
  have p5 := mul_nonneg hD hue
  have p6 := mul_nonneg hD hul
  refine ⟨?_, ?_, ?_, ?_⟩ <;> nlinarith only [h, p1, p2, p3, p4, p5, p6, hu, hue, hul]

theorem tree_len (t : Discovery.Tree ℝ) (h : ∀ b ∈ t.leaves, b ≠ []) :
    t.depth + 1 ≤ t.flat.length := by
  induction t with
  | leaf b =>
    have : b ≠ [] := h b (by simp [Tree.leaves])
    have := List.length_pos_iff.mpr this
    simp [Tree.depth, Tree.flat]; omega
  | node l r ihl ihr =>
    have hl := ihl (fun b hb => h b (by simp [Tree.leaves, hb]))
    have hr := ihr (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp only [Tree.depth, Tree.flat, List.length_append]
    omega

theorem sum_shift (l : List ℝ) (m' m : ℝ) :
    (l.map fun x => Real.exp (x - m)).sum = Real.exp (m' - m) * (l.map fun x => Real.exp (x - m')).sum := by
  rw [← List.sum_map_mul_left]
  congr 1
  apply List.map_congr_left
  intro x _
  rw [← Real.exp_add]; congr 1; ring
set_option maxHeartbeats 8000000 in
theorem inv_all (F : Rounding) (D : ℕ) (τ lo hi : ℝ) (hτ : 0 ≤ τ) (hs : small F)
    (dmax : ℕ) (nmax : ℝ) (hdm : ((dmax:ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1/16)
    (hn : nmax * (F.η + F.ηe) ≤ F.u) :
    ∀ (t : Discovery.Tree ℝ) (st : State_a),
      Tree.FEval (fblock_a F D τ) (fmerge_a F τ) t st →
      (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi) → t.depth ≤ dmax →
      (t.flat.length : ℝ) ≤ nmax →
      (st.m ∈ t.flat ∧
      st.d ≤ Real.exp (11/10*(F.u*D + F.ue) + (3*F.u + 3/2*F.ue)*(t.depth:ℝ)
          + (21/10*F.u*τ)*(rdepth t:ℝ) + F.u*(st.m - lo)) *
          (t.flat.map fun x => Real.exp (x - st.m)).sum
        + 2*((t.depth:ℝ)+1)*(t.flat.length:ℝ)*Real.exp (τ*(1+21/10*F.u)*(rdepth t:ℝ))*(F.η+F.ηe) ∧
      Real.exp (-(11/10*(F.u*D + F.ue) + (3*F.u + 3/2*F.ue)*(t.depth:ℝ)
          + (21/10*F.u*τ)*(rdepth t:ℝ) + F.u*(st.m - lo))) *
          (t.flat.map fun x => Real.exp (x - st.m)).sum
        - 2*((t.depth:ℝ)+1)*(t.flat.length:ℝ)*Real.exp (τ*(1+21/10*F.u)*(rdepth t:ℝ))*(F.η+F.ηe)
          ≤ st.d ∧
      Real.exp (-(11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*(t.depth:ℝ)))
        - 3*F.η*(t.depth:ℝ) ≤ st.d ∧
      st.d ≤ (t.flat.length:ℝ) * Real.exp (τ*(1+21/10*F.u)*(rdepth t:ℝ)
        + ((F.u*D+F.ue+F.u) + (4*F.u+2*F.ue)*(t.depth:ℝ)))) := by
  intro t st hF
  induction hF with
  | @leaf b w hb =>
    intro hne hrng hdep hlen
    have hbne : b ≠ [] := hne b (by simp [Tree.leaves])
    have hrng' : ∀ x ∈ b, lo ≤ x ∧ x ≤ hi := by simpa [Tree.flat] using hrng
    have hlen' : (b.length : ℝ) ≤ nmax := by simpa [Tree.flat] using hlen
    have hb1 : (1:ℝ) ≤ b.length := by exact_mod_cast List.length_pos_iff.mpr hbne
    have hnm : (1:ℝ) ≤ nmax := le_trans hb1 hlen'
    have hh0 : 0 ≤ F.η + F.ηe := add_nonneg F.hη F.hηe
    have hh : F.η + F.ηe ≤ F.u := by nlinarith
    have hdmax0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
    have hD : (D:ℝ) * F.u ≤ 1/16 := by
      have := num_facts (x := 0) F.hu F.hue F.hul le_rfl hdmax0
        (le_trans (mul_le_mul_of_nonneg_right (by simp) (by have := F.hu; have := F.hue; have := F.hul; positivity)) hdm)
      exact this.2.2.2
    obtain ⟨c1, c2, c3, c4, c5⟩ := leaf_inv F D τ lo hi b hbne hrng' hs hh hD w hb
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · simpa [Tree.flat] using c1
    · simpa [Tree.flat, Tree.depth, rdepth] using c2
    · simpa [Tree.flat, Tree.depth, rdepth] using c3
    · simpa [Tree.flat, Tree.depth, rdepth] using c4
    · simpa [Tree.flat, Tree.depth, rdepth] using c5
  | @node l r a c w hl hr hm ihl ihr =>
    intro hne hrng hdep hlen
    have hneL : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
    have hneR : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
    have hrngL : ∀ x ∈ l.flat, lo ≤ x ∧ x ≤ hi := fun x hx => hrng x (by simp [Tree.flat, hx])
    have hrngR : ∀ x ∈ r.flat, lo ≤ x ∧ x ≤ hi := fun x hx => hrng x (by simp [Tree.flat, hx])
    have hdep' : max l.depth r.depth + 1 ≤ dmax := by simpa [Tree.depth] using hdep
    have hdepL : l.depth ≤ dmax := by omega
    have hdepR : r.depth ≤ dmax := by omega
    have hlen' : (l.flat.length : ℝ) + (r.flat.length : ℝ) ≤ nmax := by
      simpa [Tree.flat] using hlen
    have hlL : (l.flat.length : ℝ) ≤ nmax := by
      have := Nat.cast_nonneg (α := ℝ) r.flat.length; linarith
    have hlR : (r.flat.length : ℝ) ≤ nmax := by
      have := Nat.cast_nonneg (α := ℝ) l.flat.length; linarith
    obtain ⟨L1, L2, L3, L4, L5⟩ := ihl hneL hrngL hdepL hlL
    obtain ⟨R1, R2, R3, R4, R5⟩ := ihr hneR hrngR hdepR hlR
    clear ihl ihr
    have hlenL := tree_len l hneL
    have hlenR := tree_len r hneR
    have hnL : (1:ℝ) ≤ (l.flat.length : ℝ) := by exact_mod_cast (by omega : 1 ≤ l.flat.length)
    have hnR : (1:ℝ) ≤ (r.flat.length : ℝ) := by exact_mod_cast (by omega : 1 ≤ r.flat.length)
    have hdlnL : (l.depth : ℝ) + 1 ≤ (l.flat.length : ℝ) := by exact_mod_cast hlenL
    have hdrnR : (r.depth : ℝ) + 1 ≤ (r.flat.length : ℝ) := by exact_mod_cast hlenR
    have hmaxR : ((max l.depth r.depth : ℕ) : ℝ) + 1 ≤ (l.flat.length : ℝ) + (r.flat.length : ℝ) := by
      have : max l.depth r.depth + 1 ≤ l.flat.length + r.flat.length := by omega
      exact_mod_cast this
    have hdlm : (l.depth : ℝ) ≤ ((max l.depth r.depth : ℕ) : ℝ) := by
      exact_mod_cast le_max_left _ _
    have hdrm : (r.depth : ℝ) ≤ ((max l.depth r.depth : ℕ) : ℝ) := by
      exact_mod_cast le_max_right _ _
    have hrl' : (rdepth l : ℝ) ≤ ((max (rdepth l) (rdepth r + 1) : ℕ) : ℝ) := by
      exact_mod_cast le_max_left _ _
    have hrr' : (rdepth r : ℝ) + 1 ≤ ((max (rdepth l) (rdepth r + 1) : ℕ) : ℝ) := by
      exact_mod_cast le_max_right (rdepth l) (rdepth r + 1)
    have hdnmax : ((max l.depth r.depth : ℕ) : ℝ) + 1 ≤ (dmax : ℝ) := by exact_mod_cast hdep'
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, hmem, _⟩ := merge_core F τ hτ hs.1 a c w hm
    have hs' := hs
    simp only [Tree.depth, rdepth, Tree.flat, List.length_append, List.map_append, List.sum_append,
      Nat.cast_add, Nat.cast_one]
    rw [sum_shift l.flat a.m w.m, sum_shift r.flat c.m w.m]
    have hdl0 : (0:ℝ) ≤ (l.depth : ℝ) := Nat.cast_nonneg _
    have hdr0 : (0:ℝ) ≤ (r.depth : ℝ) := Nat.cast_nonneg _
    have hdm0 : (0:ℝ) ≤ ((max l.depth r.depth : ℕ) : ℝ) := Nat.cast_nonneg _
    have hrl0 : (0:ℝ) ≤ (rdepth l : ℝ) := Nat.cast_nonneg _
    have hrr0 : (0:ℝ) ≤ (rdepth r : ℝ) := Nat.cast_nonneg _
    have hSA : 0 ≤ (l.flat.map fun x => Real.exp (x - a.m)).sum :=
      List.sum_nonneg (by
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
        exact (Real.exp_pos _).le)
    have hSB : 0 ≤ (r.flat.map fun x => Real.exp (x - c.m)).sum :=
      List.sum_nonneg (by
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
        exact (Real.exp_pos _).le)
    refine ⟨?_, ?_⟩
    · rcases hmem with h | h
      · rw [h]; exact List.mem_append.mpr (Or.inl L1)
      · rw [h]; exact List.mem_append.mpr (Or.inr R1)
    generalize (l.depth : ℝ) = dl at *
    generalize (r.depth : ℝ) = dr at *
    generalize ((max l.depth r.depth : ℕ) : ℝ) = dm at *
    generalize (rdepth l : ℝ) = rl at *
    generalize (rdepth r : ℝ) = rr at *
    generalize ((max (rdepth l) (rdepth r + 1) : ℕ) : ℝ) = rn at *
    generalize (l.flat.length : ℝ) = nL at *
    generalize (r.flat.length : ℝ) = nR at *
    have hu0 := F.hu
    have hu1' := hs.1
    have hue0 := F.hue
    have hul0 := F.hul
    have hη0 := F.hη
    have hηe0 := F.hηe
    have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
    have hnL0 : 0 ≤ nL := by linarith
    have hnR0 : 0 ≤ nR := by linarith
    have hbase : (dm + 1 + D + 1) * (F.u + F.ue + F.ul) ≤ 1/16 :=
      le_trans (mul_le_mul_of_nonneg_right (by linarith) (by positivity)) hdm
    have nf : ∀ x : ℝ, 0 ≤ x → x ≤ dm + 1 → (F.u + F.ue) * (x + 1) ≤ 1/16 ∧
        11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*x ≤ 3/16 ∧
        (F.u*D+F.ue+F.u) + (4*F.u+2*F.ue)*x ≤ 1/4 ∧ (D:ℝ)*F.u ≤ 1/16 := by
      intro x hx0 hx1
      exact num_facts hu0 hue0 hul0 hx0 hD0
        (le_trans (mul_le_mul_of_nonneg_right (by linarith) (by positivity)) hbase)
    obtain ⟨-, hBl, -, -⟩ := nf dl hdl0 (by linarith)
    obtain ⟨-, hBr, -, -⟩ := nf dr hdr0 (by linarith)
    obtain ⟨hdepN, -, hGm, -⟩ := nf dm hdm0 (by linarith)
    obtain ⟨-, hBn, -, -⟩ := nf (dm + 1) (by linarith) le_rfl
    have hnm0 : 0 ≤ nmax := by linarith
    have hh0 : 0 ≤ F.η + F.ηe := add_nonneg hη0 hηe0
    have hh2 : 2 * (F.η + F.ηe) ≤ F.u := by
      have : 2 * (F.η + F.ηe) ≤ nmax * (F.η + F.ηe) :=
        mul_le_mul_of_nonneg_right (by linarith) hh0
      linarith
    have hηn : F.η * nmax ≤ F.u := by nlinarith [mul_nonneg hnm0 hηe0]
    have h3x : ∀ x : ℝ, x ≤ nmax → 3 * F.η * x ≤ 1/16 := by
      intro x hx
      have := mul_le_mul_of_nonneg_left hx hη0
      linarith
    have hexB : ∀ B : ℝ, B ≤ 3/16 → 3/4 ≤ Real.exp (-B) := fun B hB => by
      linarith [Real.add_one_le_exp (-B)]
    have hBL34 := hexB _ hBl
    have hBR34 := hexB _ hBr
    have hBn34 := hexB _ hBn
    have hd0L : 0 ≤ a.d := by
      have := h3x dl (by linarith)
      linarith
    have hd0R : 0 ≤ c.d := by
      have := h3x dr (by linarith)
      linarith
    have hω0 : 0 ≤ 3 * F.u + 3/2 * F.ue := by positivity
    have hcr0 : 0 ≤ 21/10 * F.u * τ := by positivity
    have hωle := omega_le F hs hh2
    have c4 := nodeC4 F τ hτ hs hh2 a c w hm
      (Bn := 11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*(dm+1)) (ω := 3*F.u+3/2*F.ue)
      (dn := dm + 1)
      hd0L hd0R L4 R4 hBL34 hBR34 (h3x dl (by linarith)) (h3x dr (by linarith)) hdl0 hdr0
      (by linarith [mul_le_mul_of_nonneg_left hdlm hω0])
      (by linarith [mul_le_mul_of_nonneg_left hdrm hω0]) (by linarith) (by linarith) hωle
    have hwd0 : 0 ≤ w.d := by
      have := h3x (dm + 1) (by linarith)
      linarith
    have hAL : 11/10*(F.u*D+F.ue) + (3*F.u+3/2*F.ue)*dl + 21/10*F.u*τ*rl + (3*F.u+3/2*F.ue) ≤
        11/10*(F.u*D+F.ue) + (3*F.u+3/2*F.ue)*(dm+1) + 21/10*F.u*τ*rn := by
      linarith [mul_le_mul_of_nonneg_left hdlm hω0, mul_le_mul_of_nonneg_left hrl' hcr0]
    have hAR : 11/10*(F.u*D+F.ue) + (3*F.u+3/2*F.ue)*dr + 21/10*F.u*τ*rr + 21/10*F.u*τ +
        (3*F.u+3/2*F.ue) ≤
        11/10*(F.u*D+F.ue) + (3*F.u+3/2*F.ue)*(dm+1) + 21/10*F.u*τ*rn := by
      linarith [mul_le_mul_of_nonneg_left hdrm hω0, mul_le_mul_of_nonneg_left hrr' hcr0]
    have hσ0 : 0 ≤ τ * (1 + 21/10 * F.u) := by positivity
    have hb := b_book (u := F.u) (ue := F.ue) (η := F.η) (ηe := F.ηe) (σ := τ * (1 + 21/10 * F.u))
      (nL := nL) (nR := nR) (dl := dl) (dr := dr) (dm := dm) (rl := rl) (rr := rr) (rn := rn)
      (G0 := F.u*D+F.ue+F.u) (ΔG := 4*F.u+2*F.ue)
      hu0 hu1' hue0 hs.2.1 hη0 hηe0 hσ0 hnL hnR hdl0 hdr0 hdlm hdrm hrl' hrr' hrr0 hrl0
      (by positivity) (by positivity) hGm hdepN
    have c2 := nodeC2 F τ lo hτ hu1' a c w hm
      (An := 11/10*(F.u*D+F.ue) + (3*F.u+3/2*F.ue)*(dm+1) + 21/10*F.u*τ*rn)
      (ω := 3*F.u+3/2*F.ue) hd0L hd0R L2 R2 L5 R5 hSA hSB (by positivity) (by positivity)
      hAL hAR (by linarith) hb
    have hωC3 : Real.exp (-(3*F.u+3/2*F.ue)) ≤ (1 - F.u)^2 * (1 - F.ue) :=
      le_trans hωle (mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _))
    have c3 := nodeC3 F τ lo hτ hu1' a c w hm
      (An := 11/10*(F.u*D+F.ue) + (3*F.u+3/2*F.ue)*(dm+1) + 21/10*F.u*τ*rn)
      (ω := 3*F.u+3/2*F.ue) hd0L hd0R hwd0 L3 R3 L5 R5 hSA hSB (by positivity) (by positivity)
      hAL hAR hωC3 hb
    have hq := q_book (u := F.u) (ue := F.ue) (η := F.η) (ηe := F.ηe) (σ := τ * (1 + 21/10 * F.u))
      (nL := nL) (nR := nR) (dl := dl) (dr := dr) (dm := dm) (rl := rl) (rr := rr) (rn := rn)
      (G0 := F.u*D+F.ue+F.u)
      hu0 hu1' hue0 hs.2.1 hη0 hηe0 hh2 hσ0 hnL hnR hdl0 hdr0 hdlm hdrm hrl' hrr' hrl0
      (by positivity)
    have c5 := nodeC5 F τ hτ hu1' a c w hm hd0L hd0R L5 R5 hq
    exact ⟨c2, c3, c4, c5⟩
theorem e_low12 {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/8) : Real.exp (-(6/5*x)) ≤ 1 - x := by
  have h := Real.quadratic_le_exp_of_nonneg (x := 6/5*x) (by positivity)
  have h2 : 1 ≤ (1 - x) * Real.exp (6/5*x) := by
    have a1 : x * x ≤ x * (1/8) := mul_le_mul_of_nonneg_left h1 h0
    have a2 : 0 ≤ x * x := mul_nonneg h0 h0
    have a3 : x * x * x ≤ x * x * (1/8) := mul_le_mul_of_nonneg_left h1 a2
    have a4 : 0 ≤ x * x * x := mul_nonneg a2 h0
    have : (1 - x) * (1 + 6/5*x + (6/5*x)^2/2) ≥ 1 := by nlinarith
    calc 1 ≤ (1 - x) * (1 + 6/5*x + (6/5*x)^2/2) := this
      _ ≤ (1 - x) * Real.exp (6/5*x) := mul_le_mul_of_nonneg_left h (by linarith)
  have h3 : Real.exp (-(6/5*x)) * Real.exp (6/5*x) = 1 := by rw [← Real.exp_add]; simp
  have h4 := Real.exp_pos (-(6/5*x))
  nlinarith

theorem log_bounds {d S α y b k B u : ℝ} (hS : 1 ≤ S) (hα : 0 ≤ α) (hy : 0 ≤ y) (hk0 : 0 ≤ k)
    (hk : k ≤ 1/8) (hb0 : 0 ≤ b) (hbk : b ≤ k * Real.exp y)
    (hup : d ≤ Real.exp α * S + b) (hlow : Real.exp (-α) * S - b ≤ d)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hB0 : 0 ≤ B) (hB : B ≤ 3/16)
    (hd : Real.exp (-B) - 3 * u ≤ d) :
    0 < d ∧ Real.log d - Real.log S ≤ α + y + k ∧
      Real.log S - Real.log d ≤ max (α + y + B + 41/10 * u) (α + 12/10 * k) := by
  have hS0 : 0 < S := by linarith
  have hB1 : 13/16 ≤ Real.exp (-B) := by linarith [Real.add_one_le_exp (-B)]
  have hd0 : 0 < d := by linarith
  have hexA : 1 ≤ Real.exp α := Real.one_le_exp hα
  have hexy : 1 ≤ Real.exp y := Real.one_le_exp hy
  refine ⟨hd0, ?_, ?_⟩
  · -- upper
    have key : d ≤ S * Real.exp (α + y + k) := by
      have hk1 : 1 + k ≤ Real.exp k := by linarith [Real.add_one_le_exp k]
      have hexp : Real.exp (α + y + k) = Real.exp α * Real.exp y * Real.exp k := by
        rw [Real.exp_add, Real.exp_add]
      rcases le_total (Real.exp y) S with h | h
      · have h1 : b ≤ k * S := le_trans hbk (mul_le_mul_of_nonneg_left h hk0)
        have h2 : d ≤ S * (Real.exp α * (1 + k)) := by nlinarith
        have h3 : Real.exp α * (1 + k) ≤ Real.exp α * Real.exp k :=
          mul_le_mul_of_nonneg_left hk1 (by linarith)
        have h4 : Real.exp α * Real.exp k ≤ Real.exp α * Real.exp y * Real.exp k := by
          have := mul_le_mul_of_nonneg_left hexy (by positivity : 0 ≤ Real.exp α * Real.exp k)
          nlinarith
        rw [hexp]
        have : S * (Real.exp α * (1 + k)) ≤ S * (Real.exp α * Real.exp y * Real.exp k) :=
          mul_le_mul_of_nonneg_left (le_trans h3 h4) hS0.le
        linarith
      · have h2 : d ≤ Real.exp α * Real.exp y + k * Real.exp y := by
          have := mul_le_mul_of_nonneg_left h (Real.exp_pos α).le
          linarith
        have h3 : Real.exp α * Real.exp y + k * Real.exp y ≤ Real.exp α * Real.exp y * Real.exp k := by
          have a1 : k * Real.exp y ≤ k * (Real.exp α * Real.exp y) := by
            apply mul_le_mul_of_nonneg_left _ hk0
            nlinarith
          have a2 : Real.exp α * Real.exp y * (1 + k) ≤ Real.exp α * Real.exp y * Real.exp k :=
            mul_le_mul_of_nonneg_left hk1 (by positivity)
          nlinarith
        have h4 : Real.exp α * Real.exp y * Real.exp k ≤ S * (Real.exp α * Real.exp y * Real.exp k) := by
          have : 0 ≤ Real.exp α * Real.exp y * Real.exp k := by positivity
          nlinarith
        rw [hexp]; linarith
    have := Real.log_le_log hd0 key
    rw [Real.log_mul hS0.ne' (Real.exp_pos _).ne', Real.log_exp] at this
    linarith
  · -- lower
    have key : S ≤ d * Real.exp (max (α + y + B + 41/10 * u) (α + 12/10 * k)) := by
      rcases le_total S (Real.exp (α + y)) with h | h
      · -- case 1
        have hexB : Real.exp B ≤ 16/13 := by
          have h1 : Real.exp B * Real.exp (-B) = 1 := by rw [← Real.exp_add]; simp
          have := Real.exp_pos B
          nlinarith
        have hx0 : 0 ≤ 48/13 * u := by positivity
        have hx1 : 48/13 * u ≤ 1/10 := by linarith
        have h1 := e_low hx0 hx1
        have h2 : Real.exp (-(B + 41/10 * u)) ≤ Real.exp (-B) * (1 - 48/13 * u) := by
          rw [neg_add, Real.exp_add]
          apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
          refine le_trans (Real.exp_le_exp.mpr ?_) h1
          linarith
        have h3 : Real.exp (-B) * (1 - 48/13 * u) ≤ d := by
          have : 3 * u * Real.exp (-B) * Real.exp B = 3 * u := by
            rw [mul_assoc, ← Real.exp_add]; simp
          have h4 : 3 * u ≤ Real.exp (-B) * (48/13 * u) := by
            have : 3 * u = Real.exp (-B) * (3 * u * Real.exp B) := by
              rw [← mul_assoc, mul_comm (Real.exp (-B)) (3 * u), mul_assoc, ← Real.exp_add]; simp
            rw [this]
            apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
            nlinarith
          nlinarith
        have h5 : Real.exp (α + y) = Real.exp (α + y + B + 41/10 * u) * Real.exp (-(B + 41/10 * u)) := by
          rw [← Real.exp_add]; congr 1; ring
        have h6 : Real.exp (α + y + B + 41/10 * u) ≤
            Real.exp (max (α + y + B + 41/10 * u) (α + 12/10 * k)) :=
          Real.exp_le_exp.mpr (le_max_left _ _)
        have h7 : Real.exp (-(B + 41/10 * u)) ≤ d := le_trans h2 h3
        calc S ≤ Real.exp (α + y) := h
          _ = Real.exp (α + y + B + 41/10 * u) * Real.exp (-(B + 41/10 * u)) := h5
          _ ≤ Real.exp (max (α + y + B + 41/10 * u) (α + 12/10 * k)) * d :=
              mul_le_mul h6 h7 (Real.exp_pos _).le (Real.exp_pos _).le
          _ = _ := by ring
      · -- case 2
        have hb1 : b ≤ k * Real.exp (-α) * S := by
          have h1 : Real.exp y ≤ Real.exp (-α) * S := by
            have : Real.exp (α + y) = Real.exp α * Real.exp y := Real.exp_add α y
            have h2 : Real.exp (-α) * Real.exp α = 1 := by rw [← Real.exp_add]; simp
            have h3 := mul_le_mul_of_nonneg_left h (Real.exp_pos (-α)).le
            rw [this] at h3
            nlinarith
          have := mul_le_mul_of_nonneg_left h1 hk0
          nlinarith
        have h2 : Real.exp (-α) * S * (1 - k) ≤ d := by nlinarith
        have h3 : Real.exp (-(12/10 * k)) ≤ 1 - k := by
          have := e_low12 hk0 hk
          convert this using 3; ring
        have h4 : Real.exp (-α) * S * Real.exp (-(12/10 * k)) ≤ d := by
          refine le_trans ?_ h2
          exact mul_le_mul_of_nonneg_left h3 (by positivity)
        have h5 : Real.exp (-α) * Real.exp (-(12/10 * k)) = Real.exp (-(α + 12/10 * k)) := by
          rw [← Real.exp_add]; congr 1; ring
        have h6 : Real.exp (-(α + 12/10 * k)) * S ≤ d := by
          have : Real.exp (-α) * S * Real.exp (-(12/10 * k)) = Real.exp (-(α + 12/10 * k)) * S := by
            rw [← h5]; ring
          linarith
        have h7 : Real.exp (α + 12/10 * k) * Real.exp (-(α + 12/10 * k)) = 1 := by
          rw [← Real.exp_add]; simp
        have h8 : S ≤ d * Real.exp (α + 12/10 * k) := by
          have := mul_le_mul_of_nonneg_left h6 (Real.exp_pos (α + 12/10 * k)).le
          nlinarith
        refine le_trans h8 ?_
        apply mul_le_mul_of_nonneg_left _ hd0.le
        exact Real.exp_le_exp.mpr (le_max_right _ _)
    have := Real.log_le_log hS0 key
    rw [Real.log_mul hd0.ne' (Real.exp_pos _).ne', Real.log_exp] at this
    linarith
set_option maxHeartbeats 4000000 in
theorem fp_bound' : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ), 0 ≤ tau → ∀ (lo hi : ℝ) (X : List ℝ),
    X ≠ [] → (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree ℝ), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    (X.length : ℝ) * Real.exp (tau * (rdepth t : ℝ)) * (F.η + F.ηe) ≤ F.u →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D tau) (fmerge_a F tau) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((3 : ℝ) * ((F.u * (D : ℝ)) + ((2 : ℝ) * F.u * (t.depth : ℝ)) + F.ue + (F.ue * (t.depth : ℝ)) + ((2 : ℝ) * F.u * (hi - lo)) + ((2 : ℝ) * F.u * tau * (rdepth t : ℝ)) + ((3 : ℝ) * F.u))) := by
  intro F D tau htau lo hi X hX hrng hsmall hlen t hflat hne hdep hrd st hF
  subst hflat
  have hinv := inv_all F D tau lo hi htau hsmall t.depth (t.flat.length : ℝ) hdep hlen t st hF hne
    hrng le_rfl le_rfl
  obtain ⟨m1, i2, i3, i4, i5⟩ := hinv
  have hu0 := F.hu
  have hue0 := F.hue
  have hul0 := F.hul
  have hη0 := F.η
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hu1 := hsmall.1
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hdep0 : (0:ℝ) ≤ (t.depth : ℝ) := Nat.cast_nonneg _
  have hrd0 : (0:ℝ) ≤ (rdepth t : ℝ) := Nat.cast_nonneg _
  have hlt := tree_len t hne
  have hdn : (t.depth : ℝ) + 1 ≤ (t.flat.length : ℝ) := by exact_mod_cast hlt
  obtain ⟨hk1, hB1, -, -⟩ := num_facts hu0 hue0 hul0 hdep0 hD0 hdep
  have hm_mem := m1
  have hmr := hrng st.m m1
  -- the sum
  have hS1 : 1 ≤ (t.flat.map fun x => Real.exp (x - st.m)).sum := by
    have := le_sum_of_mem (l := t.flat) (f := fun x => Real.exp (x - st.m))
      (fun x _ => (Real.exp_pos _).le) m1
    simpa using this
  have hh0 : 0 ≤ F.η + F.ηe := add_nonneg hη0 hηe0
  set n : ℝ := (t.flat.length : ℝ) with hn
  set dep : ℝ := (t.depth : ℝ) with hdepdef
  set rd : ℝ := (rdepth t : ℝ) with hrddef
  set S := (t.flat.map fun x => Real.exp (x - st.m)).sum with hSdef
  have hn0 : 0 ≤ n := by linarith
  -- b and y
  have hy0 : 0 ≤ 21/10 * F.u * tau * rd := by positivity
  have hexpy : Real.exp (tau * (1 + 21/10 * F.u) * rd) =
      Real.exp (tau * rd) * Real.exp (21/10 * F.u * tau * rd) := by
    rw [← Real.exp_add]; congr 1; ring
  have hbk : 2 * (dep + 1) * n * Real.exp (tau * (1 + 21/10 * F.u) * rd) * (F.η + F.ηe) ≤
      (2 * (dep + 1) * F.u) * Real.exp (21/10 * F.u * tau * rd) := by
    rw [hexpy]
    have h1 : n * Real.exp (tau * rd) * (F.η + F.ηe) ≤ F.u := hrd
    have h2 : 2 * (dep + 1) * n * (Real.exp (tau * rd) * Real.exp (21/10 * F.u * tau * rd)) *
        (F.η + F.ηe) = (2 * (dep + 1)) * (n * Real.exp (tau * rd) * (F.η + F.ηe)) *
          Real.exp (21/10 * F.u * tau * rd) := by ring
    rw [h2]
    have h3 : (2 * (dep + 1)) * (n * Real.exp (tau * rd) * (F.η + F.ηe)) ≤ (2 * (dep + 1)) * F.u :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    exact mul_le_mul_of_nonneg_right h3 (Real.exp_pos _).le
  have hb0 : 0 ≤ 2 * (dep + 1) * n * Real.exp (tau * (1 + 21/10 * F.u) * rd) * (F.η + F.ηe) := by
    positivity
  have hk0 : 0 ≤ 2 * (dep + 1) * F.u := by positivity
  have hk : 2 * (dep + 1) * F.u ≤ 1/8 := by nlinarith
  have hα0 : 0 ≤ 11/10*(F.u*D + F.ue) + (3*F.u + 3/2*F.ue)*dep + (21/10*F.u*tau)*rd
      + F.u*(st.m - lo) := by
    have := mul_nonneg hu0 (sub_nonneg.mpr hmr.1)
    have : 0 ≤ (21/10*F.u*tau)*rd := by positivity
    have : 0 ≤ (3*F.u + 3/2*F.ue)*dep := by positivity
    have : 0 ≤ 11/10*(F.u*D + F.ue) := by positivity
    linarith
  have hB0 : 0 ≤ 11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*dep := by positivity
  have hd3 : Real.exp (-(11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*dep)) - 3 * F.u ≤ st.d := by
    have h1 : F.η * dep ≤ F.η * n := mul_le_mul_of_nonneg_left (by linarith) hη0
    have h2 : F.η * n ≤ (F.η + F.ηe) * n := by nlinarith [mul_nonneg hηe0 hn0]
    have h3 : (F.η + F.ηe) * n ≤ F.u := by linarith [hlen]
    linarith
  have hlb := log_bounds (S := S) (y := 21/10 * F.u * tau * rd) (k := 2 * (dep + 1) * F.u)
    (B := 11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*dep) (u := F.u) hS1 hα0 hy0 hk0 hk hb0 hbk
    i2 i3 hu0 hu1 hB0 hB1 hd3
  obtain ⟨hdpos, hup, hlow⟩ := hlb
  -- identities
  have hz : znorm st = st.d * Real.exp st.m := by
    unfold znorm
    rw [zero_sub, Real.exp_neg, one_div_div, div_inv_eq_mul]
  have hsum : (t.flat.map Real.exp).sum = Real.exp st.m * S := by
    have := sum_shift t.flat st.m 0
    simpa [hSdef] using this
  have hSpos : 0 < S := by linarith
  rw [hz, hsum, Real.log_mul hdpos.ne' (Real.exp_pos _).ne',
    Real.log_mul (Real.exp_pos _).ne' hSpos.ne', Real.log_exp]
  have e0 : |Real.log st.d + st.m - (st.m + Real.log S)| = |Real.log st.d - Real.log S| := by
    congr 1; ring
  rw [e0, abs_le]
  -- arithmetic
  have p1 : 0 ≤ F.u * D := by positivity
  have p2 : 0 ≤ F.u * dep := by positivity
  have p3 : 0 ≤ F.ue * dep := by positivity
  have p4 : 0 ≤ F.u * tau * rd := by positivity
  have p5 : F.u * (st.m - lo) ≤ F.u * (hi - lo) :=
    mul_le_mul_of_nonneg_left (by linarith [hmr.2]) hu0
  have p6 : 0 ≤ F.u * (hi - lo) := by
    have := mul_nonneg hu0 (sub_nonneg.mpr hmr.1)
    linarith
  constructor
  · have hm : max (11/10*(F.u*D+F.ue) + (3*F.u + 3/2*F.ue)*dep + (21/10*F.u*tau)*rd
        + F.u*(st.m - lo) + 21/10 * F.u * tau * rd + (11/10*(F.u*D+F.ue+F.u) + (3*F.u+3/2*F.ue)*dep)
        + 41/10 * F.u) (11/10*(F.u*D + F.ue) + (3*F.u + 3/2*F.ue)*dep + (21/10*F.u*tau)*rd
        + F.u*(st.m - lo) + 12/10 * (2 * (dep + 1) * F.u)) ≤
        (3 : ℝ) * ((F.u * (D : ℝ)) + ((2 : ℝ) * F.u * dep) + F.ue + (F.ue * dep) +
          ((2 : ℝ) * F.u * (hi - lo)) + ((2 : ℝ) * F.u * tau * rd) + ((3 : ℝ) * F.u)) := by
      apply max_le
      · nlinarith
      · nlinarith
    linarith [le_trans hlow hm]
  · linarith [hup, p1, p2, p3, p4, p5, p6, hu0, hue0]

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ), 0 ≤ tau → ∀ (lo hi : ℝ) (X : List ℝ),
    X ≠ [] → (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree ℝ), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    (X.length : ℝ) * Real.exp (tau * (rdepth t : ℝ)) * (F.η + F.ηe) ≤ F.u →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D tau) (fmerge_a F tau) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((3 : ℝ) * ((F.u * (D : ℝ)) + ((2 : ℝ) * F.u * (t.depth : ℝ)) + F.ue + (F.ue * (t.depth : ℝ)) + ((2 : ℝ) * F.u * (hi - lo)) + ((2 : ℝ) * F.u * tau * (rdepth t : ℝ)) + ((3 : ℝ) * F.u))) := by
  exact fp_bound'

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxConditionalFp
