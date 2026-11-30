import FPStatements

namespace Discovery.FP.VarianceWelford

open Discovery Discovery.Library.VarianceWelford

-- helper lemmas here

theorem abs_map_sum_le {α : Type*} (l : List α) (g : α → ℝ) :
    |(l.map g).sum| ≤ (l.map (fun x => |g x|)).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.sum_cons, List.map_cons]; exact (abs_add_le _ _).trans (by linarith)

theorem sum_map_abs_nonneg {α : Type*} (l : List α) (g : α → ℝ) : 0 ≤ (l.map (fun x => |g x|)).sum :=
  List.sum_nonneg (by intro x hx; simp at hx; obtain ⟨y, _, rfl⟩ := hx; exact abs_nonneg _)

theorem fsum_tree_err (F : Rounding) (term : ℝ → ℝ → Prop) (g ε : ℝ → ℝ)
    (hε : ∀ x, 0 ≤ ε x)
    (hterm : ∀ x y, term x y → |y - g x| ≤ ε x) :
    ∀ (t : Tree ℝ) (w : ℝ), (∀ b ∈ t.leaves, ∃ x, b = [x]) →
      Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
      |w - (t.flat.map g).sum| ≤ ((1+F.u)^t.depth - 1) * (t.flat.map (fun x => |g x|)).sum
        + (1+F.u)^t.depth * (t.flat.map ε).sum := by
  intro t
  induction t with
  | leaf b =>
    intro w hl hev
    cases hev with
    | leaf h =>
      obtain ⟨x, hb, ht⟩ := h
      subst hb
      have := hterm x w ht
      simp [Tree.flat, Tree.depth]
      exact this
  | node l r ihl ihr =>
    intro w hl hev
    cases hev with
    | node hla hrc hadd =>
      rename_i a c
      have hl1 : ∀ b ∈ l.leaves, ∃ x, b = [x] := fun b hb => hl b (by simp [Tree.leaves, hb])
      have hr1 : ∀ b ∈ r.leaves, ∃ x, b = [x] := fun b hb => hl b (by simp [Tree.leaves, hb])
      have h1 := ihl a hl1 hla
      have h2 := ihr c hr1 hrc
      obtain ⟨δ, hδ, hw⟩ := hadd
      have hG1n := sum_map_abs_nonneg l.flat g
      have hG2n := sum_map_abs_nonneg r.flat g
      have hE1n : 0 ≤ (l.flat.map ε).sum := List.sum_nonneg (by intro x hx; simp at hx; obtain ⟨y, _, rfl⟩ := hx; exact hε _)
      have hE2n : 0 ≤ (r.flat.map ε).sum := List.sum_nonneg (by intro x hx; simp at hx; obtain ⟨y, _, rfl⟩ := hx; exact hε _)
      have hS1b := abs_map_sum_le l.flat g
      have hS2b := abs_map_sum_le r.flat g
      simp only [Tree.flat, Tree.depth, List.map_append, List.sum_append, pow_succ]
      generalize (l.flat.map g).sum = S1 at *
      generalize (r.flat.map g).sum = S2 at *
      generalize (l.flat.map (fun x => |g x|)).sum = G1 at *
      generalize (r.flat.map (fun x => |g x|)).sum = G2 at *
      generalize (l.flat.map ε).sum = E1 at *
      generalize (r.flat.map ε).sum = E2 at *
      have hu := F.hu
      have e1 : (1+F.u)^l.depth ≤ (1+F.u)^(max l.depth r.depth) :=
        pow_le_pow_right₀ (by linarith) (le_max_left _ _)
      have e2 : (1+F.u)^r.depth ≤ (1+F.u)^(max l.depth r.depth) :=
        pow_le_pow_right₀ (by linarith) (le_max_right _ _)
      have p1 : 1 ≤ (1+F.u)^l.depth := one_le_pow₀ (by linarith)
      have p2 : 1 ≤ (1+F.u)^r.depth := one_le_pow₀ (by linarith)
      have hP : 1 ≤ (1+F.u)^(max l.depth r.depth) := one_le_pow₀ (by linarith)
      generalize (1+F.u)^(max l.depth r.depth) = Pm at *
      generalize (1+F.u)^l.depth = P1 at *
      generalize (1+F.u)^r.depth = P2 at *
      have hb1 : |a - S1| ≤ (Pm - 1) * G1 + Pm * E1 := by
        calc |a - S1| ≤ (P1 - 1) * G1 + P1 * E1 := h1
          _ ≤ _ := by nlinarith
      have hb2 : |c - S2| ≤ (Pm - 1) * G2 + Pm * E2 := by
        calc |c - S2| ≤ (P2 - 1) * G2 + P2 * E2 := h2
          _ ≤ _ := by nlinarith
      have key : w - (S1 + S2) = (a + c - (S1 + S2)) * (1 + δ) + (S1 + S2) * δ := by rw [hw]; ring
      have hδ' := abs_le.mp hδ
      rw [key]
      have t1 : |(a + c - (S1 + S2)) * (1 + δ)| ≤ ((Pm - 1) * (G1+G2) + Pm * (E1+E2)) * (1 + F.u) := by
        rw [abs_mul]
        have : |1 + δ| ≤ 1 + F.u := by rw [abs_le]; constructor <;> linarith [hδ'.1, hδ'.2]
        have h3 : |a + c - (S1 + S2)| ≤ (Pm - 1) * (G1+G2) + Pm * (E1+E2) := by
          have : a + c - (S1 + S2) = (a - S1) + (c - S2) := by ring
          rw [this]; exact (abs_add_le _ _).trans (by linarith)
        exact mul_le_mul h3 this (abs_nonneg _) (by nlinarith)
      have t2 : |(S1 + S2) * δ| ≤ (G1 + G2) * F.u := by
        rw [abs_mul]
        exact mul_le_mul ((abs_add_le _ _).trans (by linarith)) hδ (abs_nonneg _) (by linarith)
      calc _ ≤ |(a + c - (S1 + S2)) * (1 + δ)| + |(S1 + S2) * δ| := abs_add_le _ _
        _ ≤ _ := by nlinarith
theorem prod_rel (u p c α : ℝ) (hu : 0 ≤ u) (hp : |p - 1| ≤ α) (hc : |c| ≤ u) :
    |p * (1 + c) - 1| ≤ (1 + α) * (1 + u) - 1 := by
  have h1 : p * (1 + c) - 1 = (p - 1) * (1 + c) + c := by ring
  have h2 : |1 + c| ≤ 1 + u := by
    rw [abs_le] at hc ⊢; constructor <;> linarith [hc.1, hc.2]
  have h3 : |(p - 1) * (1 + c)| ≤ α * (1 + u) := by
    rw [abs_mul]; exact mul_le_mul hp h2 (abs_nonneg _) ((abs_nonneg _).trans hp)
  rw [h1]
  calc _ ≤ |(p - 1) * (1 + c)| + |c| := abs_add_le _ _
    _ ≤ _ := by nlinarith

theorem three_rel (u a b c : ℝ) (hu : 0 ≤ u) (ha : |a| ≤ u) (hb : |b| ≤ u) (hc : |c| ≤ u) :
    |(1 + a) * (1 + b) * (1 + c) - 1| ≤ (1 + u) ^ 3 - 1 := by
  have h1 : |(1 + a) - 1| ≤ u := by simpa using ha
  have h2 := prod_rel u (1 + a) b u hu h1 hb
  have h3 := prod_rel u ((1 + a) * (1 + b)) c _ hu h2 hc
  calc _ ≤ _ := h3
    _ = _ := by ring

theorem sum_sq_shift (A : List ℝ) (c : ℝ) :
    (A.map fun x => (x - c) * (x - c)).sum = (A.map fun x => x * x).sum - 2 * c * A.sum + A.length * (c * c) := by
  induction A with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

theorem blk_n (A : List ℝ) : (A.map fun _ => (1 : ℝ)).sum = A.length := by simp

theorem abs_mean_le (A : List ℝ) (hA : A ≠ []) (M : ℝ) (hM : ∀ x ∈ A, |x| ≤ M) :
    |A.sum / A.length| ≤ M := by
  have hpos : (0 : ℝ) < A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
  have h1 : |A.sum| ≤ (A.map fun x => |x|).sum := by
    have := abs_map_sum_le A id
    simpa using this
  have h2 : (A.map fun x => |x|).sum ≤ (A.map fun _ => M).sum := by
    apply List.sum_le_sum
    intro x hx; exact hM x hx
  have h3 : (A.map fun _ => M).sum = A.length * M := by simp
  rw [h3] at h2
  linarith
theorem sum_abs_le (A : List ℝ) (M : ℝ) (hM : ∀ x ∈ A, |x| ≤ M) :
    (A.map fun x => |x|).sum ≤ A.length * M := by
  have h2 : (A.map fun x => |x|).sum ≤ (A.map fun _ => M).sum := by
    apply List.sum_le_sum
    intro x hx; exact hM x hx
  have h3 : (A.map fun _ => M).sum = A.length * M := by simp
  rw [h3] at h2
  exact h2

theorem sum_affine (A : List ℝ) (g : ℝ → ℝ) (a b : ℝ) :
    (A.map fun x => g x * a + b).sum = (A.map g).sum * a + A.length * b := by
  induction A with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

theorem sumsq_nonneg (A : List ℝ) (c : ℝ) : 0 ≤ (A.map fun x => (x - c) * (x - c)).sum :=
  List.sum_nonneg (by intro x hx; simp at hx; obtain ⟨y, _, rfl⟩ := hx; exact mul_self_nonneg _)

theorem leaf_inv (F : Rounding) (D : ℕ) (M : ℝ) (A : List ℝ) (hA : A ≠ [])
    (hM : ∀ x ∈ A, |x| ≤ M) (P0 ρ0 B0 : ℝ)
    (hP0 : ((1+F.u)^(D+1) - 1) * M + F.η ≤ P0)
    (hρ0 : (1+F.u)^(D+3) - 1 ≤ ρ0)
    (hB0 : (1+F.u)^(D+3) * P0^2 + (1+F.u)^D * F.η ≤ B0)
    (st : State_a) (h : fblock_a F D A st) :
    st.n = (block_a A).n ∧ |st.mu - (block_a A).mu| ≤ P0 ∧
      |st.q - (block_a A).q| ≤ ρ0 * (block_a A).q + (block_a A).n * B0 := by
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, h1, h2, hs2, hm3, h5, hs4, h7, hst⟩ := h
  have hu := F.hu
  have hη := F.hη
  have hNpos : (0 : ℝ) < A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  have hbn : (block_a A).n = A.length := by simp [block_a]
  have hbmu : (block_a A).mu = A.sum / A.length := by simp [block_a]
  have hbq : (block_a A).q = (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum := by
    simp [block_a]
  subst hst
  simp only [hbn, hbmu, hbq]
  rw [h2, h1] at hm3
  rw [h5] at hs4
  rw [h2, h1, h5, h7]
  have hm : |A.sum / A.length| ≤ M := abs_mean_le A hA M hM
  have hM0 : 0 ≤ M := (abs_nonneg _).trans hm
  have hpow1 : 1 ≤ (1 + F.u) := by linarith
  have hT1 : 1 ≤ (1+F.u)^D := one_le_pow₀ hpow1
  -- mean
  obtain ⟨t, hflat, hleaves, hdepth, hev⟩ := hs2
  have e2 := fsum_tree_err F (fun x y => y = x) id (fun _ => 0) (fun _ => le_refl _)
    (by intro x y hy; simp [hy]) t r2 hleaves hev
  rw [hflat] at e2
  simp only [id, List.map_id, List.map_id', List.map_const', List.sum_replicate, smul_zero, mul_zero, add_zero] at e2
  have hpd : (1+F.u)^t.depth ≤ (1+F.u)^D := pow_le_pow_right₀ hpow1 hdepth
  have hsa := sum_abs_le A M hM
  have e2' : |r2 - A.sum| ≤ ((1+F.u)^D - 1) * (A.length * M) := by
    refine e2.trans ?_
    have h0 : 0 ≤ (1+F.u)^t.depth - 1 := by
      have := one_le_pow₀ (n := t.depth) hpow1; linarith
    calc ((1+F.u)^t.depth - 1) * (A.map fun x => |x|).sum ≤ ((1+F.u)^t.depth - 1) * (A.length * M) :=
          mul_le_mul_of_nonneg_left hsa h0
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  obtain ⟨δ, e, hδ, he, hr3, -⟩ := hm3
  have hq1 : |r2 / A.length - A.sum / A.length| ≤ ((1+F.u)^D - 1) * M := by
    have : r2 / A.length - A.sum / A.length = (r2 - A.sum) / A.length := by ring
    rw [this, abs_div, abs_of_pos hNpos, div_le_iff₀ hNpos]
    nlinarith
  have hmean : |r3 - A.sum / A.length| ≤ P0 := by
    have key : r3 - A.sum / A.length = (r2 / A.length - A.sum / A.length) * (1 + δ)
        + (A.sum / A.length) * δ + e := by rw [hr3]; ring
    rw [key]
    have h1' : |1 + δ| ≤ 1 + F.u := by
      rw [abs_le] at hδ ⊢; constructor <;> linarith [hδ.1, hδ.2]
    have t1 : |(r2 / A.length - A.sum / A.length) * (1 + δ)| ≤ ((1+F.u)^D - 1) * M * (1 + F.u) := by
      rw [abs_mul]; exact mul_le_mul hq1 h1' (abs_nonneg _) (by nlinarith)
    have t2 : |(A.sum / A.length) * δ| ≤ M * F.u := by
      rw [abs_mul]; exact mul_le_mul hm hδ (abs_nonneg _) hM0
    calc _ ≤ |(r2 / A.length - A.sum / A.length) * (1 + δ) + (A.sum / A.length) * δ| + |e| := abs_add_le _ _
      _ ≤ |(r2 / A.length - A.sum / A.length) * (1 + δ)| + |(A.sum / A.length) * δ| + |e| := by
          linarith [abs_add_le ((r2 / A.length - A.sum / A.length) * (1 + δ)) ((A.sum / A.length) * δ)]
      _ ≤ _ := by
          have : (1 + F.u) ^ (D + 1) = (1 + F.u) ^ D * (1 + F.u) := pow_succ _ _
          rw [this] at hP0
          nlinarith
  refine ⟨rfl, hmean, ?_⟩
  -- quadratic
  obtain ⟨t2, hflat2, hleaves2, hdepth2, hev2⟩ := hs4
  have hθ3 : 0 ≤ (1 + F.u)^3 - 1 := by
    have := one_le_pow₀ (n := 3) hpow1; linarith
  have e4 := fsum_tree_err F
    (fun x y => ∃ q1 q2 q3, F.add (x - r3) q1 ∧ F.add (x - r3) q2 ∧ F.mul (q1 * q2) q3 ∧ y = q3)
    (fun x => (x - r3) * (x - r3)) (fun x => (x - r3) * (x - r3) * ((1 + F.u)^3 - 1) + F.η)
    (fun x => by have := mul_self_nonneg (x - r3); positivity)
    (by
      intro x y ⟨q1, q2, q3, ha1, ha2, hmul, hy⟩
      obtain ⟨δ1, hδ1, hq1⟩ := ha1
      obtain ⟨δ2, hδ2, hq2⟩ := ha2
      obtain ⟨δ3, e3, hδ3, he3, hq3, -⟩ := hmul
      have key : y - (x - r3) * (x - r3) = (x - r3) * (x - r3) * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1) + e3 := by
        rw [hy, hq3, hq1, hq2]; ring
      rw [key]
      have h3 := three_rel F.u δ1 δ2 δ3 hu hδ1 hδ2 hδ3
      calc _ ≤ |(x - r3) * (x - r3) * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1)| + |e3| := abs_add_le _ _
        _ ≤ _ := by
          rw [abs_mul, abs_of_nonneg (mul_self_nonneg (x - r3))]
          have := mul_le_mul_of_nonneg_left h3 (mul_self_nonneg (x - r3))
          linarith)
    t2 r4 hleaves2 hev2
  rw [hflat2] at e4
  have hS0 := sumsq_nonneg A r3
  have habs : (A.map fun x => |(x - r3) * (x - r3)|) = A.map fun x => (x - r3) * (x - r3) :=
    List.map_congr_left (fun x _ => abs_of_nonneg (mul_self_nonneg _))
  rw [habs, sum_affine A (fun x => (x - r3) * (x - r3)) ((1 + F.u)^3 - 1) F.η] at e4
  generalize hS : (A.map fun x => (x - r3) * (x - r3)).sum = S at *
  have hpd2 : (1+F.u)^t2.depth ≤ (1+F.u)^D := pow_le_pow_right₀ hpow1 hdepth2
  have hT2 : 1 ≤ (1+F.u)^t2.depth := one_le_pow₀ hpow1
  have hNη : 0 ≤ (A.length : ℝ) * F.η := by positivity
  have e5 : |r4 - S| ≤ ((1 + F.u)^(D+3) - 1) * S + (1 + F.u)^D * (A.length * F.η) := by
    refine e4.trans ?_
    have hp3 : (1 + F.u)^(D+3) = (1+F.u)^D * (1+F.u)^3 := pow_add _ _ _
    rw [hp3]
    have hT3 : (0:ℝ) ≤ (1 + F.u)^3 := by positivity
    have ha := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hpd2 hT3) hS0
    have hb := mul_le_mul_of_nonneg_right hpd2 hNη
    linarith
  -- relate S and Q
  have hQ := sumsq_nonneg A (A.sum / A.length)
  have hS1 := sum_sq_shift A r3
  have hQ1 := sum_sq_shift A (A.sum / A.length)
  have hX : A.sum = A.length * (A.sum / A.length) := by field_simp
  have hSQ : S - (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum
      = A.length * ((r3 - A.sum / A.length) * (r3 - A.sum / A.length)) := by
    rw [← hS, hS1, hQ1]
    generalize A.sum / A.length = m at *
    generalize A.sum = X at *
    linear_combination (-2 * (r3 - m)) * hX
  generalize (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum = Q at *
  have he2 : (r3 - A.sum / A.length) * (r3 - A.sum / A.length) ≤ P0 * P0 := by
    calc (r3 - A.sum / A.length) * (r3 - A.sum / A.length)
        = |r3 - A.sum / A.length| * |r3 - A.sum / A.length| := (abs_mul_abs_self _).symm
      _ ≤ P0 * P0 := mul_le_mul hmean hmean (abs_nonneg _) ((abs_nonneg _).trans hmean)
  have hθ : 0 ≤ (1 + F.u)^(D+3) - 1 := by
    have := one_le_pow₀ (n := D+3) hpow1; linarith
  have hS' : S = Q + A.length * ((r3 - A.sum / A.length) * (r3 - A.sum / A.length)) := by linarith
  have hfin : |r4 - Q| ≤ |r4 - S| + |S - Q| := abs_sub_le _ _ _
  have hSQ' : |S - Q| = A.length * ((r3 - A.sum / A.length) * (r3 - A.sum / A.length)) := by
    rw [hSQ]; exact abs_of_nonneg (mul_nonneg hNpos.le (mul_self_nonneg _))
  have hN1 := mul_le_mul_of_nonneg_left he2 hNpos.le
  have hρQ := mul_le_mul_of_nonneg_right hρ0 hQ
  have hθe := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left he2 hNpos.le) hθ
  have hθS : ((1 + F.u)^(D+3) - 1) * S = ((1 + F.u)^(D+3) - 1) * Q
      + ((1 + F.u)^(D+3) - 1) * (A.length * ((r3 - A.sum / A.length) * (r3 - A.sum / A.length))) := by
    rw [hS']; ring
  have hB := mul_le_mul_of_nonneg_left hB0 hNpos.le
  have hB' : (A.length : ℝ) * (((1 + F.u)^(D+3) - 1) * (P0 * P0)) + (A.length : ℝ) * (P0 * P0)
      + (1 + F.u)^D * (A.length * F.η) ≤ A.length * B0 := by
    have hid : (A.length : ℝ) * (((1 + F.u)^(D+3) - 1) * (P0 * P0)) + (A.length : ℝ) * (P0 * P0)
      + (1 + F.u)^D * (A.length * F.η) = A.length * ((1 + F.u)^(D+3) * P0^2 + (1 + F.u)^D * F.η) := by ring
    rw [hid]; exact hB
  linarith
theorem abs_one_add_le (u δ : ℝ) (h : |δ| ≤ u) : |1 + δ| ≤ 1 + u := by
  rw [abs_le] at h ⊢; constructor <;> linarith [h.1, h.2]

theorem mean_merge (F : Rounding) (N1 N2 m1 m2 mu1 mu2 P M W r1 r2 r3 r4 : ℝ)
    (hN1 : 0 < N1) (hN2 : 0 < N2)
    (h1 : |mu1 - m1| ≤ P) (h2 : |mu2 - m2| ≤ P)
    (hd : |m2 - m1| ≤ W)
    (hm : |m1 + (m2 - m1) * (N2 / (N1 + N2))| ≤ M)
    (ha1 : F.add (mu2 - mu1) r1) (hm2 : F.mul (N2 / (N1 + N2)) r2)
    (hm3 : F.mul (r1 * r2) r3) (ha4 : F.add (mu1 + r3) r4) :
    |r4 - (m1 + (m2 - m1) * (N2 / (N1 + N2)))| ≤
      (1 + F.u) * (P + (W + 2 * P) * (((1 + F.u)^3 - 1) + (1 + F.u)^2 * F.η) + F.η) + F.u * M := by
  have hu := F.hu
  have hη := F.hη
  obtain ⟨δ1, hδ1, hr1⟩ := ha1
  obtain ⟨δ2, e2, hδ2, he2, hr2, -⟩ := hm2
  obtain ⟨δ3, e3, hδ3, he3, hr3, -⟩ := hm3
  obtain ⟨δ4, hδ4, hr4⟩ := ha4
  set f := N2 / (N1 + N2) with hf
  have hf0 : 0 ≤ f := by positivity
  have hf1 : f ≤ 1 := by rw [hf, div_le_one (by positivity)]; linarith
  have hP : 0 ≤ P := (abs_nonneg _).trans h1
  have hW : 0 ≤ W := (abs_nonneg _).trans hd
  have hY0 : 0 ≤ W + 2 * P := by linarith
  have hY : |mu2 - mu1| ≤ W + 2 * P := by
    have : mu2 - mu1 = (m2 - m1) + ((mu2 - m2) - (mu1 - m1)) := by ring
    rw [this]
    calc _ ≤ |m2 - m1| + |(mu2 - m2) - (mu1 - m1)| := abs_add_le _ _
      _ ≤ _ := by
        have := abs_sub (mu2 - m2) (mu1 - m1)
        linarith
  have hθ3 : 0 ≤ (1 + F.u)^3 - 1 := by
    have := one_le_pow₀ (n := 3) (show (1:ℝ) ≤ 1 + F.u by linarith); linarith
  set Δ := mu2 - mu1 with hΔ
  have c1 := abs_one_add_le F.u δ1 hδ1
  have c3 := abs_one_add_le F.u δ3 hδ3
  have hc : |(1 + δ1) * (1 + δ3)| ≤ (1 + F.u)^2 := by
    rw [abs_mul]; calc _ ≤ (1 + F.u) * (1 + F.u) := mul_le_mul c1 c3 (abs_nonneg _) (by linarith)
      _ = _ := by ring
  have h3rel := three_rel F.u δ1 δ2 δ3 hu hδ1 hδ2 hδ3
  have key : r3 - f * Δ = Δ * f * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1) + Δ * ((1 + δ1) * (1 + δ3)) * e2 + e3 := by
    rw [hr3, hr1, hr2]; ring
  have hX : |r3 - f * Δ| ≤ (W + 2 * P) * (((1 + F.u)^3 - 1) + (1 + F.u)^2 * F.η) + F.η := by
    rw [key]
    have t1 : |Δ * f * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1)| ≤ (W + 2 * P) * ((1 + F.u)^3 - 1) := by
      rw [abs_mul, abs_mul, abs_of_nonneg hf0]
      have : |Δ| * f ≤ W + 2 * P :=
        (mul_le_mul_of_nonneg_left hf1 (abs_nonneg _)).trans (by linarith)
      calc _ ≤ (W + 2 * P) * |(1 + δ1) * (1 + δ2) * (1 + δ3) - 1| :=
            mul_le_mul this le_rfl (abs_nonneg _) (by linarith)
        _ ≤ _ := mul_le_mul_of_nonneg_left h3rel (by linarith)
    have t2 : |Δ * ((1 + δ1) * (1 + δ3)) * e2| ≤ (W + 2 * P) * ((1 + F.u)^2 * F.η) := by
      rw [abs_mul, abs_mul]
      calc _ ≤ (W + 2 * P) * (1 + F.u)^2 * F.η :=
            mul_le_mul (mul_le_mul hY hc (abs_nonneg _) (by linarith)) he2 (abs_nonneg _) (mul_nonneg hY0 (by positivity))
        _ = _ := by ring
    calc _ ≤ |Δ * f * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1) + Δ * ((1 + δ1) * (1 + δ3)) * e2| + |e3| := abs_add_le _ _
      _ ≤ |Δ * f * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1)| + |Δ * ((1 + δ1) * (1 + δ3)) * e2| + |e3| := by
          linarith [abs_add_le (Δ * f * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1)) (Δ * ((1 + δ1) * (1 + δ3)) * e2)]
      _ ≤ _ := by linarith
  have hcomb : |mu1 + f * Δ - (m1 + (m2 - m1) * f)| ≤ P := by
    have : mu1 + f * Δ - (m1 + (m2 - m1) * f) = (1 - f) * (mu1 - m1) + f * (mu2 - m2) := by
      rw [hΔ]; ring
    rw [this]
    calc _ ≤ |(1 - f) * (mu1 - m1)| + |f * (mu2 - m2)| := abs_add_le _ _
      _ ≤ (1 - f) * P + f * P := by
          rw [abs_mul, abs_mul, abs_of_nonneg hf0, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - f)]
          exact add_le_add (mul_le_mul_of_nonneg_left h1 (by linarith)) (mul_le_mul_of_nonneg_left h2 hf0)
      _ = P := by ring
  have hr3' : |mu1 + r3 - (m1 + (m2 - m1) * f)| ≤ P + ((W + 2 * P) * (((1 + F.u)^3 - 1) + (1 + F.u)^2 * F.η) + F.η) := by
    have : mu1 + r3 - (m1 + (m2 - m1) * f) = (mu1 + f * Δ - (m1 + (m2 - m1) * f)) + (r3 - f * Δ) := by ring
    rw [this]
    exact (abs_add_le _ _).trans (add_le_add hcomb hX)
  have key4 : r4 - (m1 + (m2 - m1) * f) = (mu1 + r3 - (m1 + (m2 - m1) * f)) * (1 + δ4) + (m1 + (m2 - m1) * f) * δ4 := by
    rw [hr4]; ring
  rw [key4]
  have c4 := abs_one_add_le F.u δ4 hδ4
  have s1 := mul_le_mul hr3' c4 (abs_nonneg _) (by
    have := abs_nonneg (mu1 + r3 - (m1 + (m2 - m1) * f)); linarith [hr3'])
  have s2 := mul_le_mul hm hδ4 (abs_nonneg _) ((abs_nonneg _).trans hm)
  calc _ ≤ |(mu1 + r3 - (m1 + (m2 - m1) * f)) * (1 + δ4)| + |(m1 + (m2 - m1) * f) * δ4| := abs_add_le _ _
    _ ≤ _ := by rw [abs_mul, abs_mul]; linarith
theorem two_rel (u a b : ℝ) (hu : 0 ≤ u) (ha : |a| ≤ u) (hb : |b| ≤ u) :
    |(1 + a) * (1 + b) - 1| ≤ (1 + u) ^ 2 - 1 := by
  have h1 : |(1 + a) - 1| ≤ u := by simpa using ha
  have h2 := prod_rel u (1 + a) b u hu h1 hb
  calc _ ≤ _ := h2
    _ = _ := by ring

theorem q_r8 (F : Rounding) (n1 n2 r7 r8 : ℝ) (hn1 : 1 ≤ n1) (hn2 : 1 ≤ n2)
    (h7 : F.mul (n1 * n2) r7) (h8 : F.mul (r7 / (n1 + n2)) r8) :
    |r8 - n1 * n2 / (n1 + n2)| ≤ n1 * n2 / (n1 + n2) * ((1 + F.u)^2 - 1) + 2 * F.η := by
  have hu := F.hu
  have hη := F.hη
  obtain ⟨δ7, e7, hδ7, he7, hr7, -⟩ := h7
  obtain ⟨δ8, e8, hδ8, he8, hr8, -⟩ := h8
  have hN : 2 ≤ n1 + n2 := by linarith
  have hNp : 0 < n1 + n2 := by linarith
  set g := n1 * n2 / (n1 + n2) with hg
  have hg0 : 0 ≤ g := by positivity
  have key : r8 - g = g * ((1 + δ7) * (1 + δ8) - 1) + e7 / (n1 + n2) * (1 + δ8) + e8 := by
    rw [hr8, hr7, hg]; field_simp; ring
  rw [key]
  have t1 : |g * ((1 + δ7) * (1 + δ8) - 1)| ≤ g * ((1 + F.u)^2 - 1) := by
    rw [abs_mul, abs_of_nonneg hg0]
    exact mul_le_mul_of_nonneg_left (two_rel F.u δ7 δ8 hu hδ7 hδ8) hg0
  have t2 : |e7 / (n1 + n2) * (1 + δ8)| ≤ F.η := by
    rw [abs_mul, abs_div, abs_of_pos hNp]
    have c8 := abs_one_add_le F.u δ8 hδ8
    have h1 : |e7| / (n1 + n2) ≤ F.η / 2 := by
      rw [div_le_iff₀ hNp]; nlinarith
    have h2 : F.η / 2 * (1 + F.u) ≤ F.η := by
      have : F.u ≤ 1 := F.hu1.le
      nlinarith
    calc _ ≤ F.η / 2 * (1 + F.u) := mul_le_mul h1 c8 (abs_nonneg _) (by linarith)
      _ ≤ _ := h2
  calc _ ≤ |g * ((1 + δ7) * (1 + δ8) - 1) + e7 / (n1 + n2) * (1 + δ8)| + |e8| := abs_add_le _ _
    _ ≤ |g * ((1 + δ7) * (1 + δ8) - 1)| + |e7 / (n1 + n2) * (1 + δ8)| + |e8| := by
        linarith [abs_add_le (g * ((1 + δ7) * (1 + δ8) - 1)) (e7 / (n1 + n2) * (1 + δ8))]
    _ ≤ _ := by linarith

theorem q_r9 (F : Rounding) (d r5 r6 r9 : ℝ)
    (h5 : F.add d r5) (h6 : F.add d r6) (h9 : F.mul (r5 * r6) r9) :
    |r9 - d * d| ≤ d * d * ((1 + F.u)^3 - 1) + F.η := by
  have hu := F.hu
  obtain ⟨δ5, hδ5, hr5⟩ := h5
  obtain ⟨δ6, hδ6, hr6⟩ := h6
  obtain ⟨δ9, e9, hδ9, he9, hr9, -⟩ := h9
  have key : r9 - d * d = d * d * ((1 + δ5) * (1 + δ6) * (1 + δ9) - 1) + e9 := by
    rw [hr9, hr5, hr6]; ring
  rw [key]
  have h3 := three_rel F.u δ5 δ6 δ9 hu hδ5 hδ6 hδ9
  calc _ ≤ |d * d * ((1 + δ5) * (1 + δ6) * (1 + δ9) - 1)| + |e9| := abs_add_le _ _
    _ ≤ _ := by
      rw [abs_mul, abs_of_nonneg (mul_self_nonneg d)]
      have := mul_le_mul_of_nonneg_left h3 (mul_self_nonneg d)
      linarith

theorem q_r10 (F : Rounding) (Z0 g r8 r9 r10 : ℝ) (hZ0 : 0 ≤ Z0) (hg : 0 ≤ g)
    (h8 : |r8 - g| ≤ g * ((1 + F.u)^2 - 1) + 2 * F.η)
    (h9 : |r9 - Z0| ≤ Z0 * ((1 + F.u)^3 - 1) + F.η)
    (h10 : F.mul (r9 * r8) r10) :
    |r10 - Z0 * g| ≤ Z0 * g * ((1 + F.u)^6 - 1) +
      ((1 + F.u) * (2 * F.η * (1 + F.u)^3 * Z0 + F.η * (1 + F.u)^2 * g + 2 * F.η^2) + F.η) := by
  have hu := F.hu
  have hη := F.hη
  obtain ⟨δ10, e10, hδ10, he10, hr10, -⟩ := h10
  have hθ2 : 0 ≤ (1 + F.u)^2 - 1 := by
    have := one_le_pow₀ (n := 2) (show (1:ℝ) ≤ 1 + F.u by linarith); linarith
  have hθ3 : 0 ≤ (1 + F.u)^3 - 1 := by
    have := one_le_pow₀ (n := 3) (show (1:ℝ) ≤ 1 + F.u by linarith); linarith
  have hr9 : |r9| ≤ Z0 * (1 + F.u)^3 + F.η := by
    have : |r9| ≤ |r9 - Z0| + |Z0| := by
      have := abs_add_le (r9 - Z0) Z0; simpa using this
    rw [abs_of_nonneg hZ0] at this
    nlinarith
  have key : r9 * r8 - Z0 * g = r9 * (r8 - g) + g * (r9 - Z0) := by ring
  have hb : |r9 * r8 - Z0 * g| ≤ (Z0 * (1 + F.u)^3 + F.η) * (g * ((1 + F.u)^2 - 1) + 2 * F.η)
      + g * (Z0 * ((1 + F.u)^3 - 1) + F.η) := by
    rw [key]
    calc _ ≤ |r9 * (r8 - g)| + |g * (r9 - Z0)| := abs_add_le _ _
      _ ≤ _ := by
        rw [abs_mul, abs_mul, abs_of_nonneg hg]
        have a1 : |r9| * |r8 - g| ≤ (Z0 * (1 + F.u)^3 + F.η) * (g * ((1 + F.u)^2 - 1) + 2 * F.η) :=
          mul_le_mul hr9 h8 (abs_nonneg _) (by positivity)
        have a2 : g * |r9 - Z0| ≤ g * (Z0 * ((1 + F.u)^3 - 1) + F.η) := mul_le_mul_of_nonneg_left h9 hg
        linarith
  have key2 : r10 - Z0 * g = (r9 * r8 - Z0 * g) * (1 + δ10) + Z0 * g * δ10 + e10 := by
    rw [hr10]; ring
  rw [key2]
  have c10 := abs_one_add_le F.u δ10 hδ10
  have s1 := mul_le_mul hb c10 (abs_nonneg _) (by positivity)
  have s2 := mul_le_mul (le_refl (Z0 * g)) hδ10 (abs_nonneg _) (by positivity)
  calc _ ≤ |(r9 * r8 - Z0 * g) * (1 + δ10) + Z0 * g * δ10| + |e10| := abs_add_le _ _
    _ ≤ |(r9 * r8 - Z0 * g) * (1 + δ10)| + |Z0 * g * δ10| + |e10| := by
        linarith [abs_add_le ((r9 * r8 - Z0 * g) * (1 + δ10)) (Z0 * g * δ10)]
    _ ≤ _ := by
        rw [abs_mul, abs_mul, abs_of_nonneg (mul_nonneg hZ0 hg)]
        have : (1 + F.u) ^ 6 - 1 = (1 + F.u) * (((1 + F.u) ^ 3) * ((1 + F.u) ^ 2 - 1) + ((1 + F.u) ^ 3 - 1)) + F.u := by ring
        nlinarith
theorem q_r10' (F : Rounding) (Z0 g r8 r9 r10 : ℝ) (hZ0 : 0 ≤ Z0) (hg : 0 ≤ g) (hg2 : 1 / 2 ≤ g)
    (h8 : |r8 - g| ≤ g * ((1 + F.u)^2 - 1) + 2 * F.η)
    (h9 : |r9 - Z0| ≤ Z0 * ((1 + F.u)^3 - 1) + F.η)
    (h10 : F.mul (r9 * r8) r10) :
    |r10 - Z0 * g| ≤ Z0 * g * ((1 + F.u)^6 - 1 + 4 * F.η * (1 + F.u)^4) +
      ((1 + F.u) * (F.η * (1 + F.u)^2 * g + 2 * F.η^2) + F.η) := by
  have hu := F.hu
  have hη := F.hη
  have h := q_r10 F Z0 g r8 r9 r10 hZ0 hg h8 h9 h10
  have hp4 : 0 ≤ (1 + F.u)^4 := by positivity
  have h1 : 0 ≤ F.η * (1 + F.u)^4 * Z0 * (2 * g - 1) :=
    mul_nonneg (mul_nonneg (mul_nonneg hη hp4) hZ0) (by linarith)
  have e : (1 + F.u) * (2 * F.η * (1 + F.u)^3 * Z0 + F.η * (1 + F.u)^2 * g + 2 * F.η^2) =
      2 * F.η * (1 + F.u)^4 * Z0 + (1 + F.u) * (F.η * (1 + F.u)^2 * g + 2 * F.η^2) := by ring
  nlinarith [h, h1, e]

theorem abs10_bound (u η n1 n2 : ℝ) (hu : 0 ≤ u) (hη : 0 ≤ η) (hu1 : u ≤ 1/256) (hη1 : η ≤ 1/256)
    (hn1 : 1 ≤ n1) (hn2 : 1 ≤ n2) :
    (1 + u) * (η * (1 + u)^2 * (n1 * n2 / (n1 + n2)) + 2 * η^2) + η ≤ (n1 + n2) * η := by
  have hNp : 0 < n1 + n2 := by linarith
  have hN : 2 ≤ n1 + n2 := by linarith
  have hg : n1 * n2 / (n1 + n2) ≤ (n1 + n2) / 4 := by
    rw [div_le_div_iff₀ hNp (by norm_num)]; nlinarith [sq_nonneg (n1 - n2)]
  have hg0 : 0 ≤ n1 * n2 / (n1 + n2) := by positivity
  have hp3 : (1 + u)^3 ≤ 1.02 := by
    have : (1 + u)^3 ≤ (1 + 1/256)^3 := pow_le_pow_left₀ (by linarith) (by linarith) 3
    norm_num at this ⊢; linarith
  have hp0 : 0 ≤ (1 + u)^3 := by positivity
  have h2 : (1 + u) * (η * (1 + u)^2 * (n1 * n2 / (n1 + n2))) ≤ (n1 + n2) * η / 4 * 1.02 := by
    have : (1 + u) * (η * (1 + u)^2 * (n1 * n2 / (n1 + n2))) = (η * (1 + u)^3) * (n1 * n2 / (n1 + n2)) := by ring
    rw [this]
    calc _ ≤ (η * 1.02) * ((n1 + n2) / 4) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hp3 hη) hg hg0 (by positivity)
      _ = _ := by ring
  have h3 : (1 + u) * (2 * η^2) ≤ (n1 + n2) * η * (1/256 * 1.01) := by
    nlinarith [mul_nonneg hη hη, mul_le_mul_of_nonneg_left hη1 hη]
  have h4 : η ≤ (n1 + n2) * η / 2 := by nlinarith
  nlinarith [h2, h3, h4, mul_nonneg hη hNp.le]

theorem q_merge (F : Rounding) (n1 n2 q1 q2 Qa Qb ρ B ρ' d r5 r6 r7 r8 r9 r10 r11 r12 : ℝ)
    (hn1 : 1 ≤ n1) (hn2 : 1 ≤ n2) (hu1 : F.u ≤ 1/256) (hη1 : F.η ≤ 1/256)
    (hQa : 0 ≤ Qa) (hQb : 0 ≤ Qb) (hρ : 0 ≤ ρ)
    (hρ1 : (1 + F.u)^2 * ρ + 2 * F.u + F.u^2 ≤ ρ')
    (hρ2 : (1 + F.u)^7 - 1 + 4 * F.η * (1 + F.u)^5 ≤ ρ')
    (hq1 : |q1 - Qa| ≤ ρ * Qa + n1 * B) (hq2 : |q2 - Qb| ≤ ρ * Qb + n2 * B)
    (h5 : F.add d r5) (h6 : F.add d r6) (h7 : F.mul (n1 * n2) r7) (h8 : F.mul (r7 / (n1 + n2)) r8)
    (h9 : F.mul (r5 * r6) r9) (h10 : F.mul (r9 * r8) r10)
    (h11 : F.add (q1 + q2) r11) (h12 : F.add (r11 + r10) r12) :
    |r12 - (Qa + Qb + d * d * (n1 * n2 / (n1 + n2)))| ≤
      ρ' * (Qa + Qb + d * d * (n1 * n2 / (n1 + n2)))
      + (n1 + n2) * ((1 + F.u)^2 * B + (1 + F.u) * F.η) := by
  have hu := F.hu
  have hη := F.hη
  have hNp : 0 < n1 + n2 := by linarith
  have hg0 : 0 ≤ n1 * n2 / (n1 + n2) := by positivity
  have hg2 : 1 / 2 ≤ n1 * n2 / (n1 + n2) := by
    rw [le_div_iff₀ hNp]; nlinarith
  set g := n1 * n2 / (n1 + n2) with hg
  have b8 := q_r8 F n1 n2 r7 r8 hn1 hn2 h7 h8
  have b9 := q_r9 F d r5 r6 r9 h5 h6 h9
  have b10 := q_r10' F (d * d) g r8 r9 r10 (mul_self_nonneg d) hg0 hg2 b8 b9 h10
  have b10' := abs10_bound F.u F.η n1 n2 hu hη hu1 hη1 hn1 hn2
  obtain ⟨δ11, hδ11, hr11⟩ := h11
  obtain ⟨δ12, hδ12, hr12⟩ := h12
  have hS : 0 ≤ Qa + Qb := by linarith
  have hZ : 0 ≤ d * d * g := mul_nonneg (mul_self_nonneg d) hg0
  have a1 : |r11 - (Qa + Qb)| ≤ ((1 + F.u) * ρ + F.u) * (Qa + Qb) + (1 + F.u) * ((n1 + n2) * B) := by
    have key : r11 - (Qa + Qb) = (q1 + q2 - (Qa + Qb)) * (1 + δ11) + (Qa + Qb) * δ11 := by rw [hr11]; ring
    rw [key]
    have e1 : |q1 + q2 - (Qa + Qb)| ≤ ρ * (Qa + Qb) + (n1 + n2) * B := by
      have : q1 + q2 - (Qa + Qb) = (q1 - Qa) + (q2 - Qb) := by ring
      rw [this]; exact (abs_add_le _ _).trans (by linarith)
    have c := abs_one_add_le F.u δ11 hδ11
    have s1 := mul_le_mul e1 c (abs_nonneg _) (by
      have := abs_nonneg (q1 + q2 - (Qa + Qb)); linarith)
    have s2 := mul_le_mul (le_refl (Qa + Qb)) hδ11 (abs_nonneg _) hS
    calc _ ≤ |(q1 + q2 - (Qa + Qb)) * (1 + δ11)| + |(Qa + Qb) * δ11| := abs_add_le _ _
      _ ≤ _ := by
        rw [abs_mul, abs_mul, abs_of_nonneg hS]
        linarith
  have a2 : |r12 - ((Qa + Qb) + d * d * g)| ≤
      (1 + F.u) * (|r11 - (Qa + Qb)| + |r10 - d * d * g|) + F.u * ((Qa + Qb) + d * d * g) := by
    have key : r12 - ((Qa + Qb) + d * d * g) =
        ((r11 - (Qa + Qb)) + (r10 - d * d * g)) * (1 + δ12) + ((Qa + Qb) + d * d * g) * δ12 := by
      rw [hr12]; ring
    rw [key]
    have c := abs_one_add_le F.u δ12 hδ12
    have e1 : |(r11 - (Qa + Qb)) + (r10 - d * d * g)| ≤ |r11 - (Qa + Qb)| + |r10 - d * d * g| := abs_add_le _ _
    have s1 := mul_le_mul e1 c (abs_nonneg _) (by positivity)
    have s2 := mul_le_mul (le_refl ((Qa + Qb) + d * d * g)) hδ12 (abs_nonneg _) (add_nonneg hS hZ)
    calc _ ≤ |((r11 - (Qa + Qb)) + (r10 - d * d * g)) * (1 + δ12)| + |((Qa + Qb) + d * d * g) * δ12| := abs_add_le _ _
      _ ≤ _ := by
        rw [abs_mul, abs_mul, abs_of_nonneg (add_nonneg hS hZ)]
        linarith
  have hr10 : |r10 - d * d * g| ≤ d * d * g * ((1 + F.u)^6 - 1 + 4 * F.η * (1 + F.u)^4) + (n1 + n2) * F.η :=
    b10.trans (by linarith)
  have hfin : (1 + F.u) * (((1 + F.u) * ρ + F.u) * (Qa + Qb) + (1 + F.u) * ((n1 + n2) * B)
      + (d * d * g * ((1 + F.u)^6 - 1 + 4 * F.η * (1 + F.u)^4) + (n1 + n2) * F.η))
      + F.u * ((Qa + Qb) + d * d * g) ≤
      ρ' * (Qa + Qb + d * d * g)
      + (n1 + n2) * ((1 + F.u)^2 * B + (1 + F.u) * F.η) := by
    have h1 := mul_le_mul_of_nonneg_left hρ1 hS
    have h2 := mul_le_mul_of_nonneg_left hρ2 hZ
    linarith
  calc _ ≤ _ := a2
    _ ≤ (1 + F.u) * (((1 + F.u) * ρ + F.u) * (Qa + Qb) + (1 + F.u) * ((n1 + n2) * B)
      + (d * d * g * ((1 + F.u)^6 - 1 + 4 * F.η * (1 + F.u)^4) + (n1 + n2) * F.η))
      + F.u * ((Qa + Qb) + d * d * g) := by
        have := mul_le_mul_of_nonneg_left (add_le_add a1 hr10) (show (0:ℝ) ≤ 1 + F.u by linarith)
        linarith
    _ ≤ _ := hfin
theorem sqrt_sum3 (x1 x2 x3 y1 y2 y3 : ℝ) :
    (Real.sqrt (x1^2 + x2^2 + x3^2) - Real.sqrt (y1^2 + y2^2 + y3^2))^2
      ≤ (x1 - y1)^2 + (x2 - y2)^2 + (x3 - y3)^2 := by
  have hX : 0 ≤ x1^2 + x2^2 + x3^2 := by positivity
  have hY : 0 ≤ y1^2 + y2^2 + y3^2 := by positivity
  have hCS : (x1*y1 + x2*y2 + x3*y3)^2 ≤ (x1^2 + x2^2 + x3^2) * (y1^2 + y2^2 + y3^2) := by
    nlinarith [sq_nonneg (x1*y2 - x2*y1), sq_nonneg (x1*y3 - x3*y1), sq_nonneg (x2*y3 - x3*y2)]
  have h1 := Real.le_sqrt_of_sq_le hCS
  rw [Real.sqrt_mul hX] at h1
  have h2 := Real.sq_sqrt hX
  have h3 := Real.sq_sqrt hY
  nlinarith

theorem weighted_sq (n1 n2 e1 e2 : ℝ) (hn1 : 0 < n1) (hn2 : 0 < n2) :
    (e2 - e1)^2 * (n1 * n2 / (n1 + n2)) ≤ n1 * e1^2 + n2 * e2^2 := by
  have hN : 0 < n1 + n2 := by linarith
  rw [← mul_div_assoc, div_le_iff₀ hN]
  nlinarith [sq_nonneg (n1 * e1 + n2 * e2)]

theorem sqrt_merge (Q1' Q2' Q1 Q2 Dt Dx n1 n2 E P e1 e2 : ℝ)
    (hn1 : 0 < n1) (hn2 : 0 < n2)
    (hQ1' : 0 ≤ Q1') (hQ2' : 0 ≤ Q2') (hQ1 : 0 ≤ Q1) (hQ2 : 0 ≤ Q2)
    (h1 : (Real.sqrt Q1' - Real.sqrt Q1)^2 ≤ n1 * E)
    (h2 : (Real.sqrt Q2' - Real.sqrt Q2)^2 ≤ n2 * E)
    (he1 : |e1| ≤ P) (he2 : |e2| ≤ P) (hDt : Dt = Dx + (e2 - e1)) :
    (Real.sqrt (Q1' + Q2' + Dt * Dt * (n1 * n2 / (n1 + n2))) -
      Real.sqrt (Q1 + Q2 + Dx * Dx * (n1 * n2 / (n1 + n2))))^2 ≤ (n1 + n2) * (E + P^2) := by
  have hN : 0 < n1 + n2 := by linarith
  have hg : 0 ≤ n1 * n2 / (n1 + n2) := by positivity
  have hs := sqrt_sum3 (Real.sqrt Q1') (Real.sqrt Q2') (|Dt| * Real.sqrt (n1 * n2 / (n1 + n2)))
    (Real.sqrt Q1) (Real.sqrt Q2) (|Dx| * Real.sqrt (n1 * n2 / (n1 + n2)))
  have eg := Real.sq_sqrt hg
  have e1' := Real.sq_sqrt hQ1'
  have e2' := Real.sq_sqrt hQ2'
  have e3' := Real.sq_sqrt hQ1
  have e4' := Real.sq_sqrt hQ2
  have ex : Real.sqrt Q1' ^ 2 + Real.sqrt Q2' ^ 2 + (|Dt| * Real.sqrt (n1 * n2 / (n1 + n2)))^2
      = Q1' + Q2' + Dt * Dt * (n1 * n2 / (n1 + n2)) := by
    rw [mul_pow, eg, sq_abs, e1', e2']; ring
  have ey : Real.sqrt Q1 ^ 2 + Real.sqrt Q2 ^ 2 + (|Dx| * Real.sqrt (n1 * n2 / (n1 + n2)))^2
      = Q1 + Q2 + Dx * Dx * (n1 * n2 / (n1 + n2)) := by
    rw [mul_pow, eg, sq_abs, e3', e4']; ring
  rw [ex, ey] at hs
  have h3 : (|Dt| * Real.sqrt (n1 * n2 / (n1 + n2)) - |Dx| * Real.sqrt (n1 * n2 / (n1 + n2)))^2
      ≤ (e2 - e1)^2 * (n1 * n2 / (n1 + n2)) := by
    have : (|Dt| * Real.sqrt (n1 * n2 / (n1 + n2)) - |Dx| * Real.sqrt (n1 * n2 / (n1 + n2)))^2
        = (|Dt| - |Dx|)^2 * (n1 * n2 / (n1 + n2)) := by
      rw [← sub_mul, mul_pow, eg]
    rw [this]
    apply mul_le_mul_of_nonneg_right _ hg
    have a := abs_abs_sub_abs_le_abs_sub Dt Dx
    have b : |Dt - Dx| = |e2 - e1| := by rw [hDt]; ring_nf
    have c : (|Dt| - |Dx|)^2 ≤ |Dt - Dx|^2 := by
      have h0 : |(|Dt| - |Dx|)| ≤ |Dt - Dx| := a
      calc (|Dt| - |Dx|)^2 = |(|Dt| - |Dx|)|^2 := (sq_abs _).symm
        _ ≤ _ := pow_le_pow_left₀ (abs_nonneg _) h0 2
    calc _ ≤ |Dt - Dx|^2 := c
      _ = (e2 - e1)^2 := by rw [b, sq_abs]
  have h4 := weighted_sq n1 n2 e1 e2 hn1 hn2
  have h5 : e1^2 ≤ P^2 := by
    calc e1^2 = |e1|^2 := (sq_abs _).symm
      _ ≤ P^2 := pow_le_pow_left₀ (abs_nonneg _) he1 2
  have h6 : e2^2 ≤ P^2 := by
    calc e2^2 = |e2|^2 := (sq_abs _).symm
      _ ≤ P^2 := pow_le_pow_left₀ (abs_nonneg _) he2 2
  nlinarith [mul_le_mul_of_nonneg_left h5 hn1.le, mul_le_mul_of_nonneg_left h6 hn2.le]
theorem mean_mem (A : List ℝ) (hA : A ≠ []) (lo hi : ℝ) (h : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) :
    lo ≤ A.sum / A.length ∧ A.sum / A.length ≤ hi := by
  have hpos : (0 : ℝ) < A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  have h1 : (A.map fun _ => lo).sum ≤ A.sum := by
    have := List.sum_le_sum (l := A) (f := fun _ => lo) (g := fun x => x) (fun x hx => (h x hx).1)
    simpa using this
  have h2 : A.sum ≤ (A.map fun _ => hi).sum := by
    have := List.sum_le_sum (l := A) (f := fun x => x) (g := fun _ => hi) (fun x hx => (h x hx).2)
    simpa using this
  have e1 : (A.map fun _ => lo).sum = A.length * lo := by simp
  have e2 : (A.map fun _ => hi).sum = A.length * hi := by simp
  rw [e1] at h1
  rw [e2] at h2
  constructor
  · rw [le_div_iff₀ hpos]; linarith
  · rw [div_le_iff₀ hpos]; linarith

theorem blk_n_ge (A : List ℝ) (hA : A ≠ []) : 1 ≤ (block_a A).n := by
  have : (1 : ℝ) ≤ A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  simpa [block_a] using this

theorem blk_mu_eq (A : List ℝ) : (block_a A).mu = A.sum / A.length := by simp [block_a]

theorem blk_q_nonneg (A : List ℝ) : 0 ≤ (block_a A).q := by
  have : (block_a A).q = (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum := by
    simp [block_a]
  rw [this]; exact sumsq_nonneg A _

theorem merge_inv (F : Rounding) (lo hi M P E ρ B P' E' ρ' B' : ℝ)
    (hlo : |lo| ≤ M) (hhi : |hi| ≤ M) (hu1 : F.u ≤ 1/256) (hη1 : F.η ≤ 1/256)
    (hρ : 0 ≤ ρ)
    (hP' : (1 + F.u) * (P + ((hi - lo) + 2 * P) * (((1 + F.u)^3 - 1) + (1 + F.u)^2 * F.η) + F.η) + F.u * M ≤ P')
    (hE' : E + P^2 ≤ E')
    (hρ1 : (1 + F.u)^2 * ρ + 2 * F.u + F.u^2 ≤ ρ')
    (hρ2 : (1 + F.u)^7 - 1 + 4 * F.η * (1 + F.u)^5 ≤ ρ')
    (hB' : (1 + F.u)^2 * B + (1 + F.u) * F.η ≤ B')
    (A1 A2 : List ℝ) (hA1 : A1 ≠ []) (hA2 : A2 ≠ [])
    (hr1 : ∀ x ∈ A1, lo ≤ x ∧ x ≤ hi) (hr2 : ∀ x ∈ A2, lo ≤ x ∧ x ≤ hi)
    (st1 st2 st : State_a)
    (hI1 : st1.n = (block_a A1).n ∧ |st1.mu - (block_a A1).mu| ≤ P ∧
      ∃ Q', 0 ≤ Q' ∧ (Real.sqrt Q' - Real.sqrt (block_a A1).q)^2 ≤ (block_a A1).n * E ∧
        |st1.q - Q'| ≤ ρ * Q' + (block_a A1).n * B)
    (hI2 : st2.n = (block_a A2).n ∧ |st2.mu - (block_a A2).mu| ≤ P ∧
      ∃ Q', 0 ≤ Q' ∧ (Real.sqrt Q' - Real.sqrt (block_a A2).q)^2 ≤ (block_a A2).n * E ∧
        |st2.q - Q'| ≤ ρ * Q' + (block_a A2).n * B)
    (hm : fmerge_a F st1 st2 st) :
    st.n = (block_a (A1 ++ A2)).n ∧ |st.mu - (block_a (A1 ++ A2)).mu| ≤ P' ∧
      ∃ Q', 0 ≤ Q' ∧ (Real.sqrt Q' - Real.sqrt (block_a (A1 ++ A2)).q)^2 ≤ (block_a (A1 ++ A2)).n * E' ∧
        |st.q - Q'| ≤ ρ' * Q' + (block_a (A1 ++ A2)).n * B' := by
  have hmerge := merge_block_a A1 A2 hA1 hA2
  have hN1 := blk_n_ge A1 hA1
  have hN2 := blk_n_ge A2 hA2
  have hu := F.hu
  have hη := F.hη
  have hm1' := mean_mem A1 hA1 lo hi hr1
  have hm2' := mean_mem A2 hA2 lo hi hr2
  have hr12 : ∀ x ∈ A1 ++ A2, lo ≤ x ∧ x ≤ hi := by
    intro x hx; rcases List.mem_append.mp hx with h | h
    · exact hr1 x h
    · exact hr2 x h
  have hm12 := mean_mem (A1 ++ A2) (by simp [hA1]) lo hi hr12
  have hWd : 0 ≤ hi - lo := by linarith [hm1'.1, hm1'.2]
  have hdd : |(block_a A2).mu - (block_a A1).mu| ≤ hi - lo := by
    rw [blk_mu_eq, blk_mu_eq, abs_le]; constructor <;> linarith [hm1'.1, hm1'.2, hm2'.1, hm2'.2]
  have hMM : |(merge_a (block_a A1) (block_a A2)).mu| ≤ M := by
    rw [hmerge, blk_mu_eq, abs_le]
    have := abs_le.mp hlo; have := abs_le.mp hhi
    constructor <;> linarith [hm12.1, hm12.2]
  have hmn : (block_a (A1 ++ A2)).n = (block_a A1).n + (block_a A2).n := by rw [← hmerge]; rfl
  have hmmu : (block_a (A1 ++ A2)).mu = (block_a A1).mu +
      ((block_a A2).mu - (block_a A1).mu) * ((block_a A2).n / ((block_a A1).n + (block_a A2).n)) := by
    rw [← hmerge]; rfl
  have hmq : (block_a (A1 ++ A2)).q = (block_a A1).q + (block_a A2).q +
      ((block_a A2).mu - (block_a A1).mu) * ((block_a A2).mu - (block_a A1).mu) *
        ((block_a A1).n * (block_a A2).n / ((block_a A1).n + (block_a A2).n)) := by
    rw [← hmerge]; rfl
  rw [hmerge] at hMM
  rw [hmmu] at hMM
  have hq1n := blk_q_nonneg A1
  have hq2n := blk_q_nonneg A2
  rw [hmn, hmmu, hmq]
  generalize block_a A1 = b1 at *
  generalize block_a A2 = b2 at *
  generalize hbm : block_a (A1 ++ A2) = bm at *
  obtain ⟨n1, mu1, q1⟩ := st1
  obtain ⟨n2, mu2, q2⟩ := st2
  obtain ⟨n0, mu0, q0⟩ := st
  obtain ⟨hn1, hmu1, Qa, hQa, hsa, hqa⟩ := hI1
  obtain ⟨hn2, hmu2, Qb, hQb, hsb, hqb⟩ := hI2
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12,
    hvn, ha1, hm2, hm3, ha4, hvmu, ha5, ha6, hm7, hm8, hm9, hm10, ha11, ha12, hvq, hst⟩ := hm
  simp only [State_a.mk.injEq] at hst
  obtain ⟨e0, e1, e2⟩ := hst
  dsimp only at hn1 hmu1 hqa hn2 hmu2 hqb hvn ha1 hm2 hm3 ha4 ha5 ha6 hm7 hm8 hm9 hm10 ha11 ha12 hsa hsb e0 e1 e2 hvmu hvq ⊢
  subst hn1 hn2
  have hP0 : 0 ≤ P := (abs_nonneg _).trans hmu1
  rw [hvn] at hm2 hm8
  refine ⟨by rw [e0, hvn], ?_, ?_⟩
  · rw [e1, hvmu]
    have := mean_merge F b1.n b2.n b1.mu b2.mu mu1 mu2 P M (hi - lo) r1 r2 r3 r4
      (by linarith) (by linarith) hmu1 hmu2 hdd hMM ha1 hm2 hm3 ha4
    exact this.trans hP'
  · have hQnew : 0 ≤ Qa + Qb + (mu2 - mu1) * (mu2 - mu1) * (b1.n * b2.n / (b1.n + b2.n)) :=
      add_nonneg (add_nonneg hQa hQb) (mul_nonneg (mul_self_nonneg _) (by positivity))
    refine ⟨_, hQnew, ?_, ?_⟩
    · have hsq := sqrt_merge Qa Qb b1.q b2.q (mu2 - mu1) (b2.mu - b1.mu) b1.n b2.n E P
        (mu1 - b1.mu) (mu2 - b2.mu) (by linarith) (by linarith) hQa hQb
        hq1n hq2n hsa hsb hmu1 hmu2 (by ring)
      exact hsq.trans (mul_le_mul_of_nonneg_left hE' (by linarith))
    · rw [e2, hvq]
      have hY : |mu2 - mu1| ≤ (hi - lo) + 2 * P := by
        have : mu2 - mu1 = (b2.mu - b1.mu) + ((mu2 - b2.mu) - (mu1 - b1.mu)) := by ring
        rw [this]
        calc _ ≤ |b2.mu - b1.mu| + |(mu2 - b2.mu) - (mu1 - b1.mu)| := abs_add_le _ _
          _ ≤ _ := by
            have := abs_sub (mu2 - b2.mu) (mu1 - b1.mu)
            linarith
      have hqm := q_merge F b1.n b2.n q1 q2 Qa Qb ρ B ρ' (mu2 - mu1)
        r5 r6 r7 r8 r9 r10 r11 r12 hN1 hN2 hu1 hη1 hQa hQb hρ hρ1 hρ2 hqa hqb ha5 ha6 hm7 hm8 hm9 hm10 ha11 ha12
      refine hqm.trans ?_
      have h2 := mul_le_mul_of_nonneg_left hB' (show (0:ℝ) ≤ b1.n + b2.n by linarith)
      linarith
theorem flat_ne_nil {E : Type*} : ∀ (t : Tree E), (∀ b ∈ t.leaves, b ≠ []) → t.flat ≠ []
  | Tree.leaf b, h => by simpa [Tree.flat] using h b (by simp [Tree.leaves])
  | Tree.node l r, h => by
    have hl : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => h b (by simp [Tree.leaves, hb])
    have := flat_ne_nil l hl
    simp [Tree.flat, this]

theorem tree_inv (F : Rounding) (D d : ℕ) (lo hi M : ℝ) (hlo : |lo| ≤ M) (hhi : |hi| ≤ M)
    (hu1 : F.u ≤ 1/256) (hη1 : F.η ≤ 1/256)
    (P E ρ B : ℕ → ℝ)
    (hρ : ∀ k, 0 ≤ ρ k)
    (hP0 : ((1 + F.u)^(D+1) - 1) * M + F.η ≤ P 0)
    (hρ0 : (1 + F.u)^(D+3) - 1 ≤ ρ 0)
    (hB0 : (1 + F.u)^(D+3) * (P 0)^2 + (1 + F.u)^D * F.η ≤ B 0)
    (hE0 : 0 ≤ E 0)
    (hstep : ∀ k, k < d →
      (1 + F.u) * (P k + ((hi - lo) + 2 * P k) * (((1 + F.u)^3 - 1) + (1 + F.u)^2 * F.η) + F.η) + F.u * M ≤ P (k+1) ∧
      E k + (P k)^2 ≤ E (k+1) ∧
      ((1 + F.u)^2 * ρ k + 2 * F.u + F.u^2 ≤ ρ (k+1) ∧
        (1 + F.u)^7 - 1 + 4 * F.η * (1 + F.u)^5 ≤ ρ (k+1)) ∧
      (1 + F.u)^2 * B k + (1 + F.u) * F.η ≤ B (k+1))
    (hmono : ∀ k, k < d → P k ≤ P (k+1) ∧ E k ≤ E (k+1) ∧ ρ k ≤ ρ (k+1) ∧ B k ≤ B (k+1)) :
    ∀ (t : Tree ℝ), (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi) →
      ∀ k, t.depth ≤ k → k ≤ d → ∀ st, Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      st.n = (block_a t.flat).n ∧ |st.mu - (block_a t.flat).mu| ≤ P k ∧
        ∃ Q', 0 ≤ Q' ∧ (Real.sqrt Q' - Real.sqrt (block_a t.flat).q)^2 ≤ (block_a t.flat).n * E k ∧
          |st.q - Q'| ≤ ρ k * Q' + (block_a t.flat).n * B k := by
  have hchain : ∀ k, k ≤ d → P 0 ≤ P k ∧ E 0 ≤ E k ∧ ρ 0 ≤ ρ k ∧ B 0 ≤ B k := by
    intro k
    induction k with
    | zero => intro _; exact ⟨le_rfl, le_rfl, le_rfl, le_rfl⟩
    | succ k ih =>
      intro hk
      have h1 := ih (by omega)
      have h2 := hmono k (by omega)
      exact ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, h1.2.2.1.trans h2.2.2.1, h1.2.2.2.trans h2.2.2.2⟩
  intro t
  induction t with
  | leaf b =>
    intro hl hr k hk hkd st hev
    cases hev with
    | leaf h =>
      have hb : b ≠ [] := hl b (by simp [Tree.leaves])
      have hM : ∀ x ∈ b, |x| ≤ M := by
        intro x hx
        have := hr x (by simpa [Tree.flat] using hx)
        rw [abs_le]
        have := abs_le.mp hlo; have := abs_le.mp hhi
        constructor <;> linarith [hr x (by simpa [Tree.flat] using hx)]
      obtain ⟨h1, h2, h3⟩ := leaf_inv F D M b hb hM (P 0) (ρ 0) (B 0) hP0 hρ0 hB0 st h
      obtain ⟨c1, c2, c3, c4⟩ := hchain k hkd
      simp only [Tree.flat]
      refine ⟨h1, h2.trans c1, (block_a b).q, blk_q_nonneg b, ?_, ?_⟩
      · simp only [sub_self]
        have := blk_n_ge b hb
        have h0 : 0 ≤ E k := hE0.trans c2
        nlinarith
      · refine h3.trans ?_
        have hq := blk_q_nonneg b
        have hn := blk_n_ge b hb
        have := mul_le_mul_of_nonneg_right c3 hq
        have := mul_le_mul_of_nonneg_left c4 (by linarith : (0:ℝ) ≤ (block_a b).n)
        linarith
  | node l r ihl ihr =>
    intro hl hr k hk hkd st hev
    cases hev with
    | node hla hrc hm =>
      rename_i a c
      have hl1 : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hl b (by simp [Tree.leaves, hb])
      have hr1 : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hl b (by simp [Tree.leaves, hb])
      have hlf : ∀ x ∈ l.flat, lo ≤ x ∧ x ≤ hi := fun x hx => hr x (by simp [Tree.flat, hx])
      have hrf : ∀ x ∈ r.flat, lo ≤ x ∧ x ≤ hi := fun x hx => hr x (by simp [Tree.flat, hx])
      cases k with
      | zero => simp [Tree.depth] at hk
      | succ k' =>
        have hk' : max l.depth r.depth ≤ k' := by simp [Tree.depth] at hk; omega
        have hI1 := ihl hl1 hlf k' ((le_max_left _ _).trans hk') (by omega) a hla
        have hI2 := ihr hr1 hrf k' ((le_max_right _ _).trans hk') (by omega) c hrc
        obtain ⟨s1, s2, ⟨s3, s3'⟩, s4⟩ := hstep k' (by omega)
        have hρk := hρ k'
        simp only [Tree.flat]
        exact merge_inv F lo hi M (P k') (E k') (ρ k') (B k') (P (k'+1)) (E (k'+1)) (ρ (k'+1)) (B (k'+1))
          hlo hhi hu1 hη1 hρk s1 s2 s3 s3' s4 l.flat r.flat (flat_ne_nil l hl1) (flat_ne_nil r hr1) hlf hrf
          a c st hI1 hI2 hm
theorem vr_eq (X : List ℝ) : vr X = (block_a X).q / (block_a X).n := by
  simp [vr, block_a, sq]

theorem final_step (F : Rounding) (X : List ℝ) (hX : X ≠ []) (E ρ B A : ℝ)
    (hρ : 0 ≤ ρ) (hA : 0 ≤ A) (hEA : E ≤ A^2) (P : ℝ)
    (st : State_a)
    (hI : st.n = (block_a X).n ∧ |st.mu - (block_a X).mu| ≤ P ∧
      ∃ Q', 0 ≤ Q' ∧ (Real.sqrt Q' - Real.sqrt (block_a X).q)^2 ≤ (block_a X).n * E ∧
        |st.q - Q'| ≤ ρ * Q' + (block_a X).n * B)
    (w : ℝ) (hw : fout_var F st w) :
    |w - vr X| ≤ (1 + F.u) * (2 * Real.sqrt (vr X) * A + A^2 + ρ * (Real.sqrt (vr X) + A)^2 + B)
      + F.u * vr X + F.η := by
  obtain ⟨hn, -, Q', hQ', hsq, hq⟩ := hI
  obtain ⟨r1, hm, hwr⟩ := hw
  obtain ⟨δ, e, hδ, he, hr1, -⟩ := hm
  have hu := F.hu
  have hN1 := blk_n_ge X hX
  have hNp : 0 < (block_a X).n := by linarith
  have hQ := blk_q_nonneg X
  rw [hn] at hr1
  rw [vr_eq]
  generalize (block_a X).n = N at *
  generalize (block_a X).q = Q at *
  generalize st.q = q at *
  have hV : 0 ≤ Q / N := by positivity
  have hs : 0 < Real.sqrt N := Real.sqrt_pos.mpr hNp
  have hs2 : Real.sqrt N ^ 2 = N := Real.sq_sqrt hNp.le
  set b := Real.sqrt (Q / N) with hb
  set a := Real.sqrt (Q' / N) with ha
  have hb0 : 0 ≤ b := Real.sqrt_nonneg _
  have ha0 : 0 ≤ a := Real.sqrt_nonneg _
  have hb2 : b ^ 2 = Q / N := Real.sq_sqrt hV
  have ha2 : a ^ 2 = Q' / N := Real.sq_sqrt (by positivity)
  have hab : |a - b| ≤ A := by
    have e1 : a - b = (Real.sqrt Q' - Real.sqrt Q) / Real.sqrt N := by
      rw [ha, hb, Real.sqrt_div' _ hNp.le, Real.sqrt_div' _ hNp.le]; ring
    rw [e1, abs_div, abs_of_pos hs, div_le_iff₀ hs]
    apply abs_le_of_sq_le_sq _ (mul_nonneg hA hs.le)
    calc (Real.sqrt Q' - Real.sqrt Q)^2 ≤ N * E := hsq
      _ ≤ N * A^2 := mul_le_mul_of_nonneg_left hEA hNp.le
      _ = (A * Real.sqrt N)^2 := by rw [mul_pow, hs2]; ring
  have haA : a ≤ b + A := by linarith [(abs_le.mp hab).2]
  have h1 : |Q' / N - Q / N| ≤ A * (2 * b + A) := by
    rw [← ha2, ← hb2]
    have : a^2 - b^2 = (a - b) * (a + b) := by ring
    rw [this, abs_mul, abs_of_nonneg (by linarith : 0 ≤ a + b)]
    exact mul_le_mul hab (by linarith) (by linarith) hA
  have h2 : |q / N - Q' / N| ≤ ρ * (b + A)^2 + B := by
    rw [← sub_div, abs_div, abs_of_pos hNp, div_le_iff₀ hNp]
    have : ρ * Q' ≤ ρ * (b + A)^2 * N := by
      have : Q' = a^2 * N := by rw [ha2]; field_simp
      rw [this]
      have : a^2 ≤ (b + A)^2 := pow_le_pow_left₀ ha0 haA 2
      nlinarith [mul_le_mul_of_nonneg_left this (mul_nonneg hρ hNp.le)]
    nlinarith
  have h3 : |q / N - Q / N| ≤ ρ * (b + A)^2 + B + A * (2 * b + A) := by
    have : q / N - Q / N = (q / N - Q' / N) + (Q' / N - Q / N) := by ring
    rw [this]; exact (abs_add_le _ _).trans (by linarith)
  have key : w - Q / N = (q / N - Q / N) * (1 + δ) + (Q / N) * δ + e := by
    rw [hwr, hr1]; ring
  rw [key]
  have c := abs_one_add_le F.u δ hδ
  have s1 := mul_le_mul h3 c (abs_nonneg _) (by
    have := abs_nonneg (q / N - Q / N); linarith)
  have s2 := mul_le_mul (le_refl (Q / N)) hδ (abs_nonneg _) hV
  calc _ ≤ |(q / N - Q / N) * (1 + δ) + (Q / N) * δ| + |e| := abs_add_le _ _
    _ ≤ |(q / N - Q / N) * (1 + δ)| + |(Q / N) * δ| + |e| := by
        linarith [abs_add_le ((q / N - Q / N) * (1 + δ)) ((Q / N) * δ)]
    _ ≤ _ := by
        rw [abs_mul, abs_mul, abs_of_nonneg hV]
        linarith
theorem pow_le_quad (x : ℝ) (hx : 0 ≤ x) : ∀ j : ℕ, (j : ℝ) * x ≤ 1 → (1 + x)^j ≤ 1 + j * x + (j * x)^2 := by
  intro j
  induction j with
  | zero => intro _; simp
  | succ j ih =>
    intro h
    have hj : (j : ℝ) * x ≤ 1 := by push_cast at h; nlinarith
    have h1 := ih hj
    have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg j
    push_cast
    rw [pow_succ]
    have : (1 + x)^j * (1 + x) ≤ (1 + j * x + (j * x)^2) * (1 + x) :=
      mul_le_mul_of_nonneg_right h1 (by linarith)
    nlinarith [mul_nonneg hj0 hx, mul_nonneg (mul_nonneg hj0 hj0) (mul_nonneg hx hx)]

theorem rnd_consts (u η : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η) (hηu : η ≤ u) :
    (1 + u) * (1 + 2 * (((1 + u)^3 - 1) + (1 + u)^2 * η)) ≤ 1 + 91/10 * u ∧
    (1 + u) * (((1 + u)^3 - 1) + (1 + u)^2 * η) ≤ 303/100 * u + 1012/1000 * η ∧
    (1 + u) * η ≤ 1004/1000 * η := by
  have h3 : (1 + u)^3 - 1 ≤ 3012/1000 * u := by nlinarith [mul_nonneg hu0 hu0, mul_nonneg (mul_nonneg hu0 hu0) hu0]
  have h2 : (1 + u)^2 ≤ 1008/1000 := by nlinarith
  refine ⟨?_, ?_, ?_⟩
  · nlinarith [mul_nonneg hu0 hη0, mul_nonneg hu0 hu0, mul_nonneg hu0 (sub_nonneg.2 hηu)]
  · nlinarith [mul_nonneg hu0 hη0, mul_nonneg hu0 hu0]
  · nlinarith

theorem P_step (u η M W n k : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η) (hηu : η ≤ u)
    (hM : 0 ≤ M) (hW : 0 ≤ W) (hn : 1 ≤ n) (hk : 0 ≤ k) (hx : u * (n + k + 1) ≤ 1/16) :
    (1 + u) * ((u * ((n + k + u * (n^2 + 131/10 * k * n + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W))
      + (W + 2 * (u * ((n + k + u * (n^2 + 131/10 * k * n + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W)))
        * (((1 + u)^3 - 1) + (1 + u)^2 * η) + η) + u * M
    ≤ u * ((n + (k+1) + u * (n^2 + 131/10 * (k+1) * n + 131/20 * (k+1)^2)) * M
          + (303/100 * (k+1) + 98/5 * u * (k+1)^2) * W) + 5/2 * ((k+1) + 1) * η * (1 + W) := by
  obtain ⟨hg, hcw, hce⟩ := rnd_consts u η hu0 hu1 hη0 hηu
  have hAk0 : 0 ≤ n^2 + 131/10 * k * n + 131/20 * k^2 := by positivity
  have hPk0 : 0 ≤ u * ((n + k + u * (n^2 + 131/10 * k * n + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W) := by positivity
  have hnk : u * (n + k) ≤ 1/16 := by
    have := mul_nonneg hu0 (by norm_num : (0:ℝ) ≤ 1); linarith
  have hk' : u * k ≤ 1/16 := by
    have := mul_nonneg hu0 (by linarith : (0:ℝ) ≤ n + 1); linarith
  have e1 : 91/10 * u * (n^2 + 131/10 * k * n + 131/20 * k^2) ≤ 4 * (n + k) := by
    have h0 : n^2 + 131/10 * k * n + 131/20 * k^2 ≤ 131/20 * (n + k)^2 := by
      nlinarith [mul_nonneg hk (by linarith : (0:ℝ) ≤ n), mul_nonneg (by linarith : (0:ℝ) ≤ n) (by linarith : (0:ℝ) ≤ n)]
    have h1 : u * (n + k)^2 ≤ (n + k) / 16 := by
      have : u * (n + k)^2 = (u * (n + k)) * (n + k) := by ring
      rw [this]
      exact (mul_le_mul_of_nonneg_right hnk (by linarith)).trans (by linarith)
    have h2 := mul_le_mul_of_nonneg_left h0 hu0
    linarith [h2, h1]
  have e2 : (91/10 * (98/5)) * u * k^2 ≤ 1115/100 * k := by
    have : u * k^2 = (u * k) * k := by ring
    have h1 := mul_le_mul_of_nonneg_right hk' hk
    nlinarith [h1]
  have e3 : 91/10 * u * (k + 1) ≤ 569/1000 := by
    have := mul_nonneg hu0 (by linarith : (0:ℝ) ≤ n)
    linarith
  have Ia : 0 ≤ u * (4 * n + 4 * k + 655/100) - u * (91/10 * u * (n^2 + 131/10 * k * n + 131/20 * k^2)) := by
    have := mul_le_mul_of_nonneg_left e1 hu0
    nlinarith [mul_nonneg hu0 hk, mul_nonneg hu0 (by linarith : (0:ℝ) ≤ n)]
  have Ib : 0 ≤ u * (11627/1000 * k + 196/10) - (91/10 * (98/5)) * u^2 * k^2 := by
    have := mul_le_mul_of_nonneg_left e2 hu0
    nlinarith [mul_nonneg hu0 hk]
  have Ic : 0 ≤ 5/2 * (1 + W) * (1 - 91/10 * u * (k + 1)) - 1012/1000 * W - 1004/1000 := by
    nlinarith
  have f1 := mul_nonneg (mul_nonneg hM hu0) Ia
  have f2 := mul_nonneg (mul_nonneg hW hu0) Ib
  have f3 := mul_nonneg hη0 Ic
  generalize hPk : u * ((n + k + u * (n^2 + 131/10 * k * n + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W) = Pk at *
  have hLHS : (1 + u) * (Pk + (W + 2 * Pk) * (((1 + u)^3 - 1) + (1 + u)^2 * η) + η) + u * M
      = ((1 + u) * (1 + 2 * (((1 + u)^3 - 1) + (1 + u)^2 * η))) * Pk
        + ((1 + u) * (((1 + u)^3 - 1) + (1 + u)^2 * η)) * W + (1 + u) * η + u * M := by ring
  rw [hLHS]
  have s1 := mul_le_mul_of_nonneg_right hg hPk0
  have s2 := mul_le_mul_of_nonneg_right hcw hW
  have key : (1 + 91/10 * u) * Pk + (303/100 * u + 1012/1000 * η) * W + 1004/1000 * η + u * M
      = u * ((n + (k+1) + u * (n^2 + 131/10 * (k+1) * n + 131/20 * (k+1)^2)) * M
          + (303/100 * (k+1) + 98/5 * u * (k+1)^2) * W) + 5/2 * ((k+1) + 1) * η * (1 + W)
        - (u * M * (u * (4 * n + 4 * k + 655/100) - u * (91/10 * u * (n^2 + 131/10 * k * n + 131/20 * k^2)))
          + u * W * (u * (11627/1000 * k + 196/10) - (91/10 * (98/5)) * u^2 * k^2)
          + η * (5/2 * (1 + W) * (1 - 91/10 * u * (k + 1)) - 1012/1000 * W - 1004/1000)) := by
    rw [← hPk]; ring
  linarith [s1, s2, hce, key, f1, f2, f3]
theorem P_le_lin (u η M W n k d : ℝ) (hu0 : 0 ≤ u) (hη0 : 0 ≤ η) (hM : 0 ≤ M) (hW : 0 ≤ W)
    (hn : 1 ≤ n) (hk : 0 ≤ k) (hkd : k ≤ d) :
    u * ((n + k + u * (n^2 + 131/10 * k * n + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W)
    ≤ (u * (n + u * n^2) * M + 5/2 * η * (1 + W)) +
      k * (u * M * (1 + 131/10 * u * n + 131/20 * u * d) + u * W * (303/100 + 98/5 * u * d)
        + 5/2 * η * (1 + W)) := by
  have h1 : 0 ≤ k * (d - k) := mul_nonneg hk (by linarith)
  have h2 := mul_nonneg (mul_nonneg hu0 hu0) (mul_nonneg hM h1)
  have h3 := mul_nonneg (mul_nonneg hu0 hu0) (mul_nonneg hW h1)
  nlinarith [h2, h3]

theorem P_mono (u η M W n k k' : ℝ) (hu0 : 0 ≤ u) (hη0 : 0 ≤ η) (hM : 0 ≤ M) (hW : 0 ≤ W)
    (hn : 1 ≤ n) (hk : 0 ≤ k) (hkk : k ≤ k') :
    u * ((n + k + u * (n^2 + 131/10 * k * n + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W)
    ≤ u * ((n + k' + u * (n^2 + 131/10 * k' * n + 131/20 * k'^2)) * M
          + (303/100 * k' + 98/5 * u * k'^2) * W) + 5/2 * (k' + 1) * η * (1 + W) := by
  have h1 : 0 ≤ k' - k := by linarith
  have h2 : 0 ≤ k'^2 - k^2 := by nlinarith
  have h3 : 0 ≤ k' * n - k * n := by nlinarith
  have a1 := mul_nonneg hu0 (mul_nonneg hM h1)
  have a2 := mul_nonneg (mul_nonneg hu0 hu0) (mul_nonneg hM h3)
  have a3 := mul_nonneg (mul_nonneg hu0 hu0) (mul_nonneg hM h2)
  have a4 := mul_nonneg hu0 (mul_nonneg hW h1)
  have a5 := mul_nonneg (mul_nonneg hu0 hu0) (mul_nonneg hW h2)
  have a6 := mul_nonneg hη0 (mul_nonneg (by linarith : (0:ℝ) ≤ 1 + W) h1)
  nlinarith [a1, a2, a3, a4, a5, a6]
theorem theta_le (u : ℝ) (hu0 : 0 ≤ u) (j : ℕ) (hj : (j : ℝ) * u ≤ 1) :
    (1 + u)^j - 1 ≤ j * u * (1 + j * u) := by
  have := pow_le_quad u hu0 j hj
  nlinarith

theorem rho_step (u η n k : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η) (hn : 1 ≤ n) (hk : 0 ≤ k)
    (hx : u * (n + k + 1) ≤ 1/16) (hηk : η * k ≤ u) :
    (1 + u)^2 * (u * (23/20 * (n + 2) + 3 * k + 36/5) + 21/5 * η * k) + 2 * u + u^2
      ≤ u * (23/20 * (n + 2) + 3 * (k + 1) + 36/5) + 21/5 * η * (k + 1) ∧
    (1 + u)^7 - 1 + 4 * η * (1 + u)^5
      ≤ u * (23/20 * (n + 2) + 3 * (k + 1) + 36/5) + 21/5 * η * (k + 1) := by
  have hun := mul_nonneg hu0 (by linarith : (0:ℝ) ≤ n)
  have huk := mul_nonneg hu0 hk
  have hr : u * (23/20 * (n + 2) + 3 * k + 36/5) ≤ 23/100 := by nlinarith
  have he : 21/5 * η * k ≤ 21/5 * u := by nlinarith
  have hsum : u * (23/20 * (n + 2) + 3 * k + 36/5) + 21/5 * η * k ≤ 1/4 := by linarith
  have hnn : 0 ≤ u * (23/20 * (n + 2) + 3 * k + 36/5) + 21/5 * η * k := by positivity
  constructor
  · have h1 := mul_le_mul_of_nonneg_left hsum (by positivity : (0:ℝ) ≤ 2 * u + u^2)
    have h2 : 0 ≤ η * (21/5) := by positivity
    nlinarith [mul_nonneg hu0 hu0]
  · have h7 := theta_le u hu0 7 (by norm_num; linarith)
    norm_num at h7
    have h5 : (1 + u)^5 ≤ 105/100 := by
      have : (1 + u)^5 ≤ (1 + 1/256)^5 := pow_le_pow_left₀ (by linarith) (by linarith) 5
      norm_num at this ⊢; linarith
    have h6 : 4 * η * (1 + u)^5 ≤ 4 * η * (105/100) := by
      apply mul_le_mul_of_nonneg_left h5; positivity
    nlinarith [mul_nonneg hη0 hk]

theorem rho0_le (u : ℝ) (D : ℕ) (hu0 : 0 ≤ u) (hx : ((D : ℝ) + 3) * u ≤ 1/10) :
    (1 + u)^(D+3) - 1 ≤ u * (23/20 * (((D : ℝ) + 1) + 2) + 36/5) := by
  have h := theta_le u hu0 (D + 3) (by push_cast; linarith)
  push_cast at h
  have : ((D : ℝ) + 3) * u * (1 + ((D : ℝ) + 3) * u) ≤ ((D : ℝ) + 3) * u * (11/10) := by
    have := mul_nonneg (by positivity : (0:ℝ) ≤ ((D : ℝ) + 3) * u) (by linarith : (0:ℝ) ≤ 1/10 - ((D : ℝ) + 3) * u)
    nlinarith [mul_nonneg (by positivity : (0:ℝ) ≤ ((D : ℝ) + 3)) hu0]
  nlinarith [mul_nonneg (by positivity : (0:ℝ) ≤ ((D : ℝ) + 3)) hu0]

theorem P0_le (u η M W : ℝ) (D : ℕ) (hu0 : 0 ≤ u) (hη0 : 0 ≤ η) (hM : 0 ≤ M) (hW : 0 ≤ W)
    (hx : ((D : ℝ) + 1) * u ≤ 1/10) :
    ((1 + u)^(D+1) - 1) * M + η ≤
      u * ((((D : ℝ) + 1) + 0 + u * (((D : ℝ) + 1)^2 + 131/10 * 0 * ((D : ℝ) + 1) + 131/20 * 0^2)) * M
        + (303/100 * 0 + 98/5 * u * 0^2) * W) + 5/2 * (0 + 1) * η * (1 + W) := by
  have h := theta_le u hu0 (D + 1) (by push_cast; linarith)
  push_cast at h
  have h2 := mul_le_mul_of_nonneg_right h hM
  nlinarith [mul_nonneg hη0 hW]
theorem young_sum (pm q ph : ℝ) : ∀ d : ℕ, 0 ≤
    (1/20) * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * ((d - 1) * d * (2 * d - 1) / 6))
    - (2 * ph) * (pm * (d * (d + 1) / 2) + q * ((d - 1) * d * (d + 1) / 3))
    + 20 * ph^2 * (d * (d + 1) * (2 * d + 1) / 6) := by
  intro d
  induction d with
  | zero => simp
  | succ d ih =>
    have e : ((1/20) * (((d + 1 : ℕ) : ℝ) * pm^2 + pm * q * ((d + 1 : ℕ) : ℝ) * (((d + 1 : ℕ) : ℝ) - 1)
        + q^2 * ((((d + 1 : ℕ) : ℝ) - 1) * ((d + 1 : ℕ) : ℝ) * (2 * ((d + 1 : ℕ) : ℝ) - 1) / 6))
      - (2 * ph) * (pm * (((d + 1 : ℕ) : ℝ) * (((d + 1 : ℕ) : ℝ) + 1) / 2)
        + q * ((((d + 1 : ℕ) : ℝ) - 1) * ((d + 1 : ℕ) : ℝ) * (((d + 1 : ℕ) : ℝ) + 1) / 3))
      + 20 * ph^2 * (((d + 1 : ℕ) : ℝ) * (((d + 1 : ℕ) : ℝ) + 1) * (2 * ((d + 1 : ℕ) : ℝ) + 1) / 6))
      = ((1/20) * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * ((d - 1) * d * (2 * d - 1) / 6))
        - (2 * ph) * (pm * (d * (d + 1) / 2) + q * ((d - 1) * d * (d + 1) / 3))
        + 20 * ph^2 * (d * (d + 1) * (2 * d + 1) / 6))
        + (1/20) * (pm + d * q - 20 * ph * (1 + d))^2 := by
      push_cast; ring
    rw [e]
    have := sq_nonneg (pm + d * q - 20 * ph * (1 + d))
    nlinarith

theorem E_young (pm q ph : ℝ) (d : ℕ) :
    (d : ℝ) * (pm + ph)^2 + (pm + ph) * (q + ph) * d * (d - 1) + (q + ph)^2 * ((d - 1) * d * (2 * d - 1) / 6)
      ≤ 21/20 * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * ((d - 1) * d * (2 * d - 1) / 6))
        + 21 * (ph^2 * (d * (d + 1) * (2 * d + 1) / 6)) := by
  have h := young_sum pm q ph d
  nlinarith [h]

theorem y_sq (d : ℕ) (hd : 1 ≤ d) : ((d : ℝ) - 1) * d * (2 * d - 1) / 6 ≤ (((d : ℝ) - 1) * (d + 12) / 10)^2 := by
  rcases Nat.lt_or_ge d 2 with h | h
  · have : d = 1 := by omega
    subst this; norm_num
  · have hd2 : (2 : ℝ) ≤ d := by exact_mod_cast h
    have h1 : (1 : ℝ) ≤ (d : ℝ) - 1 := by linarith
    have key : 100 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6) ≤ ((d : ℝ) - 1)^2 * ((d : ℝ) + 12)^2 := by
      have : 0 ≤ (d : ℝ) - 1 := by linarith
      nlinarith [mul_nonneg this (by nlinarith : (0:ℝ) ≤ 6 * (d:ℝ)^3 - 62 * (d:ℝ)^2 + 820 * d - 864)]
    nlinarith [key]

theorem E_le_Ap (p0 p1 : ℝ) (d : ℕ) (hd : 1 ≤ d) (h0 : 0 ≤ p0) (h1 : 0 ≤ p1) :
    (d : ℝ) * p0^2 + p0 * p1 * d * (d - 1) + p1^2 * ((d - 1) * d * (2 * d - 1) / 6)
      ≤ (p0 * ((d + 1) / 2) + p1 * (((d : ℝ) - 1) * (d + 12) / 10))^2 := by
  have hd1 : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have hy := y_sq d hd
  have a1 : (d : ℝ) ≤ ((d + 1) / 2)^2 := by nlinarith [sq_nonneg ((d : ℝ) - 1)]
  have a2 : (d : ℝ) * (d - 1) ≤ 2 * ((d + 1) / 2) * (((d : ℝ) - 1) * (d + 12) / 10) := by
    have : 0 ≤ (d : ℝ) - 1 := by linarith
    nlinarith [mul_nonneg this (by nlinarith : (0:ℝ) ≤ (d + 1) * (d + 12) - 10 * d)]
  have b0 := mul_nonneg h0 h0
  have b1 := mul_nonneg h0 h1
  have b2 := mul_nonneg h1 h1
  nlinarith [mul_le_mul_of_nonneg_left a1 b0, mul_le_mul_of_nonneg_left a2 b1, mul_le_mul_of_nonneg_left hy b2]
theorem Fmono (d X1 Y1 a c X1' Y1' a' c' : ℝ) (hd : 1 ≤ d)
    (hX : 0 ≤ X1) (hY : 0 ≤ Y1) (ha : 0 ≤ a) (hc : 0 ≤ c)
    (hX' : X1 ≤ X1') (hY' : Y1 ≤ Y1') (ha' : a ≤ a') (hc' : c ≤ c') :
    5/4 * ((X1 + 2 * Y1) * ((d - 1) * (d + 12) / 10)
      + 21/20 * Y1 * (c * (1 + c) * d * (d - 1) + 2 * (X1 + Y1) * a * ((d - 1) * (2 * d - 1) / 6)))
    ≤ 5/4 * ((X1' + 2 * Y1') * ((d - 1) * (d + 12) / 10)
      + 21/20 * Y1' * (c' * (1 + c') * d * (d - 1) + 2 * (X1' + Y1') * a' * ((d - 1) * (2 * d - 1) / 6))) := by
  have h1 : 0 ≤ d - 1 := by linarith
  have h2 : 0 ≤ d + 12 := by linarith
  have h3 : 0 ≤ 2 * d - 1 := by linarith
  have h4 : 0 ≤ d := by linarith
  have hX2 : 0 ≤ X1' := hX.trans hX'
  have hY2 : 0 ≤ Y1' := hY.trans hY'
  have ha2 : 0 ≤ a' := ha.trans ha'
  have hc2 : 0 ≤ c' := hc.trans hc'
  gcongr

theorem N1_small (d : ℕ) (hd : 1 ≤ d) (hd8 : d ≤ 8) (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
    (hc1 : c ≤ 1/16) (had : a ≤ (d : ℝ) / 256) :
    5/4 * ((1 + 131/10 * c + 131/20 * a + 2 * (303/100 + 98/5 * a)) * (((d : ℝ) - 1) * (d + 12) / 10)
      + 21/20 * (303/100 + 98/5 * a) * (c * (1 + c) * d * (d - 1)
        + 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * (((d : ℝ) - 1) * (2 * d - 1) / 6)))
    ≤ 4 * (d : ℝ)^2 := by
  have hd1 : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have hmono := Fmono (d : ℝ) (1 + 131/10 * c + 131/20 * a) (303/100 + 98/5 * a) a c
    (1 + 131/10 * (1/16) + 131/20 * ((d : ℝ) / 256)) (303/100 + 98/5 * ((d : ℝ) / 256)) ((d : ℝ) / 256) (1/16)
    hd1 (by positivity) (by positivity) ha hc (by linarith) (by linarith) had hc1
  refine hmono.trans ?_
  have hcases : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 := by omega
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> norm_num
theorem N1_large (d a c : ℝ) (hd : 9 ≤ d) (ha : 0 ≤ a) (hc : 0 ≤ c) (hac : a + c ≤ 1/16) :
    5/4 * ((1 + 131/10 * c + 131/20 * a + 2 * (303/100 + 98/5 * a)) * ((d - 1) * (d + 12) / 10)
      + 21/20 * (303/100 + 98/5 * a) * (c * (1 + c) * d * (d - 1)
        + 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * ((d - 1) * (2 * d - 1) / 6)))
    ≤ 4 * d^2 := by
  have h1 : 0 ≤ d - 1 := by linarith
  have h2 : 0 ≤ d + 12 := by linarith
  have h3 : 0 ≤ 2 * d - 1 := by linarith
  have hK : 0 ≤ (d - 1) * (2 * d - 1) := mul_nonneg h1 h3
  have hy0 : 0 ≤ (d - 1) * (d + 12) / 10 := div_nonneg (mul_nonneg h1 h2) (by norm_num)
  have hZ : (1 + 131/10 * c + 131/20 * a) + 2 * (303/100 + 98/5 * a) ≤ 992/100 := by linarith
  have hY : 303/100 + 98/5 * a ≤ 4255/1000 := by linarith
  have hXY : (1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a) ≤ 567/100 := by linarith
  have hY0 : 0 ≤ 303/100 + 98/5 * a := by positivity
  have t1 := mul_le_mul_of_nonneg_right hZ hy0
  have e1 : c * (1 + c) * d * (d - 1) ≤ 189/100 * c * ((d - 1) * (2 * d - 1)) := by
    have hc1 : c * (1 + c) ≤ 189/100 * c := by nlinarith
    have hdd : d * (d - 1) ≤ (d - 1) * (2 * d - 1) := by nlinarith
    calc c * (1 + c) * d * (d - 1) = (c * (1 + c)) * (d * (d - 1)) := by ring
      _ ≤ (189/100 * c) * ((d - 1) * (2 * d - 1)) :=
        mul_le_mul hc1 hdd (mul_nonneg (by linarith) h1) (by positivity)
      _ = _ := by ring
  have e2 : 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * ((d - 1) * (2 * d - 1) / 6)
      ≤ 189/100 * a * ((d - 1) * (2 * d - 1)) := by
    have : 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) / 6 ≤ 189/100 := by linarith
    calc 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * ((d - 1) * (2 * d - 1) / 6)
        = (2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) / 6) * (a * ((d - 1) * (2 * d - 1))) := by ring
      _ ≤ (189/100) * (a * ((d - 1) * (2 * d - 1))) :=
        mul_le_mul_of_nonneg_right this (mul_nonneg ha hK)
      _ = _ := by ring
  have hB : c * (1 + c) * d * (d - 1)
      + 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * ((d - 1) * (2 * d - 1) / 6)
      ≤ 189/1600 * ((d - 1) * (2 * d - 1)) := by
    have := mul_le_mul_of_nonneg_right hac hK
    nlinarith [mul_nonneg ha hK, mul_nonneg hc hK]
  have hB0 : 0 ≤ c * (1 + c) * d * (d - 1)
      + 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * ((d - 1) * (2 * d - 1) / 6) := by
    have : 0 ≤ (d - 1) * (2 * d - 1) / 6 := by positivity
    positivity
  have t2 := mul_le_mul hY hB hB0 (by norm_num)
  nlinarith [t1, t2]
theorem N1 (d : ℕ) (hd : 1 ≤ d) (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) (hac : a + c ≤ 1/16)
    (had : a ≤ (d : ℝ) / 256) :
    5/4 * ((1 + 131/10 * c + 131/20 * a + 2 * (303/100 + 98/5 * a)) * (((d : ℝ) - 1) * (d + 12) / 10)
      + 21/20 * (303/100 + 98/5 * a) * (c * (1 + c) * d * (d - 1)
        + 2 * ((1 + 131/10 * c + 131/20 * a) + (303/100 + 98/5 * a)) * a * (((d : ℝ) - 1) * (2 * d - 1) / 6)))
    ≤ 4 * (d : ℝ)^2 := by
  by_cases h8 : d ≤ 8
  · exact N1_small d hd h8 a c ha hc (by linarith) had
  · have : (9 : ℝ) ≤ d := by exact_mod_cast (by omega : 9 ≤ d)
    exact N1_large d a c this ha hc hac

theorem N2 (n d pw X1 S2 : ℝ) (hn : 1 ≤ n) (hd : 1 ≤ d) (hpw0 : 0 ≤ pw) (hpw : pw ≤ 17/16)
    (hX0 : 0 ≤ X1) (hX : X1 ≤ 182/100) (hS2 : 0 ≤ S2) (hS2' : S2 ≤ d^3 / 3) :
    21/16 * (d * n^2 * pw^2 + n * pw * X1 * d * (d - 1) + X1^2 * S2) + 63/50 * n^2 * pw^2
      ≤ 3 * (d + 1) * (n + 3 * d + 1)^2 := by
  have hn0 : 0 ≤ n := by linarith
  have hd0 : 0 ≤ d := by linarith
  have hd1 : 0 ≤ d - 1 := by linarith
  have e1 : pw^2 ≤ (17/16)^2 := pow_le_pow_left₀ hpw0 hpw 2
  have e2 : X1^2 ≤ (182/100)^2 := pow_le_pow_left₀ hX0 hX 2
  have t1 : d * n^2 * pw^2 ≤ d * n^2 * (17/16)^2 := by gcongr
  have t2 : n * pw * X1 * d * (d - 1) ≤ n * (17/16) * (182/100) * d * (d - 1) := by gcongr
  have t3 : X1^2 * S2 ≤ (182/100)^2 * (d^3/3) := by gcongr
  have t4 : n^2 * pw^2 ≤ n^2 * (17/16)^2 := by gcongr
  have p1 : 0 ≤ d * n^2 := by positivity
  have p2 : 0 ≤ n * d^2 := by positivity
  have p3 : 0 ≤ d^3 := by positivity
  have p4 : 0 ≤ n^2 := by positivity
  have p5 : 0 ≤ n * d := by positivity
  have p6 : 0 ≤ d^2 := by positivity
  nlinarith [mul_nonneg p1 hd0, mul_nonneg p2 hd0, mul_nonneg p5 hd0, mul_nonneg p4 hd0, mul_nonneg hn0 hd0,
    mul_nonneg p5 hn0, mul_nonneg p6 hn0, mul_nonneg p3 hn0]
theorem combine_abc (α β γ M W R1 R2 : ℝ) (h1 : α ≤ R1) (h2 : β + 2 * γ ≤ R2) (hγ : 0 ≤ γ)
    (hM : 0 ≤ M) (hW : 0 ≤ W) (hWM : W ≤ 2 * M) :
    α * M^2 + β * (M * W) + γ * W^2 ≤ R1 * M^2 + R2 * (M * W) := by
  have hW2 : W^2 ≤ 2 * (M * W) := by
    have := mul_nonneg hW (by linarith : (0:ℝ) ≤ 2 * M - W); nlinarith
  have hMW : 0 ≤ M * W := mul_nonneg hM hW
  have hM2 : 0 ≤ M^2 := sq_nonneg M
  have a1 := mul_le_mul_of_nonneg_right h1 hM2
  have a2 := mul_le_mul_of_nonneg_left hW2 hγ
  have a3 := mul_le_mul_of_nonneg_right h2 hMW
  nlinarith [a1, a2, a3]

theorem U_main (s n M W : ℝ) (d : ℕ) (hd : 1 ≤ d) (hs0 : 0 ≤ s) (hs1 : s ≤ 1/256)
    (hτ : s * (n + d) ≤ 1/16) (hn : 1 ≤ n) (hM : 0 ≤ M) (hW : 0 ≤ W) (hWM : W ≤ 2 * M) :
    5/4 * (W * ((s * (n + s * n^2) * M) * (((d : ℝ) + 1) / 2)
          + (s * M * (1 + 131/10 * s * n + 131/20 * s * d) + s * W * (303/100 + 98/5 * s * d))
            * (((d : ℝ) - 1) * (d + 12) / 10))
      + 21/20 * ((d : ℝ) * (s * (n + s * n^2) * M)^2
          + (s * (n + s * n^2) * M) * (s * M * (1 + 131/10 * s * n + 131/20 * s * d)
              + s * W * (303/100 + 98/5 * s * d)) * d * (d - 1)
          + (s * M * (1 + 131/10 * s * n + 131/20 * s * d) + s * W * (303/100 + 98/5 * s * d))^2
            * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)))
      + 63/50 * (s * (n + s * n^2) * M)^2
    ≤ 3 * ((d : ℝ) + 1) * (n + 3 * d + 1)^2 * s^2 * M^2 + 2 * W * M * s * d * (n + 2 * d) := by
  have hdR : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have hd0 : (0 : ℝ) ≤ d := by linarith
  have hn0 : 0 ≤ n := by linarith
  have hsn : 0 ≤ s * n := mul_nonneg hs0 hn0
  have hsd : 0 ≤ s * d := mul_nonneg hs0 hd0
  have hsum : s * n + s * d ≤ 1/16 := by nlinarith
  have hsd1 : s * d ≤ (d : ℝ) / 256 := by nlinarith
  have hpw : 1 + s * n ≤ 17/16 := by linarith
  have hX : 1 + 131/10 * s * n + 131/20 * s * d ≤ 182/100 := by nlinarith
  have hX0 : 0 ≤ 1 + 131/10 * s * n + 131/20 * s * d := by positivity
  have hS2 : 0 ≤ ((d : ℝ) - 1) * d * (2 * d - 1) / 6 := by
    have : 0 ≤ (d : ℝ) - 1 := by linarith
    have : 0 ≤ 2 * (d : ℝ) - 1 := by linarith
    positivity
  have hS2' : ((d : ℝ) - 1) * d * (2 * d - 1) / 6 ≤ (d : ℝ)^3 / 3 := by nlinarith
  have hN2 := N2 n d (1 + s * n) (1 + 131/10 * s * n + 131/20 * s * d) (((d : ℝ) - 1) * d * (2 * d - 1) / 6)
    hn hdR (by positivity) hpw hX0 hX hS2 hS2'
  have hN1 := N1 d hd (s * d) (s * n) hsd hsn (by linarith) hsd1
  have hα : 21/16 * s^2 * ((d : ℝ) * n^2 * (1 + s * n)^2
        + n * (1 + s * n) * (1 + 131/10 * s * n + 131/20 * s * d) * d * (d - 1)
        + (1 + 131/10 * s * n + 131/20 * s * d)^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))
      + 63/50 * s^2 * n^2 * (1 + s * n)^2 ≤ 3 * ((d : ℝ) + 1) * (n + 3 * d + 1)^2 * s^2 := by
    have := mul_le_mul_of_nonneg_left hN2 (sq_nonneg s)
    nlinarith [this]
  have hβγ : (5/4 * (s * n * (1 + s * n) * (((d : ℝ) + 1) / 2) + s * (1 + 131/10 * s * n + 131/20 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10))
        + 21/16 * s^2 * (n * (1 + s * n) * (303/100 + 98/5 * s * d) * d * (d - 1)
          + 2 * (1 + 131/10 * s * n + 131/20 * s * d) * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)))
      + 2 * (5/4 * s * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10)
        + 21/16 * s^2 * (303/100 + 98/5 * s * d)^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))
      ≤ 2 * s * d * (n + 2 * d) := by
    have e : (5/4 * (s * n * (1 + s * n) * (((d : ℝ) + 1) / 2) + s * (1 + 131/10 * s * n + 131/20 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10))
        + 21/16 * s^2 * (n * (1 + s * n) * (303/100 + 98/5 * s * d) * d * (d - 1)
          + 2 * (1 + 131/10 * s * n + 131/20 * s * d) * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)))
      + 2 * (5/4 * s * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10)
        + 21/16 * s^2 * (303/100 + 98/5 * s * d)^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))
      = s * (5/8 * n * (1 + s * n) * ((d : ℝ) + 1)
        + 5/4 * ((1 + 131/10 * (s * n) + 131/20 * (s * d) + 2 * (303/100 + 98/5 * (s * d))) * (((d : ℝ) - 1) * (d + 12) / 10)
          + 21/20 * (303/100 + 98/5 * (s * d)) * ((s * n) * (1 + s * n) * d * (d - 1)
            + 2 * ((1 + 131/10 * (s * n) + 131/20 * (s * d)) + (303/100 + 98/5 * (s * d))) * (s * d)
              * (((d : ℝ) - 1) * (2 * d - 1) / 6)))) := by ring
    rw [e]
    have h1 : 5/8 * n * (1 + s * n) * ((d : ℝ) + 1) ≤ 2 * d * n := by
      have : 5/8 * n * (1 + s * n) * ((d : ℝ) + 1) ≤ 5/8 * n * (17/16) * ((d : ℝ) + 1) := by gcongr
      have h3 := mul_nonneg hn0 (by linarith : (0:ℝ) ≤ 2 * d - 85/128 * (d + 1))
      linarith [h3, this]
    have h2 := mul_le_mul_of_nonneg_left (add_le_add h1 hN1) hs0
    refine h2.trans (le_of_eq ?_)
    ring
  have hid : 5/4 * (W * ((s * (n + s * n^2) * M) * (((d : ℝ) + 1) / 2)
          + (s * M * (1 + 131/10 * s * n + 131/20 * s * d) + s * W * (303/100 + 98/5 * s * d))
            * (((d : ℝ) - 1) * (d + 12) / 10))
      + 21/20 * ((d : ℝ) * (s * (n + s * n^2) * M)^2
          + (s * (n + s * n^2) * M) * (s * M * (1 + 131/10 * s * n + 131/20 * s * d)
              + s * W * (303/100 + 98/5 * s * d)) * d * (d - 1)
          + (s * M * (1 + 131/10 * s * n + 131/20 * s * d) + s * W * (303/100 + 98/5 * s * d))^2
            * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)))
      + 63/50 * (s * (n + s * n^2) * M)^2
      = (21/16 * s^2 * ((d : ℝ) * n^2 * (1 + s * n)^2
        + n * (1 + s * n) * (1 + 131/10 * s * n + 131/20 * s * d) * d * (d - 1)
        + (1 + 131/10 * s * n + 131/20 * s * d)^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))
      + 63/50 * s^2 * n^2 * (1 + s * n)^2) * M^2
      + (5/4 * (s * n * (1 + s * n) * (((d : ℝ) + 1) / 2) + s * (1 + 131/10 * s * n + 131/20 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10))
        + 21/16 * s^2 * (n * (1 + s * n) * (303/100 + 98/5 * s * d) * d * (d - 1)
          + 2 * (1 + 131/10 * s * n + 131/20 * s * d) * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))) * (M * W)
      + (5/4 * s * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10)
        + 21/16 * s^2 * (303/100 + 98/5 * s * d)^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)) * W^2 := by ring
  rw [hid]
  have hγ : 0 ≤ 5/4 * s * (303/100 + 98/5 * s * d) * (((d : ℝ) - 1) * (d + 12) / 10)
        + 21/16 * s^2 * (303/100 + 98/5 * s * d)^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6) := by
    have h1 : 0 ≤ (d : ℝ) - 1 := by linarith
    have h2 : 0 ≤ (d : ℝ) + 12 := by linarith
    have : 0 ≤ ((d : ℝ) - 1) * (d + 12) / 10 := div_nonneg (mul_nonneg h1 h2) (by norm_num)
    positivity
  refine (combine_abc _ _ _ M W _ _ hα hβγ hγ hM hW hWM).trans (le_of_eq ?_)
  ring
theorem pow_six_fifths (u : ℝ) (hu0 : 0 ≤ u) (j : ℕ) (hj : (j : ℝ) * u ≤ 14/100) : (1 + u)^j ≤ 6/5 := by
  have h := pow_le_quad u hu0 j (by linarith)
  have h2 : ((j : ℝ) * u)^2 ≤ (14/100) * (14/100) := by
    have h0 : 0 ≤ (j : ℝ) * u := by positivity
    nlinarith
  nlinarith

theorem B_bound (u η pm ph : ℝ) (D d : ℕ) (hu0 : 0 ≤ u) (hη0 : 0 ≤ η) (hτ : ((d : ℝ) + D + 1) * u ≤ 1/16)
    (hu1 : u ≤ 1/256) :
    (1 + u) * ((1 + u)^(2 * d) * (((1 + u)^(D+3) * (pm + ph)^2 + (1 + u)^D * η) + d * ((1 + u) * η)))
      ≤ 63/50 * pm^2 + 126/5 * ph^2 + 6/5 * η + 6/5 * d * η := by
  have hd0 : (0 : ℝ) ≤ d := Nat.cast_nonneg d
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have e1 : (1 + u)^(2 * d + 1 + (D + 3)) ≤ 6/5 := by
    apply pow_six_fifths u hu0
    push_cast; nlinarith
  have e2 : (1 + u)^(2 * d + 1 + D) ≤ 6/5 := by
    apply pow_six_fifths u hu0
    push_cast; nlinarith
  have e3 : (1 + u)^(2 * d + 1 + 1) ≤ 6/5 := by
    apply pow_six_fifths u hu0
    push_cast; nlinarith
  have hyoung : (pm + ph)^2 ≤ 21/20 * pm^2 + 21 * ph^2 := by
    nlinarith [sq_nonneg (pm - 20 * ph)]
  have eq : (1 + u) * ((1 + u)^(2 * d) * (((1 + u)^(D+3) * (pm + ph)^2 + (1 + u)^D * η) + d * ((1 + u) * η)))
      = (1 + u)^(2 * d + 1 + (D + 3)) * (pm + ph)^2 + (1 + u)^(2 * d + 1 + D) * η
        + d * ((1 + u)^(2 * d + 1 + 1) * η) := by
    rw [pow_add, pow_add, pow_add, pow_succ, pow_succ]; ring
  rw [eq]
  have p1 : 0 ≤ (1 + u)^(2 * d + 1 + (D + 3)) := by positivity
  have p2 := mul_le_mul e1 hyoung (sq_nonneg _) (by norm_num)
  have p3 := mul_le_mul_of_nonneg_right e2 hη0
  have p4 := mul_le_mul_of_nonneg_right e3 hη0
  have p5 := mul_le_mul_of_nonneg_left p4 hd0
  nlinarith [p2, p3, p5, sq_nonneg pm, sq_nonneg ph]
theorem H_main (η W : ℝ) (d : ℕ) (hd : 1 ≤ d) (hη0 : 0 ≤ η) (hW0 : 0 ≤ W)
    (hηd : ((d : ℝ) + 1) * η ≤ 1/256) :
    5/4 * (W * (5/2 * η * (1 + W) * (((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10))
      + 21 * ((5/2 * η * (1 + W))^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6)))
      + 126/5 * (5/2 * η * (1 + W))^2 + 6/5 * η + 6/5 * d * η + η
    ≤ 6 * η * ((d : ℝ) + 1)^2 * (1 + W)^2 := by
  have hdR : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have hw : 1 ≤ 1 + W := by linarith
  have hK : 0 ≤ η * (1 + W)^2 := by positivity
  have hxy : ((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10 ≤ 7/20 * ((d : ℝ) + 1)^2 := by
    nlinarith [sq_nonneg ((d : ℝ) - 9/5)]
  have hxy0 : 0 ≤ ((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10 := by
    have : 0 ≤ (d : ℝ) - 1 := by linarith
    positivity
  have h1 : W * (5/2 * η * (1 + W) * (((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10))
      ≤ 5/2 * (η * (1 + W)^2) * (7/20 * ((d : ℝ) + 1)^2) := by
    have a1 : W * (5/2 * η * (1 + W)) ≤ 5/2 * (η * (1 + W)^2) := by nlinarith [mul_nonneg hη0 (by linarith : (0:ℝ) ≤ 1 + W)]
    calc W * (5/2 * η * (1 + W) * (((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10))
        = (W * (5/2 * η * (1 + W))) * (((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10) := by ring
      _ ≤ (5/2 * (η * (1 + W)^2)) * (7/20 * ((d : ℝ) + 1)^2) :=
        mul_le_mul a1 hxy hxy0 (by positivity)
  have hηs : η ≤ 1/512 := by nlinarith
  have h2 : ((5/2 * η * (1 + W))^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6))
      ≤ (25/4) * (η * (1 + W)^2) * (η * ((d : ℝ) + 1)) * (((d : ℝ) + 1)^2 / 3) := by
    have : (d : ℝ) * (d + 1) * (2 * d + 1) / 6 ≤ ((d : ℝ) + 1)^3 / 3 := by nlinarith
    calc ((5/2 * η * (1 + W))^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6))
        ≤ (5/2 * η * (1 + W))^2 * (((d : ℝ) + 1)^3 / 3) :=
          mul_le_mul_of_nonneg_left this (sq_nonneg _)
      _ = (25/4) * (η * (1 + W)^2) * (η * ((d : ℝ) + 1)) * (((d : ℝ) + 1)^2 / 3) := by ring
  have h3 : (η * (1 + W)^2) * (η * ((d : ℝ) + 1)) ≤ (η * (1 + W)^2) * (1/256) :=
    mul_le_mul_of_nonneg_left (by rw [mul_comm]; exact hηd) hK
  have h4 : (5/2 * η * (1 + W))^2 ≤ 25/4 * (η * (1 + W)^2) * (1/512) := by
    calc (5/2 * η * (1 + W))^2 = 25/4 * (η * (1 + W)^2) * η := by ring
      _ ≤ 25/4 * (η * (1 + W)^2) * (1/512) := by
        apply mul_le_mul_of_nonneg_left hηs (by positivity)
  have h5 : η ≤ η * (1 + W)^2 := by nlinarith [mul_nonneg hη0 (by nlinarith : (0:ℝ) ≤ (1 + W)^2 - 1)]
  have h6 : 6/5 * η + 6/5 * d * η + η ≤ 11/5 * ((d : ℝ) + 1) * (η * (1 + W)^2) := by
    nlinarith [mul_nonneg hη0 (by linarith : (0:ℝ) ≤ (d : ℝ)), mul_nonneg hK (by linarith : (0:ℝ) ≤ (d : ℝ))]
  have hp2 : 4 ≤ ((d : ℝ) + 1)^2 := by nlinarith
  have hp1 : ((d : ℝ) + 1) ≤ ((d : ℝ) + 1)^2 := by nlinarith
  have hq := mul_le_mul_of_nonneg_left h3 (by positivity : (0:ℝ) ≤ 25/4 * (((d : ℝ) + 1)^2 / 3))
  nlinarith [mul_nonneg hK (by positivity : (0:ℝ) ≤ ((d : ℝ) + 1)^2), mul_le_mul_of_nonneg_left hp2 hK,
    mul_le_mul_of_nonneg_left hp1 hK]
theorem rho_d_bounds (u η : ℝ) (D d : ℕ) (hd : 1 ≤ d) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η)
    (hηd : ((d : ℝ) + 1) * η ≤ u) (hτ : ((d : ℝ) + D + 1) * u ≤ 1/16) :
    (1 + u) * (1 + (u * (23/20 * (((D : ℝ) + 1) + 2) + 3 * d + 36/5) + 21/5 * η * d)) ≤ 5/4 ∧
    (1 + u) * (u * (23/20 * (((D : ℝ) + 1) + 2) + 3 * d + 36/5) + 21/5 * η * d) + u
      ≤ 2 * ((D : ℝ) + 7 * d + 6) * u := by
  have hdR : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have hηu : η * d ≤ u := by nlinarith
  have hr : u * (23/20 * (((D : ℝ) + 1) + 2) + 3 * d + 36/5) + 21/5 * η * d
      ≤ u * (23/20 * ((D : ℝ) + 3) + 3 * d + 114/10) := by nlinarith
  have hr0 : 0 ≤ u * (23/20 * ((D : ℝ) + 3) + 3 * d + 114/10) := by positivity
  have hr1 : u * (23/20 * ((D : ℝ) + 3) + 3 * d + 114/10) ≤ 1/4 - 1/100 := by
    have : u * (D + d + 1) ≤ 1/16 := by nlinarith
    nlinarith
  constructor
  · nlinarith [mul_nonneg hu0 hr0]
  · have h1 : (1 + u) * (u * (23/20 * (((D : ℝ) + 1) + 2) + 3 * d + 36/5) + 21/5 * η * d)
        ≤ (257/256) * (u * (23/20 * ((D : ℝ) + 3) + 3 * d + 114/10)) := by
      apply mul_le_mul (by linarith) hr (by positivity) (by norm_num)
    have h2 : 0 ≤ u * ((D : ℝ)) := mul_nonneg hu0 hD0
    have h3 : 0 ≤ u * ((d : ℝ) - 1) := mul_nonneg hu0 (by linarith)
    nlinarith [h1, h2, h3]
theorem U_main' (s n M W pm q : ℝ) (d : ℕ) (hd : 1 ≤ d) (hs0 : 0 ≤ s) (hs1 : s ≤ 1/256)
    (hτ : s * (n + d) ≤ 1/16) (hn : 1 ≤ n) (hM : 0 ≤ M) (hW : 0 ≤ W) (hWM : W ≤ 2 * M)
    (hpm : pm = s * (n + s * n^2) * M)
    (hq : q = s * M * (1 + 131/10 * s * n + 131/20 * s * d) + s * W * (303/100 + 98/5 * s * d)) :
    5/4 * (W * (pm * (((d : ℝ) + 1) / 2) + q * (((d : ℝ) - 1) * (d + 12) / 10))
      + 21/20 * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)))
      + 63/50 * pm^2
    ≤ 3 * ((d : ℝ) + 1) * (n + 3 * d + 1)^2 * s^2 * M^2 + 2 * W * M * s * d * (n + 2 * d) := by
  subst hpm hq
  exact U_main s n M W d hd hs0 hs1 hτ hn hM hW hWM

theorem H_main' (η W ph : ℝ) (d : ℕ) (hd : 1 ≤ d) (hη0 : 0 ≤ η) (hW0 : 0 ≤ W)
    (hηd : ((d : ℝ) + 1) * η ≤ 1/256) (hph : ph = 5/2 * η * (1 + W)) :
    5/4 * (W * (ph * (((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10))
      + 21 * (ph^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6)))
      + 126/5 * ph^2 + 6/5 * η + 6/5 * d * η + η
    ≤ 6 * η * ((d : ℝ) + 1)^2 * (1 + W)^2 := by
  subst hph
  exact H_main η W d hd hη0 hW0 hηd
theorem R2_zero (u η M W b ρ0 B0 pm ph : ℝ) (D : ℕ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η)
    (hηu : η ≤ u) (hun : u * ((D : ℝ) + 1) ≤ 1/16) (hM : 0 ≤ M) (hW : 0 ≤ W) (hb0 : 0 ≤ b)
    (hpm : pm = u * (((D : ℝ) + 1) + u * ((D : ℝ) + 1)^2) * M) (hph : ph = 5/2 * η * (1 + W))
    (hρ0 : ρ0 = u * (23/20 * (((D : ℝ) + 1) + 2) + 36/5))
    (hB : (1 + u) * B0 ≤ 63/50 * pm^2 + 126/5 * ph^2 + 6/5 * η) :
    (1 + u) * (2 * b * 0 + 0^2 + ρ0 * (b + 0)^2 + B0) + u * b^2 + η ≤
      2 * ((D : ℝ) + 7 * 0 + 6) * u * b^2 + 3 * (0 + 1) * (((D : ℝ) + 3 * 0 + 2)^2) * u^2 * M^2
      + 2 * W * M * u * 0 * ((D : ℝ) + 2 * 0 + 1) + 6 * η * ((0 + 1)^2) * ((1 + W)^2) := by
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have hpm0 : 0 ≤ pm := by rw [hpm]; positivity
  have hV : ((1 + u) * ρ0 + u) * b^2 ≤ 2 * ((D : ℝ) + 6) * u * b^2 := by
    apply mul_le_mul_of_nonneg_right _ (sq_nonneg b)
    rw [hρ0]
    nlinarith [mul_nonneg hu0 hD0]
  have hpm1 : pm ≤ 17/16 * (u * ((D : ℝ) + 1) * M) := by
    rw [hpm]
    have h0 : 0 ≤ u * ((D : ℝ) + 1) * M := by positivity
    nlinarith [mul_le_mul_of_nonneg_right hun h0]
  have hpm2 : pm^2 ≤ (17/16)^2 * (u * ((D : ℝ) + 1) * M)^2 := by
    have := pow_le_pow_left₀ hpm0 hpm1 2
    rw [mul_pow] at this; exact this
  have hpm3 : (u * ((D : ℝ) + 1) * M)^2 ≤ u^2 * ((D : ℝ) + 2)^2 * M^2 := by
    have : (u * ((D : ℝ) + 1) * M)^2 = u^2 * ((D : ℝ) + 1)^2 * M^2 := by ring
    rw [this]
    have h1 : ((D : ℝ) + 1)^2 ≤ ((D : ℝ) + 2)^2 := by nlinarith
    have h2 : 0 ≤ u^2 * M^2 := by positivity
    nlinarith [mul_le_mul_of_nonneg_left h1 h2]
  have hph2 : 126/5 * ph^2 ≤ 63/100 * (η * (1 + W)^2) := by
    have : ph^2 = 25/4 * (η * (1 + W)^2) * η := by rw [hph]; ring
    rw [this]
    have h0 : 0 ≤ η * (1 + W)^2 := by positivity
    have hηs : η ≤ 1/256 := by linarith
    nlinarith [mul_le_mul_of_nonneg_left hηs h0]
  have hη1 : η ≤ η * (1 + W)^2 := by nlinarith [mul_nonneg hη0 (by nlinarith : (0:ℝ) ≤ (1 + W)^2 - 1)]
  have hW1 : 0 ≤ u^2 * M^2 := by positivity
  have hfin : (1 + u) * (2 * b * 0 + 0^2 + ρ0 * (b + 0)^2 + B0) + u * b^2 + η
      = ((1 + u) * ρ0 + u) * b^2 + (1 + u) * B0 + η := by ring
  rw [hfin]
  nlinarith [hV, hB, hpm2, hpm3, hph2, hη1, mul_nonneg hW1 (sq_nonneg ((D : ℝ) + 2))]

theorem R2_pos_core (u η M W b A ρ Bd p0 p1 pm q ph Ed : ℝ) (D d : ℕ) (hu0 : 0 ≤ u) (hW : 0 ≤ W)
    (hb0 : 0 ≤ b) (hb : b ≤ W / 2) (hA0 : 0 ≤ A) (hρ : 0 ≤ ρ)
    (hS : (1 + u) * (1 + ρ) ≤ 5/4)
    (hV : (1 + u) * ρ + u ≤ 2 * ((D : ℝ) + 7 * d + 6) * u)
    (hAle : A ≤ p0 * (((d : ℝ) + 1) / 2) + p1 * (((d : ℝ) - 1) * (d + 12) / 10))
    (hA2 : A^2 = Ed)
    (hEd : Ed ≤ 21/20 * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))
        + 21 * (ph^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6)))
    (hp0' : p0 = pm + ph) (hp1' : p1 = q + ph)
    (hUx : 5/4 * (W * (pm * (((d : ℝ) + 1) / 2) + q * (((d : ℝ) - 1) * (d + 12) / 10))
      + 21/20 * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6)))
      + 63/50 * pm^2
      ≤ 3 * ((d : ℝ) + 1) * (((D : ℝ) + 1) + 3 * d + 1)^2 * u^2 * M^2 + 2 * W * M * u * d * (((D : ℝ) + 1) + 2 * d))
    (hHx : 5/4 * (W * (ph * (((d : ℝ) + 1) / 2 + ((d : ℝ) - 1) * (d + 12) / 10))
      + 21 * (ph^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6)))
      + 126/5 * ph^2 + 6/5 * η + 6/5 * d * η + η
      ≤ 6 * η * ((d : ℝ) + 1)^2 * (1 + W)^2)
    (hBd : (1 + u) * Bd ≤ 63/50 * pm^2 + 126/5 * ph^2 + 6/5 * η + 6/5 * d * η) :
    (1 + u) * (2 * b * A + A^2 + ρ * (b + A)^2 + Bd) + u * b^2 + η ≤
      2 * ((D : ℝ) + 7 * d + 6) * u * b^2 + 3 * ((d : ℝ) + 1) * (((D : ℝ) + 3 * d + 2)^2) * u^2 * M^2
      + 2 * W * M * u * d * ((D : ℝ) + 2 * d + 1) + 6 * η * (((d : ℝ) + 1)^2) * ((1 + W)^2) := by
  have hSnn : 0 ≤ (1 + u) * (1 + ρ) := by positivity
  have hkey : (1 + u) * (2 * b * A + A^2 + ρ * (b + A)^2 + Bd) + u * b^2 + η
      = ((1 + u) * ρ + u) * b^2 + ((1 + u) * (1 + ρ)) * (2 * b * A + A^2) + (1 + u) * Bd + η := by ring
  rw [hkey]
  have h2bA : 2 * b * A ≤ W * A := by nlinarith
  have h3 : ((1 + u) * (1 + ρ)) * (2 * b * A + A^2) ≤ 5/4 * (W * A + A^2) := by
    have a1 : 2 * b * A + A^2 ≤ W * A + A^2 := by linarith
    have a2 : 0 ≤ 2 * b * A + A^2 := by positivity
    have a3 : 0 ≤ W * A + A^2 := by positivity
    calc ((1 + u) * (1 + ρ)) * (2 * b * A + A^2) ≤ ((1 + u) * (1 + ρ)) * (W * A + A^2) :=
          mul_le_mul_of_nonneg_left a1 hSnn
      _ ≤ 5/4 * (W * A + A^2) := mul_le_mul_of_nonneg_right hS a3
  have h4 : W * A ≤ W * (p0 * (((d : ℝ) + 1) / 2) + p1 * (((d : ℝ) - 1) * (d + 12) / 10)) :=
    mul_le_mul_of_nonneg_left hAle hW
  have hVb : ((1 + u) * ρ + u) * b^2 ≤ 2 * ((D : ℝ) + 7 * d + 6) * u * b^2 :=
    mul_le_mul_of_nonneg_right hV (sq_nonneg b)
  rw [hp0', hp1'] at h4
  linarith [h3, h4, hVb, hEd, hUx, hHx, hBd, hA2]
theorem R2_final (u η M W : ℝ) (D d : ℕ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η)
    (hηd : ((d : ℝ) + 1) * η ≤ u) (hτ : ((d : ℝ) + D + 1) * u ≤ 1/16)
    (hM : 0 ≤ M) (hW : 0 ≤ W) (hWM : W ≤ 2 * M)
    (P ρ E B : ℕ → ℝ) (p0 p1 : ℝ)
    (hPdef : ∀ k : ℕ, P k = u * (((D : ℝ) + 1 + k + u * (((D : ℝ) + 1)^2 + 131/10 * k * ((D : ℝ) + 1) + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W))
    (hρdef : ∀ k : ℕ, ρ k = u * (23/20 * (((D : ℝ) + 1) + 2) + 3 * k + 36/5) + 21/5 * η * k)
    (hp0 : p0 = u * (((D : ℝ) + 1) + u * ((D : ℝ) + 1)^2) * M + 5/2 * η * (1 + W))
    (hp1 : p1 = u * M * (1 + 131/10 * u * ((D : ℝ) + 1) + 131/20 * u * d) + u * W * (303/100 + 98/5 * u * d)
        + 5/2 * η * (1 + W))
    (hEdef : ∀ k : ℕ, E k = k * p0^2 + p0 * p1 * k * (k - 1) + p1^2 * (k - 1) * k * (2 * k - 1) / 6)
    (hBdef : ∀ k : ℕ, B k = (1 + u)^(2 * k) * (((1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η)
        + k * ((1 + u) * η)))
    (A b : ℝ) (hA0 : 0 ≤ A) (hA2 : A^2 = E d) (hb0 : 0 ≤ b) (hb : b ≤ W / 2) :
    (1 + u) * (2 * b * A + A^2 + ρ d * (b + A)^2 + B d) + u * b^2 + η ≤
      2 * ((D : ℝ) + 7 * d + 6) * u * b^2 + 3 * ((d : ℝ) + 1) * (((D : ℝ) + 3 * d + 2)^2) * u^2 * M^2
      + 2 * W * M * u * d * ((D : ℝ) + 2 * d + 1) + 6 * η * (((d : ℝ) + 1)^2) * ((1 + W)^2) := by
  have hdR0 : (0 : ℝ) ≤ d := Nat.cast_nonneg d
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have hηu : η ≤ u := by nlinarith
  have hn1 : (1 : ℝ) ≤ (D : ℝ) + 1 := by linarith
  obtain ⟨pm, hpm⟩ : ∃ pm : ℝ, pm = u * (((D : ℝ) + 1) + u * ((D : ℝ) + 1)^2) * M := ⟨_, rfl⟩
  obtain ⟨ph, hph⟩ : ∃ ph : ℝ, ph = 5/2 * η * (1 + W) := ⟨_, rfl⟩
  obtain ⟨q, hq⟩ : ∃ q : ℝ, q = u * M * (1 + 131/10 * u * ((D : ℝ) + 1) + 131/20 * u * d)
      + u * W * (303/100 + 98/5 * u * d) := ⟨_, rfl⟩
  have hp0' : p0 = pm + ph := by rw [hp0, hpm, hph]
  have hp1' : p1 = q + ph := by rw [hp1, hq, hph]
  have hP0 : P 0 = pm + ph := by rw [hPdef 0, hpm, hph]; simp only [Nat.cast_zero]; ring
  have hpm0 : 0 ≤ pm := by rw [hpm]; positivity
  have hph0 : 0 ≤ ph := by rw [hph]; positivity
  have hq0 : 0 ≤ q := by rw [hq]; positivity
  have hτ' : u * (((D : ℝ) + 1) + d) ≤ 1/16 := by nlinarith
  have hBb := B_bound u η pm ph D d hu0 hη0 hτ hu1
  rw [← hP0] at hBb
  have hBd : (1 + u) * B d ≤ 63/50 * pm^2 + 126/5 * ph^2 + 6/5 * η + 6/5 * d * η := by
    rw [hBdef d]; exact hBb
  rcases Nat.eq_zero_or_pos d with hd0 | hdpos
  · subst hd0
    have hE0 : E 0 = 0 := by rw [hEdef 0]; simp
    have hA : A = 0 := by
      have h : A^2 = 0 := by rw [hA2, hE0]
      exact (pow_eq_zero_iff (two_ne_zero)).mp h
    subst hA
    have hρ0 : ρ 0 = u * (23/20 * (((D : ℝ) + 1) + 2) + 36/5) := by rw [hρdef 0]; simp
    have hBd0 : (1 + u) * B 0 ≤ 63/50 * pm^2 + 126/5 * ph^2 + 6/5 * η := by
      have := hBd; simp only [Nat.cast_zero, mul_zero, zero_mul, add_zero] at this; exact this
    have hun : u * ((D : ℝ) + 1) ≤ 1/16 := by
      simp only [Nat.cast_zero, zero_add] at hτ; linarith
    have hηu' : η ≤ u := hηu
    simp only [Nat.cast_zero]
    exact R2_zero u η M W b (ρ 0) (B 0) pm ph D hu0 hu1 hη0 hηu' hun hM hW hb0 hpm hph hρ0 hBd0
  · have hdR : (1 : ℝ) ≤ d := by exact_mod_cast hdpos
    have hηd' : ((d : ℝ) + 1) * η ≤ 1/256 := by linarith
    obtain ⟨hS, hV⟩ := rho_d_bounds u η D d hdpos hu0 hu1 hη0 hηd hτ
    rw [← hρdef d] at hS hV
    have hp0nn : 0 ≤ p0 := by rw [hp0']; positivity
    have hp1nn : 0 ≤ p1 := by rw [hp1']; positivity
    have hEle := E_le_Ap p0 p1 d hdpos hp0nn hp1nn
    have hd1 : (0 : ℝ) ≤ (d : ℝ) - 1 := by linarith
    have hApnn : 0 ≤ p0 * (((d : ℝ) + 1) / 2) + p1 * (((d : ℝ) - 1) * (d + 12) / 10) := by positivity
    have hAle : A ≤ p0 * (((d : ℝ) + 1) / 2) + p1 * (((d : ℝ) - 1) * (d + 12) / 10) := by
      have h2 : A^2 ≤ (p0 * (((d : ℝ) + 1) / 2) + p1 * (((d : ℝ) - 1) * (d + 12) / 10))^2 := by
        rw [hA2, hEdef d]; linarith [hEle]
      exact (pow_le_pow_iff_left₀ hA0 hApnn (two_ne_zero)).mp h2
    have hEy := E_young pm q ph d
    rw [← hp0', ← hp1'] at hEy
    have hEd : E d ≤ 21/20 * ((d : ℝ) * pm^2 + pm * q * d * (d - 1) + q^2 * (((d : ℝ) - 1) * d * (2 * d - 1) / 6))
        + 21 * (ph^2 * ((d : ℝ) * (d + 1) * (2 * d + 1) / 6)) := by
      rw [hEdef d]; linarith [hEy]
    have hUx := U_main' u ((D : ℝ) + 1) M W pm q d hdpos hu0 hu1 hτ' hn1 hM hW hWM hpm hq
    have hHx := H_main' η W ph d hdpos hη0 hW hηd' hph
    have hρnn : 0 ≤ ρ d := by rw [hρdef d]; positivity
    exact R2_pos_core u η M W b A (ρ d) (B d) p0 p1 pm q ph (E d) D d hu0 hW hb0 hb hA0 hρnn hS hV hAle
      hA2 hEd hp0' hp1' hUx hHx hBd
theorem arith_seq (u η M W : ℝ) (D d : ℕ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1/256) (hη0 : 0 ≤ η)
    (hηd : ((d : ℝ) + 1) * η ≤ u) (hτ : ((d : ℝ) + D + 1) * u ≤ 1/16)
    (hM : 0 ≤ M) (hW : 0 ≤ W) (hWM : W ≤ 2 * M) :
    ∃ (P E ρ B : ℕ → ℝ) (A : ℝ), (∀ k, 0 ≤ ρ k) ∧
      (((1 + u)^(D+1) - 1) * M + η ≤ P 0) ∧
      ((1 + u)^(D+3) - 1 ≤ ρ 0) ∧
      ((1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η ≤ B 0) ∧
      (0 ≤ E 0) ∧
      (∀ k, k < d →
        (1 + u) * (P k + (W + 2 * P k) * (((1 + u)^3 - 1) + (1 + u)^2 * η) + η) + u * M ≤ P (k+1) ∧
        E k + (P k)^2 ≤ E (k+1) ∧
        ((1 + u)^2 * ρ k + 2 * u + u^2 ≤ ρ (k+1) ∧
          (1 + u)^7 - 1 + 4 * η * (1 + u)^5 ≤ ρ (k+1)) ∧
        (1 + u)^2 * B k + (1 + u) * η ≤ B (k+1)) ∧
      (∀ k, k < d → P k ≤ P (k+1) ∧ E k ≤ E (k+1) ∧ ρ k ≤ ρ (k+1) ∧ B k ≤ B (k+1)) ∧
      0 ≤ A ∧ E d ≤ A^2 ∧
      (∀ b : ℝ, 0 ≤ b → b ≤ W / 2 →
        (1 + u) * (2 * b * A + A^2 + ρ d * (b + A)^2 + B d) + u * b^2 + η ≤
          2 * ((D : ℝ) + 7 * d + 6) * u * b^2 + 3 * ((d : ℝ) + 1) * (((D : ℝ) + 3 * d + 2)^2) * u^2 * M^2
          + 2 * W * M * u * d * ((D : ℝ) + 2 * d + 1) + 6 * η * (((d : ℝ) + 1)^2) * ((1 + W)^2)) := by
  have hdR : (0 : ℝ) ≤ d := Nat.cast_nonneg d
  have hDR : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have hηu : η ≤ u := by nlinarith
  have hn1 : (1 : ℝ) ≤ (D : ℝ) + 1 := by linarith
  obtain ⟨P, hPdef⟩ : ∃ P : ℕ → ℝ, ∀ k : ℕ, P k = u * (((D : ℝ) + 1 + k + u * (((D : ℝ) + 1)^2 + 131/10 * k * ((D : ℝ) + 1) + 131/20 * k^2)) * M
          + (303/100 * k + 98/5 * u * k^2) * W) + 5/2 * (k + 1) * η * (1 + W) := ⟨_, fun k => rfl⟩
  obtain ⟨ρ, hρdef⟩ : ∃ ρ : ℕ → ℝ, ∀ k : ℕ, ρ k = u * (23/20 * (((D : ℝ) + 1) + 2) + 3 * k + 36/5) + 21/5 * η * k :=
    ⟨_, fun k => rfl⟩
  obtain ⟨p0, hp0⟩ : ∃ p0 : ℝ, p0 = u * (((D : ℝ) + 1) + u * ((D : ℝ) + 1)^2) * M + 5/2 * η * (1 + W) := ⟨_, rfl⟩
  obtain ⟨p1, hp1⟩ : ∃ p1 : ℝ, p1 = u * M * (1 + 131/10 * u * ((D : ℝ) + 1) + 131/20 * u * d) + u * W * (303/100 + 98/5 * u * d)
        + 5/2 * η * (1 + W) := ⟨_, rfl⟩
  obtain ⟨E, hEdef⟩ : ∃ E : ℕ → ℝ, ∀ k : ℕ, E k = k * p0^2 + p0 * p1 * k * (k - 1) + p1^2 * (k - 1) * k * (2 * k - 1) / 6 :=
    ⟨_, fun k => rfl⟩
  obtain ⟨B, hBdef⟩ : ∃ B : ℕ → ℝ, ∀ k : ℕ, B k = (1 + u)^(2 * k) * (((1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η)
        + k * ((1 + u) * η)) := ⟨_, fun k => rfl⟩
  have hP0nn : ∀ k : ℕ, 0 ≤ P k := by
    intro k; rw [hPdef k]; positivity
  have hPmono : ∀ k k' : ℕ, k ≤ k' → P k ≤ P k' := by
    intro k k' hkk
    rw [hPdef k, hPdef k']
    exact P_mono u η M W ((D : ℝ) + 1) k k' hu0 hη0 hM hW hn1 (Nat.cast_nonneg k) (by exact_mod_cast hkk)
  have hp0nn : 0 ≤ p0 := by rw [hp0]; positivity
  have hp1nn : 0 ≤ p1 := by rw [hp1]; positivity
  have hEnn : ∀ k : ℕ, 0 ≤ E k := by
    intro k
    rw [hEdef k]
    rcases Nat.eq_zero_or_pos k with h | h
    · subst h; simp
    · have hk1 : (1 : ℝ) ≤ k := by exact_mod_cast h
      have a1 : 0 ≤ (k : ℝ) - 1 := by linarith
      have a2 : 0 ≤ 2 * (k : ℝ) - 1 := by linarith
      have b1 := mul_nonneg hp0nn hp1nn
      have c1 : 0 ≤ p0 * p1 * k * (k - 1) := mul_nonneg (mul_nonneg b1 (Nat.cast_nonneg k)) a1
      have c2 : 0 ≤ p1^2 * (k - 1) * k * (2 * k - 1) / 6 := by
        apply div_nonneg _ (by norm_num)
        exact mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg p1) a1) (Nat.cast_nonneg k)) a2
      have c3 : 0 ≤ (k : ℝ) * p0^2 := mul_nonneg (Nat.cast_nonneg k) (sq_nonneg p0)
      linarith
  have hBc : 0 ≤ (1 + u) * η := by positivity
  have hB0nn : 0 ≤ (1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η := by positivity
  refine ⟨P, E, ρ, B, Real.sqrt (E d), ?_, ?_, ?_, ?_, ?_, ?_, ?_, Real.sqrt_nonneg _, ?_, ?_⟩
  · intro k; rw [hρdef k]; positivity
  · rw [hPdef 0]
    simp only [Nat.cast_zero]
    exact P0_le u η M W D hu0 hη0 hM hW (by nlinarith)
  · rw [hρdef 0]
    simp only [Nat.cast_zero]
    have := rho0_le u D hu0 (by nlinarith)
    linarith
  · rw [hBdef 0]; simp
  · rw [hEdef 0]; simp
  · intro k hk
    have hkR : (k : ℝ) + 1 ≤ d := by exact_mod_cast hk
    have hx : u * (((D : ℝ) + 1) + k + 1) ≤ 1/16 := by nlinarith
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hPdef (k+1), hPdef k]
      push_cast
      exact P_step u η M W ((D : ℝ) + 1) k hu0 hu1 hη0 hηu hM hW hn1 (Nat.cast_nonneg k) hx
    · have hk' : (k : ℝ) ≤ d := by linarith
      have hPl := P_le_lin u η M W ((D : ℝ) + 1) k d hu0 hη0 hM hW hn1 (Nat.cast_nonneg k) hk'
      rw [← hPdef k, ← hp0, ← hp1] at hPl
      have hPk := hP0nn k
      have hE1 : E (k+1) - E k = (p0 + k * p1)^2 := by
        rw [hEdef (k+1), hEdef k]; push_cast; ring
      have := mul_self_le_mul_self hPk hPl
      linarith [hE1, this, sq_nonneg (P k)]
    · have hηk : η * k ≤ u := by
        have : η * k ≤ η * ((d : ℝ) + 1) := mul_le_mul_of_nonneg_left (by linarith) hη0
        nlinarith
      have := rho_step u η ((D : ℝ) + 1) k hu0 hu1 hη0 hn1 (Nat.cast_nonneg k) hx hηk
      rw [hρdef (k+1), hρdef k]
      push_cast
      exact this
    · rw [hBdef (k+1), hBdef k]
      have hp : 1 ≤ (1 + u)^(2 * (k+1)) := one_le_pow₀ (by linarith)
      have hpp : (1 + u)^(2 * (k+1)) = (1 + u)^(2 * k) * (1 + u)^2 := by
        rw [← pow_add]; ring_nf
      push_cast
      generalize (1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η = B0 at *
      generalize (1 + u)^(2 * k) = X at *
      generalize (1 + u)^(2 * (k+1)) = Y at *
      have h2 : (1 + u) * η ≤ Y * ((1 + u) * η) := by nlinarith [mul_nonneg hBc (sub_nonneg.2 hp)]
      have h4 : Y * (B0 + ((k : ℝ) + 1) * ((1 + u) * η)) = (1 + u)^2 * (X * (B0 + (k : ℝ) * ((1 + u) * η))) + Y * ((1 + u) * η) := by
        rw [hpp]; ring
      rw [h4]
      linarith
  · intro k hk
    refine ⟨?_, ?_, ?_, ?_⟩
    · exact hPmono k (k+1) (by omega)
    · have hE1 : E (k+1) - E k = (p0 + k * p1)^2 := by
        rw [hEdef (k+1), hEdef k]; push_cast; ring
      linarith [hE1, sq_nonneg (p0 + k * p1)]
    · have hρ1 : ρ (k+1) - ρ k = 3 * u + 21/5 * η := by
        rw [hρdef (k+1), hρdef k]; push_cast; ring
      linarith [hρ1]
    · rw [hBdef (k+1), hBdef k]; push_cast
      have hp : (1 + u)^(2 * k) ≤ (1 + u)^(2 * (k+1)) := pow_le_pow_right₀ (by linarith) (by omega)
      have hr : 0 ≤ ((1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η) + (k:ℝ) * ((1 + u) * η) :=
        add_nonneg hB0nn (mul_nonneg (Nat.cast_nonneg k) hBc)
      have h3 : ((1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η) + (k:ℝ) * ((1 + u) * η)
          ≤ ((1 + u)^(D+3) * (P 0)^2 + (1 + u)^D * η) + ((k:ℝ) + 1) * ((1 + u) * η) := by
        nlinarith
      exact mul_le_mul hp h3 hr (by positivity)
  · exact (Real.sq_sqrt (hEnn d)).ge
  · intro b hb0 hb
    exact R2_final u η M W D d hu0 hu1 hη0 hηd hτ hM hW hWM P ρ E B p0 p1 hPdef hρdef hp0 hp1 hEdef hBdef
      (Real.sqrt (E d)) b (Real.sqrt_nonneg _) (Real.sq_sqrt (hEnn d)) hb0 hb
theorem depth_le_len {E : Type*} : ∀ (t : Tree E), (∀ b ∈ t.leaves, b ≠ []) → t.depth + 1 ≤ t.flat.length
  | Tree.leaf b, h => by
    have : b ≠ [] := h b (by simp [Tree.leaves])
    have h1 := List.length_pos_of_ne_nil this
    simp only [Tree.flat, Tree.depth]
    omega
  | Tree.node l r, h => by
    have hl : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => h b (by simp [Tree.leaves, hb])
    have hr : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => h b (by simp [Tree.leaves, hb])
    have h1 := depth_le_len l hl
    have h2 := depth_le_len r hr
    simp only [Tree.flat, Tree.depth, List.length_append]
    omega

theorem vr_nonneg (X : List ℝ) : 0 ≤ vr X := by
  unfold vr
  apply div_nonneg
  · exact List.sum_nonneg (by intro x hx; simp at hx; obtain ⟨y, _, rfl⟩ := hx; positivity)
  · positivity

theorem vr_le (X : List ℝ) (hX : X ≠ []) (lo hi : ℝ) (h : ∀ x ∈ X, lo ≤ x ∧ x ≤ hi) :
    vr X ≤ (hi - lo)^2 / 4 := by
  have hpos : (0 : ℝ) < X.length := by exact_mod_cast List.length_pos_of_ne_nil hX
  have hQ : vr X = (X.map fun x => (x - X.sum / X.length) * (x - X.sum / X.length)).sum / X.length := by
    simp [vr, sq]
  rw [hQ, div_le_iff₀ hpos]
  have hS := sum_sq_shift X ((lo + hi) / 2)
  have hQ1 := sum_sq_shift X (X.sum / X.length)
  have hX' : X.sum = X.length * (X.sum / X.length) := by field_simp
  have hle : (X.map fun x => (x - (lo + hi) / 2) * (x - (lo + hi) / 2)).sum ≤ X.length * ((hi - lo)^2 / 4) := by
    have h2 : (X.map fun x => (x - (lo + hi) / 2) * (x - (lo + hi) / 2)).sum ≤ (X.map fun _ => (hi - lo)^2 / 4).sum := by
      apply List.sum_le_sum
      intro x hx
      have := h x hx
      nlinarith [this.1, this.2]
    have h3 : (X.map fun _ => (hi - lo)^2 / 4).sum = X.length * ((hi - lo)^2 / 4) := by simp
    rw [h3] at h2; exact h2
  have key : (X.map fun x => (x - X.sum / X.length) * (x - X.sum / X.length)).sum
      ≤ (X.map fun x => (x - (lo + hi) / 2) * (x - (lo + hi) / 2)).sum := by
    rw [hS, hQ1]
    generalize X.sum / X.length = m at *
    generalize X.sum = S0 at *
    have e : S0 * (m - (lo + hi) / 2) = X.length * m * (m - (lo + hi) / 2) := by rw [hX']
    nlinarith [e, mul_nonneg hpos.le (sq_nonneg (m - (lo + hi) / 2))]
  linarith

theorem fp_main : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (((2 : ℝ) * ((D : ℝ) + ((7 : ℝ) * (t.depth : ℝ)) + (6 : ℝ)) * F.u * (vr X)) + ((3 : ℝ) * ((t.depth : ℝ) + (1 : ℝ)) * (((D : ℝ) + ((3 : ℝ) * (t.depth : ℝ)) + (2 : ℝ)) ^ 2) * (F.u ^ 2) * ((max |lo| |hi|) ^ 2)) + ((2 : ℝ) * (hi - lo) * (max |lo| |hi|) * F.u * (t.depth : ℝ) * ((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ)) + (1 : ℝ))) + ((6 : ℝ) * F.η * (((t.depth : ℝ) + (1 : ℝ)) ^ 2) * (((1 : ℝ) + (hi - lo)) ^ 2))) := by
  intro F D lo hi X hX hbd hsm hN1 hN2 t hflat hleaves hdepth st hev w hw
  obtain ⟨hu1, -, -, hη1, hηe1⟩ := hsm
  have hu0 := F.hu
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hue0 := F.hue
  have hul0 := F.hul
  have hη1' : F.η ≤ 1/256 := by
    refine hη1.trans ?_
    norm_num
  have hlen := depth_le_len t hleaves
  rw [hflat] at hlen
  have hlenR : (t.depth : ℝ) + 1 ≤ X.length := by exact_mod_cast hlen
  have hηd : ((t.depth : ℝ) + 1) * F.η ≤ F.u := by
    have h1 : ((t.depth : ℝ) + 1) * F.η ≤ (X.length : ℝ) * F.η := mul_le_mul_of_nonneg_right hlenR hη0
    have h2 : (X.length : ℝ) * F.η ≤ (X.length : ℝ) * (F.η + F.ηe) :=
      mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg _)
    linarith
  have hτ : ((t.depth : ℝ) + D + 1) * F.u ≤ 1/16 := by
    have h0 : (0 : ℝ) ≤ (t.depth : ℝ) + D + 1 := by positivity
    have := mul_le_mul_of_nonneg_left (show F.u ≤ F.u + F.ue + F.ul by linarith) h0
    linarith
  obtain ⟨x0, hx0⟩ := List.exists_mem_of_ne_nil X hX
  have hbx := hbd x0 hx0
  have hlohi : lo ≤ hi := hbx.1.trans hbx.2
  set M := max |lo| |hi| with hMdef
  have hlo : |lo| ≤ M := le_max_left _ _
  have hhi : |hi| ≤ M := le_max_right _ _
  have hM0 : 0 ≤ M := (abs_nonneg _).trans hlo
  have hWM : hi - lo ≤ 2 * M := by
    have := le_abs_self hi; have := neg_abs_le lo; linarith
  obtain ⟨P, E, ρ, B, A, hρ, hP0, hρ0, hB0, hE0, hstep, hmono, hA0, hEA, hfin⟩ :=
    arith_seq F.u F.η M (hi - lo) D t.depth hu0 hu1 hη0 hηd hτ hM0 (by linarith) hWM
  have hflatb : ∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi := by rw [hflat]; exact hbd
  have hInv := tree_inv F D t.depth lo hi M hlo hhi hu1 hη1' P E ρ B hρ hP0 hρ0 hB0 hE0 hstep hmono
    t hleaves hflatb t.depth le_rfl le_rfl st hev
  rw [hflat] at hInv
  have hfs := final_step F X hX (E t.depth) (ρ t.depth) (B t.depth) A (hρ _) hA0 hEA (P t.depth) st hInv w hw
  have hV0 := vr_nonneg X
  have hVle := vr_le X hX lo hi hbd
  set b := Real.sqrt (vr X) with hbdef
  have hb0 : 0 ≤ b := Real.sqrt_nonneg _
  have hbb : b ^ 2 = vr X := Real.sq_sqrt hV0
  have hb : b ≤ (hi - lo) / 2 := by
    have : b ^ 2 ≤ ((hi - lo) / 2)^2 := by rw [hbb]; nlinarith
    exact (pow_le_pow_iff_left₀ hb0 (by linarith) (by norm_num)).1 this
  have hf := hfin b hb0 hb
  rw [← hbb] at hfs ⊢
  calc _ ≤ (1 + F.u) * (2 * b * A + A^2 + ρ t.depth * (b + A)^2 + B t.depth) + F.u * b^2 + F.η := hfs
    _ ≤ _ := by linarith [hf]

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (((2 : ℝ) * ((D : ℝ) + ((7 : ℝ) * (t.depth : ℝ)) + (6 : ℝ)) * F.u * (vr X)) + ((3 : ℝ) * ((t.depth : ℝ) + (1 : ℝ)) * (((D : ℝ) + ((3 : ℝ) * (t.depth : ℝ)) + (2 : ℝ)) ^ 2) * (F.u ^ 2) * ((max |lo| |hi|) ^ 2)) + ((2 : ℝ) * (hi - lo) * (max |lo| |hi|) * F.u * (t.depth : ℝ) * ((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ)) + (1 : ℝ))) + ((6 : ℝ) * F.η * (((t.depth : ℝ) + (1 : ℝ)) ^ 2) * (((1 : ℝ) + (hi - lo)) ^ 2))) := by
  exact fp_main

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.VarianceWelford
