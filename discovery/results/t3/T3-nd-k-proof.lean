import FPStatements

namespace Discovery.FP.FoldNDK

open Discovery

-- helper lemmas here

theorem sum_map_le_aux {α : Type*} (l : List α) (f g : α → ℝ) (h : ∀ x ∈ l, f x ≤ g x) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem sum_map_nonneg_aux {α : Type*} (l : List α) (f : α → ℝ) (h : ∀ x ∈ l, 0 ≤ f x) :
    0 ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem sum_map_le_const_aux {α : Type*} (l : List α) (f : α → ℝ) (C : ℝ)
    (h : ∀ x ∈ l, f x ≤ C) : (l.map f).sum ≤ (l.length : ℝ) * C := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem sum_map_ge_mem_aux {α : Type*} (l : List α) (f : α → ℝ) (h : ∀ x ∈ l, 0 ≤ f x)
    (a : α) (ha : a ∈ l) : f a ≤ (l.map f).sum := by
  induction l with
  | nil => simp at ha
  | cons b t ih =>
    simp only [List.map_cons, List.sum_cons]
    have hb := h b (by simp)
    have ht := sum_map_nonneg_aux t f (fun x hx => h x (by simp [hx]))
    rcases List.mem_cons.mp ha with h' | h'
    · rw [h']; linarith
    · have := ih (fun x hx => h x (by simp [hx])) h'
      linarith

theorem sum_map_aff_aux {α : Type*} (l : List α) (f : α → ℝ) (a b : ℝ) :
    (l.map (fun x => a * f x + b)).sum = a * (l.map f).sum + (l.length : ℝ) * b := by
  induction l with
  | nil => simp
  | cons y t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    rw [ih]; ring

theorem sum_map_lin_aux {α : Type*} (l : List α) (f g : α → ℝ) (a c b : ℝ) :
    (l.map (fun x => a * f x + c * g x + b)).sum =
      a * (l.map f).sum + c * (l.map g).sum + (l.length : ℝ) * b := by
  induction l with
  | nil => simp
  | cons y t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    rw [ih]; ring

theorem sum_shift_aux (l : List ℝ) (c r m : ℝ) :
    (l.map fun x => Real.exp (c * (x - r))).sum =
      Real.exp (-(c * (r - m))) * (l.map fun x => Real.exp (c * (x - m))).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih, mul_add, ← Real.exp_add]
    have e : -(c * (r - m)) + c * (a - m) = c * (a - r) := by ring
    rw [e]

theorem sum_exp_ge_one_aux (l : List ℝ) (c m : ℝ) (hm : m ∈ l) :
    1 ≤ (l.map fun x => Real.exp (c * (x - m))).sum := by
  have h := sum_map_ge_mem_aux l (fun x => Real.exp (c * (x - m)))
    (fun _ _ => (Real.exp_pos _).le) m hm
  have h0 : Real.exp (c * (m - m)) = 1 := by rw [sub_self, mul_zero, Real.exp_zero]
  exact le_of_eq_of_le h0.symm h

theorem exp_neg_le_aux (c u : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hc : c * u ≤ c - 1) :
    Real.exp (-(c * u)) ≤ 1 - u := by
  by_contra hcon
  push_neg at hcon
  have h1 := Real.add_one_le_exp (c * u)
  have h5 : (1 - u) * Real.exp (c * u) < Real.exp (-(c * u)) * Real.exp (c * u) :=
    mul_lt_mul_of_pos_right hcon (Real.exp_pos _)
  rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at h5
  have h6 := mul_le_mul_of_nonneg_left h1 (by linarith : (0:ℝ) ≤ 1 - u)
  have h7 := mul_nonneg hu (by linarith : (0:ℝ) ≤ c - 1 - c * u)
  nlinarith [h5, h6, h7]

theorem exp_le_aux (y : ℝ) (hy0 : 0 ≤ y) (hy : y ≤ 1/16) : Real.exp y ≤ 16/15 := by
  have h := Real.add_one_le_exp (-y)
  have h' : (15/16 : ℝ) ≤ Real.exp (-y) := by linarith
  have h2 := mul_le_mul_of_nonneg_left h' (Real.exp_pos y).le
  rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at h2
  linarith

theorem exp_ge_aux (p : ℝ) (hp : p ≤ 1/8) : 111/128 ≤ Real.exp (-(17/16) * p) := by
  have := Real.add_one_le_exp (-(17/16) * p)
  linarith

theorem rho_aux (u e : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/17) (he0 : 0 ≤ e) (he : e ≤ 1/17) :
    Real.exp (-(17/16) * (u + e)) ≤ (1 - u) * (1 - e) := by
  have a1 := exp_neg_le_aux (17/16) u hu0 (by linarith) (by linarith)
  have a2 := exp_neg_le_aux (17/16) e he0 (by linarith) (by linarith)
  have e1 : Real.exp (-(17/16) * (u + e)) = Real.exp (-(17/16 * u)) * Real.exp (-(17/16 * e)) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [e1]
  exact mul_le_mul a1 a2 (Real.exp_pos _).le (by linarith)

theorem sq_le_exp_aux (g u : ℝ) (hg : 0 ≤ g) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) :
    g ^ 2 ≤ Real.exp ((1 - u) * g) := by
  have h1 := Real.add_one_le_exp ((1 - u) * g / 2 - 1)
  have h2 : Real.exp ((1 - u) * g / 2) = Real.exp ((1 - u) * g / 2 - 1) * Real.exp 1 := by
    rw [← Real.exp_add]; congr 1; ring
  have h3 : (9/4 : ℝ) ≤ Real.exp 1 := by
    have a := Real.add_one_le_exp (1/2 : ℝ)
    have b : Real.exp 1 = Real.exp (1/2) * Real.exp (1/2) := by
      rw [← Real.exp_add]; congr 1; norm_num
    rw [b]
    nlinarith [a]
  have hy : 0 ≤ (1 - u) * g := mul_nonneg (by linarith) hg
  have h4 : g ≤ Real.exp ((1 - u) * g / 2) := by
    rw [h2]
    have h5 : (1 - u) * g / 2 * Real.exp 1 ≤ Real.exp ((1 - u) * g / 2 - 1) * Real.exp 1 :=
      mul_le_mul_of_nonneg_right (by linarith) (Real.exp_pos 1).le
    have h6 : (1 - u) * g / 2 * (9/4) ≤ (1 - u) * g / 2 * Real.exp 1 :=
      mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    nlinarith [mul_nonneg hg (by linarith : (0:ℝ) ≤ 1/256 - u)]
  have h7 : Real.exp ((1 - u) * g) = Real.exp ((1 - u) * g / 2) * Real.exp ((1 - u) * g / 2) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [h7]
  nlinarith [mul_le_mul h4 h4 hg (Real.exp_pos ((1 - u) * g / 2)).le]

theorem exp_quad_aux (z : ℝ) (hz : 0 ≤ z) : Real.exp z ≤ 1 + z + z ^ 2 * Real.exp z := by
  have hA := Real.add_one_le_exp (-z)
  have hmul : Real.exp (-z) * Real.exp z = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  have h1 := mul_le_mul_of_nonneg_right hA
    (mul_nonneg (by linarith : (0:ℝ) ≤ 1 + z) (Real.exp_pos z).le)
  have h2 : Real.exp (-z) * ((1 + z) * Real.exp z) = 1 + z := by
    calc Real.exp (-z) * ((1 + z) * Real.exp z)
        = (Real.exp (-z) * Real.exp z) * (1 + z) := by ring
      _ = 1 + z := by rw [hmul]; ring
  rw [h2] at h1
  nlinarith [h1]

theorem item_up_aux (x M u : ℝ) (hx : x ≤ M) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) :
    Real.exp (x + u * (M - x)) ≤
      1 * Real.exp x + u * (Real.exp x * (M - x)) + u ^ 2 * Real.exp M := by
  obtain ⟨g, hg⟩ : ∃ g, g = M - x := ⟨_, rfl⟩
  have hM : M = x + g := by linarith
  rw [← hg, hM]
  have hg0 : 0 ≤ g := by linarith
  have hz : 0 ≤ u * g := mul_nonneg hu0 hg0
  have hB := exp_quad_aux (u * g) hz
  have hsq := sq_le_exp_aux g u hg0 hu0 hu
  have e1 : Real.exp (x + u * g) = Real.exp (x + g) * Real.exp (-((1 - u) * g)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : Real.exp ((1 - u) * g) * Real.exp (-((1 - u) * g)) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have h3 : g ^ 2 * Real.exp (-((1 - u) * g)) ≤ 1 := by
    have := mul_le_mul_of_nonneg_right hsq (Real.exp_pos (-((1 - u) * g))).le
    linarith
  have hxz : Real.exp (x + u * g) = Real.exp x * Real.exp (u * g) := Real.exp_add _ _
  have h4 := mul_le_mul_of_nonneg_left hB (Real.exp_pos x).le
  have h5 : Real.exp x * ((u * g) ^ 2 * Real.exp (u * g)) =
      u ^ 2 * Real.exp (x + g) * (g ^ 2 * Real.exp (-((1 - u) * g))) := by
    calc Real.exp x * ((u * g) ^ 2 * Real.exp (u * g))
        = (u * g) ^ 2 * (Real.exp x * Real.exp (u * g)) := by ring
      _ = (u * g) ^ 2 * (Real.exp (x + g) * Real.exp (-((1 - u) * g))) := by rw [← hxz, e1]
      _ = u ^ 2 * Real.exp (x + g) * (g ^ 2 * Real.exp (-((1 - u) * g))) := by ring
  have h6 : u ^ 2 * Real.exp (x + g) * (g ^ 2 * Real.exp (-((1 - u) * g))) ≤
      u ^ 2 * Real.exp (x + g) * 1 :=
    mul_le_mul_of_nonneg_left h3 (mul_nonneg (sq_nonneg u) (Real.exp_pos _).le)
  rw [hxz]
  nlinarith [h4, h5, h6]

theorem gap_up_aux (X : List ℝ) (hX : X ≠ []) (u : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) :
    (X.map fun x => Real.exp (x + u * (lmax X - x))).sum ≤
      (X.map Real.exp).sum * (1 + u * gapG X + (X.length : ℝ) * u ^ 2) := by
  have hS : Real.exp (lmax X) ≤ (X.map Real.exp).sum :=
    sum_map_ge_mem_aux X Real.exp (fun _ _ => (Real.exp_pos _).le) _ (lmax_mem hX)
  have hSpos : 0 < (X.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hS
  have hG : gapG X * (X.map Real.exp).sum = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG; exact div_mul_cancel₀ _ hSpos.ne'
  have h1 : (X.map fun x => Real.exp (x + u * (lmax X - x))).sum ≤
      (X.map fun x => 1 * Real.exp x + u * (Real.exp x * (lmax X - x)) +
        u ^ 2 * Real.exp (lmax X)).sum := by
    apply sum_map_le_aux
    intro x hx
    exact item_up_aux x (lmax X) u (le_lmax hx) hu0 hu
  have h2 := sum_map_lin_aux X Real.exp (fun x => Real.exp x * (lmax X - x)) 1 u
    (u ^ 2 * Real.exp (lmax X))
  rw [h2, ← hG] at h1
  have h3 : (X.length : ℝ) * (u ^ 2 * Real.exp (lmax X)) ≤
      (X.length : ℝ) * (u ^ 2 * (X.map Real.exp).sum) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hS (sq_nonneg u)) (Nat.cast_nonneg _)
  nlinarith [h1, h3]

theorem gap_lo_aux (X : List ℝ) (hX : X ≠ []) (u : ℝ) :
    (X.map Real.exp).sum * Real.exp (-(u * gapG X)) ≤
      (X.map fun x => Real.exp (x - u * (lmax X - x))).sum := by
  have hS : Real.exp (lmax X) ≤ (X.map Real.exp).sum :=
    sum_map_ge_mem_aux X Real.exp (fun _ _ => (Real.exp_pos _).le) _ (lmax_mem hX)
  have hSpos : 0 < (X.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hS
  have hG : gapG X * (X.map Real.exp).sum = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG; exact div_mul_cancel₀ _ hSpos.ne'
  have h1 : (X.map fun x => (Real.exp (-(u * gapG X)) * (1 + u * gapG X)) * Real.exp x +
        (-(Real.exp (-(u * gapG X)) * u)) * (Real.exp x * (lmax X - x)) + 0).sum ≤
      (X.map fun x => Real.exp (x - u * (lmax X - x))).sum := by
    apply sum_map_le_aux
    intro x _
    have hA := Real.add_one_le_exp (u * gapG X - u * (lmax X - x))
    have e : Real.exp (x - u * (lmax X - x)) =
        Real.exp x * Real.exp (-(u * gapG X)) * Real.exp (u * gapG X - u * (lmax X - x)) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [e]
    have := mul_le_mul_of_nonneg_left hA
      (mul_pos (Real.exp_pos x) (Real.exp_pos (-(u * gapG X)))).le
    nlinarith [this]
  have h2 := sum_map_lin_aux X Real.exp (fun x => Real.exp x * (lmax X - x))
    (Real.exp (-(u * gapG X)) * (1 + u * gapG X)) (-(Real.exp (-(u * gapG X)) * u)) 0
  rw [h2, ← hG] at h1
  nlinarith [h1]

theorem block_lo_arith (p p0 q0 ue V B w Slo : ℝ) (h1 : p0 ≤ p) (h2 : p ≤ 1) (h3 : 0 ≤ p0)
    (h4 : 0 ≤ q0) (h5 : q0 ≤ 1 - ue) (hV : 0 ≤ V) (hB : 0 ≤ B)
    (hS : (1 - ue) * V - B ≤ Slo) (hw : p * Slo ≤ w) : p0 * q0 * V - B ≤ w := by
  have hp : 0 ≤ p := le_trans h3 h1
  have a1 : p0 * q0 ≤ p * (1 - ue) := mul_le_mul h1 h5 h4 hp
  have a2 := mul_le_mul_of_nonneg_right a1 hV
  have a3 := mul_nonneg hB (by linarith : (0:ℝ) ≤ 1 - p)
  have a4 := mul_le_mul_of_nonneg_left hS hp
  nlinarith [a2, a3, a4]

theorem block_hi_arith (p p1 q1 ue W B w Shi : ℝ) (h0 : 0 ≤ p) (h1 : p ≤ p1)
    (h2 : 1 + ue ≤ q1) (h3 : 0 ≤ ue) (hW : 0 ≤ W) (hB : 0 ≤ B)
    (hS : Shi ≤ (1 + ue) * W + B) (hw : w ≤ p * Shi) : w ≤ p1 * q1 * (W + B) := by
  have a1 := mul_le_mul_of_nonneg_left hS h0
  have hR : 0 ≤ (1 + ue) * W + B := by positivity
  have a2 := mul_le_mul_of_nonneg_right h1 hR
  have hp1 : 0 ≤ p1 := le_trans h0 h1
  have a3 : (1 + ue) * W + B ≤ q1 * (W + B) := by
    nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ q1 - (1 + ue)) hW,
      mul_nonneg (by linarith : (0:ℝ) ≤ q1 - 1) hB]
  have a4 := mul_le_mul_of_nonneg_left a3 hp1
  nlinarith [a1, a2, a4]

theorem block_bounds (F : Discovery.Rounding) (D : ℕ) (tau r : ℝ) (A : List ℝ) (w : ℝ)
    (hτ : 0 ≤ tau) (hu : F.u ≤ 1/256) (hue : F.ue ≤ 1/64)
    (hA : ∀ x ∈ A, x - r ≤ tau)
    (h : Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    Real.exp (-(17/16) * (F.u * D + F.ue)) *
        (Real.exp (-(2 * F.u * tau)) * (A.map fun x => Real.exp ((1 + F.u) * (x - r))).sum)
        - (A.length : ℝ) * F.ηe ≤ w ∧
    w ≤ Real.exp (F.u * D + F.ue) *
        (Real.exp (2 * F.u * tau) * (A.map fun x => Real.exp ((1 - F.u) * (x - r))).sum
          + (A.length : ℝ) * F.ηe) := by
  have u0 := F.hu
  have e0 := F.hue
  have e1 := F.hue1
  have ηe0 := F.hηe
  have hb := Discovery.fsum_bounds F D _
    (fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe))
    (fun x => Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe)
    (fun x => le_max_left _ _)
    (by
      rintro x y ⟨q1, q2, h1, h2, rfl⟩
      obtain ⟨δ, hδ, rfl⟩ := h1
      obtain ⟨hlo, hhi, hnn⟩ := F.exp_bounds h2
      have habs : |(x - r) * δ| ≤ F.u * |x - r| := by
        calc |(x - r) * δ| = |x - r| * |δ| := abs_mul _ _
          _ ≤ |x - r| * F.u := mul_le_mul_of_nonneg_left hδ (abs_nonneg _)
          _ = F.u * |x - r| := mul_comm _ _
      have hab := abs_le.mp habs
      have hE1 : Real.exp ((x - r) - F.u * |x - r|) ≤ Real.exp ((x - r) * (1 + δ)) :=
        Real.exp_le_exp.mpr (by nlinarith [hab.1])
      have hE2 : Real.exp ((x - r) * (1 + δ)) ≤ Real.exp ((x - r) + F.u * |x - r|) :=
        Real.exp_le_exp.mpr (by nlinarith [hab.2])
      refine ⟨max_le hnn ?_, ?_⟩
      · have := mul_le_mul_of_nonneg_right hE1 (by linarith : (0:ℝ) ≤ 1 - F.ue)
        linarith
      · have := mul_le_mul_of_nonneg_right hE2 (by linarith : (0:ℝ) ≤ 1 + F.ue)
        linarith)
    A w h
  obtain ⟨hwlo, hwhi⟩ := hb
  have hkey : ∀ x ∈ A, F.u * (|x - r| + (x - r)) ≤ F.u * (2 * tau) := by
    intro x hx
    have := hA x hx
    apply mul_le_mul_of_nonneg_left _ u0
    rcases abs_cases (x - r) with ⟨h1, _⟩ | ⟨h1, _⟩ <;> linarith
  have hSL0 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * (x - r))).sum :=
    sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
  have hSU0 : 0 ≤ (A.map fun x => Real.exp ((1 - F.u) * (x - r))).sum :=
    sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
  have hnA : (0:ℝ) ≤ A.length := Nat.cast_nonneg _
  constructor
  · have hs1 : (A.map fun x => ((1 - F.ue) * Real.exp (-(2 * F.u * tau))) *
          Real.exp ((1 + F.u) * (x - r)) + (-F.ηe)).sum
        ≤ (A.map fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe)).sum := by
      apply sum_map_le_aux
      intro x hx
      have hk := hkey x hx
      have hE : Real.exp (-(2 * F.u * tau)) * Real.exp ((1 + F.u) * (x - r)) ≤
          Real.exp ((x - r) - F.u * |x - r|) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by nlinarith)
      have h3 := mul_le_mul_of_nonneg_right hE (by linarith : (0:ℝ) ≤ 1 - F.ue)
      refine le_trans ?_ (le_max_right _ _)
      nlinarith
    have hs2 := sum_map_aff_aux A (fun x => Real.exp ((1 + F.u) * (x - r)))
      ((1 - F.ue) * Real.exp (-(2 * F.u * tau))) (-F.ηe)
    rw [hs2] at hs1
    have hp0 : Real.exp (-(17/16) * (F.u * D)) ≤ (1 - F.u) ^ D := by
      have h1 := exp_neg_le_aux (17/16) F.u u0 (by linarith) (by linarith)
      have h2 := pow_le_pow_left₀ (Real.exp_pos _).le h1 D
      rw [← Real.exp_nat_mul] at h2
      have e : (D:ℝ) * -(17/16 * F.u) = -(17/16) * (F.u * D) := by ring
      rw [e] at h2; exact h2
    have hp1 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith [F.hu1]) (by linarith)
    have hq0 := exp_neg_le_aux (17/16) F.ue e0 (by linarith) (by linarith)
    have hexp : Real.exp (-(17/16) * (F.u * D + F.ue)) =
        Real.exp (-(17/16) * (F.u * D)) * Real.exp (-(17/16 * F.ue)) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [hexp]
    exact block_lo_arith _ _ _ F.ue _ _ w _ hp0 hp1 (Real.exp_pos _).le (Real.exp_pos _).le hq0
      (mul_nonneg (Real.exp_pos _).le hSL0) (mul_nonneg hnA ηe0) (by nlinarith [hs1]) hwlo
  · have hs1 : (A.map fun x => Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe).sum
        ≤ (A.map fun x => ((1 + F.ue) * Real.exp (2 * F.u * tau)) *
          Real.exp ((1 - F.u) * (x - r)) + F.ηe).sum := by
      apply sum_map_le_aux
      intro x hx
      have hk := hkey x hx
      have hE : Real.exp ((x - r) + F.u * |x - r|) ≤
          Real.exp (2 * F.u * tau) * Real.exp ((1 - F.u) * (x - r)) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by nlinarith)
      have h3 := mul_le_mul_of_nonneg_right hE (by linarith : (0:ℝ) ≤ 1 + F.ue)
      nlinarith
    have hs2 := sum_map_aff_aux A (fun x => Real.exp ((1 - F.u) * (x - r)))
      ((1 + F.ue) * Real.exp (2 * F.u * tau)) (F.ηe)
    rw [hs2] at hs1
    have hp0 : (1 + F.u) ^ D ≤ Real.exp (F.u * D) := by
      have h1 : 1 + F.u ≤ Real.exp F.u := by linarith [Real.add_one_le_exp F.u]
      have h2 := pow_le_pow_left₀ (by linarith : (0:ℝ) ≤ 1 + F.u) h1 D
      rw [← Real.exp_nat_mul] at h2
      have e : (D:ℝ) * F.u = F.u * D := by ring
      rw [e] at h2; exact h2
    have hq0 : 1 + F.ue ≤ Real.exp F.ue := by linarith [Real.add_one_le_exp F.ue]
    rw [Real.exp_add]
    exact block_hi_arith _ _ _ F.ue _ _ w _ (pow_nonneg (by linarith) D) hp0 hq0 e0
      (mul_nonneg (Real.exp_pos _).le hSU0) (mul_nonneg hnA ηe0) (by nlinarith [hs1]) hwhi

theorem T_up_bound_aux (u tau m : ℝ) (X : List ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hτ : 0 ≤ tau)
    (huτ : u * tau ≤ 1/16) (hle : ∀ x ∈ X, x - m ≤ tau) :
    Real.exp (2 * u * tau) * (X.map fun x => Real.exp ((1 - u) * (x - m))).sum ≤
      16/15 * ((X.length : ℝ) * Real.exp tau) := by
  have h1 : (X.map fun x => Real.exp ((1 - u) * (x - m))).sum ≤
      (X.length : ℝ) * Real.exp ((1 - u) * tau) := by
    apply sum_map_le_const_aux
    intro x hx
    exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hle x hx) (by linarith))
  have h2 : Real.exp (2 * u * tau) * Real.exp ((1 - u) * tau) =
      Real.exp tau * Real.exp (u * tau) := by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have h3 := exp_le_aux (u * tau) (mul_nonneg hu0 hτ) huτ
  have h4 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (2 * u * tau)).le
  have hn : (0:ℝ) ≤ X.length := Nat.cast_nonneg _
  have h5 : (X.length : ℝ) * (Real.exp tau * Real.exp (u * tau)) ≤
      (X.length : ℝ) * (Real.exp tau * (16/15)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 (Real.exp_pos _).le) hn
  calc Real.exp (2 * u * tau) * (X.map fun x => Real.exp ((1 - u) * (x - m))).sum
      ≤ Real.exp (2 * u * tau) * ((X.length : ℝ) * Real.exp ((1 - u) * tau)) := h4
    _ = (X.length : ℝ) * (Real.exp (2 * u * tau) * Real.exp ((1 - u) * tau)) := by ring
    _ = (X.length : ℝ) * (Real.exp tau * Real.exp (u * tau)) := by rw [h2]
    _ ≤ (X.length : ℝ) * (Real.exp tau * (16/15)) := h5
    _ = 16/15 * ((X.length : ℝ) * Real.exp tau) := by ring

theorem V_up_bound_aux (u tau m : ℝ) (X : List ℝ) (hu0 : 0 ≤ u) (hτ : 0 ≤ tau)
    (hle : ∀ x ∈ X, x - m ≤ tau) :
    Real.exp (-(2 * u * tau)) * (X.map fun x => Real.exp ((1 + u) * (x - m))).sum ≤
      (X.length : ℝ) * Real.exp tau := by
  have h1 : (X.map fun x => Real.exp ((1 + u) * (x - m))).sum ≤
      (X.length : ℝ) * Real.exp ((1 + u) * tau) := by
    apply sum_map_le_const_aux
    intro x hx
    exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hle x hx) (by linarith))
  have h2 : Real.exp (-(2 * u * tau)) * Real.exp ((1 + u) * tau) ≤ Real.exp tau := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by nlinarith [mul_nonneg hu0 hτ])
  have h4 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (-(2 * u * tau))).le
  have hn : (0:ℝ) ≤ X.length := Nat.cast_nonneg _
  have h5 := mul_le_mul_of_nonneg_left h2 hn
  calc Real.exp (-(2 * u * tau)) * (X.map fun x => Real.exp ((1 + u) * (x - m))).sum
      ≤ Real.exp (-(2 * u * tau)) * ((X.length : ℝ) * Real.exp ((1 + u) * tau)) := h4
    _ = (X.length : ℝ) * (Real.exp (-(2 * u * tau)) * Real.exp ((1 + u) * tau)) := by ring
    _ ≤ (X.length : ℝ) * Real.exp tau := h5

theorem rescale_up_arith (u e η ηe P T a E d q2 d1 : ℝ)
    (hu : 0 ≤ u) (he : 0 ≤ e) (hη : 0 ≤ η) (hηe : 0 ≤ ηe) (hP : 1 ≤ P) (hT : 0 ≤ T) (ha : 0 ≤ a)
    (hE0 : 0 ≤ E) (hE1 : E ≤ 1) (hd : d ≤ P * (T + a)) (hq0 : 0 ≤ q2)
    (hq : q2 ≤ E * (1 + e) + ηe) (hd1 : d1 ≤ (1 + u) * (d * q2) + η)
    (hsm : (T + a) * ηe + η ≤ 5/4 * u) :
    d1 ≤ P * Real.exp (u + e) * (T * E + (a + 5/4 * u)) := by
  have hP0 : 0 ≤ P := by linarith
  have hX : (1 + u) * (1 + e) ≤ Real.exp (u + e) := by
    rw [Real.exp_add]
    exact mul_le_mul (by linarith [Real.add_one_le_exp u]) (by linarith [Real.add_one_le_exp e])
      (by linarith) (Real.exp_pos _).le
  have hPT : 0 ≤ P * (T + a) := mul_nonneg hP0 (add_nonneg hT ha)
  have h1 : d * q2 ≤ P * (T + a) * (E * (1 + e) + ηe) := mul_le_mul hd hq hq0 hPT
  have hZ : 0 ≤ P * (1 + u) := mul_nonneg hP0 (by linarith)
  have h1E : 0 ≤ 1 - E := by linarith
  have k1 : 5/4 * u ≤ (1 + e) * (a * (1 - E) + 5/4 * u) := by
    nlinarith [mul_nonneg ha h1E, mul_nonneg he (mul_nonneg ha h1E), mul_nonneg he hu]
  have k3 : η ≤ P * (1 + u) * η :=
    le_mul_of_one_le_left hη (by nlinarith [mul_nonneg hP0 hu])
  have m1 := mul_le_mul_of_nonneg_left k1 hZ
  have m2 := mul_le_mul_of_nonneg_left (by linarith : η ≤ 5/4 * u - (T + a) * ηe) hZ
  have m3 := mul_le_mul_of_nonneg_left h1 (by linarith : (0:ℝ) ≤ 1 + u)
  have hR : 0 ≤ T * E + (a + 5/4 * u) := add_nonneg (mul_nonneg hT hE0) (by linarith)
  have m4 := mul_le_mul_of_nonneg_left hX hP0
  have m5 := mul_le_mul_of_nonneg_right m4 hR
  nlinarith [m1, m2, m3, m5, k3]

theorem rescale_lo_arith (u e η ηe Q V aL E ρ d q2 d1 u' : ℝ)
    (hu : 0 ≤ u) (hu1 : u ≤ 1) (he : 0 ≤ e) (he1 : e ≤ 1) (hηe : 0 ≤ ηe)
    (hQ0 : 0 ≤ Q) (hQ1 : Q ≤ 1) (hV : 0 ≤ V) (haL : 0 ≤ aL) (hE0 : 0 ≤ E) (hE1 : E ≤ 1)
    (hρ : ρ ≤ (1 - u) * (1 - e)) (hLb : 0 ≤ Q * V - aL) (hd : Q * V - aL ≤ d)
    (hq0 : 0 ≤ q2) (hq : E * (1 - e) - ηe ≤ q2) (hd1 : (1 - u) * (d * q2) - η ≤ d1)
    (hsm : V * ηe + η ≤ u') :
    Q * ρ * (V * E) - (aL + u') ≤ d1 := by
  have h1 : (Q * V - aL) * (E * (1 - e) - ηe) ≤ d * q2 := by
    calc (Q * V - aL) * (E * (1 - e) - ηe) ≤ (Q * V - aL) * q2 :=
          mul_le_mul_of_nonneg_left hq hLb
      _ ≤ d * q2 := mul_le_mul_of_nonneg_right hd hq0
  have h2 := mul_le_mul_of_nonneg_left h1 (by linarith : (0:ℝ) ≤ 1 - u)
  have hQVE : 0 ≤ Q * V * E := mul_nonneg (mul_nonneg hQ0 hV) hE0
  have t1 := mul_le_mul_of_nonneg_right hρ hQVE
  have hue1 : (1 - u) * (1 - e) ≤ 1 := by
    nlinarith [mul_nonneg hu (by linarith : (0:ℝ) ≤ 1 - e)]
  have hue0 : 0 ≤ (1 - u) * (1 - e) := mul_nonneg (by linarith) (by linarith)
  have t2 : (1 - u) * (1 - e) * (aL * E) ≤ 1 * aL :=
    mul_le_mul hue1 (by nlinarith [mul_nonneg haL (by linarith : (0:ℝ) ≤ 1 - E)])
      (mul_nonneg haL hE0) (by norm_num)
  have t3 : (1 - u) * ((Q * V - aL) * ηe) ≤ 1 * (V * ηe) :=
    mul_le_mul (by linarith)
      (mul_le_mul_of_nonneg_right
        (by nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ 1 - Q) hV]) hηe)
      (mul_nonneg hLb hηe) (by norm_num)
  nlinarith [h2, t1, t2, t3]

theorem lo_pos_arith (Q V S a : ℝ) (hQ : 111/128 ≤ Q) (hV : 7/8 ≤ V) (hS : 1 ≤ S)
    (ha : a ≤ 1/8) : 5/8 ≤ Q * (V * S) - a := by
  have h1 : 7/8 ≤ V * S := by nlinarith
  have h2 : (111/128 : ℝ) * (7/8) ≤ Q * (V * S) := mul_le_mul hQ h1 (by norm_num) (by linarith)
  linarith

theorem combine_up_arith (u P R s d δ : ℝ) (hs : s ≤ P * R) (hs0 : 0 ≤ s)
    (hδ : δ ≤ u) (hd : d = s * (1 + δ)) : d ≤ P * Real.exp u * R := by
  have h1 : d ≤ s * Real.exp u := by
    rw [hd]; exact mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp u]) hs0
  have h2 := mul_le_mul_of_nonneg_right hs (Real.exp_pos u).le
  nlinarith [h1, h2]

theorem combine_lo_arith (u ρ M c s d δ : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hρ : ρ ≤ 1 - u)
    (hM : 0 ≤ M) (hc : 0 ≤ c) (hpos : 0 ≤ M - c) (hs : M - c ≤ s)
    (hδ : -u ≤ δ) (hd : d = s * (1 + δ)) : ρ * M - c ≤ d := by
  have hs0 : 0 ≤ s := le_trans hpos hs
  have h3 : s * (1 - u) ≤ d := by
    rw [hd]; exact mul_le_mul_of_nonneg_left (by linarith) hs0
  have h4 := mul_le_mul_of_nonneg_right hs (by linarith : (0:ℝ) ≤ 1 - u)
  have h5 := mul_le_mul_of_nonneg_right hρ hM
  have h6 := mul_nonneg hc hu
  nlinarith [h3, h4, h5, h6]

theorem pe_bound_aux (u ue ul L D j k : ℝ) (u0 : 0 ≤ u) (e0 : 0 ≤ ue) (l0 : 0 ≤ ul)
    (hD : 0 ≤ D) (hL : (L + D) * (u + ue + ul) ≤ 1/16) (hj : j ≤ L) (hj1 : 1 ≤ j)
    (hk0 : 0 ≤ k) (hk : k + 1 ≤ L) :
    0 ≤ u * (D + (j - 1) + k) + ue * (k + 1) ∧
    u * (D + (j - 1) + k) + ue * (k + 1) ≤ 1/8 ∧
    k * u ≤ 1/16 ∧
    u * D + ue ≤ u * (D + (j - 1) + k) + ue * (k + 1) ∧
    (k + 1) * u ≤ 1/16 := by
  have hL0 : 0 ≤ L := by linarith
  have p1 := mul_nonneg u0 (by linarith : (0:ℝ) ≤ L - j)
  have p2 := mul_nonneg u0 (by linarith : (0:ℝ) ≤ L - (k + 1))
  have p3 := mul_nonneg e0 (by linarith : (0:ℝ) ≤ L - (k + 1))
  have p4 := mul_nonneg hL0 l0
  have p5 := mul_nonneg hD e0
  have p6 := mul_nonneg hD l0
  have p7 := mul_nonneg u0 (by linarith : (0:ℝ) ≤ j - 1)
  have p8 := mul_nonneg u0 hk0
  have p9 := mul_nonneg e0 hk0
  have p10 := mul_nonneg hD u0
  have p11 := mul_nonneg hL0 e0
  refine ⟨by nlinarith, by nlinarith, by nlinarith, by nlinarith, by nlinarith⟩

theorem M_aux (N et η ηe u : ℝ) (hN1 : 1 ≤ N) (het : 1 ≤ et) (η0 : 0 ≤ η) (ηe0 : 0 ≤ ηe)
    (h : N * et * (η + ηe) ≤ u) : N * ηe ≤ u ∧ 1 ≤ N * et := by
  have hN0 : 0 ≤ N := by linarith
  have het0 : 0 ≤ et := by linarith
  refine ⟨?_, ?_⟩
  · nlinarith [mul_nonneg (mul_nonneg hN0 het0) η0,
      mul_nonneg (mul_nonneg hN0 ηe0) (by linarith : (0:ℝ) ≤ et - 1)]
  · nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ N - 1) (by linarith : (0:ℝ) ≤ et - 1)]

theorem final_up_arith (d em S SUm pe t g nn aU : ℝ) (hem : 0 ≤ em) (hS : 0 ≤ S)
    (hemS : em ≤ S) (ht : 0 ≤ t) (haU : 0 ≤ aU)
    (hd : d ≤ Real.exp pe * (Real.exp t * SUm + aU)) (hsu : SUm * em ≤ S * (1 + g + nn)) :
    d * em ≤ S * Real.exp (pe + t + g + nn + aU) := by
  have h1 := mul_le_mul_of_nonneg_right hd hem
  have hT1 : 1 ≤ Real.exp t := Real.one_le_exp ht
  have h2 : (Real.exp t * SUm + aU) * em ≤ Real.exp t * (S * (1 + g + nn + aU)) := by
    nlinarith [mul_le_mul_of_nonneg_left hsu (Real.exp_pos t).le,
      mul_le_mul_of_nonneg_left hemS haU,
      mul_nonneg (mul_nonneg haU hS) (sub_nonneg.2 hT1)]
  have h3 : 1 + g + nn + aU ≤ Real.exp (g + nn + aU) := by
    linarith [Real.add_one_le_exp (g + nn + aU)]
  have e : Real.exp (pe + t + g + nn + aU) =
      Real.exp pe * (Real.exp t * Real.exp (g + nn + aU)) := by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  rw [e]
  have h4 := mul_le_mul_of_nonneg_left h3 (mul_nonneg hS (Real.exp_pos t).le)
  have h5 := mul_le_mul_of_nonneg_left h2 (Real.exp_pos pe).le
  have h6 := mul_le_mul_of_nonneg_left h4 (Real.exp_pos pe).le
  calc d * em ≤ Real.exp pe * (Real.exp t * SUm + aU) * em := h1
    _ = Real.exp pe * ((Real.exp t * SUm + aU) * em) := by ring
    _ ≤ Real.exp pe * (Real.exp t * (S * (1 + g + nn + aU))) := h5
    _ = Real.exp pe * (S * Real.exp t * (1 + g + nn + aU)) := by ring
    _ ≤ Real.exp pe * (S * Real.exp t * Real.exp (g + nn + aU)) := h6
    _ = S * (Real.exp pe * (Real.exp t * Real.exp (g + nn + aU))) := by ring

theorem final_lo_arith (d em S SLm pe t g aL : ℝ) (hem : 0 ≤ em) (hS : 0 ≤ S)
    (hQ : 111/128 ≤ Real.exp (-(17/16) * pe)) (hV : 7/8 ≤ Real.exp (-t)) (hSL : 1 ≤ SLm)
    (haL0 : 0 ≤ aL) (haL : aL ≤ 1/16)
    (hd : Real.exp (-(17/16) * pe) * (Real.exp (-t) * SLm) - aL ≤ d)
    (hsl : S * Real.exp (-g) ≤ SLm * em) :
    S * Real.exp (-((17/16) * pe + 3/2 * aL + t + g)) ≤ d * em := by
  have hVS : 7/8 ≤ Real.exp (-t) * SLm := by nlinarith [Real.exp_pos (-t)]
  have hQV : 3/4 ≤ Real.exp (-(17/16) * pe) * (Real.exp (-t) * SLm) := by
    have := mul_le_mul hQ hVS (by norm_num) (Real.exp_pos (-(17/16) * pe)).le
    linarith
  have h1 := exp_neg_le_aux (9/8) (4/3 * aL) (by linarith) (by linarith) (by linarith)
  have e1 : Real.exp (-(9/8 * (4/3 * aL))) = Real.exp (-(3/2 * aL)) := by congr 1; ring
  rw [e1] at h1
  have h2 : Real.exp (-(17/16) * pe) * (Real.exp (-t) * SLm) * Real.exp (-(3/2 * aL)) ≤ d := by
    have := mul_le_mul_of_nonneg_left h1 (by linarith :
      (0:ℝ) ≤ Real.exp (-(17/16) * pe) * (Real.exp (-t) * SLm))
    nlinarith [mul_nonneg haL0 (by linarith :
      (0:ℝ) ≤ Real.exp (-(17/16) * pe) * (Real.exp (-t) * SLm) - 3/4)]
  have e : Real.exp (-((17/16) * pe + 3/2 * aL + t + g)) =
      Real.exp (-(17/16) * pe) * Real.exp (-t) * Real.exp (-(3/2 * aL)) * Real.exp (-g) := by
    rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
  rw [e]
  have h3 := mul_le_mul_of_nonneg_right h2 hem
  have h4 := mul_le_mul_of_nonneg_left hsl
    (mul_nonneg (mul_nonneg (Real.exp_pos (-(17/16) * pe)).le (Real.exp_pos (-t)).le)
      (Real.exp_pos (-(3/2 * aL))).le)
  nlinarith [h3, h4]

set_option maxHeartbeats 4000000 in
theorem inv_main (F : Discovery.Rounding) (D : ℕ) (tau N L : ℝ)
    (hτ : 0 ≤ tau) (huτ : F.u * tau ≤ 1/16) (hs : small F)
    (hN : N * Real.exp tau * (F.η + F.ηe) ≤ F.u)
    (hL : (L + D) * (F.u + F.ue + F.ul) ≤ 1/16) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st →
      (∀ b ∈ Bs, b ≠ []) → (Bs.length : ℝ) ≤ L → (Bs.flatten.length : ℝ) ≤ N →
      st.m ∈ Bs.flatten ∧ (∀ x ∈ Bs.flatten, x - st.m ≤ tau) ∧ (st.k : ℝ) + 1 ≤ Bs.length ∧
      st.d ≤ Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1)) *
        (Real.exp (2 * F.u * tau) *
            (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - st.m))).sum
          + ((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * (5/4) * F.u)) ∧
      Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1))) *
        (Real.exp (-(2 * F.u * tau)) *
            (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - st.m))).sum)
          - ((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * F.u) ≤ st.d := by
  obtain ⟨hu, hue, hul, hη, hηe⟩ := hs
  have u0 := F.hu
  have e0 := F.hue
  have l0 := F.hul
  have η0 := F.hη
  have ηe0 := F.hηe
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hexpτ : 1 ≤ Real.exp tau := Real.one_le_exp hτ
  intro Bs st h
  induction h with
  | @first A st hf =>
    intro hne _ hNlen
    obtain ⟨hm, hk, hsum⟩ := hf
    have hfl : ([A] : List (List ℝ)).flatten = A := by simp
    have hA : A ≠ [] := hne A (by simp)
    have hmA : st.m ∈ A := by rw [hm]; exact lmax_mem hA
    have hle : ∀ x ∈ A, x - st.m ≤ tau := by
      intro x hx
      have := le_lmax hx
      rw [hm]; linarith
    obtain ⟨hlo, hhi⟩ := block_bounds F D tau st.m A st.d hτ hu hue hle hsum
    have hkR : (st.k : ℝ) = 0 := by rw [hk]; simp
    rw [hfl, hkR]
    simp only [List.length_singleton, Nat.cast_one]
    refine ⟨hmA, hle, by norm_num, ?_, ?_⟩
    · have e1 : F.u * ((D:ℝ) + (1 - 1) + 0) + F.ue * (0 + 1) = F.u * D + F.ue := by ring
      have e2 : (A.length : ℝ) * F.ηe + 0 * (5/4) * F.u = (A.length : ℝ) * F.ηe := by ring
      rw [e1, e2]; exact hhi
    · have e1 : -(17/16) * (F.u * ((D:ℝ) + (1 - 1) + 0) + F.ue * (0 + 1)) =
          -(17/16) * (F.u * D + F.ue) := by ring
      have e2 : (A.length : ℝ) * F.ηe + 0 * F.u = (A.length : ℝ) * F.ηe := by ring
      rw [e1, e2]; exact hlo
  | @step Bs A s st hfold hstep ih =>
    intro hne hLen hNlen
    have hfl : (Bs ++ [A]).flatten = Bs.flatten ++ A := by simp
    have hlen : ((Bs ++ [A]).length : ℝ) = (Bs.length : ℝ) + 1 := by simp
    have hNl : ((Bs.flatten ++ A).length : ℝ) = (Bs.flatten.length : ℝ) + A.length := by simp
    rw [hfl] at hNlen ⊢
    rw [hlen] at hLen ⊢
    rw [hNl] at hNlen ⊢
    simp only [List.map_append, List.sum_append]
    have hA : A ≠ [] := hne A (by simp)
    have hnA : (0:ℝ) ≤ A.length := Nat.cast_nonneg _
    obtain ⟨ihm, ihle, ihk, ihU, ihL⟩ :=
      ih (fun b hb => hne b (by simp [hb])) (by linarith) (by linarith)
    obtain ⟨r, d1, w, hcase, hsum, hadd, hmr⟩ := hstep
    have hn1 : (1:ℝ) ≤ Bs.flatten.length := by
      have := List.length_pos_of_mem ihm
      exact_mod_cast this
    have hk0 : (0:ℝ) ≤ s.k := Nat.cast_nonneg _
    have hk0' : (0:ℝ) ≤ st.k := Nat.cast_nonneg _
    have hj1 : (1:ℝ) ≤ Bs.length := by linarith
    have hnN : (Bs.flatten.length : ℝ) ≤ N := by linarith
    obtain ⟨hNηe, hM1⟩ := M_aux N (Real.exp tau) F.η F.ηe F.u (by linarith) hexpτ η0 ηe0 hN
    have hnηe : (Bs.flatten.length : ℝ) * F.ηe ≤ F.u :=
      le_trans (mul_le_mul_of_nonneg_right hnN ηe0) hNηe
    have hnAηe : ((Bs.flatten.length : ℝ) + A.length) * F.ηe ≤ F.u :=
      le_trans (mul_le_mul_of_nonneg_right hNlen ηe0) hNηe
    have hnM : (Bs.flatten.length : ℝ) * Real.exp tau ≤ N * Real.exp tau :=
      mul_le_mul_of_nonneg_right hnN (Real.exp_pos tau).le
    have hV78 : 7/8 ≤ Real.exp (-(2 * F.u * tau)) := by
      have := Real.add_one_le_exp (-(2 * F.u * tau)); linarith
    have hI : s.m ≤ r ∧ (st.k : ℝ) ≤ Bs.length ∧ (s.k:ℝ) ≤ st.k ∧ (∀ x ∈ A, x - r ≤ tau) ∧
        r ∈ Bs.flatten ++ A ∧
        d1 ≤ Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1)) *
          (Real.exp (2 * F.u * tau) *
              (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - r))).sum
            + ((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * (5/4) * F.u)) ∧
        Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1))) *
          (Real.exp (-(2 * F.u * tau)) *
              (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - r))).sum)
            - ((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * F.u) ≤ d1 := by
      rcases hcase with ⟨hr, hk, q1, q2, hq1, hq2, hmul⟩ | ⟨hlm, hr, hd1, hk⟩
      · have hsr : s.m ≤ r := by rw [hr]; exact le_max_left _ _
        have hkR : (st.k : ℝ) = (s.k:ℝ) + 1 := by rw [hk]; push_cast; ring
        have hAr : ∀ x ∈ A, x - r ≤ tau := by
          intro x hx
          have h1 := le_lmax hx
          have h2 : lmax A ≤ r := by rw [hr]; exact le_max_right _ _
          linarith
        have hrm : r ∈ Bs.flatten ++ A := by
          rcases max_choice s.m (lmax A) with h | h
          · rw [hr, h]; exact List.mem_append_left _ ihm
          · rw [hr, h]; exact List.mem_append_right _ (lmax_mem hA)
        obtain ⟨δ, hδ, rfl⟩ := hq1
        obtain ⟨hq2lo, hq2hi, hq2nn⟩ := F.exp_bounds hq2
        obtain ⟨δm, em, hδm, hem, hd1eq, _⟩ := hmul
        have hδ' := abs_le.mp hδ
        have hδm' := abs_le.mp hδm
        have hem' := abs_le.mp hem
        have hΔ : 0 ≤ r - s.m := by linarith
        obtain ⟨hpe0, hpe1, hku, hDle, hk1u⟩ := pe_bound_aux F.u F.ue F.ul L D Bs.length s.k
          u0 e0 l0 hD hL (by linarith) hj1 hk0 (by linarith)
        have hSL1 := sum_exp_ge_one_aux Bs.flatten (1 + F.u) s.m ihm
        have hQ := exp_ge_aux _ hpe1
        have hLb := lo_pos_arith _ _ _ ((Bs.flatten.length : ℝ) * F.ηe + (s.k:ℝ) * F.u)
          hQ hV78 hSL1 (by linarith)
        have hd0 : 0 ≤ s.d := by linarith
        have hdq : 0 ≤ s.d * q2 := mul_nonneg hd0 hq2nn
        have hSU0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m))).sum :=
          sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
        have hSL0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - s.m))).sum :=
          sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
        have hTle := T_up_bound_aux F.u tau s.m Bs.flatten u0 F.hu1.le hτ huτ ihle
        have hVle := V_up_bound_aux F.u tau s.m Bs.flatten u0 hτ ihle
        have hT0 : 0 ≤ Real.exp (2 * F.u * tau) *
            (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m))).sum :=
          mul_nonneg (Real.exp_pos _).le hSU0
        have hV0 : 0 ≤ Real.exp (-(2 * F.u * tau)) *
            (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - s.m))).sum :=
          mul_nonneg (Real.exp_pos _).le hSL0
        have haU0 : 0 ≤ (Bs.flatten.length : ℝ) * F.ηe + (s.k:ℝ) * (5/4) * F.u := by
          have := mul_nonneg (by linarith : (0:ℝ) ≤ (Bs.flatten.length : ℝ)) ηe0
          have := mul_nonneg hk0 u0
          linarith
        have haL0 : 0 ≤ (Bs.flatten.length : ℝ) * F.ηe + (s.k:ℝ) * F.u := by
          have := mul_nonneg (by linarith : (0:ℝ) ≤ (Bs.flatten.length : ℝ)) ηe0
          have := mul_nonneg hk0 u0
          linarith
        have hMη : F.η ≤ N * Real.exp tau * F.η := le_mul_of_one_le_left η0 hM1
        rw [hkR]
        refine ⟨hsr, ihk, by linarith, hAr, hrm, ?_, ?_⟩
        · have hEu : Real.exp ((s.m - r) * (1 + δ)) ≤ Real.exp (-((1 - F.u) * (r - s.m))) :=
            Real.exp_le_exp.mpr (by linarith [mul_nonneg hΔ (by linarith : (0:ℝ) ≤ δ + F.u)])
          have hq2up : q2 ≤ Real.exp (-((1 - F.u) * (r - s.m))) * (1 + F.ue) + F.ηe := by
            linarith [mul_le_mul_of_nonneg_right hEu (by linarith : (0:ℝ) ≤ 1 + F.ue)]
          have hd1up : d1 ≤ (1 + F.u) * (s.d * q2) + F.η := by
            rw [hd1eq]
            linarith [mul_le_mul_of_nonneg_left hδm'.2 hdq, hem'.2]
          have hE1 : Real.exp (-((1 - F.u) * (r - s.m))) ≤ 1 := by
            apply Real.exp_le_one_iff.mpr
            have := mul_nonneg (by linarith [F.hu1] : (0:ℝ) ≤ 1 - F.u) hΔ
            linarith
          have hsm : (Real.exp (2 * F.u * tau) *
              (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m))).sum +
              ((Bs.flatten.length : ℝ) * F.ηe + (s.k:ℝ) * (5/4) * F.u)) * F.ηe + F.η ≤
              5/4 * F.u := by
            have hTa : Real.exp (2 * F.u * tau) *
              (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m))).sum +
              ((Bs.flatten.length : ℝ) * F.ηe + (s.k:ℝ) * (5/4) * F.u) ≤
              5/4 * (N * Real.exp tau) := by linarith
            have h1 := mul_le_mul_of_nonneg_right hTa ηe0
            linarith [hN]
          have hup := rescale_up_arith F.u F.ue F.η F.ηe
            (Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (s.k:ℝ)) + F.ue * ((s.k:ℝ) + 1)))
            _ _ (Real.exp (-((1 - F.u) * (r - s.m)))) s.d q2 d1 u0 e0 η0 ηe0
            (Real.one_le_exp hpe0) hT0 haU0 (Real.exp_pos _).le hE1 ihU hq2nn hq2up hd1up hsm
          rw [sum_shift_aux Bs.flatten (1 - F.u) r s.m]
          have eexp : Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + ((s.k:ℝ) + 1)) +
              F.ue * ((s.k:ℝ) + 1 + 1)) =
              Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (s.k:ℝ)) + F.ue * ((s.k:ℝ) + 1)) *
                Real.exp (F.u + F.ue) := by
            rw [← Real.exp_add]; congr 1; ring
          rw [eexp]
          refine le_trans hup (le_of_eq ?_)
          ring
        · have hEl : Real.exp (-((1 + F.u) * (r - s.m))) ≤ Real.exp ((s.m - r) * (1 + δ)) :=
            Real.exp_le_exp.mpr (by linarith [mul_nonneg hΔ (by linarith : (0:ℝ) ≤ F.u - δ)])
          have hq2low : Real.exp (-((1 + F.u) * (r - s.m))) * (1 - F.ue) - F.ηe ≤ q2 := by
            linarith [mul_le_mul_of_nonneg_right hEl (by linarith [F.hue1] : (0:ℝ) ≤ 1 - F.ue)]
          have hd1low : (1 - F.u) * (s.d * q2) - F.η ≤ d1 := by
            rw [hd1eq]
            linarith [mul_le_mul_of_nonneg_left hδm'.1 hdq, hem'.1]
          have hE1 : Real.exp (-((1 + F.u) * (r - s.m))) ≤ 1 := by
            apply Real.exp_le_one_iff.mpr
            have := mul_nonneg (by linarith : (0:ℝ) ≤ 1 + F.u) hΔ
            linarith
          have hQ1 : Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (s.k:ℝ)) +
              F.ue * ((s.k:ℝ) + 1))) ≤ 1 := by
            apply Real.exp_le_one_iff.mpr
            linarith
          have hρ := rho_aux F.u F.ue u0 (by linarith) e0 (by linarith)
          have hsm : Real.exp (-(2 * F.u * tau)) *
              (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - s.m))).sum * F.ηe + F.η ≤
              F.u := by
            have hVN : Real.exp (-(2 * F.u * tau)) *
              (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - s.m))).sum ≤
              N * Real.exp tau := le_trans hVle hnM
            have h1 := mul_le_mul_of_nonneg_right hVN ηe0
            linarith [hN]
          have hlow := rescale_lo_arith F.u F.ue F.η F.ηe
            (Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (s.k:ℝ)) +
              F.ue * ((s.k:ℝ) + 1))))
            _ _ (Real.exp (-((1 + F.u) * (r - s.m)))) (Real.exp (-(17/16) * (F.u + F.ue)))
            s.d q2 d1 F.u u0 F.hu1.le e0 F.hue1.le ηe0 (Real.exp_pos _).le hQ1 hV0 haL0
            (Real.exp_pos _).le hE1 hρ (by linarith) ihL hq2nn hq2low hd1low hsm
          rw [sum_shift_aux Bs.flatten (1 + F.u) r s.m]
          have eexp : Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + ((s.k:ℝ) + 1)) +
              F.ue * ((s.k:ℝ) + 1 + 1))) =
              Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (s.k:ℝ)) +
                F.ue * ((s.k:ℝ) + 1))) * Real.exp (-(17/16) * (F.u + F.ue)) := by
            rw [← Real.exp_add]; congr 1; ring
          rw [eexp]
          refine le_trans (le_of_eq ?_) hlow
          ring
      · rw [hr, hd1, hk]
        refine ⟨le_refl _, by linarith, le_refl _, ?_, List.mem_append_left _ ihm, ihU, ihL⟩
        intro x hx
        have := le_lmax hx
        linarith
    obtain ⟨hsr, hkj, hkk, hAle, hrmem, hU1, hL1⟩ := hI
    obtain ⟨hwlo, hwhi⟩ := block_bounds F D tau r A w hτ hu hue hAle hsum
    obtain ⟨δa, hδa, hdeq⟩ := hadd
    have hδa' := abs_le.mp hδa
    rw [hmr]
    obtain ⟨hpe0, hpe1, hku, hDle, hk1u⟩ := pe_bound_aux F.u F.ue F.ul L D Bs.length st.k
      u0 e0 l0 hD hL (by linarith) hj1 hk0' (by linarith)
    have hSUA0 : 0 ≤ (A.map fun x => Real.exp ((1 - F.u) * (x - r))).sum :=
      sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
    have hSLA0 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * (x - r))).sum :=
      sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
    have hSLX0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - r))).sum :=
      sum_map_nonneg_aux _ _ (fun _ _ => (Real.exp_pos _).le)
    have hS1 := sum_exp_ge_one_aux (Bs.flatten ++ A) (1 + F.u) r hrmem
    rw [List.map_append, List.sum_append] at hS1
    have hQ := exp_ge_aux _ hpe1
    have hnn0 : (0:ℝ) ≤ (Bs.flatten.length : ℝ) * F.ηe :=
      mul_nonneg (by linarith) ηe0
    have hAηe0 : (0:ℝ) ≤ (A.length : ℝ) * F.ηe := mul_nonneg hnA ηe0
    have hku0 : (0:ℝ) ≤ (st.k:ℝ) * F.u := mul_nonneg hk0' u0
    have hpos := lo_pos_arith _ _ _
      (((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * F.u) + (A.length : ℝ) * F.ηe)
      hQ hV78 hS1 (by linarith)
    have hQQ0 : Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) +
        F.ue * ((st.k:ℝ) + 1))) ≤ Real.exp (-(17/16) * (F.u * D + F.ue)) :=
      Real.exp_le_exp.mpr (by linarith)
    have hP0P : Real.exp (F.u * D + F.ue) ≤
        Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1)) :=
      Real.exp_le_exp.mpr hDle
    have hsumL : Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) +
        F.ue * ((st.k:ℝ) + 1))) *
        (Real.exp (-(2 * F.u * tau)) *
          ((Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - r))).sum +
            (A.map fun x => Real.exp ((1 + F.u) * (x - r))).sum)) -
        (((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * F.u) + (A.length : ℝ) * F.ηe) ≤ d1 + w := by
      have h1 := mul_le_mul_of_nonneg_right hQQ0
        (mul_nonneg (Real.exp_pos (-(2 * F.u * tau))).le hSLA0)
      linarith [hL1, hwlo, h1]
    have hs0 : 0 ≤ d1 + w := by linarith
    refine ⟨hrmem, ?_, by linarith, ?_, ?_⟩
    · intro x hx
      rcases List.mem_append.mp hx with h | h
      · have := ihle x h
        linarith
      · exact hAle x h
    · have hsumU : d1 + w ≤
          Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1)) *
          (Real.exp (2 * F.u * tau) *
            (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - r))).sum +
           Real.exp (2 * F.u * tau) * (A.map fun x => Real.exp ((1 - F.u) * (x - r))).sum +
           (((Bs.flatten.length : ℝ) * F.ηe + (st.k:ℝ) * (5/4) * F.u) + (A.length : ℝ) * F.ηe)) := by
        have h1 := mul_le_mul_of_nonneg_right hP0P
          (add_nonneg (mul_nonneg (Real.exp_pos (2 * F.u * tau)).le hSUA0) hAηe0)
        linarith [hU1, hwhi, h1]
      have hres := combine_up_arith F.u _ _ (d1 + w) st.d δa hsumU hs0 hδa'.2 hdeq
      have eexp : Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) + 1 - 1) + (st.k:ℝ)) +
          F.ue * ((st.k:ℝ) + 1)) =
          Real.exp (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) + F.ue * ((st.k:ℝ) + 1)) *
            Real.exp F.u := by
        rw [← Real.exp_add]; congr 1; ring
      rw [eexp]
      refine le_trans hres (le_of_eq ?_)
      ring
    · have hρ := exp_neg_le_aux (17/16) F.u u0 (by linarith) (by linarith)
      have hres := combine_lo_arith F.u (Real.exp (-(17/16 * F.u))) _ _ (d1 + w) st.d δa
        u0 F.hu1.le hρ (by linarith) (by linarith) (by linarith) hsumL hδa'.1 hdeq
      have eexp : Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) + 1 - 1) + (st.k:ℝ)) +
          F.ue * ((st.k:ℝ) + 1))) =
          Real.exp (-(17/16 * F.u)) *
          Real.exp (-(17/16) * (F.u * ((D:ℝ) + ((Bs.length : ℝ) - 1) + (st.k:ℝ)) +
            F.ue * ((st.k:ℝ) + 1))) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [eexp]
      refine le_trans (le_of_eq ?_) hres
      ring

set_option maxHeartbeats 4000000 in
theorem fp_bound_core : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤
        ((F.u * (gapG X)) + ((X.length : ℝ) * (F.u ^ 2))) + 2 * F.u * tau + ((17 / 16) * ((D : ℝ) + ((Bs.length : ℝ) - 1)) + 3 * (st.k : ℝ) + 3) * F.u +
          (17 / 16) * ((st.k : ℝ) + 1) * F.ue := by
  intro F D tau Bs X hτ huτ hBs hne hflat hs hN hL st hfold
  subst hflat
  obtain ⟨hmem, hle, hk, hU, hLo⟩ :=
    inv_main F D tau _ _ hτ huτ hs hN hL Bs st hfold hne (le_refl _) (le_refl _)
  obtain ⟨hu, hue, hul, hη, hηe⟩ := hs
  have u0 := F.hu
  have e0 := F.hue
  have l0 := F.hul
  have η0 := F.hη
  have ηe0 := F.hηe
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hk0 : (0:ℝ) ≤ st.k := Nat.cast_nonneg _
  have hX : Bs.flatten ≠ [] := List.ne_nil_of_mem hmem
  have hn1 : (1:ℝ) ≤ Bs.flatten.length := by
    have := List.length_pos_of_mem hmem
    exact_mod_cast this
  have hexpτ := Real.one_le_exp hτ
  obtain ⟨hnηe, _⟩ := M_aux _ (Real.exp tau) F.η F.ηe F.u hn1 hexpτ η0 ηe0 hN
  have hj1 : (1:ℝ) ≤ Bs.length := by linarith
  obtain ⟨hpe0, hpe1, hku, hDle, hk1u⟩ := pe_bound_aux F.u F.ue F.ul Bs.length D Bs.length st.k
    u0 e0 l0 hD hL (le_refl _) hj1 hk0 hk
  have hemS : Real.exp st.m ≤ (Bs.flatten.map Real.exp).sum :=
    sum_map_ge_mem_aux _ Real.exp (fun _ _ => (Real.exp_pos _).le) st.m hmem
  have hSpos : 0 < (Bs.flatten.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hemS
  have hmM : st.m ≤ lmax Bs.flatten := le_lmax hmem
  have huM := mul_nonneg u0 (sub_nonneg.2 hmM)
  have hsu : (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - st.m))).sum * Real.exp st.m ≤
      (Bs.flatten.map Real.exp).sum *
        (1 + F.u * gapG Bs.flatten + (Bs.flatten.length : ℝ) * F.u ^ 2) := by
    have a1 : (Bs.flatten.map fun x =>
        Real.exp st.m * Real.exp ((1 - F.u) * (x - st.m)) + 0).sum ≤
        (Bs.flatten.map fun x => Real.exp (x + F.u * (lmax Bs.flatten - x))).sum := by
      apply sum_map_le_aux
      intro x _
      rw [add_zero, ← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [huM])
    have a2 := sum_map_aff_aux Bs.flatten (fun x => Real.exp ((1 - F.u) * (x - st.m)))
      (Real.exp st.m) 0
    rw [a2] at a1
    have a3 := gap_up_aux Bs.flatten hX F.u u0 hu
    linarith
  have hsl : (Bs.flatten.map Real.exp).sum * Real.exp (-(F.u * gapG Bs.flatten)) ≤
      (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - st.m))).sum * Real.exp st.m := by
    have a1 : (Bs.flatten.map fun x => Real.exp (x - F.u * (lmax Bs.flatten - x))).sum ≤
        (Bs.flatten.map fun x =>
          Real.exp st.m * Real.exp ((1 + F.u) * (x - st.m)) + 0).sum := by
      apply sum_map_le_aux
      intro x _
      rw [add_zero, ← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [huM])
    have a2 := sum_map_aff_aux Bs.flatten (fun x => Real.exp ((1 + F.u) * (x - st.m)))
      (Real.exp st.m) 0
    rw [a2] at a1
    have a3 := gap_lo_aux Bs.flatten hX F.u
    linarith
  have hnn0 : (0:ℝ) ≤ (Bs.flatten.length : ℝ) * F.ηe := mul_nonneg (by linarith) ηe0
  have hku0 : (0:ℝ) ≤ (st.k:ℝ) * F.u := mul_nonneg hk0 u0
  have hupF := final_up_arith st.d (Real.exp st.m) _ _ _ (2 * F.u * tau)
    (F.u * gapG Bs.flatten) ((Bs.flatten.length : ℝ) * F.u ^ 2) _
    (Real.exp_pos _).le hSpos.le hemS (by linarith [mul_nonneg u0 hτ]) (by linarith) hU hsu
  have hV78 : 7/8 ≤ Real.exp (-(2 * F.u * tau)) := by
    have := Real.add_one_le_exp (-(2 * F.u * tau)); linarith
  have hSL1 := sum_exp_ge_one_aux Bs.flatten (1 + F.u) st.m hmem
  have hloF := final_lo_arith st.d (Real.exp st.m) _ _ _ (2 * F.u * tau)
    (F.u * gapG Bs.flatten) _
    (Real.exp_pos _).le hSpos.le (exp_ge_aux _ hpe1) hV78 hSL1 (by linarith) (by linarith)
    hLo hsl
  have hpos : 0 < st.d * Real.exp st.m :=
    lt_of_lt_of_le (mul_pos hSpos (Real.exp_pos _)) hloF
  have h1 := Real.log_le_log hpos hupF
  rw [Real.log_mul hSpos.ne' (Real.exp_pos _).ne', Real.log_exp] at h1
  have h2 := Real.log_le_log (mul_pos hSpos (Real.exp_pos _)) hloF
  rw [Real.log_mul hSpos.ne' (Real.exp_pos _).ne', Real.log_exp] at h2
  have p1 := mul_nonneg u0 (by linarith : (0:ℝ) ≤ (D:ℝ) + ((Bs.length : ℝ) - 1))
  have p3 := mul_nonneg e0 (by linarith : (0:ℝ) ≤ (st.k:ℝ) + 1)
  have p4 : (0:ℝ) ≤ (Bs.flatten.length : ℝ) * F.u ^ 2 :=
    mul_nonneg (by linarith) (sq_nonneg _)
  rw [abs_le]
  constructor
  · linarith [h2, p1, p3, p4, hku0, hnηe, hnn0]
  · linarith [h1, p1, p3, p4, hku0, hnηe, hnn0]

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤
        ((F.u * (gapG X)) + ((X.length : ℝ) * (F.u ^ 2))) + 2 * F.u * tau + ((17 / 16) * ((D : ℝ) + ((Bs.length : ℝ) - 1)) + 3 * (st.k : ℝ) + 3) * F.u +
          (17 / 16) * ((st.k : ℝ) + 1) * F.ue := by
  exact fp_bound_core

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FoldNDK
