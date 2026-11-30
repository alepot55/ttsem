import FPStatements

namespace Discovery.FP.FoldV5

open Discovery

-- helper lemmas here

theorem sum_lin (p q b : ℝ) (f g : ℝ → ℝ) (X : List ℝ) :
    (X.map fun x => p * f x + q * g x + b).sum
      = p * (X.map f).sum + q * (X.map g).sum + (X.length : ℝ) * b := by
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one] at ih ⊢
    rw [ih]; ring

theorem sum_mono (f g : ℝ → ℝ) (X : List ℝ) (h : ∀ x ∈ X, f x ≤ g x) :
    (X.map f).sum ≤ (X.map g).sum := by
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem sum_nonneg' (f : ℝ → ℝ) (X : List ℝ) (h : ∀ x ∈ X, 0 ≤ f x) : 0 ≤ (X.map f).sum := by
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem single_le (f : ℝ → ℝ) (X : List ℝ) (h : ∀ x ∈ X, 0 ≤ f x) (x₀ : ℝ) (hx : x₀ ∈ X) :
    f x₀ ≤ (X.map f).sum := by
  induction X with
  | nil => simp at hx
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (by simp)
    have h2 := sum_nonneg' f t (fun x hx => h x (by simp [hx]))
    rcases List.mem_cons.1 hx with hxa | hx'
    · rw [hxa]; linarith
    · have := ih (fun x hx => h x (by simp [hx])) hx'
      linarith

theorem sum_le_len (f : ℝ → ℝ) (b : ℝ) (X : List ℝ) (h : ∀ x ∈ X, f x ≤ b) :
    (X.map f).sum ≤ (X.length : ℝ) * b := by
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem sum_shift (c m m' : ℝ) (X : List ℝ) :
    (X.map fun x => Real.exp (-(c * (m' - x)))).sum
      = Real.exp (-(c * (m' - m))) * (X.map fun x => Real.exp (-(c * (m - x)))).sum := by
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    have : Real.exp (-(c * (m' - a)))
        = Real.exp (-(c * (m' - m))) * Real.exp (-(c * (m - a))) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [this]; ring

theorem sum_expL (v m : ℝ) (X : List ℝ) :
    Real.exp m * (X.map fun x => Real.exp (-((1 + v) * (m - x)))).sum
      = (X.map fun x => Real.exp x * Real.exp (-(v * (m - x)))).sum := by
  have key : ∀ a, Real.exp m * Real.exp (-((1 + v) * (m - a)))
      = Real.exp a * Real.exp (-(v * (m - a))) := by
    intro a; rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [mul_add, key, ih]

theorem sum_expH (v m : ℝ) (X : List ℝ) :
    Real.exp m * (X.map fun x => Real.exp (-((1 - v) * (m - x)))).sum
      = (X.map fun x => Real.exp x * Real.exp (v * (m - x))).sum := by
  have key : ∀ a, Real.exp m * Real.exp (-((1 - v) * (m - a)))
      = Real.exp a * Real.exp (v * (m - a)) := by
    intro a; rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  induction X with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [mul_add, key, ih]

theorem exp_neg_le (c x : ℝ) (hx : 0 ≤ x) (hc : 0 ≤ c) (h : 1 + c * x ≤ c) :
    Real.exp (-(c * x)) ≤ 1 - x := by
  have h1 := Real.add_one_le_exp (c * x)
  have h2 : Real.exp (-(c * x)) * Real.exp (c * x) = 1 := by
    rw [← Real.exp_add]; simp
  have h3 := Real.exp_pos (-(c * x))
  have h4 : 0 ≤ c * x := mul_nonneg hc hx
  have h5 : 0 ≤ x * (c - 1 - c * x) := mul_nonneg hx (by linarith)
  have h6 : Real.exp (-(c * x)) * (1 + c * x) ≤ 1 := by
    nlinarith [mul_le_mul_of_nonneg_left h1 h3.le]
  have h7 : (1 - x) * (1 + c * x) ≥ 1 := by nlinarith
  have h8 : 0 < 1 + c * x := by linarith
  by_contra hcon
  rw [not_le] at hcon
  nlinarith [mul_lt_mul_of_pos_right hcon h8]

theorem exp_le_inv (x : ℝ) : Real.exp x * (1 - x) ≤ 1 := by
  have h1 := Real.add_one_le_exp (-x)
  have h2 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  nlinarith [mul_le_mul_of_nonneg_left h1 (Real.exp_pos x).le]

theorem sq_le_exp (g : ℝ) (hg : 0 ≤ g) : g ^ 2 ≤ Real.exp (15 * g / 16) := by
  have h1 := Real.add_one_le_exp (15 * g / 32 - 1)
  have h1' : 15 * g / 32 ≤ Real.exp (15 * g / 32 - 1) := by linarith
  have h2 : Real.exp (15 * g / 32) = Real.exp (15 * g / 32 - 1) * Real.exp 1 := by
    rw [← Real.exp_add]; congr 1; ring
  have h3 : (2.25 : ℝ) ≤ Real.exp 1 := by
    have t1 := Real.add_one_le_exp (1/2 : ℝ)
    have t2 : Real.exp 1 = Real.exp (1/2) * Real.exp (1/2) := by
      rw [← Real.exp_add]; congr 1; norm_num
    rw [t2]; nlinarith
  have h0 : 0 ≤ 15 * g / 32 := by positivity
  have h4 : g ≤ Real.exp (15 * g / 32) := by
    rw [h2]
    nlinarith [mul_nonneg (sub_nonneg.2 h1') (Real.exp_pos 1).le,
      mul_nonneg h0 (show (0:ℝ) ≤ Real.exp 1 - 32 / 15 by linarith)]
  have h5 : Real.exp (15 * g / 16) = Real.exp (15 * g / 32) * Real.exp (15 * g / 32) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [h5]; nlinarith

theorem exp_quad (u g : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1/16) (hg : 0 ≤ g) :
    Real.exp (u * g) ≤ 1 + u * g + u ^ 2 * Real.exp g := by
  have hug : 0 ≤ u * g := mul_nonneg hu hg
  have hsq := sq_le_exp g hg
  by_cases h : u * g ≤ 1
  · have h1 := Real.abs_exp_sub_one_sub_id_le (x := u * g) (by rw [abs_of_nonneg hug]; exact h)
    have h2 := (abs_le.1 h1).2
    have h3 : Real.exp (15 * g / 16) ≤ Real.exp g := Real.exp_le_exp.2 (by linarith)
    have h4 : (u * g) ^ 2 ≤ u ^ 2 * Real.exp g := by
      have : (u*g)^2 = u^2 * g^2 := by ring
      rw [this]; exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg u)
    linarith
  · rw [not_le] at h
    have h3 : Real.exp (15 * g / 16) ≤ Real.exp (g - u * g) :=
      Real.exp_le_exp.2 (by nlinarith [mul_le_mul_of_nonneg_right hu' hg])
    have h4 : Real.exp g = Real.exp (u * g) * Real.exp (g - u * g) := by
      rw [← Real.exp_add]; congr 1; ring
    have h5 : 1 ≤ u ^ 2 * Real.exp (g - u * g) := by
      have t1 : 1 ≤ (u*g)*(u*g) := by nlinarith
      have t2 := mul_le_mul_of_nonneg_left (hsq.trans h3) (sq_nonneg u)
      nlinarith
    rw [h4]
    nlinarith [mul_le_mul_of_nonneg_left h5 (Real.exp_pos (u * g)).le]

theorem A_ge_exp (u ue : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hu' : u ≤ 1/16) (hue : 0 ≤ ue)
    (hue' : ue ≤ 1/16) :
    Real.exp (-(16/15 * ((D:ℝ) * u + ue + (j:ℝ) * (2 * u + ue))))
      ≤ (1 - u)^D * (1 - ue) * ((1 - u)^2 * (1 - ue))^j := by
  have ha : Real.exp (-(16/15 * u)) ≤ 1 - u :=
    exp_neg_le (16/15) u hu (by norm_num) (by linarith)
  have hb : Real.exp (-(16/15 * ue)) ≤ 1 - ue :=
    exp_neg_le (16/15) ue hue (by norm_num) (by linarith)
  have e1 : Real.exp (-(16/15 * ((D:ℝ) * u + ue + (j:ℝ) * (2 * u + ue))))
      = Real.exp ((D:ℝ) * (-(16/15 * u))) * Real.exp (-(16/15 * ue))
        * Real.exp ((j:ℝ) * (((2:ℕ):ℝ) * (-(16/15 * u)) + (-(16/15 * ue)))) := by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; push_cast; ring
  rw [e1, Real.exp_nat_mul _ D, Real.exp_nat_mul _ j, Real.exp_add, Real.exp_nat_mul _ 2]
  have p1 := Real.exp_pos (-(16/15 * u))
  have p2 := Real.exp_pos (-(16/15 * ue))
  have q1 : 0 ≤ 1 - u := by linarith
  have q2 : 0 ≤ 1 - ue := by linarith
  gcongr

theorem B_le_exp (u ue : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) :
    (1 + u)^D * (1 + ue) * ((1 + u)^2 * (1 + ue))^j
      ≤ Real.exp ((D:ℝ) * u + ue + (j:ℝ) * (2 * u + ue)) := by
  have ha : 1 + u ≤ Real.exp u := by linarith [Real.add_one_le_exp u]
  have hb : 1 + ue ≤ Real.exp ue := by linarith [Real.add_one_le_exp ue]
  have e1 : Real.exp ((D:ℝ) * u + ue + (j:ℝ) * (2 * u + ue))
      = Real.exp ((D:ℝ) * u) * Real.exp ue
        * Real.exp ((j:ℝ) * (((2:ℕ):ℝ) * u + ue)) := by
    have h2 : ((2:ℕ):ℝ) = 2 := by norm_num
    rw [h2, ← Real.exp_add, ← Real.exp_add]
  rw [e1, Real.exp_nat_mul _ D, Real.exp_nat_mul _ j, Real.exp_add, Real.exp_nat_mul _ 2]
  have p1 : 0 ≤ 1 + u := by linarith
  have p2 : 0 ≤ 1 + ue := by linarith
  gcongr

theorem A_half (u ue : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hu' : u ≤ 1/16) (hue : 0 ≤ ue)
    (hue' : ue ≤ 1/16) (h : ((j:ℝ) + 1 + D) * (u + ue) ≤ 1/4) :
    1/2 ≤ (1 - u)^D * (1 - ue) * ((1 - u)^2 * (1 - ue))^j := by
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hj : (0:ℝ) ≤ j := Nat.cast_nonneg j
  have h1 : 1 + (D:ℝ) * (-u) ≤ (1 + -u)^D := one_add_mul_le_pow (by linarith) D
  have hc : 1 + (-(2*u + ue)) ≤ (1 - u)^2 * (1 - ue) := by
    nlinarith [mul_nonneg (sq_nonneg u) (show 0 ≤ 1 - ue by linarith), mul_nonneg hu hue]
  have h2 : 1 + (j:ℝ) * (-(2*u+ue)) ≤ (1 + -(2*u+ue))^j := one_add_mul_le_pow (by linarith) j
  have h3 : (1 + -(2*u+ue))^j ≤ ((1 - u)^2 * (1 - ue))^j :=
    pow_le_pow_left₀ (by linarith) hc j
  have hx : 0 ≤ (D:ℝ) * u := mul_nonneg hD hu
  have hz : 0 ≤ (j:ℝ) * (2*u+ue) := mul_nonneg hj (by linarith)
  have hsum : (D:ℝ) * u + ue + (j:ℝ) * (2*u+ue) ≤ 1/2 := by
    nlinarith [mul_nonneg hD hue, mul_nonneg hj hue, mul_nonneg hj hu]
  have e1 : (1 - u)^D = (1 + -u)^D := by ring
  have g1 : 1 - (D:ℝ) * u ≤ (1-u)^D := by rw [e1]; linarith
  have g2 : 1 - (j:ℝ)*(2*u+ue) ≤ ((1 - u)^2 * (1 - ue))^j := by linarith
  have g3 : (1 - (D:ℝ)*u) * (1 - ue) ≤ (1-u)^D * (1-ue) :=
    mul_le_mul_of_nonneg_right g1 (by linarith)
  have g4 : (1 - (D:ℝ)*u) * (1 - ue) * (1 - (j:ℝ)*(2*u+ue))
      ≤ (1-u)^D * (1-ue) * ((1 - u)^2 * (1 - ue))^j :=
    mul_le_mul g3 g2 (by linarith) (mul_nonneg (pow_nonneg (by linarith) D) (by linarith))
  nlinarith [mul_nonneg hx hue, mul_nonneg hx hz, mul_nonneg hue hz,
    mul_nonneg (mul_nonneg hx hue) (show 0 ≤ 1 - (j:ℝ)*(2*u+ue) by linarith)]

theorem mul_le_one_h {a b : ℝ} (ha : a ≤ 1) (hb : 0 ≤ b) (hb1 : b ≤ 1) : a * b ≤ 1 := by
  have := mul_le_mul_of_nonneg_right ha hb
  linarith

theorem scale_lb (x A P y : ℝ) (hx : 0 ≤ x) (h : A * y ≤ x) (hP : 0 ≤ P) (hPA : P ≤ A) :
    P * y ≤ x := by
  by_cases hy : 0 ≤ y
  · nlinarith [mul_le_mul_of_nonneg_right hPA hy]
  · rw [not_le] at hy
    nlinarith [mul_nonneg hP (neg_nonneg.2 hy.le)]

theorem mul_lb (d q A b y z T : ℝ) (hd : 0 ≤ d) (hq : 0 ≤ q) (hA : 0 ≤ A) (hb : 0 ≤ b)
    (h1 : A * y ≤ d) (h2 : b * z ≤ q) (hT : T ≤ y * z) (hT1 : y < 0 → T ≤ 0)
    (hT2 : z < 0 → T ≤ 0) :
    A * b * T ≤ d * q := by
  have hdq : 0 ≤ d * q := mul_nonneg hd hq
  have hAb : 0 ≤ A * b := mul_nonneg hA hb
  by_cases hy : y < 0
  · nlinarith [mul_nonneg hAb (neg_nonneg.2 (hT1 hy))]
  by_cases hz : z < 0
  · nlinarith [mul_nonneg hAb (neg_nonneg.2 (hT2 hz))]
  rw [not_lt] at hy hz
  have h3 : (A * y) * (b * z) ≤ d * q := mul_le_mul h1 h2 (mul_nonneg hb hz) hd
  nlinarith [mul_le_mul_of_nonneg_left hT hAb]

theorem tail_lo (pu pe AD Qj eLk eLA g g' nk nA Et ηe η d1 w d' : ℝ)
    (hpu0 : 0 ≤ pu) (hpu1 : pu ≤ 1) (hpe0 : 15/16 ≤ pe) (hpe1 : pe ≤ 1) (hAD : 0 ≤ AD)
    (hQ0 : 0 ≤ Qj) (hQ1 : Qj ≤ 1) (hη : 0 ≤ η) (hnA : 0 ≤ nA * ηe)
    (hd1 : AD * pe * Qj * pu * pe * (eLk - g - 16/15 * (nk * Et * ηe)) - η ≤ d1)
    (hw : AD * (pe * eLA - nA * ηe) ≤ w) (hw0 : 0 ≤ w)
    (hadd : pu * (d1 + w) ≤ d')
    (half : 1/2 ≤ AD * pe * (Qj * (pu^2 * pe)))
    (hg : g + 16/15 * (nk * Et * ηe) + 16/15 * (nA * ηe) + 2 * η ≤ g') :
    AD * pe * (Qj * (pu^2 * pe)) * (eLk + eLA - g') ≤ d' := by
  have hpe : 0 ≤ pe := by linarith
  have hADpe : 0 ≤ AD * pe := mul_nonneg hAD hpe
  have hQpp0 : 0 ≤ Qj * pu * pe := mul_nonneg (mul_nonneg hQ0 hpu0) hpe
  have hQpp : Qj * pu * pe ≤ 1 := by
    have t1 : Qj * pu ≤ 1 := by nlinarith
    nlinarith [mul_nonneg hQ0 hpu0]
  have hP0 : 0 ≤ AD * pe * Qj * pu * pe := by
    have := mul_nonneg hADpe hQpp0
    nlinarith
  have hPle : AD * pe * Qj * pu * pe ≤ AD * pe := by
    nlinarith [mul_nonneg hADpe (sub_nonneg.2 hQpp)]
  have s1 : AD * pe * (eLA - 16/15 * (nA * ηe)) ≤ w := by
    nlinarith [mul_nonneg hAD (mul_nonneg hnA (sub_nonneg.2 hpe0))]
  have s2 := scale_lb w (AD*pe) (AD * pe * Qj * pu * pe) _ hw0 s1 hP0 hPle
  have s4 : pu * (AD * pe * Qj * pu * pe
      * (eLk - g - 16/15 * (nk * Et * ηe) + (eLA - 16/15 * (nA * ηe))) - η) ≤ d' := by
    have : AD * pe * Qj * pu * pe
        * (eLk - g - 16/15 * (nk * Et * ηe) + (eLA - 16/15 * (nA * ηe))) - η ≤ d1 + w := by
      linarith
    nlinarith [mul_le_mul_of_nonneg_left this hpu0]
  have s5 : (AD * pe * (Qj * (pu^2 * pe)))
      * (g' - g - 16/15 * (nk * Et * ηe) - 16/15 * (nA * ηe)) ≥ η := by
    nlinarith [mul_le_mul_of_nonneg_right half (show 0 ≤ 2*η by linarith),
      mul_nonneg (show 0 ≤ AD * pe * (Qj * (pu^2 * pe)) by linarith)
        (show 0 ≤ g' - g - 16/15 * (nk * Et * ηe) - 16/15 * (nA * ηe) - 2*η by linarith)]
  nlinarith [mul_nonneg (sub_nonneg.2 hpu1) hη]

theorem tail_hi (qu qe BD Rj eHk eHA G nA ηe η c u d1 w d' : ℝ)
    (hqu : 1 ≤ qu) (hqe : 1 ≤ qe) (hBD : 1 ≤ BD) (hR : 1 ≤ Rj) (hη : 0 ≤ η)
    (hHA : 0 ≤ eHA) (hnA : 0 ≤ nA * ηe)
    (hd1 : d1 ≤ BD * qe * Rj * qu * qe * (eHk + G + c) + η)
    (hw : w ≤ BD * (qe * eHA + nA * ηe))
    (hadd : d' ≤ qu * (d1 + w))
    (hc : c + η ≤ 2 * u) :
    d' ≤ BD * qe * (Rj * (qu^2 * qe)) * (eHk + eHA + (G + nA * ηe + 2 * u)) := by
  have hBq : 1 ≤ BD * qe := by nlinarith
  have hRq : 1 ≤ Rj * qu := by nlinarith
  have hRqq : 1 ≤ Rj * qu * qe := by nlinarith
  have hP : BD * qe ≤ BD * qe * Rj * qu * qe := by
    nlinarith [mul_nonneg (show 0 ≤ BD * qe by linarith) (sub_nonneg.2 hRqq)]
  have w1 : w ≤ BD * qe * (eHA + nA * ηe) := by
    nlinarith [mul_nonneg (mul_nonneg (show 0 ≤ BD by linarith) hnA) (sub_nonneg.2 hqe)]
  have w2 : w ≤ BD * qe * Rj * qu * qe * (eHA + nA * ηe) := by
    nlinarith [mul_nonneg (sub_nonneg.2 hP) (show 0 ≤ eHA + nA * ηe by linarith)]
  have e1 : η ≤ BD * qe * Rj * qu * qe * η := by
    nlinarith [mul_nonneg (show 0 ≤ BD * qe * Rj * qu * qe - 1 by linarith) hη]
  have s1 : d1 + w ≤ BD * qe * Rj * qu * qe * (eHk + eHA + (G + nA * ηe + 2 * u)) := by
    nlinarith [mul_nonneg (show 0 ≤ BD * qe * Rj * qu * qe by linarith)
      (show 0 ≤ 2 * u - c - η by linarith)]
  nlinarith [mul_le_mul_of_nonneg_left s1 (show 0 ≤ qu by linarith)]

theorem hc_bound (nk Et ηe η u N j : ℝ) (hηe : 0 ≤ ηe) (hη : 0 ≤ η) (hu : 0 ≤ u)
    (hu' : u ≤ 1/16) (hEt : 1 ≤ Et) (hj : 0 ≤ j) (hjn : j + 1 ≤ nk) (hnN : nk ≤ N)
    (hN : N * Et * (η + ηe) ≤ u) :
    (16/15 * (nk * Et) + (nk * ηe + j * (2 * u))) * ηe + η ≤ 2 * u := by
  have hN1 : 1 ≤ N := by linarith
  have hNEt : 1 ≤ N * Et := by nlinarith
  have a1 : N * Et * ηe + N * Et * η ≤ u := by linarith
  have a2 : η ≤ N * Et * η := by nlinarith [mul_nonneg (sub_nonneg.2 hNEt) hη]
  have a3 : nk * Et * ηe ≤ N * Et * ηe := by
    have : nk * Et ≤ N * Et := mul_le_mul_of_nonneg_right hnN (by linarith)
    exact mul_le_mul_of_nonneg_right this hηe
  have a4 : ηe ≤ N * Et * ηe := by nlinarith [mul_nonneg (sub_nonneg.2 hNEt) hηe]
  have a5 : nk * ηe ≤ nk * Et * ηe := by
    nlinarith [mul_nonneg (mul_nonneg (show 0 ≤ nk by linarith) hηe) (sub_nonneg.2 hEt)]
  have a6 : j * ηe ≤ nk * ηe := mul_le_mul_of_nonneg_right (by linarith) hηe
  have b1 : nk * ηe ≤ u := by linarith
  have b2 : ηe ≤ 1/16 := by linarith
  have b3 : (nk * ηe) * ηe ≤ u * (1/16) := mul_le_mul b1 b2 hηe hu
  have b4 : (j * ηe) * (2*u) ≤ u * (2 * (1/16)) :=
    mul_le_mul (by linarith) (by linarith) (by linarith) hu
  nlinarith

theorem jensen_lo (u : ℝ) (X : List ℝ) (hX : X ≠ []) :
    (X.map Real.exp).sum * Real.exp (-(u * gapG X))
      ≤ (X.map fun x => Real.exp x * Real.exp (-(u * (lmax X - x)))).sum := by
  have hS : 0 < (X.map Real.exp).sum := by
    have := single_le Real.exp X (fun x _ => (Real.exp_pos x).le) (lmax X) (lmax_mem hX)
    linarith [Real.exp_pos (lmax X)]
  have hG : gapG X * (X.map Real.exp).sum
      = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG; field_simp
  have hl : (X.map fun x => (Real.exp (-(u * gapG X)) * (1 + u * gapG X)) * Real.exp x
        + (-(Real.exp (-(u * gapG X)) * u)) * (Real.exp x * (lmax X - x)) + 0).sum
      = (Real.exp (-(u * gapG X)) * (1 + u * gapG X)) * (X.map Real.exp).sum
        + (-(Real.exp (-(u * gapG X)) * u)) * (X.map fun x => Real.exp x * (lmax X - x)).sum
        + (X.length : ℝ) * 0 :=
    sum_lin _ _ _ Real.exp (fun x => Real.exp x * (lmax X - x)) X
  have hm : (X.map fun x => (Real.exp (-(u * gapG X)) * (1 + u * gapG X)) * Real.exp x
        + (-(Real.exp (-(u * gapG X)) * u)) * (Real.exp x * (lmax X - x)) + 0).sum
      ≤ (X.map fun x => Real.exp x * Real.exp (-(u * (lmax X - x)))).sum := by
    apply sum_mono
    intro x _
    have h1 := Real.add_one_le_exp (-(u * (lmax X - x)) + u * gapG X)
    have h2 : Real.exp (-(u * (lmax X - x)))
        = Real.exp (-(u * gapG X)) * Real.exp (-(u * (lmax X - x)) + u * gapG X) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h2]
    nlinarith [mul_le_mul_of_nonneg_left h1
      (mul_nonneg (Real.exp_pos x).le (Real.exp_pos (-(u * gapG X))).le)]
  rw [hl, ← hG] at hm
  linarith

theorem jensen_hi (u : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1/16) (X : List ℝ) (hX : X ≠ []) :
    (X.map fun x => Real.exp x * Real.exp (u * (lmax X - x))).sum
      ≤ (X.map Real.exp).sum * Real.exp (u * gapG X + (X.length : ℝ) * u^2) := by
  have hM := single_le Real.exp X (fun x _ => (Real.exp_pos x).le) (lmax X) (lmax_mem hX)
  have hS : 0 < (X.map Real.exp).sum := by linarith [Real.exp_pos (lmax X)]
  have hG : gapG X * (X.map Real.exp).sum
      = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG; field_simp
  have hl : (X.map fun x => 1 * Real.exp x + u * (Real.exp x * (lmax X - x))
        + u^2 * Real.exp (lmax X)).sum
      = 1 * (X.map Real.exp).sum + u * (X.map fun x => Real.exp x * (lmax X - x)).sum
        + (X.length : ℝ) * (u^2 * Real.exp (lmax X)) :=
    sum_lin _ _ _ Real.exp (fun x => Real.exp x * (lmax X - x)) X
  have hm : (X.map fun x => Real.exp x * Real.exp (u * (lmax X - x))).sum
      ≤ (X.map fun x => 1 * Real.exp x + u * (Real.exp x * (lmax X - x))
        + u^2 * Real.exp (lmax X)).sum := by
    apply sum_mono
    intro x hx
    have hg : 0 ≤ lmax X - x := by linarith [le_lmax hx]
    have h1 := exp_quad u (lmax X - x) hu hu' hg
    have h2 : Real.exp (lmax X) = Real.exp x * Real.exp (lmax X - x) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h2]
    nlinarith [mul_le_mul_of_nonneg_left h1 (Real.exp_pos x).le]
  rw [hl, ← hG] at hm
  have h3 := Real.add_one_le_exp (u * gapG X + (X.length:ℝ) * u^2)
  have hn : 0 ≤ (X.length:ℝ) * u^2 := by positivity
  nlinarith [mul_le_mul_of_nonneg_left h3 hS.le, mul_le_mul_of_nonneg_left hM hn]

theorem blk (F : Discovery.Rounding) (D : ℕ) (tau r : ℝ) (A : List ℝ) (w : ℝ) (hτ : 0 ≤ tau)
    (hA : ∀ x ∈ A, x - r ≤ tau)
    (h : Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    (1 - F.u)^D * ((1 - F.ue) * (Real.exp (-(2*F.u*tau))
        * (A.map fun x => Real.exp (-((1+F.u)*(r - x)))).sum) - (A.length:ℝ) * F.ηe) ≤ w ∧
    w ≤ (1 + F.u)^D * ((1 + F.ue) * (Real.exp (2*F.u*tau)
        * (A.map fun x => Real.exp (-((1-F.u)*(r - x)))).sum) + (A.length:ℝ) * F.ηe) ∧
    0 ≤ w := by
  have hu := F.hu; have hu1 := F.hu1; have hue := F.hue; have hue1 := F.hue1
  have hηe := F.hηe
  have hterm : ∀ x y, (∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) →
      max 0 ((1 - F.ue) * Real.exp (x - r - F.u*|x - r|) - F.ηe) ≤ y ∧
      y ≤ (1 + F.ue) * Real.exp (x - r + F.u*|x - r|) + F.ηe := by
    rintro x y ⟨q1, q2, h1, h2, rfl⟩
    have e1 := abs_le.1 (F.add_err h1)
    obtain ⟨b1, b2, b3⟩ := F.exp_bounds h2
    have m1 : Real.exp (x - r - F.u*|x - r|) ≤ Real.exp q1 :=
      Real.exp_le_exp.2 (by linarith [e1.1])
    have m2 : Real.exp q1 ≤ Real.exp (x - r + F.u*|x - r|) :=
      Real.exp_le_exp.2 (by linarith [e1.2])
    constructor
    · apply max_le b3
      nlinarith [mul_le_mul_of_nonneg_left m1 (show 0 ≤ 1 - F.ue by linarith)]
    · nlinarith [mul_le_mul_of_nonneg_left m2 (show 0 ≤ 1 + F.ue by linarith)]
  obtain ⟨k1, k2⟩ := Discovery.fsum_bounds F D _
      (fun x => max 0 ((1 - F.ue) * Real.exp (x - r - F.u*|x - r|) - F.ηe))
      (fun x => (1 + F.ue) * Real.exp (x - r + F.u*|x - r|) + F.ηe)
      (fun x => le_max_left _ _) hterm A w h
  have hexpo : ∀ x ∈ A, F.u * |x - r| ≤ 2*F.u*tau + F.u*(r - x) := by
    intro x hx
    have := hA x hx
    rcases abs_cases (x - r) with ⟨h1, _⟩ | ⟨h1, _⟩
    · rw [h1]; nlinarith [mul_le_mul_of_nonneg_left this hu]
    · rw [h1]; nlinarith [mul_nonneg hu hτ]
  have hl : (A.map fun x => ((1 - F.ue) * Real.exp (-(2*F.u*tau)))
        * Real.exp (-((1+F.u)*(r - x))) + 0 * 0 + -F.ηe).sum
      = ((1 - F.ue) * Real.exp (-(2*F.u*tau)))
          * (A.map fun x => Real.exp (-((1+F.u)*(r - x)))).sum
        + 0 * (A.map fun _ => (0:ℝ)).sum + (A.length:ℝ) * -F.ηe :=
    sum_lin _ _ _ (fun x => Real.exp (-((1+F.u)*(r - x)))) (fun _ => 0) A
  have hlm : (A.map fun x => ((1 - F.ue) * Real.exp (-(2*F.u*tau)))
        * Real.exp (-((1+F.u)*(r - x))) + 0 * 0 + -F.ηe).sum
      ≤ (A.map fun x => max 0 ((1 - F.ue) * Real.exp (x - r - F.u*|x - r|) - F.ηe)).sum := by
    apply sum_mono
    intro x hx
    have h1 : Real.exp (-(2*F.u*tau)) * Real.exp (-((1+F.u)*(r - x)))
        ≤ Real.exp (x - r - F.u*|x - r|) := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith [hexpo x hx])
    refine le_trans ?_ (le_max_right _ _)
    nlinarith [mul_le_mul_of_nonneg_left h1 (show 0 ≤ 1 - F.ue by linarith)]
  have hh : (A.map fun x => ((1 + F.ue) * Real.exp (2*F.u*tau))
        * Real.exp (-((1-F.u)*(r - x))) + 0 * 0 + F.ηe).sum
      = ((1 + F.ue) * Real.exp (2*F.u*tau))
          * (A.map fun x => Real.exp (-((1-F.u)*(r - x)))).sum
        + 0 * (A.map fun _ => (0:ℝ)).sum + (A.length:ℝ) * F.ηe :=
    sum_lin _ _ _ (fun x => Real.exp (-((1-F.u)*(r - x)))) (fun _ => 0) A
  have hhm : (A.map fun x => (1 + F.ue) * Real.exp (x - r + F.u*|x - r|) + F.ηe).sum
      ≤ (A.map fun x => ((1 + F.ue) * Real.exp (2*F.u*tau))
        * Real.exp (-((1-F.u)*(r - x))) + 0 * 0 + F.ηe).sum := by
    apply sum_mono
    intro x hx
    have h1 : Real.exp (x - r + F.u*|x - r|)
        ≤ Real.exp (2*F.u*tau) * Real.exp (-((1-F.u)*(r - x))) := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith [hexpo x hx])
    nlinarith [mul_le_mul_of_nonneg_left h1 (show 0 ≤ 1 + F.ue by linarith)]
  rw [hl] at hlm
  rw [hh] at hhm
  have hp1 : 0 ≤ (1 - F.u)^D := pow_nonneg (by linarith) D
  have hp2 : 0 ≤ (1 + F.u)^D := pow_nonneg (by linarith) D
  refine ⟨?_, ?_, ?_⟩
  · refine le_trans (mul_le_mul_of_nonneg_left ?_ hp1) k1
    linarith
  · refine le_trans k2 (mul_le_mul_of_nonneg_left ?_ hp2)
    linarith
  · exact le_trans (mul_nonneg hp1 (sum_nonneg' _ A (fun x _ => le_max_left _ _))) k1

set_option maxHeartbeats 1600000 in
theorem inv (F : Discovery.Rounding) (D : ℕ) (tau N Kb : ℝ) (hτ : 0 ≤ tau)
    (huτ : F.u * tau ≤ 1/16) (hu16 : F.u ≤ 1/16) (hue16 : F.ue ≤ 1/16)
    (hN : N * Real.exp tau * (F.η + F.ηe) ≤ F.u)
    (hK : (Kb + D) * (F.u + F.ue) ≤ 1/4) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st →
      (∀ b ∈ Bs, b ≠ []) → (Bs.flatten.length : ℝ) ≤ N → (Bs.length : ℝ) ≤ Kb →
      ∃ j : ℕ, Bs.length = j + 1 ∧ st.m ∈ Bs.flatten ∧ (∀ x ∈ Bs.flatten, x ≤ st.m + tau) ∧
        0 ≤ st.d ∧ ((j:ℝ) + 1 ≤ Bs.flatten.length) ∧
        (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j *
          (Real.exp (-(2*F.u*tau))
              * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(st.m - x)))).sum
            - 16/15 * ((Bs.flatten.length:ℝ) * F.ηe
                + j * (N * Real.exp tau * (F.η + F.ηe)))) ≤ st.d ∧
        st.d ≤ (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j *
          (Real.exp (2*F.u*tau)
              * (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(st.m - x)))).sum
            + ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u))) := by
  have hu := F.hu; have hu1 := F.hu1; have hue := F.hue; have hη := F.hη
  have hηe := F.hηe
  have hEt : 1 ≤ Real.exp tau := Real.one_le_exp hτ
  have hpu0 : 0 ≤ 1 - F.u := by linarith
  have hpe0 : (15:ℝ)/16 ≤ 1 - F.ue := by linarith
  have hAD0 : 0 ≤ (1 - F.u)^D := pow_nonneg hpu0 D
  have hBD1 : 1 ≤ (1 + F.u)^D := one_le_pow₀ (by linarith)
  have hux : 0 ≤ F.u * tau := mul_nonneg hu hτ
  have he0 : 0 < Real.exp (-(2*F.u*tau)) := Real.exp_pos _
  have he78 : 7/8 ≤ Real.exp (-(2*F.u*tau)) := by
    have := Real.add_one_le_exp (-(2*F.u*tau)); linarith
  have he'1 : 1 ≤ Real.exp (2*F.u*tau) := Real.one_le_exp (by linarith)
  intro Bs st hf
  induction hf with
  | @first A st h =>
    intro hne hlen hk
    obtain ⟨hm, hs⟩ := h
    rw [hm] at hs
    have hAne : A ≠ [] := hne A (by simp)
    have hfl : [A].flatten = A := by simp
    rw [hfl] at hlen ⊢
    have hA1 : (1:ℝ) ≤ A.length := by
      have : 0 < A.length := List.length_pos_iff.2 hAne
      exact_mod_cast this
    obtain ⟨wlo, whi, w0⟩ :=
      blk F D tau (lmax A) A st.d hτ (fun x hx => by linarith [le_lmax hx]) hs
    rw [hm]
    refine ⟨0, rfl, lmax_mem hAne, fun x hx => by linarith [le_lmax hx], w0,
      by simpa using hA1, ?_, ?_⟩
    · refine le_trans ?_ wlo
      simp only [pow_zero, mul_one, Nat.cast_zero, zero_mul, add_zero]
      have hnη : 0 ≤ (A.length:ℝ) * F.ηe := mul_nonneg (by linarith) hηe
      have key : (1 - F.ue) * (Real.exp (-(2*F.u*tau))
            * (A.map fun x => Real.exp (-((1+F.u)*(lmax A - x)))).sum
            - 16/15 * ((A.length:ℝ) * F.ηe))
          ≤ (1 - F.ue) * (Real.exp (-(2*F.u*tau))
            * (A.map fun x => Real.exp (-((1+F.u)*(lmax A - x)))).sum)
            - (A.length:ℝ) * F.ηe := by
        nlinarith [mul_nonneg hnη (show 0 ≤ 1/16 - F.ue by linarith)]
      have := mul_le_mul_of_nonneg_left key hAD0
      linarith
    · refine le_trans whi ?_
      simp only [pow_zero, mul_one, Nat.cast_zero, zero_mul, add_zero]
      have hnη : 0 ≤ (A.length:ℝ) * F.ηe := mul_nonneg (by linarith) hηe
      have key : (1 + F.ue) * (Real.exp (2*F.u*tau)
            * (A.map fun x => Real.exp (-((1-F.u)*(lmax A - x)))).sum)
            + (A.length:ℝ) * F.ηe
          ≤ (1 + F.ue) * (Real.exp (2*F.u*tau)
            * (A.map fun x => Real.exp (-((1-F.u)*(lmax A - x)))).sum
            + (A.length:ℝ) * F.ηe) := by
        nlinarith [mul_nonneg hnη hue]
      have := mul_le_mul_of_nonneg_left key (show 0 ≤ (1 + F.u)^D by linarith)
      linarith
  | @step Bs A s st hprev hstep ih =>
    intro hne hlen hk
    have hneB : ∀ b ∈ Bs, b ≠ [] := fun b hb => hne b (by simp [hb])
    have hAne : A ≠ [] := hne A (by simp)
    have hfl : (Bs ++ [A]).flatten = Bs.flatten ++ A := by simp
    rw [hfl] at hlen ⊢
    have hA1 : (1:ℝ) ≤ A.length := by
      have : 0 < A.length := List.length_pos_iff.2 hAne
      exact_mod_cast this
    have hlen' : (Bs.flatten.length:ℝ) + A.length ≤ N := by
      have := hlen; rw [List.length_append] at this; push_cast at this; exact this
    have hk' : (Bs.length:ℝ) + 1 ≤ Kb := by
      have := hk; rw [List.length_append] at this; simpa using this
    have hnk0 : (0:ℝ) ≤ Bs.flatten.length := Nat.cast_nonneg _
    obtain ⟨j, hj, hmem, hall, hd0, hjn, hlo, hhi⟩ := ih hneB (by linarith) (by linarith)
    obtain ⟨r, d1, w, hcase, hw, hadd, hmr⟩ := hstep
    have hjr : (Bs.length:ℝ) = j + 1 := by rw [hj]; push_cast; ring
    have hj0 : (0:ℝ) ≤ j := Nat.cast_nonneg j
    have hN0 : 0 ≤ N := by linarith
    have hN1 : 1 ≤ N := by linarith
    have hNEt2 : 2 ≤ N * Real.exp tau := by
      have := mul_le_mul (show (2:ℝ) ≤ N by linarith) hEt (by norm_num) hN0
      linarith
    have hNEt : 1 ≤ N * Real.exp tau := by linarith
    have hh0 : 0 ≤ N * Real.exp tau * (F.η + F.ηe) :=
      mul_nonneg (by linarith) (by linarith)
    have hc0 : 0 ≤ (1 - F.u)^2 * (1 - F.ue) := mul_nonneg (sq_nonneg _) (by linarith)
    have hc1 : (1 - F.u)^2 * (1 - F.ue) ≤ 1 := by
      have t1 : (1 - F.u)^2 ≤ 1 := pow_le_one₀ hpu0 (by linarith)
      exact mul_le_one_h t1 (by linarith) (by linarith)
    have hQ0 : 0 ≤ ((1 - F.u)^2 * (1 - F.ue))^j := pow_nonneg hc0 j
    have hQ1 : ((1 - F.u)^2 * (1 - F.ue))^j ≤ 1 := pow_le_one₀ hc0 hc1
    have hR1 : 1 ≤ ((1 + F.u)^2 * (1 + F.ue))^j :=
      one_le_pow₀ (by
        have t1 : 1 ≤ (1 + F.u)^2 := one_le_pow₀ (by linarith)
        have t2 := mul_le_mul t1 (show 1 ≤ 1 + F.ue by linarith) (by norm_num)
          (by linarith)
        linarith)
    have hAA0 : 0 ≤ (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j :=
      mul_nonneg (mul_nonneg hAD0 (by linarith)) hQ0
    have hBB0 : 0 ≤ (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j :=
      mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
    have half : 1/2 ≤ (1 - F.u)^D * (1 - F.ue)
        * (((1 - F.u)^2 * (1 - F.ue))^j * ((1 - F.u)^2 * (1 - F.ue))) := by
      have := A_half F.u F.ue D (j+1) hu hu16 hue hue16 (by
        push_cast
        have : ((j:ℝ) + 1 + 1 + D) ≤ Kb + D := by linarith
        exact le_trans (mul_le_mul_of_nonneg_right this
          (show 0 ≤ F.u + F.ue by linarith)) hK)
      rwa [pow_succ ((1 - F.u)^2 * (1 - F.ue)) j] at this
    have hNe : N * F.ηe ≤ F.u := by
      linarith [mul_nonneg (mul_nonneg hN0 hηe) (sub_nonneg.2 hEt),
        mul_nonneg (mul_nonneg hN0 (Real.exp_pos tau).le) hη]
    have hηu : F.η ≤ F.u := by
      linarith [mul_nonneg (sub_nonneg.2 hNEt) hη,
        mul_nonneg (mul_nonneg hN0 (Real.exp_pos tau).le) hηe]
    have a3 : (Bs.flatten.length:ℝ) * Real.exp tau * F.ηe ≤ N * Real.exp tau * F.ηe := by
      have : (Bs.flatten.length:ℝ) * Real.exp tau ≤ N * Real.exp tau :=
        mul_le_mul_of_nonneg_right (by linarith) (by linarith)
      exact mul_le_mul_of_nonneg_right this hηe
    have hγ0 : 0 ≤ 16/15 * ((Bs.flatten.length:ℝ) * F.ηe
        + j * (N * Real.exp tau * (F.η + F.ηe))) := by
      have t1 := mul_nonneg hnk0 hηe
      have t2 := mul_nonneg hj0 hh0
      linarith
    have hΓ0 : 0 ≤ (Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u) := by
      have t1 := mul_nonneg hnk0 hηe
      have t2 := mul_nonneg hj0 hu
      linarith
    have hnEη : 0 ≤ (Bs.flatten.length:ℝ) * Real.exp tau * F.ηe :=
      mul_nonneg (mul_nonneg hnk0 (by linarith)) hηe
    have hLm0 : 0 ≤ (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(s.m - x)))).sum :=
      sum_nonneg' _ _ (fun x _ => (Real.exp_pos _).le)
    have hHm0 : 0 ≤ (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(s.m - x)))).sum :=
      sum_nonneg' _ _ (fun x _ => (Real.exp_pos _).le)
    have hbl : Real.exp (-(2*F.u*tau))
          * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(s.m - x)))).sum
        ≤ (Bs.flatten.length:ℝ) * Real.exp tau := by
      have h1 := sum_le_len (fun x => Real.exp (-((1+F.u)*(s.m - x))))
        (Real.exp ((1+F.u)*tau)) Bs.flatten (fun x hx => Real.exp_le_exp.2 (by
          have := mul_nonneg (show 0 ≤ 1 + F.u by linarith)
            (show 0 ≤ s.m + tau - x by linarith [hall x hx])
          linarith))
      have h2 : Real.exp (-(2*F.u*tau)) * Real.exp ((1+F.u)*tau) ≤ Real.exp tau := by
        rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith)
      calc _ ≤ Real.exp (-(2*F.u*tau))
              * ((Bs.flatten.length:ℝ) * Real.exp ((1+F.u)*tau)) :=
            mul_le_mul_of_nonneg_left h1 he0.le
        _ = (Bs.flatten.length:ℝ)
              * (Real.exp (-(2*F.u*tau)) * Real.exp ((1+F.u)*tau)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left h2 hnk0
    have hbh : Real.exp (2*F.u*tau)
          * (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(s.m - x)))).sum
        ≤ 16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau) := by
      have h1 := sum_le_len (fun x => Real.exp (-((1-F.u)*(s.m - x))))
        (Real.exp ((1-F.u)*tau)) Bs.flatten (fun x hx => Real.exp_le_exp.2 (by
          have := mul_nonneg hpu0 (show 0 ≤ s.m + tau - x by linarith [hall x hx])
          linarith))
      have h2 : Real.exp (2*F.u*tau) * Real.exp ((1-F.u)*tau) ≤ 16/15 * Real.exp tau := by
        have h3 : Real.exp (2*F.u*tau) * Real.exp ((1-F.u)*tau)
            = Real.exp (F.u*tau) * Real.exp tau := by
          rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        rw [h3]
        have h4 := exp_le_inv (F.u*tau)
        have h5 : Real.exp (F.u*tau) ≤ 16/15 := by
          linarith [Real.exp_pos (F.u*tau),
            mul_nonneg (Real.exp_pos (F.u*tau)).le (sub_nonneg.2 huτ)]
        exact mul_le_mul_of_nonneg_right h5 (Real.exp_pos _).le
      calc _ ≤ Real.exp (2*F.u*tau)
              * ((Bs.flatten.length:ℝ) * Real.exp ((1-F.u)*tau)) :=
            mul_le_mul_of_nonneg_left h1 (by linarith)
        _ = (Bs.flatten.length:ℝ)
              * (Real.exp (2*F.u*tau) * Real.exp ((1-F.u)*tau)) := by ring
        _ ≤ (Bs.flatten.length:ℝ) * (16/15 * Real.exp tau) :=
            mul_le_mul_of_nonneg_left h2 hnk0
        _ = _ := by ring
    have hrA : ∀ x ∈ A, x - r ≤ tau := by
      intro x hx
      have := le_lmax hx
      rcases hcase with ⟨_, hr, _⟩ | ⟨hle, hr, _⟩
      · rw [hr]; linarith
      · rw [hr]; linarith
    obtain ⟨wlo, whi, w0⟩ := blk F D tau r A w hτ hrA hw
    have key : r ∈ Bs.flatten ++ A ∧ (∀ x ∈ Bs.flatten, x ≤ r + tau) ∧ 0 ≤ d1 + w ∧
        (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j * (1 - F.u) * (1 - F.ue) *
          (Real.exp (-(2*F.u*tau))
              * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(r - x)))).sum
            - 16/15 * ((Bs.flatten.length:ℝ) * F.ηe
                + j * (N * Real.exp tau * (F.η + F.ηe)))
            - 16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau * F.ηe)) - F.η ≤ d1 ∧
        d1 ≤ (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j * (1 + F.u)
            * (1 + F.ue) *
          (Real.exp (2*F.u*tau)
              * (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(r - x)))).sum
            + ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u))
            + (16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau)
                + ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u))) * F.ηe) + F.η := by
      rcases hcase with ⟨hgt, hr, q1, q2, ha, hexp, hmul⟩ | ⟨hle, hr, hd1⟩
      · subst hr
        have hΔ : 0 ≤ lmax A - s.m := by linarith
        have e1 := F.add_err ha
        rw [abs_of_nonpos (by linarith : s.m - lmax A ≤ 0)] at e1
        obtain ⟨e1a, e1b⟩ := abs_le.1 e1
        obtain ⟨x1, x2, x3⟩ := F.exp_bounds hexp
        have hE0 : Real.exp (-((1+F.u)*(lmax A - s.m))) ≤ Real.exp q1 :=
          Real.exp_le_exp.2 (by linarith)
        have hE1 : Real.exp q1 ≤ Real.exp (-((1-F.u)*(lmax A - s.m))) :=
          Real.exp_le_exp.2 (by linarith)
        have hE0' : Real.exp (-((1+F.u)*(lmax A - s.m))) ≤ 1 :=
          Real.exp_le_one_iff.2 (by
            have := mul_nonneg (show 0 ≤ 1 + F.u by linarith) hΔ; linarith)
        have hE1' : Real.exp (-((1-F.u)*(lmax A - s.m))) ≤ 1 :=
          Real.exp_le_one_iff.2 (by have := mul_nonneg hpu0 hΔ; linarith)
        have hE0p := Real.exp_pos (-((1+F.u)*(lmax A - s.m)))
        have hE1p := Real.exp_pos (-((1-F.u)*(lmax A - s.m)))
        have hdq : 0 ≤ s.d * q2 := mul_nonneg hd0 x3
        have e2 := F.mul_err hmul
        rw [abs_of_nonneg hdq] at e2
        obtain ⟨e2a, e2b⟩ := abs_le.1 e2
        have shL := sum_shift (1+F.u) s.m (lmax A) Bs.flatten
        have shH := sum_shift (1-F.u) s.m (lmax A) Bs.flatten
        -- the block's sum is at least η
        have hLA1 : 1 ≤ (A.map fun x => Real.exp (-((1+F.u)*(lmax A - x)))).sum := by
          have h := single_le (fun x => Real.exp (-((1+F.u)*(lmax A - x)))) A
            (fun x _ => (Real.exp_pos _).le) (lmax A) (lmax_mem hAne)
          have h' : Real.exp (-((1+F.u)*(lmax A - lmax A))) ≤ _ := h
          rwa [sub_self, mul_zero, neg_zero, Real.exp_zero] at h'
        have hADhalf : 1/2 ≤ (1 - F.u)^D := by
          have t0 : (1 - F.ue) * (((1 - F.u)^2 * (1 - F.ue))^j
              * ((1 - F.u)^2 * (1 - F.ue))) ≤ 1 := by
            have t1 : ((1 - F.u)^2 * (1 - F.ue))^j * ((1 - F.u)^2 * (1 - F.ue)) ≤ 1 :=
              mul_le_one_h hQ1 hc0 hc1
            have t2 : 0 ≤ ((1 - F.u)^2 * (1 - F.ue))^j * ((1 - F.u)^2 * (1 - F.ue)) :=
              mul_nonneg hQ0 hc0
            exact mul_le_one_h (by linarith) t2 t1
          linarith [mul_nonneg hAD0 (sub_nonneg.2 t0)]
        have hwη : F.η ≤ w := by
          have i1 : 7/8 ≤ Real.exp (-(2*F.u*tau))
              * (A.map fun x => Real.exp (-((1+F.u)*(lmax A - x)))).sum := by
            linarith [mul_le_mul_of_nonneg_left hLA1 he0.le]
          have i2 : (15/16:ℝ) * (7/8) ≤ (1 - F.ue) * (Real.exp (-(2*F.u*tau))
              * (A.map fun x => Real.exp (-((1+F.u)*(lmax A - x)))).sum) :=
            mul_le_mul hpe0 i1 (by norm_num) (by linarith)
          have i3 : (A.length:ℝ) * F.ηe ≤ 1/16 := by
            have : (A.length:ℝ) * F.ηe ≤ N * F.ηe :=
              mul_le_mul_of_nonneg_right (by linarith) hηe
            linarith
          have i4 : (1/2:ℝ) * (97/128) ≤ (1 - F.u)^D * ((1 - F.ue)
              * (Real.exp (-(2*F.u*tau))
              * (A.map fun x => Real.exp (-((1+F.u)*(lmax A - x)))).sum)
              - (A.length:ℝ) * F.ηe) :=
            mul_le_mul hADhalf (by linarith) (by norm_num) hAD0
          linarith
        have hd1η : -F.η ≤ d1 := by
          have := mul_nonneg hpu0 hdq
          linarith
        refine ⟨List.mem_append_right _ (lmax_mem hAne),
          fun x hx => by linarith [hall x hx], by linarith, ?_, ?_⟩
        · -- lower
          have hml := mul_lb s.d q2
            ((1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j) (1 - F.ue)
            (Real.exp (-(2*F.u*tau))
              * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(s.m - x)))).sum
              - 16/15 * ((Bs.flatten.length:ℝ) * F.ηe
                + j * (N * Real.exp tau * (F.η + F.ηe))))
            (Real.exp (-((1+F.u)*(lmax A - s.m))) - 16/15 * F.ηe)
            ((Real.exp (-(2*F.u*tau))
              * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(s.m - x)))).sum
              - 16/15 * ((Bs.flatten.length:ℝ) * F.ηe
                + j * (N * Real.exp tau * (F.η + F.ηe))))
              * Real.exp (-((1+F.u)*(lmax A - s.m)))
              - (Real.exp (-(2*F.u*tau))
              * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(s.m - x)))).sum)
                * (16/15 * F.ηe))
            hd0 x3 hAA0 (by linarith) hlo
            (by linarith [mul_le_mul_of_nonneg_right hE0 (show 0 ≤ 1 - F.ue by linarith),
                mul_nonneg hηe (show 0 ≤ 1/16 - F.ue by linarith)])
            (by linarith [mul_nonneg hγ0 hηe])
            (fun hy => by
              linarith [mul_pos (neg_pos.2 hy) hE0p,
                mul_nonneg (mul_nonneg he0.le hLm0) hηe])
            (fun hz => by
              linarith [mul_nonneg (mul_nonneg he0.le hLm0) (neg_nonneg.2 hz.le),
                mul_nonneg hγ0 hE0p.le])
          rw [shL]
          generalize (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(s.m - x)))).sum = Lm
            at hml hbl hLm0 ⊢
          generalize Real.exp (-((1+F.u)*(lmax A - s.m))) = E0 at hml hE0' hE0p ⊢
          generalize 16/15 * ((Bs.flatten.length:ℝ) * F.ηe
                + j * (N * Real.exp tau * (F.η + F.ηe))) = γ at hml hγ0 ⊢
          have hTT : Real.exp (-(2*F.u*tau)) * (E0 * Lm) - γ
                - 16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau * F.ηe)
              ≤ (Real.exp (-(2*F.u*tau)) * Lm - γ) * E0
                - (Real.exp (-(2*F.u*tau)) * Lm) * (16/15 * F.ηe) := by
            linarith [mul_nonneg hγ0 (sub_nonneg.2 hE0'),
              mul_le_mul_of_nonneg_right hbl hηe]
          have hP0 : 0 ≤ (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j
              * (1 - F.u) * (1 - F.ue) :=
            mul_nonneg (mul_nonneg hAA0 hpu0) (by linarith)
          have t1 := mul_le_mul_of_nonneg_left hml hpu0
          have t2 := mul_le_mul_of_nonneg_left hTT hP0
          linarith
        · -- upper
          have hq2 : q2 ≤ (1 + F.ue)
              * (Real.exp (-((1-F.u)*(lmax A - s.m))) + F.ηe) := by
            linarith [mul_le_mul_of_nonneg_right hE1 (show 0 ≤ 1 + F.ue by linarith),
              mul_nonneg hηe hue]
          rw [shH]
          generalize (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(s.m - x)))).sum = Hm
            at hhi hbh hHm0 ⊢
          generalize Real.exp (-((1-F.u)*(lmax A - s.m))) = E1 at hq2 hE1' hE1p ⊢
          generalize (Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u) = Γ at hhi hΓ0 ⊢
          have hY0 : 0 ≤ Real.exp (2*F.u*tau) * Hm + Γ := by
            have := mul_nonneg (show 0 ≤ Real.exp (2*F.u*tau) by linarith) hHm0
            linarith
          have hsq : s.d * q2 ≤ ((1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j
              * (Real.exp (2*F.u*tau) * Hm + Γ)) * ((1 + F.ue) * (E1 + F.ηe)) :=
            mul_le_mul hhi hq2 x3 (mul_nonneg hBB0 hY0)
          have hYY : (Real.exp (2*F.u*tau) * Hm + Γ) * (E1 + F.ηe)
              ≤ Real.exp (2*F.u*tau) * (E1 * Hm) + Γ
                + (16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau) + Γ) * F.ηe := by
            linarith [mul_nonneg hΓ0 (sub_nonneg.2 hE1'),
              mul_le_mul_of_nonneg_right hbh hηe]
          have hP0 : 0 ≤ (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j
              * (1 + F.u) * (1 + F.ue) :=
            mul_nonneg (mul_nonneg hBB0 (by linarith)) (by linarith)
          have t1 := mul_le_mul_of_nonneg_left hsq (show 0 ≤ 1 + F.u by linarith)
          have t2 := mul_le_mul_of_nonneg_left hYY hP0
          linarith
      · subst hr; subst hd1
        refine ⟨List.mem_append_left _ hmem, hall, by linarith, ?_, ?_⟩
        · have hP0 : 0 ≤ (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j
              * (1 - F.u) * (1 - F.ue) :=
            mul_nonneg (mul_nonneg hAA0 hpu0) (by linarith)
          have hPle : (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j
              * (1 - F.u) * (1 - F.ue)
              ≤ (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j := by
            have t : (1 - F.u) * (1 - F.ue) ≤ 1 :=
              mul_le_one_h (by linarith) (by linarith) (by linarith)
            linarith [mul_nonneg hAA0 (sub_nonneg.2 t)]
          have s1 := scale_lb s.d _ _ _ hd0 hlo hP0 hPle
          have s2 := mul_nonneg hP0 hnEη
          linarith
        · have hY0 : 0 ≤ Real.exp (2*F.u*tau)
              * (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(s.m - x)))).sum
              + ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u)) := by
            have := mul_nonneg (show 0 ≤ Real.exp (2*F.u*tau) by linarith) hHm0
            linarith
          have hcc : 0 ≤ (16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau)
                + ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u))) * F.ηe :=
            mul_nonneg (by
              have := mul_nonneg hnk0 (show 0 ≤ Real.exp tau by linarith)
              linarith) hηe
          have t : 1 ≤ (1 + F.u) * (1 + F.ue) := by
            have := mul_nonneg hu hue
            linarith
          have s1 := mul_nonneg (mul_nonneg hBB0 (sub_nonneg.2 t)) hY0
          have s2 := mul_nonneg (mul_nonneg (mul_nonneg hBB0 (show 0 ≤ 1 + F.u by linarith))
            (show 0 ≤ 1 + F.ue by linarith)) hcc
          linarith
    obtain ⟨kmem, kall, ksum, klo, khi⟩ := key
    obtain ⟨a1, a2⟩ := F.add_bounds ksum hadd
    rw [hmr]
    have hnAη : 0 ≤ (A.length:ℝ) * F.ηe := mul_nonneg (by linarith) hηe
    refine ⟨j+1, by simp [hj], kmem, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      rcases List.mem_append.1 hx with h | h
      · exact kall x h
      · linarith [hrA x h]
    · have := mul_nonneg hpu0 ksum
      linarith
    · rw [List.length_append]; push_cast; linarith
    · have := tail_lo (1 - F.u) (1 - F.ue) ((1 - F.u)^D) (((1 - F.u)^2 * (1 - F.ue))^j)
        (Real.exp (-(2*F.u*tau))
          * (Bs.flatten.map fun x => Real.exp (-((1+F.u)*(r - x)))).sum)
        (Real.exp (-(2*F.u*tau)) * (A.map fun x => Real.exp (-((1+F.u)*(r - x)))).sum)
        (16/15 * ((Bs.flatten.length:ℝ) * F.ηe + j * (N * Real.exp tau * (F.η + F.ηe))))
        (16/15 * (((Bs.flatten.length:ℝ) + A.length) * F.ηe
          + ((j:ℝ) + 1) * (N * Real.exp tau * (F.η + F.ηe))))
        (Bs.flatten.length) (A.length) (Real.exp tau) F.ηe F.η d1 w st.d
        hpu0 (by linarith) hpe0 (by linarith) hAD0 hQ0 hQ1 hη hnAη klo wlo w0 a1 half
        (by linarith [mul_nonneg hη (sub_nonneg.2 hNEt2), a3])
      simp only [List.map_append, List.sum_append, List.length_append, Nat.cast_add,
        Nat.cast_one]
      refine le_trans (le_of_eq ?_) this
      ring
    · have := tail_hi (1 + F.u) (1 + F.ue) ((1 + F.u)^D) (((1 + F.u)^2 * (1 + F.ue))^j)
        (Real.exp (2*F.u*tau)
          * (Bs.flatten.map fun x => Real.exp (-((1-F.u)*(r - x)))).sum)
        (Real.exp (2*F.u*tau) * (A.map fun x => Real.exp (-((1-F.u)*(r - x)))).sum)
        ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u))
        (A.length) F.ηe F.η
        ((16/15 * ((Bs.flatten.length:ℝ) * Real.exp tau)
                + ((Bs.flatten.length:ℝ) * F.ηe + j * (2 * F.u))) * F.ηe)
        F.u d1 w st.d
        (by linarith) (by linarith) hBD1 hR1 hη
        (mul_nonneg (by linarith) (sum_nonneg' _ _ (fun x _ => (Real.exp_pos _).le)))
        hnAη khi whi a2
        (hc_bound _ _ _ _ _ N _ hηe hη hu hu16 hEt hj0 hjn (by linarith) hN)
      simp only [List.map_append, List.sum_append, List.length_append, Nat.cast_add,
        Nat.cast_one]
      refine le_trans this (le_of_eq ?_)
      ring

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 4 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((2 : ℝ) * F.u * tau) + ((X.length : ℝ) * (F.u ^ 2)) + (((9 : ℝ) * ((1 : ℝ) / 8)) * ((D : ℝ) + ((4 : ℝ) * ((Bs.length : ℝ) - 1)) + (3 : ℝ)) * F.u) + (((9 : ℝ) * ((1 : ℝ) / 8)) * (((Bs.length : ℝ) - 1) + (1 : ℝ)) * F.ue)) := by
  intro F D tau Bs X hτ huτ hBs hne hflat hsmall hN hK st hfold
  obtain ⟨hu16, hue16, hul16⟩ := hsmall
  subst hflat
  have hu := F.hu; have hue := F.hue; have hul := F.hul; have hη := F.hη
  have hηe := F.hηe
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hKn : (0:ℝ) ≤ (Bs.length:ℝ) + D := by positivity
  have hK' : ((Bs.length:ℝ) + D) * (F.u + F.ue) ≤ 1/4 := by
    linarith [mul_nonneg hKn hul]
  obtain ⟨j, hj, hmem, hall, hd0, hjn, hlo, hhi⟩ :=
    inv F D tau (Bs.flatten.length) (Bs.length) hτ huτ hu16 hue16 hN hK' Bs st hfold hne
      le_rfl le_rfl
  have hjr : (Bs.length:ℝ) = j + 1 := by rw [hj]; push_cast; ring
  rw [hjr] at hK' ⊢
  have hj0 : (0:ℝ) ≤ j := Nat.cast_nonneg j
  have hX : Bs.flatten ≠ [] := List.ne_nil_of_mem hmem
  have hmM : st.m ≤ lmax Bs.flatten := le_lmax hmem
  generalize Bs.flatten = X at hmem hall hjn hlo hhi hN hX hmM ⊢
  have hn0 : (0:ℝ) ≤ X.length := Nat.cast_nonneg _
  have hEt : 1 ≤ Real.exp tau := Real.one_le_exp hτ
  have hux : 0 ≤ F.u * tau := mul_nonneg hu hτ
  have he0 : 0 < Real.exp (-(2*F.u*tau)) := Real.exp_pos _
  have he'1 : 1 ≤ Real.exp (2*F.u*tau) := Real.one_le_exp (by linarith)
  have hee : Real.exp (-(2*F.u*tau)) * Real.exp (2*F.u*tau) = 1 := by
    rw [← Real.exp_add]; simp
  have he'87 : Real.exp (2*F.u*tau) ≤ 8/7 := by
    have := exp_le_inv (2*F.u*tau)
    linarith [mul_nonneg (show 0 ≤ Real.exp (2*F.u*tau) by linarith)
      (show 0 ≤ 1/8 - 2*F.u*tau by linarith)]
  have he'τ : Real.exp (2*F.u*tau) ≤ Real.exp tau :=
    Real.exp_le_exp.2 (by
      have := mul_nonneg (show 0 ≤ 1/2 - F.u by linarith) hτ
      linarith)
  have hS1 := single_le Real.exp X (fun x _ => (Real.exp_pos x).le) (lmax X) (lmax_mem hX)
  have hSpos : 0 < (X.map Real.exp).sum := by linarith [Real.exp_pos (lmax X)]
  have hmexp : Real.exp st.m ≤ Real.exp (lmax X) := Real.exp_le_exp.2 hmM
  have hmpos := Real.exp_pos st.m
  have hju0 : 0 ≤ (j:ℝ) * F.u := mul_nonneg hj0 hu
  have hjue0 : 0 ≤ (j:ℝ) * F.ue := mul_nonneg hj0 hue
  have hDu0 : 0 ≤ (D:ℝ) * F.u := mul_nonneg hD0 hu
  have hDue0 : 0 ≤ (D:ℝ) * F.ue := mul_nonneg hD0 hue
  have hju : (j:ℝ) * F.u ≤ 1/4 := by linarith
  have hnu2 : 0 ≤ (X.length:ℝ) * F.u^2 := by positivity
  have hnEη : 0 ≤ (X.length:ℝ) * Real.exp tau * F.η :=
    mul_nonneg (mul_nonneg hn0 (by linarith)) hη
  have hnηe : 0 ≤ (X.length:ℝ) * F.ηe := mul_nonneg hn0 hηe
  have hnηu : (X.length:ℝ) * F.ηe * Real.exp tau ≤ F.u := by linarith
  have hnηu' : (X.length:ℝ) * F.ηe ≤ F.u := by
    linarith [mul_nonneg hnηe (sub_nonneg.2 hEt)]
  -- lower bound
  have hLow : Real.exp (-(16/15 * ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        + 2*F.u*tau + 5/3 * (16/15 * (F.u + 8/7 * ((j:ℝ) * F.u))) + F.u * gapG X))
      * (X.map Real.exp).sum ≤ st.d * Real.exp st.m := by
    have hJ := jensen_lo F.u X hX
    have hL := sum_expL F.u st.m X
    have hLmono : (X.map fun x => Real.exp x * Real.exp (-(F.u * (lmax X - x)))).sum
        ≤ (X.map fun x => Real.exp x * Real.exp (-(F.u * (st.m - x)))).sum := by
      apply sum_mono; intro x _
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by
        linarith [mul_le_mul_of_nonneg_left hmM hu])) (Real.exp_pos x).le
    have hMm : Real.exp (lmax X)
        ≤ (X.map fun x => Real.exp x * Real.exp (-(F.u * (lmax X - x)))).sum := by
      have h := single_le (fun x => Real.exp x * Real.exp (-(F.u * (lmax X - x)))) X
        (fun x _ => by positivity) (lmax X) (lmax_mem hX)
      have h' : Real.exp (lmax X) * Real.exp (-(F.u * (lmax X - lmax X))) ≤ _ := h
      rwa [sub_self, mul_zero, neg_zero, Real.exp_zero, mul_one] at h'
    generalize (X.map fun x => Real.exp x * Real.exp (-(F.u * (lmax X - x)))).sum = Sm
      at hJ hLmono hMm
    generalize (X.map fun x => Real.exp x * Real.exp (-(F.u * (st.m - x)))).sum = Sm'
      at hL hLmono
    generalize (X.map fun x => Real.exp (-((1+F.u)*(st.m - x)))).sum = L at hL hlo
    generalize (X.map Real.exp).sum = S at hJ hSpos ⊢
    have hε0 : 0 ≤ 16/15 * (F.u + 8/7 * ((j:ℝ) * F.u)) := by linarith
    have hε1 : 16/15 * (F.u + 8/7 * ((j:ℝ) * F.u)) ≤ 2/5 := by linarith
    have g1 : (X.length:ℝ) * F.ηe * Real.exp (2*F.u*tau) ≤ F.u := by
      have := mul_le_mul_of_nonneg_left he'τ hnηe
      linarith
    have hjh0 : 0 ≤ (j:ℝ) * ((X.length:ℝ) * Real.exp tau * (F.η + F.ηe)) :=
      mul_nonneg hj0 (mul_nonneg (mul_nonneg hn0 (by linarith)) (by linarith))
    have g2 : (j:ℝ) * ((X.length:ℝ) * Real.exp tau * (F.η + F.ηe)) * Real.exp (2*F.u*tau)
        ≤ (j:ℝ) * F.u * (8/7) :=
      mul_le_mul (mul_le_mul_of_nonneg_left hN hj0) he'87 (by linarith) hju0
    have hγ0 : 0 ≤ 16/15 * ((X.length:ℝ) * F.ηe
        + j * ((X.length:ℝ) * Real.exp tau * (F.η + F.ηe))) := by linarith
    have g3 : 16/15 * ((X.length:ℝ) * F.ηe
        + j * ((X.length:ℝ) * Real.exp tau * (F.η + F.ηe))) * Real.exp (2*F.u*tau)
        ≤ 16/15 * (F.u + 8/7 * ((j:ℝ) * F.u)) := by linarith
    generalize 16/15 * ((X.length:ℝ) * F.ηe
        + j * ((X.length:ℝ) * Real.exp tau * (F.η + F.ηe))) = γ at hlo hγ0 g3
    generalize 16/15 * (F.u + 8/7 * ((j:ℝ) * F.u)) = ε at hε0 hε1 g3 ⊢
    have hγ : γ ≤ ε * Real.exp (-(2*F.u*tau)) := by
      have t1 : γ * Real.exp (2*F.u*tau) * Real.exp (-(2*F.u*tau)) = γ := by
        linear_combination γ * hee
      have t2 := mul_le_mul_of_nonneg_right g3 he0.le
      linarith
    have h1eps : Real.exp (-(5/3 * ε)) ≤ 1 - ε :=
      exp_neg_le (5/3) ε hε0 (by norm_num) (by linarith)
    have hAexp := A_ge_exp F.u F.ue D j hu hu16 hue hue16
    have hA0 : 0 ≤ (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j :=
      le_trans (Real.exp_pos _).le hAexp
    have hSm0 : 0 ≤ Sm := le_trans (Real.exp_pos _).le hMm
    have b0 : γ * Real.exp st.m ≤ ε * Real.exp (-(2*F.u*tau)) * Sm :=
      mul_le_mul hγ (le_trans hmexp hMm) hmpos.le (mul_nonneg hε0 he0.le)
    have b1 : Real.exp (-(2*F.u*tau)) * ((1 - ε) * Sm)
        ≤ (Real.exp (-(2*F.u*tau)) * L - γ) * Real.exp st.m := by
      have t1 : (Real.exp (-(2*F.u*tau)) * L - γ) * Real.exp st.m
          = Real.exp (-(2*F.u*tau)) * Sm' - γ * Real.exp st.m := by rw [← hL]; ring
      rw [t1]
      linarith [mul_le_mul_of_nonneg_left hLmono he0.le]
    have stepa : (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j
        * (Real.exp (-(2*F.u*tau)) * ((1 - ε) * Sm)) ≤ st.d * Real.exp st.m := by
      have t1 := mul_le_mul_of_nonneg_left b1 hA0
      have t2 := mul_le_mul_of_nonneg_right hlo hmpos.le
      linarith
    have stepb : Real.exp (-(16/15 * ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))))
        * (Real.exp (-(2*F.u*tau))
          * (Real.exp (-(5/3 * ε)) * (S * Real.exp (-(F.u * gapG X)))))
        ≤ (1 - F.u)^D * (1 - F.ue) * ((1 - F.u)^2 * (1 - F.ue))^j
        * (Real.exp (-(2*F.u*tau)) * ((1 - ε) * Sm)) :=
      mul_le_mul hAexp
        (mul_le_mul_of_nonneg_left
          (mul_le_mul h1eps hJ (mul_nonneg hSpos.le (Real.exp_pos _).le) (by linarith))
          he0.le)
        (mul_nonneg he0.le (mul_nonneg (Real.exp_pos _).le
          (mul_nonneg hSpos.le (Real.exp_pos _).le))) hA0
    have e1 : Real.exp (-(16/15 * ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        + 2*F.u*tau + 5/3 * ε + F.u * gapG X)) * S
        = Real.exp (-(16/15 * ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))))
        * (Real.exp (-(2*F.u*tau))
          * (Real.exp (-(5/3 * ε)) * (S * Real.exp (-(F.u * gapG X))))) := by
      rw [show -(16/15 * ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        + 2*F.u*tau + 5/3 * ε + F.u * gapG X)
        = -(16/15 * ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue)))
          + (-(2*F.u*tau) + (-(5/3 * ε) + -(F.u * gapG X))) by ring,
        Real.exp_add, Real.exp_add, Real.exp_add]
      ring
    rw [e1]
    exact le_trans stepb stepa
  -- upper bound
  have hHigh : st.d * Real.exp st.m
      ≤ Real.exp (((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        + 2*F.u*tau + (F.u + (j:ℝ) * (2 * F.u))
        + (F.u * gapG X + (X.length:ℝ) * F.u^2)) * (X.map Real.exp).sum := by
    have hJ := jensen_hi F.u hu hu16 X hX
    have hH := sum_expH F.u st.m X
    have hHmono : (X.map fun x => Real.exp x * Real.exp (F.u * (st.m - x))).sum
        ≤ (X.map fun x => Real.exp x * Real.exp (F.u * (lmax X - x))).sum := by
      apply sum_mono; intro x _
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by
        linarith [mul_le_mul_of_nonneg_left hmM hu])) (Real.exp_pos x).le
    have hMp : Real.exp (lmax X)
        ≤ (X.map fun x => Real.exp x * Real.exp (F.u * (lmax X - x))).sum := by
      have h := single_le (fun x => Real.exp x * Real.exp (F.u * (lmax X - x))) X
        (fun x _ => by positivity) (lmax X) (lmax_mem hX)
      have h' : Real.exp (lmax X) * Real.exp (F.u * (lmax X - lmax X)) ≤ _ := h
      rwa [sub_self, mul_zero, Real.exp_zero, mul_one] at h'
    generalize (X.map fun x => Real.exp x * Real.exp (F.u * (lmax X - x))).sum = Sp
      at hJ hHmono hMp
    generalize (X.map fun x => Real.exp x * Real.exp (F.u * (st.m - x))).sum = Sp'
      at hH hHmono
    generalize (X.map fun x => Real.exp (-((1-F.u)*(st.m - x)))).sum = H at hH hhi
    generalize (X.map Real.exp).sum = S at hJ hSpos ⊢
    have hBexp := B_le_exp F.u F.ue D j hu hue
    have hB0 : 0 ≤ (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j := by
      have : 0 ≤ (1 + F.u)^D := pow_nonneg (by linarith) D
      have : 0 ≤ ((1 + F.u)^2 * (1 + F.ue))^j :=
        pow_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) j
      exact mul_nonneg (mul_nonneg (by assumption) (by linarith)) this
    have hSp0 : 0 ≤ Sp := le_trans (Real.exp_pos _).le hMp
    have hΓ : (X.length:ℝ) * F.ηe + j * (2 * F.u) ≤ F.u + (j:ℝ) * (2 * F.u) := by linarith
    have hΓ0 : 0 ≤ (X.length:ℝ) * F.ηe + j * (2 * F.u) := by linarith
    generalize (X.length:ℝ) * F.ηe + j * (2 * F.u) = Γ at hhi hΓ hΓ0
    have hΓ00 : 0 ≤ F.u + (j:ℝ) * (2 * F.u) := by linarith
    have c0 : Γ * Real.exp st.m ≤ (F.u + (j:ℝ) * (2 * F.u)) * Sp :=
      mul_le_mul hΓ (le_trans hmexp hMp) hmpos.le hΓ00
    have c1 : (Real.exp (2*F.u*tau) * H + Γ) * Real.exp st.m
        ≤ Real.exp (2*F.u*tau) * (Real.exp (F.u + (j:ℝ) * (2 * F.u)) * Sp) := by
      have t1 : (Real.exp (2*F.u*tau) * H + Γ) * Real.exp st.m
          = Real.exp (2*F.u*tau) * Sp' + Γ * Real.exp st.m := by rw [← hH]; ring
      rw [t1]
      have t2 := mul_le_mul_of_nonneg_left hHmono (show 0 ≤ Real.exp (2*F.u*tau) by linarith)
      have t3 := Real.add_one_le_exp (F.u + (j:ℝ) * (2 * F.u))
      have t4 : (1 + (F.u + (j:ℝ) * (2 * F.u))) * Sp
          ≤ Real.exp (F.u + (j:ℝ) * (2 * F.u)) * Sp :=
        mul_le_mul_of_nonneg_right (by linarith) hSp0
      have t5 : Real.exp (2*F.u*tau) * ((1 + (F.u + (j:ℝ) * (2 * F.u))) * Sp)
          ≤ Real.exp (2*F.u*tau) * (Real.exp (F.u + (j:ℝ) * (2 * F.u)) * Sp) :=
        mul_le_mul_of_nonneg_left t4 (by linarith)
      have t6 := mul_nonneg (mul_nonneg (sub_nonneg.2 he'1) hΓ00) hSp0
      linarith
    have stepa : st.d * Real.exp st.m
        ≤ (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j
        * (Real.exp (2*F.u*tau) * (Real.exp (F.u + (j:ℝ) * (2 * F.u)) * Sp)) := by
      have t1 := mul_le_mul_of_nonneg_left c1 hB0
      have t2 := mul_le_mul_of_nonneg_right hhi hmpos.le
      linarith
    have stepb : (1 + F.u)^D * (1 + F.ue) * ((1 + F.u)^2 * (1 + F.ue))^j
        * (Real.exp (2*F.u*tau) * (Real.exp (F.u + (j:ℝ) * (2 * F.u)) * Sp))
        ≤ Real.exp ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        * (Real.exp (2*F.u*tau) * (Real.exp (F.u + (j:ℝ) * (2 * F.u))
          * (S * Real.exp (F.u * gapG X + (X.length:ℝ) * F.u^2)))) :=
      mul_le_mul hBexp
        (mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left hJ (Real.exp_pos _).le) (Real.exp_pos _).le)
        (mul_nonneg (Real.exp_pos _).le (mul_nonneg (Real.exp_pos _).le hSp0))
        (Real.exp_pos _).le
    have e1 : Real.exp (((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        + 2*F.u*tau + (F.u + (j:ℝ) * (2 * F.u))
        + (F.u * gapG X + (X.length:ℝ) * F.u^2)) * S
        = Real.exp ((D:ℝ) * F.u + F.ue + (j:ℝ) * (2 * F.u + F.ue))
        * (Real.exp (2*F.u*tau) * (Real.exp (F.u + (j:ℝ) * (2 * F.u))
          * (S * Real.exp (F.u * gapG X + (X.length:ℝ) * F.u^2)))) := by
      rw [Real.exp_add, Real.exp_add, Real.exp_add]
      ring
    rw [e1]
    exact le_trans stepa stepb
  have hpos : 0 < st.d * Real.exp st.m :=
    lt_of_lt_of_le (mul_pos (Real.exp_pos _) hSpos) hLow
  have l1 := Real.log_le_log (mul_pos (Real.exp_pos _) hSpos) hLow
  rw [Real.log_mul (Real.exp_pos _).ne' hSpos.ne', Real.log_exp] at l1
  have l2 := Real.log_le_log hpos hHigh
  rw [Real.log_mul (Real.exp_pos _).ne' hSpos.ne', Real.log_exp] at l2
  rw [abs_le]
  constructor
  · linarith
  · linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FoldV5
