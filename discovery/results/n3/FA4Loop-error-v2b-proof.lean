import FPStatements

namespace Discovery.FP.FA4Loop

open Discovery

-- helper lemmas here

lemma sum_affine_sub (A : List ℝ) (f : ℝ → ℝ) (c e : ℝ) :
    (A.map fun x => f x * c - e).sum = c * (A.map f).sum - A.length * e := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

lemma sum_affine_add (A : List ℝ) (f : ℝ → ℝ) (c e : ℝ) :
    (A.map fun x => f x * c + e).sum = c * (A.map f).sum + A.length * e := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

lemma sum_lin3 (A : List ℝ) (f g : ℝ → ℝ) (c a b : ℝ) :
    (A.map fun x => c * (a * f x + b * g x)).sum = c * (a * (A.map f).sum + b * (A.map g).sum) := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, ih]; ring

lemma sum_lin_const (A : List ℝ) (f g : ℝ → ℝ) (b c : ℝ) :
    (A.map fun x => f x + b * g x + c).sum = (A.map f).sum + b * (A.map g).sum + A.length * c := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

lemma sum_le_len (A : List ℝ) (f : ℝ → ℝ) (B : ℝ) (h : ∀ x ∈ A, f x ≤ B) :
    (A.map f).sum ≤ A.length * B := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]; push_cast
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

lemma sum_nonneg_map (A : List ℝ) (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) : 0 ≤ (A.map f).sum := by
  apply List.sum_nonneg
  intro y hy
  obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
  exact hf x

lemma mem_le_sum (A : List ℝ) (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) {a : ℝ} (ha : a ∈ A) :
    f a ≤ (A.map f).sum := by
  induction A with
  | nil => simp at ha
  | cons b A ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp ha with h | h
    · subst h
      have := sum_nonneg_map A f hf
      linarith
    · have := ih h
      have := hf b
      linarith

lemma sum_ge_base (X : List ℝ) (c p m : ℝ) (hm : m ∈ X) :
    Real.exp p ≤ (X.map fun x => Real.exp (c * (x - m) + p)).sum := by
  calc Real.exp p = Real.exp (c * (m - m) + p) := by congr 1; ring
    _ ≤ _ := mem_le_sum X (fun x => Real.exp (c * (x - m) + p)) (fun _ => Real.exp_nonneg _) hm

lemma sum_shift (X : List ℝ) (c p m M : ℝ) :
    (X.map fun x => Real.exp (c * (x - m) + p)).sum * Real.exp (c * (m - M)) =
      (X.map fun x => Real.exp (c * (x - M) + p)).sum := by
  induction X with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ih]
    congr 1
    rw [← Real.exp_add]; congr 1; ring

lemma exp_mul_one_sub (x c : ℝ) (hx : x ≤ c) (hc : c ≤ 1) : Real.exp x * (1 - c) ≤ 1 := by
  have h1 : Real.exp x ≤ Real.exp c := Real.exp_le_exp.mpr hx
  have h2 := Real.add_one_le_exp (-c)
  have h3 : Real.exp c * Real.exp (-c) = 1 := by rw [← Real.exp_add]; simp
  have h4 := Real.exp_pos c
  nlinarith [mul_le_mul_of_nonneg_left h2 h4.le, mul_le_mul_of_nonneg_right h1 (by linarith : (0:ℝ) ≤ 1 - c)]

lemma exp_neg_le_of (x v : ℝ) (hx : 0 ≤ x) (hv : 1 ≤ (1 + x) * v) : Real.exp (-x) ≤ v := by
  have h1 := Real.add_one_le_exp x
  have h3 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  have h4 := Real.exp_pos (-x)
  have hv0 : 0 ≤ v := by
    by_contra h
    push_neg at h
    nlinarith
  nlinarith [mul_le_mul_of_nonneg_right h1 h4.le, mul_le_mul_of_nonneg_right h1 hv0,
    mul_le_mul_of_nonneg_left hv h4.le]

lemma pow_lower (u ue : ℝ) (a b : ℕ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue)
    (hue' : ue ≤ 1 / 64) :
    Real.exp (-((a : ℝ) * (u + 256 / 255 * u ^ 2) + (b : ℝ) * (64 / 63 * ue))) ≤
      (1 - u) ^ a * (1 - ue) ^ b := by
  have h1 : Real.exp (-(u + 256 / 255 * u ^ 2)) ≤ 1 - u :=
    exp_neg_le_of _ _ (by positivity) (by nlinarith [mul_nonneg (sq_nonneg u) (by linarith : (0:ℝ) ≤ 1 / 256 - u)])
  have h2 : Real.exp (-(64 / 63 * ue)) ≤ 1 - ue :=
    exp_neg_le_of _ _ (by positivity) (by nlinarith [mul_nonneg hue (by linarith : (0:ℝ) ≤ 1 / 64 - ue)])
  have e : -((a : ℝ) * (u + 256 / 255 * u ^ 2) + (b : ℝ) * (64 / 63 * ue)) =
      (a : ℝ) * (-(u + 256 / 255 * u ^ 2)) + (b : ℝ) * (-(64 / 63 * ue)) := by ring
  rw [e, Real.exp_add, Real.exp_nat_mul, Real.exp_nat_mul]
  exact mul_le_mul (pow_le_pow_left₀ (Real.exp_nonneg _) h1 _)
    (pow_le_pow_left₀ (Real.exp_nonneg _) h2 _) (pow_nonneg (Real.exp_nonneg _) _)
    (pow_nonneg (by linarith) _)

lemma pow_upper (u ue : ℝ) (a b : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) :
    (1 + u) ^ a * (1 + ue) ^ b ≤ Real.exp ((a : ℝ) * u + (b : ℝ) * ue) := by
  have h1 : 1 + u ≤ Real.exp u := by linarith [Real.add_one_le_exp u]
  have h2 : 1 + ue ≤ Real.exp ue := by linarith [Real.add_one_le_exp ue]
  rw [Real.exp_add, Real.exp_nat_mul, Real.exp_nat_mul]
  exact mul_le_mul (pow_le_pow_left₀ (by linarith) h1 _)
    (pow_le_pow_left₀ (by linarith) h2 _) (pow_nonneg (by linarith) _)
    (pow_nonneg (Real.exp_nonneg _) _)

lemma coef_facts (u ue : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue)
    (hue' : ue ≤ 1 / 64) (hb : ((j : ℝ) + 1 + D) * (u + ue) ≤ 1 / 16) :
    55 / 63 ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) ∧
    (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) ≤ 1 ∧
    1 ≤ (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) ∧
    (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) ≤ 8 / 7 := by
  have hj : (0:ℝ) ≤ j := Nat.cast_nonneg _
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hs : ((D + 2 * j : ℕ) : ℝ) * u + ((j + 1 : ℕ) : ℝ) * ue ≤ 1 / 8 := by
    push_cast
    nlinarith [mul_nonneg hD hu, mul_nonneg hD hue, mul_nonneg hj hue, mul_nonneg hj hu]
  have hau : 0 ≤ ((D + 2 * j : ℕ) : ℝ) * u := mul_nonneg (Nat.cast_nonneg _) hu
  have hbu : 0 ≤ ((j + 1 : ℕ) : ℝ) * ue := mul_nonneg (Nat.cast_nonneg _) hue
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine le_trans ?_ (pow_lower u ue (D + 2 * j) (j + 1) hu hu' hue hue')
    have hE : ((D + 2 * j : ℕ) : ℝ) * (u + 256 / 255 * u ^ 2) + ((j + 1 : ℕ) : ℝ) * (64 / 63 * ue)
        ≤ 8 / 63 := by
      have : ((D + 2 * j : ℕ) : ℝ) * (u + 256 / 255 * u ^ 2) ≤ ((D + 2 * j : ℕ) : ℝ) * (64 / 63 * u) := by
        apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
        nlinarith
      nlinarith
    have := Real.add_one_le_exp (-(((D + 2 * j : ℕ) : ℝ) * (u + 256 / 255 * u ^ 2) + ((j + 1 : ℕ) : ℝ) * (64 / 63 * ue)))
    linarith
  · exact mul_le_one₀ (pow_le_one₀ (by linarith) (by linarith)) (pow_nonneg (by linarith) _)
      (pow_le_one₀ (by linarith) (by linarith))
  · exact one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  · refine le_trans (pow_upper u ue (D + 2 * j) (j + 1) hu hue) ?_
    have := exp_mul_one_sub _ (1 / 8) hs (by norm_num)
    linarith

lemma low_combine {u c1 c2 SX SA z d' L' : ℝ} (hz : c1 * SX + c2 * SA ≤ z)
    (hd' : (1 - u) * z ≤ d') (hu1 : u ≤ 1) (hSX : 0 ≤ SX) (hSA : 0 ≤ SA)
    (h1 : L' ≤ (1 - u) * c1) (h2 : L' ≤ (1 - u) * c2) : L' * (SX + SA) ≤ d' := by
  have := mul_le_mul_of_nonneg_left hz (by linarith : (0:ℝ) ≤ 1 - u)
  nlinarith [mul_le_mul_of_nonneg_right h1 hSX, mul_le_mul_of_nonneg_right h2 hSA]

lemma up_combine {u c1 c2 SX SA z d' U' : ℝ} (hz : z ≤ c1 * SX + c2 * SA)
    (hd' : d' ≤ (1 + u) * z) (hu : 0 ≤ u) (hSX : 0 ≤ SX) (hSA : 0 ≤ SA)
    (h1 : (1 + u) * c1 ≤ U') (h2 : (1 + u) * c2 ≤ U') : d' ≤ U' * (SX + SA) := by
  have := mul_le_mul_of_nonneg_left hz (by linarith : (0:ℝ) ≤ 1 + u)
  nlinarith [mul_le_mul_of_nonneg_right h1 hSX, mul_le_mul_of_nonneg_right h2 hSA]

lemma term_bounds (F : Rounding) {x r q1 q2 : ℝ} (h1 : F.add (x - r) q1) (h2 : F.exp q1 q2) :
    max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe) ≤ q2 ∧
    q2 ≤ Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe := by
  obtain ⟨hlo, hhi, h0⟩ := F.exp_bounds h2
  obtain ⟨ha, hb⟩ := abs_le.mp (F.add_err h1)
  have hue : 0 ≤ 1 - F.ue := by linarith [F.hue1]
  have hue' : 0 ≤ 1 + F.ue := by linarith [F.hue]
  constructor
  · apply max_le h0
    have : Real.exp ((x - r) - F.u * |x - r|) ≤ Real.exp q1 := Real.exp_le_exp.mpr (by linarith)
    nlinarith [mul_le_mul_of_nonneg_right this hue]
  · have : Real.exp q1 ≤ Real.exp ((x - r) + F.u * |x - r|) := Real.exp_le_exp.mpr (by linarith)
    nlinarith [mul_le_mul_of_nonneg_right this hue']

lemma block_bounds (F : Rounding) (D : ℕ) (r σ : ℝ) (A : List ℝ) (w : ℝ) (hσ : 0 ≤ σ)
    (hA : ∀ x ∈ A, x ≤ r + σ)
    (h : fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    (1 - F.u) ^ D * ((1 - F.ue) *
        (A.map fun x => Real.exp ((1 + F.u) * (x - r) + -(2 * F.u * σ))).sum - A.length * F.ηe) ≤ w ∧
    w ≤ (1 + F.u) ^ D * ((1 + F.ue) *
        (A.map fun x => Real.exp ((1 - F.u) * (x - r) + 2 * F.u * σ)).sum + A.length * F.ηe) ∧
    0 ≤ w := by
  have hb := fsum_bounds F D _
    (fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe))
    (fun x => Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe) (fun x => le_max_left _ _)
    (by rintro x y ⟨q1, q2, h1, h2, rfl⟩; exact term_bounds F h1 h2) A w h
  have hu := F.hu
  have hu1 := F.hu1
  have hue : 0 ≤ 1 - F.ue := by linarith [F.hue1]
  have hue' : 0 ≤ 1 + F.ue := by linarith [F.hue]
  have hp : (0:ℝ) ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
  refine ⟨?_, ?_, ?_⟩
  · refine le_trans ?_ hb.1
    apply mul_le_mul_of_nonneg_left _ hp
    rw [← sum_affine_sub]
    apply List.sum_le_sum
    intro x hx
    refine le_trans ?_ (le_max_right _ _)
    have hx' := hA x hx
    have : Real.exp ((1 + F.u) * (x - r) + -(2 * F.u * σ)) ≤ Real.exp ((x - r) - F.u * |x - r|) := by
      apply Real.exp_le_exp.mpr
      rcases abs_cases (x - r) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;>
        nlinarith [mul_le_mul_of_nonneg_left hx' hu, mul_nonneg hu hσ]
    nlinarith [mul_le_mul_of_nonneg_right this hue]
  · refine le_trans hb.2 ?_
    apply mul_le_mul_of_nonneg_left _ (pow_nonneg (by linarith) _)
    rw [← sum_affine_add]
    apply List.sum_le_sum
    intro x hx
    have hx' := hA x hx
    have : Real.exp ((x - r) + F.u * |x - r|) ≤ Real.exp ((1 - F.u) * (x - r) + 2 * F.u * σ) := by
      apply Real.exp_le_exp.mpr
      rcases abs_cases (x - r) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;>
        nlinarith [mul_le_mul_of_nonneg_left hx' hu, mul_nonneg hu hσ]
    nlinarith [mul_le_mul_of_nonneg_right this hue']
  · refine le_trans ?_ hb.1
    apply mul_nonneg hp
    exact sum_nonneg_map A _ (fun x => le_max_left _ _)

lemma ffold_len (F : Rounding) (D : ℕ) (tau : ℝ) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st → 1 ≤ Bs.length := by
  intro Bs st h
  induction h with
  | first _ => simp
  | step _ _ _ => simp

lemma expfac (u tau S : ℝ) (h0 : 0 ≤ tau) (hu : 0 ≤ u) (hu' : u ≤ 1 / 2)
    (hS : Real.exp (-(2 * u * tau)) ≤ S) : 1 ≤ Real.exp tau * S := by
  have h1 : Real.exp tau * Real.exp (-(2 * u * tau)) = Real.exp (tau - 2 * u * tau) := by
    rw [← Real.exp_add]; congr 1
  have h2 : 1 ≤ Real.exp (tau - 2 * u * tau) := Real.one_le_exp (by nlinarith)
  have := mul_le_mul_of_nonneg_left hS (Real.exp_nonneg tau)
  linarith

lemma resc_low {u ue η ηe d q2 d1 ρ E Lc SXm SXM w Q T SAM nAη nAK errB : ℝ}
    (hu : 0 ≤ u) (hu1 : u ≤ 1) (hue1 : ue ≤ 1) (hηe : 0 ≤ ηe)
    (hd0 : 0 ≤ d) (hL : Lc * SXm ≤ d) (hsh : SXm * ρ = SXM) (hρ : 0 ≤ ρ) (hρE : ρ ≤ E)
    (hq2 : E * (1 - ue) - ηe ≤ q2) (hd1 : (1 - u) * (d * q2) - η ≤ d1)
    (herr : d * ηe + η ≤ errB) (hw : Q * T - nAη ≤ w) (hnA : nAη ≤ nAK) (hnAK : 0 ≤ nAK)
    (herrB : 0 ≤ errB)
    (hT1 : 1 ≤ T) (hTS : SAM ≤ T) (hc2 : 0 ≤ Q - nAK - errB) :
    (1 - u) * (1 - ue) * Lc * SXM + (Q - nAK - errB) * SAM ≤ d1 + w := by
  have e0 : ρ * (1 - ue) - ηe ≤ q2 := by
    have := mul_le_mul_of_nonneg_right hρE (by linarith : (0:ℝ) ≤ 1 - ue)
    linarith
  have e1 : (1 - u) * (d * (ρ * (1 - ue) - ηe)) ≤ (1 - u) * (d * q2) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left e0 hd0) (by linarith)
  have e2 : Lc * SXm * ρ ≤ d * ρ := mul_le_mul_of_nonneg_right hL hρ
  have e3 : (1 - u) * (1 - ue) * (Lc * SXm * ρ) ≤ (1 - u) * (1 - ue) * (d * ρ) :=
    mul_le_mul_of_nonneg_left e2 (mul_nonneg (by linarith) (by linarith))
  have e4 : (Q - nAK - errB) * SAM ≤ (Q - nAK - errB) * T := mul_le_mul_of_nonneg_left hTS hc2
  have e5 : (nAK + errB) * 1 ≤ (nAK + errB) * T := mul_le_mul_of_nonneg_left hT1 (by linarith)
  have e6 : 0 ≤ u * (d * ηe) := mul_nonneg hu (mul_nonneg hd0 hηe)
  subst hsh
  linarith

lemma resc_up {u ue η ηe d q2 d1 ρ E Uc SXm SXM w Q SAM QnA nAK errB : ℝ}
    (hu : 0 ≤ u) (hue : 0 ≤ ue)
    (hd0 : 0 ≤ d) (hU : d ≤ Uc * SXm) (hsh : SXm * ρ = SXM) (hρ : 0 ≤ ρ) (hEρ : E ≤ ρ)
    (hq2 : q2 ≤ E * (1 + ue) + ηe) (hd1 : d1 ≤ (1 + u) * (d * q2) + η)
    (herr : (1 + u) * (d * ηe) + η ≤ errB) (hw : w ≤ Q * SAM + QnA) (hnA : QnA ≤ Q * nAK)
    (hQ : 0 ≤ Q) (hnAK : 0 ≤ nAK) (herrB : 0 ≤ errB) (hS1 : 1 ≤ SAM) :
    d1 + w ≤ (1 + u) * (1 + ue) * Uc * SXM + (Q + Q * nAK + errB) * SAM := by
  have e0 : q2 ≤ ρ * (1 + ue) + ηe := by
    have := mul_le_mul_of_nonneg_right hEρ (by linarith : (0:ℝ) ≤ 1 + ue)
    linarith
  have e1 : (1 + u) * (d * q2) ≤ (1 + u) * (d * (ρ * (1 + ue) + ηe)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left e0 hd0) (by linarith)
  have e2 : d * ρ ≤ Uc * SXm * ρ := mul_le_mul_of_nonneg_right hU hρ
  have e3 : (1 + u) * (1 + ue) * (d * ρ) ≤ (1 + u) * (1 + ue) * (Uc * SXm * ρ) :=
    mul_le_mul_of_nonneg_left e2 (mul_nonneg (by linarith) (by linarith))
  have e5 : (Q * nAK + errB) * 1 ≤ (Q * nAK + errB) * SAM :=
    mul_le_mul_of_nonneg_left hS1 (by nlinarith [mul_nonneg hQ hnAK])
  subst hsh
  linarith

lemma coef_low {u ue P P' Q nK nAK J : ℝ} (hu : 0 ≤ u) (hu1 : u ≤ 1) (hue : 0 ≤ ue)
    (hue1 : ue ≤ 1) (hP : 0 ≤ P)
    (hP' : P' = (1 - u) ^ 2 * (1 - ue) * P) (hP'Q : P' ≤ (1 - u) * Q) (hnK : 0 ≤ nK)
    (hnAK : 0 ≤ nAK) (hJ : 0 ≤ J) :
    P' - (nK + nAK) - (J + 11 / 8 * u) ≤ (1 - u) * ((1 - u) * (1 - ue) * (P - nK - J)) ∧
    P' - (nK + nAK) - (J + 11 / 8 * u) ≤ (1 - u) * (Q - nAK - 11 / 8 * u) ∧
    P' - (nK + nAK) - (J + 11 / 8 * u) ≤ (1 - u) * ((P - nK - J) - nAK) ∧
    P' - (nK + nAK) - (J + 11 / 8 * u) ≤ (1 - u) * Q := by
  have hf0 : 0 ≤ (1 - u) * (1 - ue) := mul_nonneg (by linarith) (by linarith)
  have hf1 : (1 - u) * (1 - ue) ≤ 1 := by nlinarith
  have hg1 : (1 - u) ^ 2 * (1 - ue) ≤ 1 := by nlinarith
  have hg0 : 0 ≤ (1 - u) ^ 2 * (1 - ue) := by nlinarith
  have hPP : P' ≤ (1 - u) * P := by
    rw [hP']
    have := mul_le_mul_of_nonneg_right hf1 (mul_nonneg (by linarith : (0:ℝ) ≤ 1 - u) hP)
    nlinarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · have := mul_le_mul_of_nonneg_right hg1 (by linarith : (0:ℝ) ≤ nK + J)
    have e : (1 - u) * ((1 - u) * (1 - ue) * (P - nK - J)) =
        (1 - u) ^ 2 * (1 - ue) * P - (1 - u) ^ 2 * (1 - ue) * (nK + J) := by ring
    rw [e, ← hP']
    nlinarith
  · nlinarith [mul_nonneg hu (by nlinarith : (0:ℝ) ≤ nAK + 11 / 8 * u)]
  · nlinarith [mul_nonneg hu (by linarith : (0:ℝ) ≤ nK + J + nAK)]
  · nlinarith

lemma coef_up {u ue M M' Q nK nAK J : ℝ} (hu : 0 ≤ u) (hue : 0 ≤ ue) (hM : 1 ≤ M)
    (hQ : 1 ≤ Q)
    (hM' : M' = (1 + u) ^ 2 * (1 + ue) * M) (hQM : (1 + u) * Q ≤ M') (hnK : 0 ≤ nK)
    (hnAK : 0 ≤ nAK) (hJ : 0 ≤ J) :
    (1 + u) * ((1 + u) * (1 + ue) * (M * (1 + nK + J))) ≤ M' * (1 + (nK + nAK) + (J + 11 / 8 * u)) ∧
    (1 + u) * (Q + Q * nAK + 11 / 8 * u) ≤ M' * (1 + (nK + nAK) + (J + 11 / 8 * u)) ∧
    (1 + u) * (M * (1 + nK + J) + Q * nAK) ≤ M' * (1 + (nK + nAK) + (J + 11 / 8 * u)) ∧
    (1 + u) * Q ≤ M' * (1 + (nK + nAK) + (J + 11 / 8 * u)) := by
  have hM0 : 0 ≤ M' := by nlinarith
  have hMM : (1 + u) * M ≤ M' := by
    rw [hM']
    have h1 : 1 ≤ (1 + u) * (1 + ue) := by nlinarith [mul_nonneg hu hue]
    have := mul_le_mul_of_nonneg_right h1 (by nlinarith : (0:ℝ) ≤ (1 + u) * M)
    nlinarith
  have h1u : (1 + u) ≤ M' := by nlinarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · have e : (1 + u) * ((1 + u) * (1 + ue) * (M * (1 + nK + J))) = M' * (1 + nK + J) := by
      rw [hM']; ring
    rw [e]
    apply mul_le_mul_of_nonneg_left _ hM0
    nlinarith
  · have e1 := mul_le_mul_of_nonneg_right hQM (by linarith : (0:ℝ) ≤ 1 + nAK)
    have e2 := mul_le_mul_of_nonneg_right h1u (by nlinarith : (0:ℝ) ≤ 11 / 8 * u)
    have e3 : 0 ≤ M' * (nK + J) := mul_nonneg hM0 (by linarith)
    nlinarith
  · have e1 := mul_le_mul_of_nonneg_right hMM (by linarith : (0:ℝ) ≤ 1 + nK + J)
    have e2 := mul_le_mul_of_nonneg_right hQM hnAK
    have e3 : 0 ≤ M' * (11 / 8 * u) := mul_nonneg hM0 (by nlinarith)
    nlinarith
  · have e3 : 0 ≤ M' * ((nK + nAK) + (J + 11 / 8 * u)) := mul_nonneg hM0 (by nlinarith)
    nlinarith

lemma pow_step_low (u ue : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hue : 0 ≤ ue)
    (hue1 : ue ≤ 1) :
    (1 - u) ^ (D + 2 * (j + 1)) * (1 - ue) ^ (j + 1 + 1) =
      (1 - u) ^ 2 * (1 - ue) * ((1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1)) ∧
    (1 - u) ^ (D + 2 * (j + 1)) * (1 - ue) ^ (j + 1 + 1) ≤ (1 - u) * ((1 - u) ^ D * (1 - ue)) := by
  refine ⟨by ring, ?_⟩
  have e : (1 - u) ^ (D + 2 * (j + 1)) * (1 - ue) ^ (j + 1 + 1) =
      (1 - u) * ((1 - u) ^ D * (1 - ue)) * ((1 - u) ^ (2 * j + 1) * (1 - ue) ^ (j + 1)) := by ring
  rw [e]
  have hg : (1 - u) ^ (2 * j + 1) * (1 - ue) ^ (j + 1) ≤ 1 :=
    mul_le_one₀ (pow_le_one₀ (by linarith) (by linarith)) (pow_nonneg (by linarith) _)
      (pow_le_one₀ (by linarith) (by linarith))
  have h0 : 0 ≤ (1 - u) * ((1 - u) ^ D * (1 - ue)) :=
    mul_nonneg (by linarith) (mul_nonneg (pow_nonneg (by linarith) _) (by linarith))
  nlinarith [mul_le_mul_of_nonneg_left hg h0]

lemma pow_step_up (u ue : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) :
    (1 + u) ^ (D + 2 * (j + 1)) * (1 + ue) ^ (j + 1 + 1) =
      (1 + u) ^ 2 * (1 + ue) * ((1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1)) ∧
    (1 + u) * ((1 + u) ^ D * (1 + ue)) ≤ (1 + u) ^ (D + 2 * (j + 1)) * (1 + ue) ^ (j + 1 + 1) := by
  refine ⟨by ring, ?_⟩
  have e : (1 + u) ^ (D + 2 * (j + 1)) * (1 + ue) ^ (j + 1 + 1) =
      (1 + u) * ((1 + u) ^ D * (1 + ue)) * ((1 + u) ^ (2 * j + 1) * (1 + ue) ^ (j + 1)) := by ring
  rw [e]
  have hg : 1 ≤ (1 + u) ^ (2 * j + 1) * (1 + ue) ^ (j + 1) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  have h0 : 0 ≤ (1 + u) * ((1 + u) ^ D * (1 + ue)) :=
    mul_nonneg (by linarith) (mul_nonneg (pow_nonneg (by linarith) _) (by linarith))
  nlinarith [mul_le_mul_of_nonneg_left hg h0]

lemma coef_lower_final (u ue κ : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue)
    (hue' : ue ≤ 1 / 64) (hb : ((j : ℝ) + 1 + D) * (u + ue) ≤ 1 / 16) (hκ : κ ≤ u) :
    Real.exp (-(((D : ℝ) + 4 * j + 3) * u + 17 / 16 * ((j : ℝ) + 1) * ue)) ≤
      (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) - κ - (j : ℝ) * (11 / 8) * u := by
  have hj : (0:ℝ) ≤ j := Nat.cast_nonneg _
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hju := mul_nonneg hj hu
  have hDu := mul_nonneg hD hu
  have hjue := mul_nonneg hj hue
  have hDue := mul_nonneg hD hue
  have hP := pow_lower u ue (D + 2 * j) (j + 1) hu hu' hue hue'
  push_cast at hP
  have hs : ((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue ≤ 1 / 8 := by nlinarith
  have hE : ((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) + ((j : ℝ) + 1) * (64 / 63 * ue) ≤ 8 / 63 := by
    have : ((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) ≤ ((D : ℝ) + 2 * j) * (64 / 63 * u) := by
      apply mul_le_mul_of_nonneg_left _ (by linarith)
      nlinarith
    nlinarith
  have hE1 := Real.add_one_le_exp (-(((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) + ((j : ℝ) + 1) * (64 / 63 * ue)))
  have ht0 : 0 ≤ (2 * (j : ℝ) + 11 / 4) * u := by nlinarith
  have ht1 : (2 * (j : ℝ) + 11 / 4) * u ≤ 1 / 7 := by nlinarith
  have ht : Real.exp (-((2 * (j : ℝ) + 11 / 4) * u)) ≤ 1 - 7 / 8 * ((2 * (j : ℝ) + 11 / 4) * u) :=
    exp_neg_le_of _ _ ht0 (by nlinarith)
  have hbud : ((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) + ((j : ℝ) + 1) * (64 / 63 * ue) +
      (2 * (j : ℝ) + 11 / 4) * u ≤ ((D : ℝ) + 4 * j + 3) * u + 17 / 16 * ((j : ℝ) + 1) * ue := by
    have h1 : ((D : ℝ) + 2 * j) * u * u ≤ 1 / 8 * u := by
      apply mul_le_mul_of_nonneg_right _ hu
      nlinarith
    nlinarith
  have hexp : Real.exp (-(((D : ℝ) + 4 * j + 3) * u + 17 / 16 * ((j : ℝ) + 1) * ue)) ≤
      Real.exp (-(((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) + ((j : ℝ) + 1) * (64 / 63 * ue))) *
        Real.exp (-((2 * (j : ℝ) + 11 / 4) * u)) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    linarith
  have hpos := Real.exp_pos (-(((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) + ((j : ℝ) + 1) * (64 / 63 * ue)))
  have h2 := mul_le_mul_of_nonneg_left ht hpos.le
  have h3 : (55 / 63 : ℝ) * (7 / 8 * ((2 * (j : ℝ) + 11 / 4) * u)) ≤
      Real.exp (-(((D : ℝ) + 2 * j) * (u + 256 / 255 * u ^ 2) + ((j : ℝ) + 1) * (64 / 63 * ue))) *
        (7 / 8 * ((2 * (j : ℝ) + 11 / 4) * u)) :=
    mul_le_mul_of_nonneg_right (by linarith) (by linarith)
  nlinarith

lemma coef_upper_final (u ue κ : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue)
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ u) :
    (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) * (1 + κ + (j : ℝ) * (11 / 8) * u) ≤
      Real.exp (((D : ℝ) + 4 * j + 3) * u + 17 / 16 * ((j : ℝ) + 1) * ue) := by
  have hj : (0:ℝ) ≤ j := Nat.cast_nonneg _
  have hju := mul_nonneg hj hu
  have hjue := mul_nonneg hj hue
  have hP := pow_upper u ue (D + 2 * j) (j + 1) hu hue
  push_cast at hP
  have h1 : 1 + κ + (j : ℝ) * (11 / 8) * u ≤ Real.exp (κ + (j : ℝ) * (11 / 8) * u) := by
    linarith [Real.add_one_le_exp (κ + (j : ℝ) * (11 / 8) * u)]
  calc _ ≤ Real.exp (((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue) *
        Real.exp (κ + (j : ℝ) * (11 / 8) * u) :=
        mul_le_mul hP h1 (by nlinarith) (Real.exp_nonneg _)
    _ ≤ _ := by
        rw [← Real.exp_add]
        apply Real.exp_le_exp.mpr
        nlinarith

lemma exp_second_order (u g : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hg : 0 ≤ g) :
    Real.exp (u * g) - 1 - u * g ≤ u ^ 2 * Real.exp g := by
  have ht : 0 ≤ u * g := mul_nonneg hu hg
  have hpos := Real.exp_pos (u * g)
  have h1 : Real.exp (u * g) - 1 ≤ u * g * Real.exp (u * g) := by
    have h := Real.add_one_le_exp (-(u * g))
    have h2 : Real.exp (-(u * g)) * Real.exp (u * g) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [mul_le_mul_of_nonneg_right h hpos.le]
  have h3 : Real.exp (u * g) - 1 - u * g ≤ (u * g) * (u * g) * Real.exp (u * g) := by
    nlinarith [mul_le_mul_of_nonneg_left h1 ht]
  have h4 : g ^ 2 * Real.exp (u * g) ≤ Real.exp g := by
    have hv : 0 ≤ (1 - u) * g := mul_nonneg (by linarith) hg
    have ha := Real.add_one_le_exp ((1 - u) * g / 2 - 1)
    have hb : Real.exp ((1 - u) * g / 2) = Real.exp ((1 - u) * g / 2 - 1) * Real.exp 1 := by
      rw [← Real.exp_add]; congr 1; ring
    have he : (2.25 : ℝ) ≤ Real.exp 1 := by
      have h5 := Real.add_one_le_exp (1 / 2 : ℝ)
      have h6 : Real.exp 1 = Real.exp (1 / 2) * Real.exp (1 / 2) := by
        rw [← Real.exp_add]; congr 1; norm_num
      rw [h6]
      nlinarith
    have hc : 1.125 * ((1 - u) * g) ≤ Real.exp ((1 - u) * g / 2) := by
      rw [hb]
      nlinarith [Real.exp_pos ((1 - u) * g / 2 - 1)]
    have hd : Real.exp ((1 - u) * g) = Real.exp ((1 - u) * g / 2) * Real.exp ((1 - u) * g / 2) := by
      rw [← Real.exp_add]; congr 1; ring
    have hsq : (1.125 * ((1 - u) * g)) * (1.125 * ((1 - u) * g)) ≤ Real.exp ((1 - u) * g) := by
      rw [hd]
      exact mul_le_mul hc hc (by positivity) (Real.exp_nonneg _)
    have hg2 : g ^ 2 ≤ Real.exp ((1 - u) * g) := by
      have h255 : (255 / 256 : ℝ) * g ≤ (1 - u) * g := mul_le_mul_of_nonneg_right (by linarith) hg
      nlinarith [mul_le_mul h255 h255 (by positivity) hv, sq_nonneg g]
    have hf : Real.exp g = Real.exp ((1 - u) * g) * Real.exp (u * g) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [hf]
    exact mul_le_mul_of_nonneg_right hg2 hpos.le
  nlinarith [mul_le_mul_of_nonneg_left h4 (sq_nonneg u)]

lemma sum_exp_pos (X : List ℝ) (hX : X ≠ []) : 0 < (X.map Real.exp).sum := by
  obtain ⟨a, l, rfl⟩ := List.exists_cons_of_ne_nil hX
  have := mem_le_sum (a :: l) Real.exp (fun _ => Real.exp_nonneg _) (List.mem_cons_self)
  linarith [Real.exp_pos a]

lemma jensen_lower (X : List ℝ) (hX : X ≠ []) (u M : ℝ) :
    Real.exp (-(u * ((X.map fun x => Real.exp x * (M - x)).sum / (X.map Real.exp).sum))) *
      (X.map Real.exp).sum ≤ (X.map fun x => Real.exp (x - u * (M - x))).sum := by
  have hZ := sum_exp_pos X hX
  generalize hG : (X.map fun x => Real.exp x * (M - x)).sum / (X.map Real.exp).sum = G
  have hGZ : G * (X.map Real.exp).sum = (X.map fun x => Real.exp x * (M - x)).sum := by
    rw [← hG]; exact div_mul_cancel₀ _ hZ.ne'
  have key : ∀ x, Real.exp (-(u * G)) * ((1 + u * G) * Real.exp x + (-u) * (Real.exp x * (M - x))) ≤
      Real.exp (x - u * (M - x)) := by
    intro x
    have h1 := Real.add_one_le_exp (u * G - u * (M - x))
    have e : Real.exp (x - u * (M - x)) =
        Real.exp (-(u * G)) * (Real.exp x * Real.exp (u * G - u * (M - x))) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [e]
    apply mul_le_mul_of_nonneg_left _ (Real.exp_nonneg _)
    nlinarith [Real.exp_pos x]
  calc Real.exp (-(u * G)) * (X.map Real.exp).sum
      = Real.exp (-(u * G)) * ((1 + u * G) * (X.map Real.exp).sum +
          (-u) * (X.map fun x => Real.exp x * (M - x)).sum) := by rw [← hGZ]; ring
    _ = (X.map fun x => Real.exp (-(u * G)) * ((1 + u * G) * Real.exp x +
          (-u) * (Real.exp x * (M - x)))).sum :=
        (sum_lin3 X Real.exp (fun x => Real.exp x * (M - x)) _ _ _).symm
    _ ≤ _ := List.sum_le_sum (fun x _ => key x)

lemma jensen_upper (X : List ℝ) (hX : X ≠ []) (u : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) :
    (X.map fun x => Real.exp (x + u * (lmax X - x))).sum ≤
      Real.exp (u * ((X.map fun x => Real.exp x * (lmax X - x)).sum / (X.map Real.exp).sum) +
        X.length * u ^ 2) * (X.map Real.exp).sum := by
  have hZ := sum_exp_pos X hX
  have hMZ : Real.exp (lmax X) ≤ (X.map Real.exp).sum :=
    mem_le_sum X Real.exp (fun _ => Real.exp_nonneg _) (lmax_mem hX)
  generalize hG : (X.map fun x => Real.exp x * (lmax X - x)).sum / (X.map Real.exp).sum = G
  have hGZ : G * (X.map Real.exp).sum = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    rw [← hG]; exact div_mul_cancel₀ _ hZ.ne'
  have key : ∀ x ∈ X, Real.exp (x + u * (lmax X - x)) ≤
      Real.exp x + u * (Real.exp x * (lmax X - x)) + Real.exp (lmax X) * u ^ 2 := by
    intro x hx
    have hg : 0 ≤ lmax X - x := by linarith [le_lmax hx]
    have h := exp_second_order u (lmax X - x) hu hu' hg
    have e1 : Real.exp (x + u * (lmax X - x)) = Real.exp x * Real.exp (u * (lmax X - x)) := by
      rw [← Real.exp_add]
    have e2 : Real.exp (lmax X) = Real.exp x * Real.exp (lmax X - x) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [e1, e2]
    nlinarith [mul_le_mul_of_nonneg_left h (Real.exp_pos x).le]
  have hn : (0:ℝ) ≤ (X.length : ℝ) * u ^ 2 := by positivity
  calc (X.map fun x => Real.exp (x + u * (lmax X - x))).sum
      ≤ (X.map fun x => Real.exp x + u * (Real.exp x * (lmax X - x)) + Real.exp (lmax X) * u ^ 2).sum :=
        List.sum_le_sum key
    _ = (X.map Real.exp).sum + u * (X.map fun x => Real.exp x * (lmax X - x)).sum +
          X.length * (Real.exp (lmax X) * u ^ 2) :=
        sum_lin_const X Real.exp (fun x => Real.exp x * (lmax X - x)) _ _
    _ ≤ (1 + (u * G + X.length * u ^ 2)) * (X.map Real.exp).sum := by
        rw [← hGZ]
        have := mul_le_mul_of_nonneg_left hMZ hn
        nlinarith
    _ ≤ _ := by
        apply mul_le_mul_of_nonneg_right _ hZ.le
        linarith [Real.add_one_le_exp (u * G + X.length * u ^ 2)]

lemma data_lower (X : List ℝ) (hX : X ≠ []) (u tau m : ℝ) (hu : 0 ≤ u) (hm : m ≤ lmax X) :
    Real.exp (-(u * gapG X + 2 * u * tau)) * (X.map Real.exp).sum ≤
      (X.map fun x => Real.exp ((1 + u) * (x - m) + -(2 * u * tau))).sum * Real.exp m := by
  have h := jensen_lower X hX u (lmax X)
  have key : ∀ x ∈ X, Real.exp (-(2 * u * tau)) * Real.exp (x - u * (lmax X - x)) ≤
      Real.exp ((1 + u) * (x - m) + -(2 * u * tau)) * Real.exp m := by
    intro x _
    rw [← Real.exp_add, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    nlinarith [mul_le_mul_of_nonneg_left hm hu]
  have h2 := List.sum_le_sum key
  rw [List.sum_map_mul_left, List.sum_map_mul_right] at h2
  have e : Real.exp (-(u * gapG X + 2 * u * tau)) =
      Real.exp (-(2 * u * tau)) * Real.exp (-(u * gapG X)) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [e]
  have := mul_le_mul_of_nonneg_left h (Real.exp_nonneg (-(2 * u * tau)))
  unfold gapG
  linarith

lemma data_upper (X : List ℝ) (hX : X ≠ []) (u tau m : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256)
    (hm : m ≤ lmax X) :
    (X.map fun x => Real.exp ((1 - u) * (x - m) + 2 * u * tau)).sum * Real.exp m ≤
      Real.exp (u * gapG X + 2 * u * tau + X.length * u ^ 2) * (X.map Real.exp).sum := by
  have h := jensen_upper X hX u hu hu'
  have key : ∀ x ∈ X, Real.exp ((1 - u) * (x - m) + 2 * u * tau) * Real.exp m ≤
      Real.exp (2 * u * tau) * Real.exp (x + u * (lmax X - x)) := by
    intro x _
    rw [← Real.exp_add, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    nlinarith [mul_le_mul_of_nonneg_left hm hu]
  have h2 := List.sum_le_sum key
  rw [List.sum_map_mul_left, List.sum_map_mul_right] at h2
  have e : Real.exp (u * gapG X + 2 * u * tau + X.length * u ^ 2) =
      Real.exp (2 * u * tau) * Real.exp (u * gapG X + X.length * u ^ 2) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [e]
  have := mul_le_mul_of_nonneg_left h (Real.exp_nonneg (2 * u * tau))
  unfold gapG
  linarith

lemma ju_le (j D u ue : ℝ) (hj : 0 ≤ j) (hD : 0 ≤ D) (hu : 0 ≤ u) (hue : 0 ≤ ue)
    (hb : (j + 1 + D) * (u + ue) ≤ 1 / 16) : j * u ≤ 1 / 16 := by
  nlinarith [mul_nonneg hj hue, mul_nonneg hD hu, mul_nonneg hD hue]

set_option maxHeartbeats 4000000 in
lemma ffold_inv (F : Rounding) (D : ℕ) (tau : ℝ) (h0 : 0 ≤ tau) (hθ : F.u * tau ≤ 1 / 16)
    (hs : small F) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st → ∀ j : ℕ, Bs.length = j + 1 →
    (∀ b ∈ Bs, b ≠ []) →
    (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((j : ℝ) + 1 + D) * (F.u + F.ue) ≤ 1 / 16 →
    st.m ∈ Bs.flatten ∧ (∀ x ∈ Bs.flatten, x ≤ st.m + tau) ∧
    ((1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1)
        - (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) - (j : ℝ) * (11 / 8) * F.u) *
      (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - st.m) + -(2 * F.u * tau))).sum ≤ st.d ∧
    st.d ≤ (1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
        (1 + (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) + (j : ℝ) * (11 / 8) * F.u) *
      (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - st.m) + 2 * F.u * tau)).sum := by
  intro Bs st hf
  have hu := F.hu
  have hue := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨hu256, hue64, -, -, -⟩ := hs
  have hτ1 : 1 ≤ Real.exp tau := Real.one_le_exp h0
  have hε : 0 ≤ F.η + F.ηe := by linarith
  have hθ0 : 0 ≤ F.u * tau := mul_nonneg hu h0
  induction hf with
  | @first A st hA =>
    intro j hj hne hκ hb
    have hj0 : j = 0 := by simp at hj; omega
    subst hj0
    obtain ⟨hm, hsum⟩ := hA
    have hAne : A ≠ [] := hne A (by simp)
    have hfl : [A].flatten = A := by simp
    rw [hfl] at hκ ⊢
    have hmem : st.m ∈ A := by rw [hm]; exact lmax_mem hAne
    have hle : ∀ x ∈ A, x ≤ st.m + tau := fun x hx => by
      have := le_lmax hx; rw [← hm] at this; linarith
    obtain ⟨hwlo, hwhi, hw0⟩ := block_bounds F D st.m tau A st.d h0 hle hsum
    have hS1 := sum_ge_base A (1 + F.u) (-(2 * F.u * tau)) st.m hmem
    have hS2 := sum_ge_base A (1 - F.u) (2 * F.u * tau) st.m hmem
    have hEx := expfac F.u tau _ h0 hu (by linarith) hS1
    have hS2' : 1 ≤ (A.map fun x => Real.exp ((1 - F.u) * (x - st.m) + 2 * F.u * tau)).sum :=
      le_trans (Real.one_le_exp (by linarith)) hS2
    have hn : (0:ℝ) ≤ (A.length : ℝ) := Nat.cast_nonneg _
    refine ⟨hmem, hle, ?_, ?_⟩
    · simp only [mul_zero, add_zero, zero_add, pow_one, Nat.cast_zero, zero_mul, sub_zero]
      have hD1 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
      have f1 : (1 - F.u) ^ D * (A.length * F.ηe) ≤ 1 * (A.length * F.ηe) :=
        mul_le_mul_of_nonneg_right hD1 (mul_nonneg hn hηe)
      have f2 := mul_le_mul (by nlinarith : (A.length : ℝ) * F.ηe ≤ A.length * (F.η + F.ηe)) hEx
        (by norm_num) (mul_nonneg hn hε)
      linarith
    · simp only [mul_zero, add_zero, zero_add, pow_one, Nat.cast_zero, zero_mul]
      have hDp : (0:ℝ) ≤ (1 + F.u) ^ D := pow_nonneg (by linarith) _
      have f1 : (A.length : ℝ) * F.ηe ≤ A.length * (F.η + F.ηe) * Real.exp tau := by
        have := mul_le_mul_of_nonneg_left hτ1 (mul_nonneg hn hε)
        nlinarith
      have f2 := mul_le_mul_of_nonneg_left
        (one_le_mul_of_one_le_of_one_le (by linarith : (1:ℝ) ≤ 1 + F.ue) hS2')
        (mul_nonneg (mul_nonneg hn hε) (by linarith : (0:ℝ) ≤ Real.exp tau))
      have f3 := mul_le_mul_of_nonneg_left (by linarith :
        (1 + F.ue) * (A.map fun x => Real.exp ((1 - F.u) * (x - st.m) + 2 * F.u * tau)).sum
          + A.length * F.ηe ≤
        (1 + F.ue) * (A.map fun x => Real.exp ((1 - F.u) * (x - st.m) + 2 * F.u * tau)).sum
          + A.length * (F.η + F.ηe) * Real.exp tau * ((1 + F.ue) *
            (A.map fun x => Real.exp ((1 - F.u) * (x - st.m) + 2 * F.u * tau)).sum)) hDp
      linarith
  | @step Bs A s st hprev hstep ih =>
    intro j' hj hne hκ hb
    have hpos := ffold_len F D tau Bs s hprev
    have hjB' : Bs.length + 1 = j' + 1 := by simpa using hj
    obtain ⟨j, rfl⟩ : ∃ j, j' = j + 1 := ⟨j' - 1, by omega⟩
    have hjB : Bs.length = j + 1 := by omega
    have hAne : A ≠ [] := hne A (by simp)
    have hfl : (Bs ++ [A]).flatten = Bs.flatten ++ A := by simp
    rw [hfl] at hκ ⊢
    simp only [List.length_append, List.map_append, List.sum_append, Nat.cast_add,
      Nat.cast_one] at hκ hb ⊢
    have hn0 : (0:ℝ) ≤ (Bs.flatten.length : ℝ) := Nat.cast_nonneg _
    have hnA0 : (0:ℝ) ≤ (A.length : ℝ) := Nat.cast_nonneg _
    have hj0 : (0:ℝ) ≤ (j : ℝ) := Nat.cast_nonneg _
    have hD0 : (0:ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
    have hK : 0 ≤ Real.exp tau * (F.η + F.ηe) := mul_nonneg (by linarith) hε
    have hnK : 0 ≤ (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) := by
      rw [mul_assoc]; exact mul_nonneg hn0 hK
    have hnAK : 0 ≤ (A.length : ℝ) * Real.exp tau * (F.η + F.ηe) := by
      rw [mul_assoc]; exact mul_nonneg hnA0 hK
    have hκX : (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u := by
      linarith only [hκ, hnAK]
    have hκA : (A.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u := by
      linarith only [hκ, hnK]
    have hbj : ((j : ℝ) + 1 + D) * (F.u + F.ue) ≤ 1 / 16 := by linarith only [hb, hu, hue]
    obtain ⟨hm, hX, hL, hU⟩ := ih j hjB (fun b hb => hne b (by simp [hb])) hκX hbj
    obtain ⟨hP1, hP2, hM1, hM2⟩ := coef_facts F.u F.ue D j hu hu256 hue hue64 hbj
    obtain ⟨hPe, hPQ⟩ := pow_step_low F.u F.ue D j hu (by linarith only [hu256]) hue
      (by linarith only [hue64])
    obtain ⟨hMe, hMQ⟩ := pow_step_up F.u F.ue D j hu hue
    have hb0 : (((0:ℕ) : ℝ) + 1 + D) * (F.u + F.ue) ≤ 1 / 16 := by
      push_cast; linarith only [hbj, mul_nonneg hj0 hu, mul_nonneg hj0 hue]
    obtain ⟨hQ1, hQ2, hQ3, hQ4⟩ := coef_facts F.u F.ue D 0 hu hu256 hue hue64 hb0
    simp only [mul_zero, add_zero, zero_add, pow_one] at hQ1 hQ2 hQ3 hQ4
    have hju : (j : ℝ) * F.u ≤ 1 / 16 := ju_le _ _ _ _ hj0 hD0 hu hue hbj
    have hJ : 0 ≤ (j : ℝ) * (11 / 8) * F.u := by positivity
    have hLc : 0 ≤ (1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1)
        - (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) - (j : ℝ) * (11 / 8) * F.u := by
      linarith only [hP1, hκX, hju, hu256]
    have hUc : (1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
        (1 + (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) + (j : ℝ) * (11 / 8) * F.u)
        ≤ 5 / 4 := by
      have := mul_le_mul hM2 (by linarith only [hκX, hju, hu256] :
        1 + (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) + (j : ℝ) * (11 / 8) * F.u
          ≤ 279 / 256) (by linarith only [hnK, hJ]) (by norm_num)
      linarith only [this]
    have hSm := sum_ge_base Bs.flatten (1 + F.u) (-(2 * F.u * tau)) s.m hm
    have hSp := sum_ge_base Bs.flatten (1 - F.u) (2 * F.u * tau) s.m hm
    have hSm0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - s.m) + -(2 * F.u * tau))).sum :=
      le_trans (Real.exp_nonneg _) hSm
    have hSp1 : 1 ≤ (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m) + 2 * F.u * tau)).sum :=
      le_trans (Real.one_le_exp (by linarith only [hθ0])) hSp
    have hd0 : 0 ≤ s.d := le_trans (mul_nonneg hLc hSm0) hL
    have hSp_hi : (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m) + 2 * F.u * tau)).sum
        ≤ Bs.flatten.length * Real.exp (tau + F.u * tau) :=
      sum_le_len _ _ _ (fun x hx => Real.exp_le_exp.mpr (by
        have hh := mul_nonneg (by linarith only [hu256] : (0:ℝ) ≤ 1 - F.u)
          (by linarith only [hX x hx] : (0:ℝ) ≤ tau + s.m - x)
        linarith only [hh]))
    have hexpθ : Real.exp (tau + F.u * tau) ≤ Real.exp tau * (16 / 15) := by
      rw [Real.exp_add]
      apply mul_le_mul_of_nonneg_left _ (by linarith only [hτ1])
      have := exp_mul_one_sub (F.u * tau) (1 / 16) hθ (by norm_num)
      linarith only [this]
    have hn1 : (1:ℝ) ≤ (Bs.flatten.length : ℝ) := by
      exact_mod_cast List.length_pos_of_mem hm
    have hdhi : s.d ≤ 4 / 3 * (Bs.flatten.length * Real.exp tau) := by
      have a1 := mul_le_mul hUc hSp_hi (by linarith only [hSp1]) (by norm_num)
      have a2 := mul_le_mul_of_nonneg_left hexpθ hn0
      linarith only [hU, a1, a2]
    have herrU : (1 + F.u) * (s.d * F.ηe) + F.η ≤ 11 / 8 * F.u := by
      have a1 := mul_le_mul_of_nonneg_right hdhi hηe
      have a2 := mul_le_mul (by linarith only [hu256] : 1 + F.u ≤ 257 / 256) a1
        (mul_nonneg hd0 hηe) (by norm_num)
      have a3 := mul_le_mul_of_nonneg_left
        (one_le_mul_of_one_le_of_one_le hn1 hτ1) hη
      have a4 : 0 ≤ (Bs.flatten.length : ℝ) * Real.exp tau * F.ηe :=
        mul_nonneg (mul_nonneg hn0 (by linarith only [hτ1])) hηe
      have a5 : 0 ≤ (Bs.flatten.length : ℝ) * Real.exp tau * F.η :=
        mul_nonneg (mul_nonneg hn0 (by linarith only [hτ1])) hη
      linarith only [a2, a3, a4, a5, hκX]
    have herrL : s.d * F.ηe + F.η ≤ 11 / 8 * F.u := by
      have := mul_nonneg hu (mul_nonneg hd0 hηe)
      linarith only [this, herrU]
    have hnAη : (A.length : ℝ) * F.ηe ≤ (A.length : ℝ) * Real.exp tau * (F.η + F.ηe) := by
      have := mul_le_mul_of_nonneg_left hτ1 (mul_nonneg hnA0 hε)
      linarith only [this, mul_nonneg hnA0 hη]
    have hD1 : (1 - F.u) ^ D ≤ 1 :=
      pow_le_one₀ (by linarith only [hu256]) (by linarith only [hu])
    have hDp : (0:ℝ) ≤ (1 + F.u) ^ D := pow_nonneg (by linarith only [hu]) _
    have hDQ : (1 + F.u) ^ D ≤ (1 + F.u) ^ D * (1 + F.ue) :=
      le_mul_of_one_le_right hDp (by linarith only [hue])
    have hf1 : (1 - F.u) ^ D * (A.length * F.ηe) ≤ 1 * (A.length * F.ηe) :=
      mul_le_mul_of_nonneg_right hD1 (mul_nonneg hnA0 hηe)
    have hf2 : (1 + F.u) ^ D * (A.length * F.ηe) ≤
        (1 + F.u) ^ D * (1 + F.ue) * ((A.length : ℝ) * Real.exp tau * (F.η + F.ηe)) :=
      mul_le_mul hDQ hnAη (mul_nonneg hnA0 hηe) (by linarith only [hDp, hDQ])
    obtain ⟨cl1, cl2, cl3, cl4⟩ := coef_low hu (by linarith only [hu256]) hue
      (by linarith only [hue64]) (by linarith only [hP1])
      hPe hPQ hnK hnAK hJ
    obtain ⟨cu1, cu2, cu3, cu4⟩ := coef_up hu hue hM1 hQ3 hMe hMQ hnK hnAK hJ
    obtain ⟨r, d1, w, hcase, hsum, hadd, hmr⟩ := hstep
    rcases hcase with ⟨hgt, hr, q1, q2, hq1, hq2, hmul⟩ | ⟨hle, hr, hd1⟩
    · subst hr
      have hMmem := lmax_mem hAne
      have hAle0 : ∀ x ∈ A, x ≤ lmax A + 0 := fun x hx => by linarith only [le_lmax hx]
      have hAleτ : ∀ x ∈ A, x ≤ lmax A + tau := fun x hx => by linarith only [le_lmax hx, h0]
      obtain ⟨hwlo, -, hw0⟩ := block_bounds F D (lmax A) 0 A w le_rfl hAle0 hsum
      obtain ⟨-, hwhi, -⟩ := block_bounds F D (lmax A) tau A w h0 hAleτ hsum
      obtain ⟨hq2lo, hq2hi, hq20⟩ := F.exp_bounds hq2
      obtain ⟨he1, he2⟩ := abs_le.mp (F.add_err hq1)
      have habs : |s.m - lmax A| = lmax A - s.m := by
        rw [abs_of_nonpos (by linarith only [hgt, h0])]; ring
      rw [habs] at he1 he2
      have hρlo : Real.exp ((1 + F.u) * (s.m - lmax A)) ≤ Real.exp q1 :=
        Real.exp_le_exp.mpr (by linarith only [he1])
      have hρhi : Real.exp q1 ≤ Real.exp ((1 - F.u) * (s.m - lmax A)) :=
        Real.exp_le_exp.mpr (by linarith only [he2])
      obtain ⟨δ, e, hδ, he, hd1eq, -⟩ := hmul
      obtain ⟨hδ1, hδ2⟩ := abs_le.mp hδ
      obtain ⟨hee1, hee2⟩ := abs_le.mp he
      have hx0 : 0 ≤ s.d * q2 := mul_nonneg hd0 hq20
      have hd1lo : (1 - F.u) * (s.d * q2) - F.η ≤ d1 := by
        rw [hd1eq]
        have hh := mul_le_mul_of_nonneg_left (by linarith only [hδ1] : 1 - F.u ≤ 1 + δ) hx0
        linarith only [hh, hee1]
      have hd1hi : d1 ≤ (1 + F.u) * (s.d * q2) + F.η := by
        rw [hd1eq]
        have hh := mul_le_mul_of_nonneg_left (by linarith only [hδ2] : 1 + δ ≤ 1 + F.u) hx0
        linarith only [hh, hee2]
      have hshm := sum_shift Bs.flatten (1 + F.u) (-(2 * F.u * tau)) s.m (lmax A)
      have hshp := sum_shift Bs.flatten (1 - F.u) (2 * F.u * tau) s.m (lmax A)
      have hT1 := sum_ge_base A (1 + F.u) (-(2 * F.u * 0)) (lmax A) hMmem
      have hz0 : Real.exp (-(2 * F.u * 0)) = 1 := by simp
      rw [hz0] at hT1
      have hTS : (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A) + -(2 * F.u * tau))).sum ≤
          (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A) + -(2 * F.u * 0))).sum :=
        List.sum_le_sum (fun x _ => Real.exp_le_exp.mpr (by linarith only [hθ0]))
      have hSA1 : 1 ≤ (A.map fun x => Real.exp ((1 - F.u) * (x - lmax A) + 2 * F.u * tau)).sum :=
        le_trans (Real.one_le_exp (by linarith only [hθ0]))
          (sum_ge_base A (1 - F.u) (2 * F.u * tau) (lmax A) hMmem)
      have hSAm0 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A) + -(2 * F.u * tau))).sum :=
        sum_nonneg_map _ _ (fun _ => Real.exp_nonneg _)
      have hSXM0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - lmax A) + -(2 * F.u * tau))).sum :=
        sum_nonneg_map _ _ (fun _ => Real.exp_nonneg _)
      have hSXMp0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - lmax A) + 2 * F.u * tau)).sum :=
        sum_nonneg_map _ _ (fun _ => Real.exp_nonneg _)
      have hc2 : 0 ≤ (1 - F.u) ^ D * (1 - F.ue)
          - (A.length : ℝ) * Real.exp tau * (F.η + F.ηe) - 11 / 8 * F.u := by
        linarith only [hQ1, hκA, hu256]
      have hzlo := resc_low hu (by linarith only [hu256]) (by linarith only [hue64]) hηe hd0 hL
        hshm (Real.exp_nonneg _)
        hρlo hq2lo hd1lo herrL
        (by linarith only [hwlo, hf1] : (1 - F.u) ^ D * (1 - F.ue) *
          (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A) + -(2 * F.u * 0))).sum
            - A.length * F.ηe ≤ w)
        hnAη hnAK (by linarith only [hu]) hT1 hTS hc2
      have hzup := resc_up hu hue hd0 hU hshp (Real.exp_nonneg _) hρhi hq2hi hd1hi herrU
        (by linarith only [hwhi] : w ≤ (1 + F.u) ^ D * (1 + F.ue) *
          (A.map fun x => Real.exp ((1 - F.u) * (x - lmax A) + 2 * F.u * tau)).sum
            + (1 + F.u) ^ D * (A.length * F.ηe))
        hf2 (by linarith only [hQ3]) hnAK (by linarith only [hu]) hSA1
      have hzpos : 0 ≤ d1 + w := by
        refine le_trans ?_ hzlo
        exact add_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (by linarith only [hu256])
          (by linarith only [hue64])) hLc) hSXM0)
          (mul_nonneg hc2 hSAm0)
      have hadd' := F.add_bounds hzpos hadd
      rw [hmr]
      refine ⟨List.mem_append_right _ hMmem, ?_, ?_, ?_⟩
      · intro x hx
        rcases List.mem_append.mp hx with h | h
        · have := hX x h; linarith only [this, hgt, h0]
        · have := le_lmax h; linarith only [this, h0]
      · exact low_combine hzlo hadd'.1 (by linarith only [hu256]) hSXM0 hSAm0
          (by linarith only [cl1]) (by linarith only [cl2])
      · exact up_combine hzup hadd'.2 hu hSXMp0 (by linarith only [hSA1])
          (by linarith only [cu1]) (by linarith only [cu2])
    · subst hr
      subst hd1
      have hAle : ∀ x ∈ A, x ≤ s.m + tau := fun x hx => by linarith only [le_lmax hx, hle]
      obtain ⟨hwlo, hwhi, hw0⟩ := block_bounds F D s.m tau A w h0 hAle hsum
      have hadd' := F.add_bounds (add_nonneg hd0 hw0) hadd
      have hSAm0 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * (x - s.m) + -(2 * F.u * tau))).sum :=
        sum_nonneg_map _ _ (fun _ => Real.exp_nonneg _)
      have hSAp0 : 0 ≤ (A.map fun x => Real.exp ((1 - F.u) * (x - s.m) + 2 * F.u * tau)).sum :=
        sum_nonneg_map _ _ (fun _ => Real.exp_nonneg _)
      have hEx := expfac F.u tau _ h0 hu (by linarith only [hu256]) hSm
      rw [hmr]
      refine ⟨List.mem_append_left _ hm, ?_, ?_, ?_⟩
      · intro x hx
        rcases List.mem_append.mp hx with h | h
        · exact hX x h
        · exact hAle x h
      · have f2 := mul_le_mul (by linarith only [mul_nonneg hnA0 hη] :
          (A.length : ℝ) * F.ηe ≤ A.length * (F.η + F.ηe)) hEx
          (by norm_num) (mul_nonneg hnA0 hε)
        have hz : ((1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1)
            - (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) - (j : ℝ) * (11 / 8) * F.u
            - (A.length : ℝ) * Real.exp tau * (F.η + F.ηe)) *
            (Bs.flatten.map fun x => Real.exp ((1 + F.u) * (x - s.m) + -(2 * F.u * tau))).sum +
            ((1 - F.u) ^ D * (1 - F.ue)) *
            (A.map fun x => Real.exp ((1 + F.u) * (x - s.m) + -(2 * F.u * tau))).sum ≤ s.d + w := by
          linarith only [hL, hwlo, hf1, f2]
        exact low_combine hz hadd'.1 (by linarith only [hu256]) hSm0 hSAm0
          (by linarith only [cl3]) (by linarith only [cl4])
      · have f2 := mul_le_mul_of_nonneg_left hSp1
          (mul_nonneg (by linarith only [hQ3] : (0:ℝ) ≤ (1 + F.u) ^ D * (1 + F.ue)) hnAK)
        have hz : s.d + w ≤ ((1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
            (1 + (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) + (j : ℝ) * (11 / 8) * F.u)
            + (1 + F.u) ^ D * (1 + F.ue) * ((A.length : ℝ) * Real.exp tau * (F.η + F.ηe))) *
            (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - s.m) + 2 * F.u * tau)).sum +
            ((1 + F.u) ^ D * (1 + F.ue)) *
            (A.map fun x => Real.exp ((1 - F.u) * (x - s.m) + 2 * F.u * tau)).sum := by
          linarith only [hU, hwhi, hf2, f2]
        exact up_combine hz hadd'.2 hu (by linarith only [hSp1]) hSAp0
          (by linarith only [cu3]) (by linarith only [cu4])

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((2 : ℝ) * F.u * tau) + ((X.length : ℝ) * (F.u ^ 2)) + (((D : ℝ) + ((4 : ℝ) * ((Bs.length : ℝ) - 1)) + (3 : ℝ)) * F.u) + (((17 : ℝ) * ((1 : ℝ) / 16)) * (((Bs.length : ℝ) - 1) + (1 : ℝ)) * F.ue)) := by
  intro F D tau Bs X h0 hθ hne hbne hX hs hκ hb st hf
  subst hX
  have hu := F.hu
  have hue := F.hue
  have hul := F.hul
  obtain ⟨j, hj⟩ : ∃ j, Bs.length = j + 1 :=
    ⟨Bs.length - 1, by have := List.length_pos_iff.mpr hne; omega⟩
  have hBl : (Bs.length : ℝ) = (j : ℝ) + 1 := by rw [hj]; push_cast; ring
  rw [hBl] at hb ⊢
  have hj0 : (0:ℝ) ≤ j := Nat.cast_nonneg _
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hbj : ((j : ℝ) + 1 + D) * (F.u + F.ue) ≤ 1 / 16 := by
    nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ (j:ℝ) + 1 + D) hul]
  obtain ⟨hm, hXle, hL, hU⟩ := ffold_inv F D tau h0 hθ hs Bs st hf j hj hbne hκ hbj
  obtain ⟨hu256, hue64, -, -, -⟩ := hs
  have hXne : Bs.flatten ≠ [] := List.ne_nil_of_mem hm
  have hmle : st.m ≤ lmax Bs.flatten := le_lmax hm
  have hZ := sum_exp_pos Bs.flatten hXne
  have hκ0 : 0 ≤ (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) :=
    mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (Real.exp_nonneg _)) (by linarith [F.hη, F.hηe])
  have hCL := coef_lower_final F.u F.ue _ D j hu hu256 hue hue64 hbj hκ
  have hCU := coef_upper_final F.u F.ue _ D j hu hue hκ0 hκ
  have hDL := data_lower Bs.flatten hXne F.u tau st.m hu hmle
  have hDU := data_upper Bs.flatten hXne F.u tau st.m hu hu256 hmle
  have hSp0 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 - F.u) * (x - st.m) + 2 * F.u * tau)).sum :=
    sum_nonneg_map _ _ (fun _ => Real.exp_nonneg _)
  have em := Real.exp_pos st.m
  have h1 := mul_le_mul hCL hDL (mul_nonneg (Real.exp_nonneg _) hZ.le)
    (le_trans (Real.exp_nonneg _) hCL)
  have h2 := mul_le_mul_of_nonneg_right hL em.le
  have hlow := h1.trans (le_of_eq_of_le (mul_assoc _ _ _).symm h2)
  have h3 := mul_le_mul_of_nonneg_right hU em.le
  have h4 := mul_le_mul hCU hDU (mul_nonneg hSp0 em.le) (Real.exp_nonneg _)
  have hup := h3.trans (le_of_eq_of_le (mul_assoc _ _ _) h4)
  have hlpos := mul_pos (Real.exp_pos (-(((D : ℝ) + 4 * j + 3) * F.u + 17 / 16 * ((j : ℝ) + 1) * F.ue)))
    (mul_pos (Real.exp_pos (-(F.u * gapG Bs.flatten + 2 * F.u * tau))) hZ)
  have hdpos : 0 < st.d * Real.exp st.m := lt_of_lt_of_le hlpos hlow
  have hl1 := Real.log_le_log hlpos hlow
  have hl2 := Real.log_le_log hdpos hup
  rw [Real.log_mul (Real.exp_ne_zero _) (mul_pos (Real.exp_pos _) hZ).ne',
    Real.log_mul (Real.exp_ne_zero _) hZ.ne', Real.log_exp, Real.log_exp] at hl1 hl2
  have hn2 : 0 ≤ (Bs.flatten.length : ℝ) * F.u ^ 2 := by positivity
  rw [abs_le]
  constructor <;> linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FA4Loop
