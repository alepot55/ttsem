import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- helper lemmas here

theorem sm_affine (f : ℝ → ℝ) (c e : ℝ) (A : List ℝ) :
    (A.map fun x => f x * c + e).sum = (A.map f).sum * c + (A.length : ℝ) * e := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

theorem sm_lin (f g h : ℝ → ℝ) (s c0 c1 c2 c3 : ℝ) (A : List ℝ) :
    (A.map fun x => s * (c0 * f x + c1 * g x + c2 * h x) + c3).sum
      = s * (c0 * (A.map f).sum + c1 * (A.map g).sum + c2 * (A.map h).sum)
        + (A.length : ℝ) * c3 := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

theorem sm_shift (a m c : ℝ) (A : List ℝ) :
    (A.map fun x => Real.exp ((x - a) * c)).sum * Real.exp ((a - m) * c)
      = (A.map fun x => Real.exp ((x - m) * c)).sum := by
  induction A with
  | nil => simp
  | cons b A ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ih]
    rw [← Real.exp_add, show (b - a) * c + (a - m) * c = (b - m) * c by ring]

theorem sm_nonneg (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) (A : List ℝ) : 0 ≤ (A.map f).sum := by
  apply List.sum_nonneg
  intro y hy
  rw [List.mem_map] at hy
  obtain ⟨x, -, rfl⟩ := hy
  exact hf x

theorem sm_le_len (m c : ℝ) (hc : 0 ≤ c) (A : List ℝ) (h : ∀ x ∈ A, x ≤ m) :
    (A.map fun x => Real.exp ((x - m) * c)).sum ≤ (A.length : ℝ) := by
  induction A with
  | nil => simp
  | cons b A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have hb := h b (by simp)
    have h1 : Real.exp ((b - m) * c) ≤ 1 :=
      Real.exp_le_one_iff.mpr (by nlinarith [mul_nonneg (sub_nonneg.mpr hb) hc])
    have := ih (fun x hx => h x (by simp [hx]))
    push_cast; linarith

theorem sm_ge_one (m c : ℝ) (A : List ℝ) (h : m ∈ A) :
    1 ≤ (A.map fun x => Real.exp ((x - m) * c)).sum := by
  have e : ∀ z : ℝ, Real.exp ((z - z) * c) = 1 := by intro z; simp
  induction A with
  | nil => simp at h
  | cons b A ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp h with h' | h'
    · have := sm_nonneg (fun x => Real.exp ((x - m) * c)) (fun x => (Real.exp_pos _).le) A
      rw [← h', e]; linarith
    · have := ih h'; have := Real.exp_pos ((b - m) * c); linarith

theorem sum_exp_pos (X : List ℝ) (hX : X ≠ []) : 0 < (X.map Real.exp).sum := by
  cases X with
  | nil => exact absurd rfl hX
  | cons a A =>
    simp only [List.map_cons, List.sum_cons]
    have := sm_nonneg Real.exp (fun x => (Real.exp_pos _).le) A
    have := Real.exp_pos a
    linarith

theorem sum_pw (X : List ℝ) (hX : X ≠ []) : (X.map (pw X)).sum = 1 := by
  have h := sum_exp_pos X hX
  have : (X.map (pw X)) = X.map (fun x => Real.exp x * ((X.map Real.exp).sum)⁻¹) := by
    apply List.map_congr_left; intro x _; simp [pw, div_eq_mul_inv]
  rw [this, List.sum_map_mul_right]
  exact mul_inv_cancel₀ h.ne'

theorem len_one (X : List ℝ) (h : (X.length : ℝ) ≤ 1) : ∀ x ∈ X, x = lmax X := by
  cases X with
  | nil => simp
  | cons a A =>
    cases A with
    | nil => simp
    | cons b B =>
      simp only [List.length_cons] at h; push_cast at h
      have : (0:ℝ) ≤ (B.length : ℝ) := Nat.cast_nonneg _
      linarith

theorem add_up (F : Rounding) {s v B : ℝ} (h : F.add s v) (hs : s ≤ B) (hB : 0 ≤ B) :
    v ≤ (1 + F.u) * B := by
  obtain ⟨δ, hδ, rfl⟩ := h
  have hd := abs_le.mp hδ
  have hu1 := F.hu1; have hu := F.hu
  by_cases h0 : 0 ≤ s
  · nlinarith [mul_nonneg h0 (sub_nonneg.mpr hd.2),
      mul_nonneg (sub_nonneg.mpr hs) (by linarith : (0:ℝ) ≤ 1 + F.u)]
  · have h1 : s * (1 + δ) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    have h2 : 0 ≤ (1 + F.u) * B := mul_nonneg (by linarith) hB
    linarith

theorem add_lo (F : Rounding) {s v B : ℝ} (h : F.add s v) (hs : B ≤ s) (hB : 0 ≤ B) :
    (1 - F.u) * B ≤ v := by
  obtain ⟨δ, hδ, rfl⟩ := h
  have hd := abs_le.mp hδ
  have hu1 := F.hu1; have hu := F.hu
  nlinarith [mul_nonneg (le_trans hB hs) (by linarith : (0:ℝ) ≤ δ + F.u),
    mul_nonneg (sub_nonneg.mpr hs) (by linarith : (0:ℝ) ≤ 1 - F.u)]

theorem half_up (F : Rounding) {a d G T ε N r1 r2 r3 : ℝ} (ha : a ≤ 0) (hd0 : 0 ≤ d)
    (hd : d ≤ G * (T + ε)) (hG : 0 ≤ G) (hT : 0 ≤ T) (hε : 0 ≤ ε) (hTN : T + ε ≤ 2 * N)
    (h1 : F.add a r1) (h2 : F.exp r1 r2) (h3 : F.mul (d * r2) r3) :
    r3 ≤ G * (1 + F.ue) * (1 + F.u) * (T * Real.exp (a * (1 - F.u)) + ε + 2 * N * F.ηe)
      + F.η := by
  obtain ⟨δ1, hδ1, rfl⟩ := h1
  obtain ⟨-, hhi, h20⟩ := F.exp_bounds h2
  have hd1 := abs_le.mp hδ1
  have hu1 := F.hu1; have hu := F.hu; have hue := F.hue; have hηe := F.hηe
  have hE : Real.exp (a * (1 + δ1)) ≤ Real.exp (a * (1 - F.u)) :=
    Real.exp_le_exp.mpr
      (by nlinarith [mul_nonneg (neg_nonneg.mpr ha) (by linarith : (0:ℝ) ≤ δ1 + F.u)])
  have hE1 : Real.exp (a * (1 - F.u)) ≤ 1 :=
    Real.exp_le_one_iff.mpr
      (by nlinarith [mul_nonneg (neg_nonneg.mpr ha) (by linarith : (0:ℝ) ≤ 1 - F.u)])
  have hE0 := Real.exp_pos (a * (1 - F.u))
  generalize Real.exp (a * (1 - F.u)) = E at *
  generalize Real.exp (a * (1 + δ1)) = E' at *
  have hr2 : r2 ≤ E * (1 + F.ue) + F.ηe := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hE) (by linarith : (0:ℝ) ≤ 1 + F.ue)]
  have hTε : 0 ≤ G * (T + ε) := mul_nonneg hG (by linarith)
  have hx : d * r2 ≤ G * (T + ε) * (E * (1 + F.ue) + F.ηe) := mul_le_mul hd hr2 h20 hTε
  have hy : G * (T + ε) * (E * (1 + F.ue) + F.ηe)
      ≤ G * (1 + F.ue) * (T * E + ε + 2 * N * F.ηe) := by
    have e1 : 0 ≤ G * (1 + F.ue) * (ε * (1 - E)) :=
      mul_nonneg (mul_nonneg hG (by linarith)) (mul_nonneg hε (by linarith))
    have e2 : 0 ≤ G * F.ηe * (2 * N - (T + ε)) :=
      mul_nonneg (mul_nonneg hG hηe) (by linarith)
    have e3 : 0 ≤ G * F.ue * (2 * N * F.ηe) :=
      mul_nonneg (mul_nonneg hG hue) (mul_nonneg (by linarith) hηe)
    nlinarith
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := h3
  have hd3 := abs_le.mp hδ
  have he3 := abs_le.mp he
  have hx0 : 0 ≤ d * r2 := mul_nonneg hd0 h20
  have hxy := le_trans hx hy
  nlinarith [mul_nonneg hx0 (by linarith : (0:ℝ) ≤ F.u - δ),
    mul_nonneg (sub_nonneg.mpr hxy) (by linarith : (0:ℝ) ≤ 1 + F.u)]

theorem half_lo (F : Rounding) {a d g T ε N r1 r2 r3 : ℝ} (ha : a ≤ 0) (hd0 : 0 ≤ d)
    (hdN : d ≤ 3 / 2 * N) (hd : g * T - ε ≤ d) (hε : 0 ≤ ε)
    (hN : 0 ≤ N)
    (h1 : F.add a r1) (h2 : F.exp r1 r2) (h3 : F.mul (d * r2) r3) :
    g * (1 - F.ue) * (1 - F.u) * (T * Real.exp (a * (1 + F.u))) - ε - 3 / 2 * N * F.ηe - F.η
      ≤ r3 := by
  obtain ⟨δ1, hδ1, rfl⟩ := h1
  obtain ⟨hlo, -, h20⟩ := F.exp_bounds h2
  have hd1 := abs_le.mp hδ1
  have hu1 := F.hu1; have hu := F.hu; have hue := F.hue; have hηe := F.hηe
  have hue1 := F.hue1
  have hE : Real.exp (a * (1 + F.u)) ≤ Real.exp (a * (1 + δ1)) :=
    Real.exp_le_exp.mpr
      (by nlinarith [mul_nonneg (neg_nonneg.mpr ha) (by linarith : (0:ℝ) ≤ F.u - δ1)])
  have hE1 : Real.exp (a * (1 + F.u)) ≤ 1 :=
    Real.exp_le_one_iff.mpr
      (by nlinarith [mul_nonneg (neg_nonneg.mpr ha) (by linarith : (0:ℝ) ≤ 1 + F.u)])
  have hE0 := Real.exp_pos (a * (1 + F.u))
  generalize Real.exp (a * (1 + F.u)) = E at *
  generalize Real.exp (a * (1 + δ1)) = E' at *
  have hr2 : E * (1 - F.ue) - F.ηe ≤ r2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hE) (by linarith : (0:ℝ) ≤ 1 - F.ue)]
  have hEu : 0 ≤ E * (1 - F.ue) := mul_nonneg hE0.le (by linarith)
  have hEu1 : E * (1 - F.ue) ≤ 1 := by nlinarith
  have hx : g * T * E * (1 - F.ue) - ε - 3 / 2 * N * F.ηe ≤ d * r2 := by
    have e1 : d * (E * (1 - F.ue) - F.ηe) ≤ d * r2 := mul_le_mul_of_nonneg_left hr2 hd0
    have e2 : (g * T - ε) * (E * (1 - F.ue)) ≤ d * (E * (1 - F.ue)) :=
      mul_le_mul_of_nonneg_right hd hEu
    have e3 : d * F.ηe ≤ 3 / 2 * N * F.ηe := mul_le_mul_of_nonneg_right hdN hηe
    have e4 : 0 ≤ ε * (1 - E * (1 - F.ue)) := mul_nonneg hε (by linarith)
    nlinarith
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := h3
  have hd3 := abs_le.mp hδ
  have he3 := abs_le.mp he
  have hx0 : 0 ≤ d * r2 := mul_nonneg hd0 h20
  have e5 : 0 ≤ (ε + 3 / 2 * N * F.ηe) * F.u :=
    mul_nonneg (add_nonneg hε (mul_nonneg (mul_nonneg (by norm_num) hN) hηe)) hu
  nlinarith [mul_nonneg hx0 (by linarith : (0:ℝ) ≤ δ + F.u),
    mul_nonneg (sub_nonneg.mpr hx) (by linarith : (0:ℝ) ≤ 1 - F.u)]

theorem gfact (u w : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) (a b : ℕ) :
    1 - ((a : ℝ) * u + (b : ℝ) * w) ≤ (1 - u) ^ a * (1 - w) ^ b := by
  have h1 : 1 + (a : ℝ) * (-u) ≤ (1 + -u) ^ a := one_add_mul_le_pow (by linarith) a
  have h2 : 1 + (b : ℝ) * (-w) ≤ (1 + -w) ^ b := one_add_mul_le_pow (by linarith) b
  have h3 : (1 + -u) ^ a ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have h4 : (1 + -w) ^ b ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  rw [← sub_eq_add_neg] at h1 h2 h3 h4
  nlinarith [mul_nonneg (sub_nonneg.mpr h3) (sub_nonneg.mpr h4)]

theorem Gg_le (u w : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) (a b : ℕ) :
    (1 + u) ^ a * (1 + w) ^ b * ((1 - u) ^ a * (1 - w) ^ b) ≤ 1 := by
  have e : (1 + u) ^ a * (1 + w) ^ b * ((1 - u) ^ a * (1 - w) ^ b)
      = ((1 + u) * (1 - u)) ^ a * ((1 + w) * (1 - w)) ^ b := by
    rw [mul_pow, mul_pow]; ring
  rw [e]
  have h1 : ((1 + u) * (1 - u)) ^ a ≤ 1 :=
    pow_le_one₀ (mul_nonneg (by linarith) (by linarith)) (by nlinarith)
  have h2 : ((1 + w) * (1 - w)) ^ b ≤ 1 :=
    pow_le_one₀ (mul_nonneg (by linarith) (by linarith)) (by nlinarith)
  have h3 : 0 ≤ ((1 + w) * (1 - w)) ^ b :=
    pow_nonneg (mul_nonneg (by linarith) (by linarith)) _
  calc _ ≤ 1 * ((1 + w) * (1 - w)) ^ b := mul_le_mul_of_nonneg_right h1 h3
    _ ≤ 1 := by linarith

theorem Gexp (u w : ℝ) (hu0 : 0 ≤ u) (hw0 : 0 ≤ w) (a b : ℕ) :
    (1 + u) ^ a * (1 + w) ^ b ≤ Real.exp ((a : ℝ) * u + (b : ℝ) * w) := by
  rw [Real.exp_add, Real.exp_nat_mul, Real.exp_nat_mul]
  have h1 : (1 + u) ^ a ≤ Real.exp u ^ a :=
    pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp u]) a
  have h2 : (1 + w) ^ b ≤ Real.exp w ^ b :=
    pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp w]) b
  exact mul_le_mul h1 h2 (pow_nonneg (by linarith) _) (pow_nonneg (Real.exp_pos _).le _)

theorem lemA (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1 / 64) :
    Real.exp (-(101 / 100 * x)) ≤ 1 - x := by
  have hq := Real.quadratic_le_exp_of_nonneg (by linarith : (0:ℝ) ≤ 101 / 100 * x)
  have hp : 1 ≤ (1 - x) * Real.exp (101 / 100 * x) := by
    have : 1 ≤ (1 - x) * (1 + 101 / 100 * x + (101 / 100 * x) ^ 2 / 2) := by
      nlinarith [mul_nonneg h0 (sub_nonneg.mpr h1), mul_nonneg h0 h0,
        mul_nonneg (mul_nonneg h0 h0) (sub_nonneg.mpr h1)]
    nlinarith [mul_le_mul_of_nonneg_left hq (by linarith : (0:ℝ) ≤ 1 - x)]
  have hn := Real.exp_pos (-(101 / 100 * x))
  calc Real.exp (-(101 / 100 * x))
      ≤ Real.exp (-(101 / 100 * x)) * ((1 - x) * Real.exp (101 / 100 * x)) :=
        le_mul_of_one_le_right hn.le hp
    _ = (1 - x) * (Real.exp (-(101 / 100 * x)) * Real.exp (101 / 100 * x)) := by ring
    _ = 1 - x := by rw [← Real.exp_add]; simp

theorem gexp (u w : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1 / 64) (hw0 : 0 ≤ w) (hw1 : w ≤ 1 / 64)
    (a b : ℕ) :
    Real.exp (-(101 / 100 * ((a : ℝ) * u + (b : ℝ) * w))) ≤ (1 - u) ^ a * (1 - w) ^ b := by
  have e : -(101 / 100 * ((a : ℝ) * u + (b : ℝ) * w))
      = (a : ℝ) * (-(101 / 100 * u)) + (b : ℝ) * (-(101 / 100 * w)) := by ring
  rw [e, Real.exp_add, Real.exp_nat_mul, Real.exp_nat_mul]
  have h1 : Real.exp (-(101 / 100 * u)) ^ a ≤ (1 - u) ^ a :=
    pow_le_pow_left₀ (Real.exp_pos _).le (lemA u hu0 hu1) a
  have h2 : Real.exp (-(101 / 100 * w)) ^ b ≤ (1 - w) ^ b :=
    pow_le_pow_left₀ (Real.exp_pos _).le (lemA w hw0 hw1) b
  exact mul_le_mul h1 h2 (pow_nonneg (Real.exp_pos _).le _) (pow_nonneg (by linarith) _)

theorem lemB (e : ℝ) (h0 : 0 ≤ e) (h1 : e ≤ 1 / 8) :
    Real.exp (-(4 / 3 * e)) ≤ 1 - 8 / 7 * e := by
  have hq := Real.add_one_le_exp (4 / 3 * e)
  have hp : 1 ≤ (1 - 8 / 7 * e) * Real.exp (4 / 3 * e) := by
    have : 1 ≤ (1 - 8 / 7 * e) * (4 / 3 * e + 1) := by
      nlinarith [mul_nonneg h0 (sub_nonneg.mpr h1)]
    nlinarith [mul_le_mul_of_nonneg_left hq (by linarith : (0:ℝ) ≤ 1 - 8 / 7 * e)]
  have hn := Real.exp_pos (-(4 / 3 * e))
  calc Real.exp (-(4 / 3 * e))
      ≤ Real.exp (-(4 / 3 * e)) * ((1 - 8 / 7 * e) * Real.exp (4 / 3 * e)) :=
        le_mul_of_one_le_right hn.le hp
    _ = (1 - 8 / 7 * e) * (Real.exp (-(4 / 3 * e)) * Real.exp (4 / 3 * e)) := by ring
    _ = 1 - 8 / 7 * e := by rw [← Real.exp_add]; simp

theorem logsand (S z ql qu : ℝ) (hS : 0 < S) (h1 : S * Real.exp (-ql) ≤ z)
    (h2 : z ≤ S * Real.exp qu) : |Real.log z - Real.log S| ≤ max ql qu := by
  have hz : 0 < z := lt_of_lt_of_le (mul_pos hS (Real.exp_pos _)) h1
  have a1 := Real.log_le_log hz h2
  have a2 := Real.log_le_log (mul_pos hS (Real.exp_pos _)) h1
  rw [Real.log_mul hS.ne' (Real.exp_pos _).ne', Real.log_exp] at a1 a2
  rw [abs_le]
  constructor
  · have := le_max_left ql qu; linarith
  · have := le_max_right ql qu; linarith

theorem merge_up (F : Rounding)
    {dL dR mL mR G TL TR εL εR NL NR r1 r2 r3 r4 r5 r6 r7 : ℝ}
    (hdL0 : 0 ≤ dL) (hdR0 : 0 ≤ dR) (hdL : dL ≤ G * (TL + εL)) (hdR : dR ≤ G * (TR + εR))
    (hG : 1 ≤ G) (hTL : 0 ≤ TL) (hTR : 0 ≤ TR) (hεL : 0 ≤ εL) (hεR : 0 ≤ εR)
    (hNL : TL + εL ≤ 2 * NL) (hNR : TR + εR ≤ 2 * NR)
    (h1 : F.add (mL - max mL mR) r1) (h2 : F.exp r1 r2) (h3 : F.mul (dL * r2) r3)
    (h4 : F.add (mR - max mL mR) r4) (h5 : F.exp r4 r5) (h6 : F.mul (dR * r5) r6)
    (h7 : F.add (r3 + r6) r7) :
    r7 ≤ G * (1 + F.ue) * (1 + F.u) ^ 2 *
      (TL * Real.exp ((mL - max mL mR) * (1 - F.u))
        + TR * Real.exp ((mR - max mL mR) * (1 - F.u))
        + (εL + εR + 2 * (NL + NR) * F.ηe + 2 * F.η)) := by
  have a1 := half_up F (sub_nonpos.mpr (le_max_left mL mR)) hdL0 hdL (by linarith) hTL hεL
    hNL h1 h2 h3
  have a2 := half_up F (sub_nonpos.mpr (le_max_right mL mR)) hdR0 hdR (by linarith) hTR hεR
    hNR h4 h5 h6
  have hu := F.hu; have hue := F.hue; have hη := F.hη; have hηe := F.hηe
  have hEL := Real.exp_pos ((mL - max mL mR) * (1 - F.u))
  have hER := Real.exp_pos ((mR - max mL mR) * (1 - F.u))
  generalize Real.exp ((mL - max mL mR) * (1 - F.u)) = EL at *
  generalize Real.exp ((mR - max mL mR) * (1 - F.u)) = ER at *
  have hK : 1 ≤ G * (1 + F.ue) * (1 + F.u) :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le hG (by linarith)) (by linarith)
  obtain ⟨K, hKd⟩ : ∃ K, K = G * (1 + F.ue) * (1 + F.u) := ⟨_, rfl⟩
  rw [← hKd] at a1 a2 hK
  have hB0 : 0 ≤ TL * EL + TR * ER + (εL + εR + 2 * (NL + NR) * F.ηe + 2 * F.η) := by
    have := mul_nonneg hTL hEL.le
    have := mul_nonneg hTR hER.le
    have := mul_nonneg (by linarith : (0:ℝ) ≤ 2 * (NL + NR)) hηe
    linarith
  have hs : r3 + r6 ≤ K * (TL * EL + TR * ER + (εL + εR + 2 * (NL + NR) * F.ηe + 2 * F.η)) := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hK) hη]
  have := add_up F h7 hs (mul_nonneg (by linarith) hB0)
  subst hKd
  calc r7 ≤ _ := this
    _ = _ := by ring

theorem merge_lo (F : Rounding)
    {dL dR mL mR g TL TR εL εR NL NR r1 r2 r3 r4 r5 r6 r7 : ℝ}
    (hdL0 : 0 ≤ dL) (hdR0 : 0 ≤ dR) (hdNL : dL ≤ 3 / 2 * NL) (hdNR : dR ≤ 3 / 2 * NR)
    (hdL : g * TL - εL ≤ dL) (hdR : g * TR - εR ≤ dR)
    (hεL : 0 ≤ εL) (hεR : 0 ≤ εR) (hNL : 0 ≤ NL) (hNR : 0 ≤ NR)
    (h1 : F.add (mL - max mL mR) r1) (h2 : F.exp r1 r2) (h3 : F.mul (dL * r2) r3)
    (h4 : F.add (mR - max mL mR) r4) (h5 : F.exp r4 r5) (h6 : F.mul (dR * r5) r6)
    (h7 : F.add (r3 + r6) r7)
    (hpos : 0 ≤ g * (1 - F.ue) * (1 - F.u) *
      (TL * Real.exp ((mL - max mL mR) * (1 + F.u))
        + TR * Real.exp ((mR - max mL mR) * (1 + F.u)))
      - (εL + εR + 3 / 2 * (NL + NR) * F.ηe + 2 * F.η)) :
    g * (1 - F.ue) * (1 - F.u) ^ 2 *
      (TL * Real.exp ((mL - max mL mR) * (1 + F.u))
        + TR * Real.exp ((mR - max mL mR) * (1 + F.u)))
      - (εL + εR + 3 / 2 * (NL + NR) * F.ηe + 2 * F.η) ≤ r7 := by
  have a1 := half_lo F (sub_nonpos.mpr (le_max_left mL mR)) hdL0 hdNL hdL hεL hNL h1 h2 h3
  have a2 := half_lo F (sub_nonpos.mpr (le_max_right mL mR)) hdR0 hdNR hdR hεR hNR h4 h5 h6
  have hu := F.hu; have hue := F.hue; have hη := F.hη; have hηe := F.hηe
  generalize Real.exp ((mL - max mL mR) * (1 + F.u)) = EL at *
  generalize Real.exp ((mR - max mL mR) * (1 + F.u)) = ER at *
  have hs : g * (1 - F.ue) * (1 - F.u) * (TL * EL + TR * ER)
      - (εL + εR + 3 / 2 * (NL + NR) * F.ηe + 2 * F.η) ≤ r3 + r6 := by linarith
  have := add_lo F h7 hs hpos
  have he : 0 ≤ F.u * (εL + εR + 3 / 2 * (NL + NR) * F.ηe + 2 * F.η) := by
    have := mul_nonneg (by linarith : (0:ℝ) ≤ 3 / 2 * (NL + NR)) hηe
    exact mul_nonneg hu (by linarith)
  nlinarith

theorem ni (u a : ℝ) (j : ℕ) (hu0 : 0 < u) (hu : u ≤ 1 / 256)
    (hj : ((j:ℝ) + 1) * u ≤ 1 / 16) (ha : 1 < u * a) :
    Real.exp (-(a * (1 - u))) * 2 ^ j ≤ u / 100 := by
  have hv0 : 0 < 1 / u := one_div_pos.mpr hu0
  have hv : u * (1 / u) = 1 := mul_one_div_cancel hu0.ne'
  generalize 1 / u = v at hv0 hv
  have hv256 : 256 ≤ v := by nlinarith [mul_nonneg (sub_nonneg.mpr hu) hv0.le]
  have hva : v ≤ a := by
    by_contra hc
    have hc := not_le.mp hc
    nlinarith [mul_lt_mul_of_pos_left hc hu0]
  have hjv : (j:ℝ) + 1 ≤ v / 16 := by
    by_contra hc
    have hc := not_le.mp hc
    nlinarith [mul_lt_mul_of_pos_right hc hu0]
  have h2 : (2:ℝ) ^ j ≤ Real.exp j := by
    have : (2:ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp 1]
    calc (2:ℝ) ^ j ≤ Real.exp 1 ^ j := pow_le_pow_left₀ (by norm_num) this j
      _ = Real.exp j := by rw [← Real.exp_nat_mul]; simp
  have h3 : Real.exp (-(a * (1 - u))) * Real.exp j ≤ Real.exp (-(15 / 16 * v)) := by
    rw [← Real.exp_add]; apply Real.exp_le_exp.mpr
    nlinarith [mul_le_mul_of_nonneg_right hva (by linarith : (0:ℝ) ≤ 1 - u)]
  have h4 : Real.exp (-(15 / 16 * v)) ≤ u / 100 := by
    have hc : (5 / 16 * v) ^ 3 ≤ Real.exp (15 / 16 * v) := by
      have : 5 / 16 * v ≤ Real.exp (5 / 16 * v) := by
        linarith [Real.add_one_le_exp (5 / 16 * v)]
      calc (5 / 16 * v) ^ 3 ≤ Real.exp (5 / 16 * v) ^ 3 :=
            pow_le_pow_left₀ (by linarith) this 3
        _ = Real.exp (15 / 16 * v) := by
            rw [← Real.exp_nat_mul]; congr 1; push_cast; ring
    have hp : 1 ≤ u / 100 * Real.exp (15 / 16 * v) := by
      have : 1 ≤ u / 100 * (5 / 16 * v) ^ 3 := by
        have e : u / 100 * (5 / 16 * v) ^ 3 = (u * v) * (125 / 409600) * v ^ 2 := by ring
        rw [e, hv]; nlinarith
      nlinarith [mul_le_mul_of_nonneg_left hc (by linarith : (0:ℝ) ≤ u / 100)]
    calc Real.exp (-(15 / 16 * v))
        ≤ Real.exp (-(15 / 16 * v)) * (u / 100 * Real.exp (15 / 16 * v)) :=
          le_mul_of_one_le_right (Real.exp_pos _).le hp
      _ = u / 100 * (Real.exp (-(15 / 16 * v)) * Real.exp (15 / 16 * v)) := by ring
      _ = u / 100 := by rw [← Real.exp_add]; simp
  calc Real.exp (-(a * (1 - u))) * 2 ^ j
      ≤ Real.exp (-(a * (1 - u))) * Real.exp j :=
        mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le
    _ ≤ u / 100 := h3.trans h4

theorem wmom_nonneg (a b : ℕ) (c : ℝ) (X : List ℝ) (hX : X ≠ []) : 0 ≤ wmom a b c X := by
  unfold wmom
  apply sm_nonneg
  intro x
  have : 0 ≤ pw X x := div_nonneg (Real.exp_pos x).le (sum_exp_pos X hX).le
  exact mul_nonneg (pow_nonneg this _) (pow_nonneg (abs_nonneg _) _)

theorem tplus (u : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (j : ℕ) (X : List ℝ) (hX : X ≠ [])
    (hn : (X.length:ℝ) ≤ 2 ^ j) (hj : ((j:ℝ) + 1) * u ≤ 1 / 16) :
    (X.map fun x => Real.exp ((x - lmax X) * (1 - u))).sum ≤
      (X.map Real.exp).sum * Real.exp (-lmax X) *
        (1 + u * wmom 1 1 (lmax X) X + u ^ 2 * wmom 1 2 (lmax X) X) + (j:ℝ) * u / 100 := by
  have hSg := sum_exp_pos X hX
  have hS : 0 < (X.map Real.exp).sum * Real.exp (-lmax X) := mul_pos hSg (Real.exp_pos _)
  have hc0 : 0 ≤ (j:ℝ) * u / 100 / 2 ^ j := by positivity
  have hpe : ∀ x ∈ X, Real.exp ((x - lmax X) * (1 - u)) ≤
      (X.map Real.exp).sum * Real.exp (-lmax X) *
        (1 * pw X x + u * (pw X x ^ 1 * |x - lmax X| ^ 1)
          + u ^ 2 * (pw X x ^ 1 * |x - lmax X| ^ 2)) + (j:ℝ) * u / 100 / 2 ^ j := by
    intro x hx
    have hxm : x ≤ lmax X := le_lmax hx
    have habs : |x - lmax X| = lmax X - x := by rw [abs_of_nonpos (by linarith)]; ring
    have hp : (X.map Real.exp).sum * Real.exp (-lmax X) * pw X x = Real.exp (x - lmax X) := by
      unfold pw; rw [sub_eq_add_neg, Real.exp_add]; field_simp
    have key : (X.map Real.exp).sum * Real.exp (-lmax X) *
        (1 * pw X x + u * (pw X x ^ 1 * (lmax X - x) ^ 1)
          + u ^ 2 * (pw X x ^ 1 * (lmax X - x) ^ 2))
        = Real.exp (x - lmax X) * (1 + u * (lmax X - x) + (u * (lmax X - x)) ^ 2) := by
      rw [← hp]; ring
    rw [habs, key]
    have hua0 : 0 ≤ u * (lmax X - x) := mul_nonneg hu0 (by linarith)
    have hpos : 0 ≤ Real.exp (x - lmax X) * (1 + u * (lmax X - x) + (u * (lmax X - x)) ^ 2) :=
      mul_nonneg (Real.exp_pos _).le (by positivity)
    by_cases hua : u * (lmax X - x) ≤ 1
    · have he := Real.abs_exp_sub_one_sub_id_le (x := u * (lmax X - x))
        (by rw [abs_of_nonneg hua0]; exact hua)
      have he' := (abs_le.mp he).2
      have e : Real.exp ((x - lmax X) * (1 - u))
          = Real.exp (x - lmax X) * Real.exp (u * (lmax X - x)) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [e]
      have := mul_le_mul_of_nonneg_left
        (show Real.exp (u * (lmax X - x)) ≤ 1 + u * (lmax X - x) + (u * (lmax X - x)) ^ 2 by
          linarith) (Real.exp_pos (x - lmax X)).le
      linarith
    · have hua := not_le.mp hua
      have hu0' : 0 < u := by
        rcases hu0.lt_or_eq with h | h
        · exact h
        · rw [← h] at hua; simp at hua; linarith
      have hj1 : 1 ≤ j := by
        by_contra hc
        have hj0 : j = 0 := by omega
        subst hj0
        simp at hn
        have := len_one X (by exact_mod_cast hn) x hx
        rw [this] at hua; simp at hua; linarith
      have h := ni u (lmax X - x) j hu0' hu hj hua
      have e : Real.exp ((x - lmax X) * (1 - u)) = Real.exp (-((lmax X - x) * (1 - u))) := by
        congr 1; ring
      rw [e]
      have h2 : Real.exp (-((lmax X - x) * (1 - u))) ≤ (j:ℝ) * u / 100 / 2 ^ j := by
        rw [le_div_iff₀ (by positivity)]
        have : (1:ℝ) ≤ j := by exact_mod_cast hj1
        nlinarith
      linarith
  refine le_trans (List.sum_le_sum hpe) ?_
  refine le_of_eq_of_le (sm_lin (pw X) (fun x => pw X x ^ 1 * |x - lmax X| ^ 1)
    (fun x => pw X x ^ 1 * |x - lmax X| ^ 2) _ _ _ _ _ X) ?_
  rw [sum_pw X hX]
  have hlen : (X.length:ℝ) * ((j:ℝ) * u / 100 / 2 ^ j) ≤ (j:ℝ) * u / 100 := by
    calc (X.length:ℝ) * ((j:ℝ) * u / 100 / 2 ^ j)
        ≤ 2 ^ j * ((j:ℝ) * u / 100 / 2 ^ j) := mul_le_mul_of_nonneg_right hn hc0
      _ = (j:ℝ) * u / 100 := by field_simp
  have e : wmom 1 1 (lmax X) X = (X.map fun x => pw X x ^ 1 * |x - lmax X| ^ 1).sum := rfl
  have e2 : wmom 1 2 (lmax X) X = (X.map fun x => pw X x ^ 1 * |x - lmax X| ^ 2).sum := rfl
  rw [e, e2]
  linarith

theorem tminus (u : ℝ) (X : List ℝ) (hX : X ≠ []) :
    (X.map Real.exp).sum * Real.exp (-lmax X) * Real.exp (-(u * wmom 1 1 (lmax X) X))
      ≤ (X.map fun x => Real.exp ((x - lmax X) * (1 + u))).sum := by
  have hSg := sum_exp_pos X hX
  have hpe : ∀ x ∈ X,
      (X.map Real.exp).sum * Real.exp (-lmax X) * Real.exp (-(u * wmom 1 1 (lmax X) X)) *
        ((1 + u * wmom 1 1 (lmax X) X) * pw X x + (-u) * (pw X x ^ 1 * |x - lmax X| ^ 1)
          + 0 * 0) + 0 ≤ Real.exp ((x - lmax X) * (1 + u)) := by
    intro x hx
    have hxm : x ≤ lmax X := le_lmax hx
    have habs : |x - lmax X| = lmax X - x := by rw [abs_of_nonpos (by linarith)]; ring
    have hp : (X.map Real.exp).sum * Real.exp (-lmax X) * pw X x = Real.exp (x - lmax X) := by
      unfold pw; rw [sub_eq_add_neg, Real.exp_add]; field_simp
    rw [habs]
    generalize wmom 1 1 (lmax X) X = W at *
    have key : (X.map Real.exp).sum * Real.exp (-lmax X) * Real.exp (-(u * W)) *
        ((1 + u * W) * pw X x + (-u) * (pw X x ^ 1 * (lmax X - x) ^ 1) + 0 * 0) + 0
        = Real.exp (x - lmax X) * (Real.exp (-(u * W)) * (1 + (u * W - u * (lmax X - x)))) := by
      rw [← hp]; ring
    have e : Real.exp ((x - lmax X) * (1 + u))
        = Real.exp (x - lmax X)
          * (Real.exp (-(u * W)) * Real.exp (u * W - u * (lmax X - x))) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [key, e]
    apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
    apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
    linarith [Real.add_one_le_exp (u * W - u * (lmax X - x))]
  refine le_trans ?_ (List.sum_le_sum hpe)
  refine le_of_le_of_eq ?_ (sm_lin (pw X) (fun x => pw X x ^ 1 * |x - lmax X| ^ 1)
    (fun _ => 0) _ _ _ _ _ X).symm
  rw [sum_pw X hX]
  have e : wmom 1 1 (lmax X) X = (X.map fun x => pw X x ^ 1 * |x - lmax X| ^ 1).sum := rfl
  rw [e]
  apply le_of_eq; ring

theorem single_len : ∀ t : Tree ℝ, (∀ b ∈ t.leaves, ∃ x, b = [x]) →
    t.flat.length ≤ 2 ^ t.depth
  | .leaf b, h => by
    obtain ⟨x, rfl⟩ := h b (by simp [Tree.leaves])
    simp [Tree.flat, Tree.depth]
  | .node l r, h => by
    have hl := single_len l (fun b hb => h b (by simp [Tree.leaves, hb]))
    have hr := single_len r (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp only [Tree.flat, Tree.depth, List.length_append]
    have h1 : 2 ^ l.depth ≤ 2 ^ max l.depth r.depth :=
      Nat.pow_le_pow_right (by norm_num) (le_max_left _ _)
    have h2 : 2 ^ r.depth ≤ 2 ^ max l.depth r.depth :=
      Nat.pow_le_pow_right (by norm_num) (le_max_right _ _)
    rw [pow_succ]; linarith

theorem flat_ne : ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → t.flat ≠ []
  | .leaf b, h => h b (by simp [Tree.leaves])
  | .node l r, h => by
    have hl := flat_ne l (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp [Tree.flat, hl]

theorem len_ge_one (A : List ℝ) (hA : A ≠ []) : (1:ℝ) ≤ (A.length : ℝ) := by
  cases A with
  | nil => exact absurd rfl hA
  | cons a A => simp

theorem smf (F : Rounding) (hs : small F) (k D : ℕ) (N : ℝ) (hN : 1 ≤ N)
    (h1 : ((k:ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16) (h2 : N * (F.η + F.ηe) ≤ F.u) :
    ((k:ℝ) + D + 1) * F.u ≤ 1 / 16 ∧ ((D:ℝ) + 2 * k) * F.u + ((k:ℝ) + 1) * F.ue ≤ 1 / 8 ∧
    ((k:ℝ) + 1) * N * F.ηe ≤ 1 / 16 ∧ N * F.η ≤ 1 / 256 ∧ 0 ≤ N * F.ηe ∧ 0 ≤ N * F.η := by
  obtain ⟨hu256, -, -, -, -⟩ := hs
  have hu := F.hu; have hue := F.hue; have hul := F.hul; have hη := F.hη; have hηe := F.hηe
  have hk : (0:ℝ) ≤ k := Nat.cast_nonneg _
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have a1 : 0 ≤ N * F.η := mul_nonneg (by linarith) hη
  have a2 : 0 ≤ N * F.ηe := mul_nonneg (by linarith) hηe
  have a3 : N * F.ηe ≤ F.u := by nlinarith
  have b1 : 0 ≤ ((k:ℝ) + D + 1) * (F.ue + F.ul) := mul_nonneg (by linarith) (by linarith)
  have c1 : ((k:ℝ) + D + 1) * F.u ≤ 1 / 16 := by nlinarith
  refine ⟨c1, ?_, ?_, ?_, a2, a1⟩
  · nlinarith [mul_nonneg hD hu, mul_nonneg hk hue, mul_nonneg hD hue, mul_nonneg hk hul,
      mul_nonneg hD hul]
  · nlinarith [mul_le_mul_of_nonneg_left a3 (by linarith : (0:ℝ) ≤ (k:ℝ) + 1),
      mul_nonneg hD hu]
  · nlinarith

theorem crude (F : Rounding) (hs : small F) (k D : ℕ) (N T T' d : ℝ) (hN : 1 ≤ N)
    (h1 : ((k:ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16) (h2 : N * (F.η + F.ηe) ≤ F.u)
    (hT0 : 0 ≤ T) (hT : T ≤ N) (hT' : 1 ≤ T')
    (hup : d ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) *
      (T + (2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η)))
    (hlo : (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) * T'
      - (3 / 2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η) ≤ d) :
    0 ≤ d ∧ d ≤ 3 / 2 * N ∧ T + (2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η) ≤ 2 * N ∧
    0 ≤ 2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η ∧
    0 ≤ 3 / 2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η ∧
    1 ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) ∧
    0 ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) := by
  obtain ⟨s1, s2, s3, s4, s5, s6⟩ := smf F hs k D N hN h1 h2
  have hu := F.hu; have hue := F.hue; have hη := F.hη; have hηe := F.hηe
  have hu1 := F.hu1; have hue1 := F.hue1
  have hk : (0:ℝ) ≤ k := Nat.cast_nonneg _
  have hg := gfact F.u F.ue hu hu1.le hue hue1.le (D + 2 * k) (k + 1)
  push_cast at hg
  have hGg := Gg_le F.u F.ue hu hu1.le hue hue1.le (D + 2 * k) (k + 1)
  have hG1 : 1 ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  have hg0 : 0 ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  generalize (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) = G at *
  generalize (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) = g at *
  have hg78 : 7 / 8 ≤ g := by linarith
  have hG87 : G ≤ 8 / 7 := by nlinarith
  have e1 : 0 ≤ ((k:ℝ) + 1) * N * F.ηe :=
    mul_nonneg (mul_nonneg (by linarith) (by linarith)) hηe
  have e2 : 0 ≤ (N - 1) * F.η := mul_nonneg (by linarith) hη
  have e3 : (N - 1) * F.η ≤ 1 / 256 := by nlinarith
  refine ⟨?_, ?_, by linarith, by linarith, by linarith, hG1, hg0⟩
  · nlinarith [mul_le_mul_of_nonneg_left hT' hg0]
  · nlinarith [mul_le_mul_of_nonneg_right hG87
      (by linarith : (0:ℝ) ≤ T + (2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η))]

theorem leaf_inv (F : Rounding) (D k : ℕ) (A : List ℝ) (hA : A ≠ []) (st : State_a)
    (h : fblock_a F D A st) :
    st.m = lmax A ∧ (A.length:ℝ) ≤ 2 ^ (D + k) ∧
    st.d ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) *
      ((A.map fun x => Real.exp ((x - lmax A) * (1 - F.u))).sum
        + (2 * ((k:ℝ) + 1) * (A.length:ℝ) * F.ηe + 2 * ((A.length:ℝ) - 1) * F.η)) ∧
    (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) *
      (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum
      - (3 / 2 * ((k:ℝ) + 1) * (A.length:ℝ) * F.ηe + 2 * ((A.length:ℝ) - 1) * F.η) ≤ st.d := by
  obtain ⟨vm, vd, r1, r2, rfl, rfl, hsum, rfl, rfl⟩ := h
  have hu := F.hu; have hu1 := F.hu1; have hue := F.hue; have hue1 := F.hue1
  have hηe := F.hηe; have hη := F.hη
  have hN1 := len_ge_one A hA
  have hk : (0:ℝ) ≤ k := Nat.cast_nonneg _
  have hterm : ∀ x y, (∃ q1 q2, F.add (x - lmax A) q1 ∧ F.exp q1 q2 ∧ y = q2) →
      max 0 (Real.exp ((x - lmax A) - F.u * |x - lmax A|) * (1 - F.ue) - F.ηe) ≤ y ∧
      y ≤ Real.exp ((x - lmax A) + F.u * |x - lmax A|) * (1 + F.ue) + F.ηe := by
    rintro x y ⟨q1, q2, ⟨δ, hδ, rfl⟩, hq2, rfl⟩
    obtain ⟨b1, b2, b3⟩ := F.exp_bounds hq2
    have ha : |(x - lmax A) * δ| ≤ F.u * |x - lmax A| := by
      rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hδ (abs_nonneg _)
    have ha' := abs_le.mp ha
    have e1 : Real.exp ((x - lmax A) - F.u * |x - lmax A|)
        ≤ Real.exp ((x - lmax A) * (1 + δ)) := Real.exp_le_exp.mpr (by linarith)
    have e2 : Real.exp ((x - lmax A) * (1 + δ))
        ≤ Real.exp ((x - lmax A) + F.u * |x - lmax A|) := Real.exp_le_exp.mpr (by linarith)
    constructor
    · apply max_le b3
      linarith [mul_le_mul_of_nonneg_right e1 (by linarith : (0:ℝ) ≤ 1 - F.ue)]
    · linarith [mul_le_mul_of_nonneg_right e2 (by linarith : (0:ℝ) ≤ 1 + F.ue)]
  have hb := fsum_bounds F D _ _ _ (fun x => le_max_left _ _) hterm A vd hsum
  have hhi : (A.map fun x =>
      Real.exp ((x - lmax A) + F.u * |x - lmax A|) * (1 + F.ue) + F.ηe).sum
      = (A.map fun x => Real.exp ((x - lmax A) * (1 - F.u))).sum * (1 + F.ue)
        + (A.length:ℝ) * F.ηe := by
    rw [← sm_affine (fun x => Real.exp ((x - lmax A) * (1 - F.u)))]
    congr 1
    apply List.map_congr_left
    intro x hx
    have := le_lmax hx
    rw [abs_of_nonpos (by linarith),
      show (x - lmax A) + F.u * -(x - lmax A) = (x - lmax A) * (1 - F.u) by ring]
  have hlo : (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum * (1 - F.ue)
        + (A.length:ℝ) * (-F.ηe)
      ≤ (A.map fun x =>
        max 0 (Real.exp ((x - lmax A) - F.u * |x - lmax A|) * (1 - F.ue) - F.ηe)).sum := by
    rw [← sm_affine (fun x => Real.exp ((x - lmax A) * (1 + F.u)))]
    apply List.sum_le_sum
    intro x hx
    have := le_lmax hx
    rw [abs_of_nonpos (by linarith),
      show (x - lmax A) - F.u * -(x - lmax A) = (x - lmax A) * (1 + F.u) by ring]
    exact (le_of_eq (by ring)).trans (le_max_right _ _)
  rw [hhi] at hb
  have hTp0 := sm_nonneg (fun x => Real.exp ((x - lmax A) * (1 - F.u)))
    (fun _ => (Real.exp_pos _).le) A
  have hTm0 := sm_nonneg (fun x => Real.exp ((x - lmax A) * (1 + F.u)))
    (fun _ => (Real.exp_pos _).le) A
  have hkN : 0 ≤ (k:ℝ) * (A.length:ℝ) * F.ηe :=
    mul_nonneg (mul_nonneg hk (by linarith)) hηe
  have hNη : 0 ≤ ((A.length:ℝ) - 1) * F.η := mul_nonneg (by linarith) hη
  have hNηe : 0 ≤ (A.length:ℝ) * F.ηe := mul_nonneg (by linarith) hηe
  refine ⟨rfl, ?_, ?_, ?_⟩
  · obtain ⟨t', hfl, hlv, hdp, -⟩ := hsum
    have h1 := single_len t' hlv
    rw [hfl] at h1
    have h2 : A.length ≤ 2 ^ (D + k) :=
      h1.trans (Nat.pow_le_pow_right (by norm_num) (by omega))
    exact_mod_cast h2
  · dsimp only
    generalize (A.map fun x => Real.exp ((x - lmax A) * (1 - F.u))).sum = T at *
    generalize (A.length:ℝ) = N at *
    have hε0 : 0 ≤ 2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η := by nlinarith
    have hεN : N * F.ηe ≤ 2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η := by nlinarith
    calc vd ≤ (1 + F.u) ^ D * (T * (1 + F.ue) + N * F.ηe) := hb.2
      _ ≤ (1 + F.u) ^ D *
          ((1 + F.ue) * (T + (2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η))) :=
        mul_le_mul_of_nonneg_left (by nlinarith [mul_nonneg hue hε0])
          (pow_nonneg (by linarith) _)
      _ ≤ (1 + F.u) ^ (D + 2 * k) *
          ((1 + F.ue) ^ (k + 1) * (T + (2 * ((k:ℝ) + 1) * N * F.ηe + 2 * (N - 1) * F.η))) :=
        mul_le_mul (pow_le_pow_right₀ (by linarith) (by omega))
          (mul_le_mul_of_nonneg_right (le_self_pow₀ (by linarith) (by omega)) (by linarith))
          (mul_nonneg (by linarith) (by linarith)) (pow_nonneg (by linarith) _)
      _ = _ := by ring
  · dsimp only
    generalize (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum = T at *
    generalize (A.length:ℝ) = N at *
    have hp1 : (1 - F.u) ^ (D + 2 * k) ≤ (1 - F.u) ^ D :=
      pow_le_pow_of_le_one (by linarith) (by linarith) (by omega)
    have hp2 : (1 - F.ue) ^ (k + 1) ≤ 1 - F.ue :=
      pow_le_of_le_one (by linarith) (by linarith) (by omega)
    have hp3 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have hp4 : 0 ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
    have hp5 : 0 ≤ (1 - F.ue) ^ (k + 1) := pow_nonneg (by linarith) _
    have c1 : (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) * T
        ≤ (1 - F.u) ^ D * (1 - F.ue) * T :=
      mul_le_mul_of_nonneg_right (mul_le_mul hp1 hp2 hp5 hp4) hTm0
    have c2 : (1 - F.u) ^ D * (N * F.ηe) ≤ N * F.ηe := by nlinarith
    have c3 := mul_le_mul_of_nonneg_left hlo hp4
    have c4 := hb.1
    nlinarith

set_option maxHeartbeats 1000000 in
theorem node_inv (F : Rounding) (D : ℕ) (hs : small F) (k : ℕ) (A B : List ℝ)
    (hA : A ≠ []) (hB : B ≠ [])
    (h1 : (((k + 1 : ℕ) : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16)
    (h2 : ((A ++ B).length:ℝ) * (F.η + F.ηe) ≤ F.u) (L R st : State_a)
    (hL : L.m = lmax A ∧ (A.length:ℝ) ≤ 2 ^ (D + k) ∧
      L.d ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) *
        ((A.map fun x => Real.exp ((x - lmax A) * (1 - F.u))).sum
          + (2 * ((k:ℝ) + 1) * (A.length:ℝ) * F.ηe + 2 * ((A.length:ℝ) - 1) * F.η)) ∧
      (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) *
        (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum
        - (3 / 2 * ((k:ℝ) + 1) * (A.length:ℝ) * F.ηe + 2 * ((A.length:ℝ) - 1) * F.η) ≤ L.d)
    (hR : R.m = lmax B ∧ (B.length:ℝ) ≤ 2 ^ (D + k) ∧
      R.d ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) *
        ((B.map fun x => Real.exp ((x - lmax B) * (1 - F.u))).sum
          + (2 * ((k:ℝ) + 1) * (B.length:ℝ) * F.ηe + 2 * ((B.length:ℝ) - 1) * F.η)) ∧
      (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) *
        (B.map fun x => Real.exp ((x - lmax B) * (1 + F.u))).sum
        - (3 / 2 * ((k:ℝ) + 1) * (B.length:ℝ) * F.ηe + 2 * ((B.length:ℝ) - 1) * F.η) ≤ R.d)
    (hm : fmerge_a F L R st) :
    st.m = lmax (A ++ B) ∧ ((A ++ B).length:ℝ) ≤ 2 ^ (D + (k + 1)) ∧
    st.d ≤ (1 + F.u) ^ (D + 2 * (k + 1)) * (1 + F.ue) ^ (k + 1 + 1) *
      (((A ++ B).map fun x => Real.exp ((x - lmax (A ++ B)) * (1 - F.u))).sum
        + (2 * (((k + 1 : ℕ):ℝ) + 1) * ((A ++ B).length:ℝ) * F.ηe
          + 2 * (((A ++ B).length:ℝ) - 1) * F.η)) ∧
    (1 - F.u) ^ (D + 2 * (k + 1)) * (1 - F.ue) ^ (k + 1 + 1) *
      ((A ++ B).map fun x => Real.exp ((x - lmax (A ++ B)) * (1 + F.u))).sum
      - (3 / 2 * (((k + 1 : ℕ):ℝ) + 1) * ((A ++ B).length:ℝ) * F.ηe
        + 2 * (((A ++ B).length:ℝ) - 1) * F.η) ≤ st.d := by
  obtain ⟨Lm, Ld⟩ := L
  obtain ⟨Rm, Rd⟩ := R
  obtain ⟨hLm, hLn, hLu, hLl⟩ := hL
  obtain ⟨hRm, hRn, hRu, hRl⟩ := hR
  obtain ⟨vm, vd, r1, r2, r3, r4, r5, r6, r7, rfl, a1, a2, a3, a4, a5, a6, a7, rfl, rfl⟩ := hm
  dsimp only at hLm hRm hLu hLl hRu hRl a1 a3 a4 a6 ⊢
  subst hLm; subst hRm
  have hu := F.hu; have hu1 := F.hu1; have hue := F.hue; have hue1 := F.hue1
  have hηe := F.hηe; have hη := F.hη; have hul := F.hul
  have hNA := len_ge_one A hA
  have hNB := len_ge_one B hB
  have hk : (0:ℝ) ≤ k := Nat.cast_nonneg _
  have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
  simp only [List.length_append, Nat.cast_add] at h2
  have h1k : ((k:ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 := by
    push_cast at h1; nlinarith
  have h2A : (A.length:ℝ) * (F.η + F.ηe) ≤ F.u := by
    nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ (B.length:ℝ)) (by linarith : 0 ≤ F.η + F.ηe)]
  have h2B : (B.length:ℝ) * (F.η + F.ηe) ≤ F.u := by
    nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ (A.length:ℝ)) (by linarith : 0 ≤ F.η + F.ηe)]
  have hTA0 := sm_nonneg (fun x => Real.exp ((x - lmax A) * (1 - F.u)))
    (fun _ => (Real.exp_pos _).le) A
  have hTB0 := sm_nonneg (fun x => Real.exp ((x - lmax B) * (1 - F.u)))
    (fun _ => (Real.exp_pos _).le) B
  have hTA := sm_le_len (lmax A) (1 - F.u) (by linarith) A (fun x hx => le_lmax hx)
  have hTB := sm_le_len (lmax B) (1 - F.u) (by linarith) B (fun x hx => le_lmax hx)
  have hTA1 := sm_ge_one (lmax A) (1 + F.u) A (lmax_mem hA)
  have hTB1 := sm_ge_one (lmax B) (1 + F.u) B (lmax_mem hB)
  obtain ⟨cA1, cA2, cA3, cA4, cA5, cA6, cA7⟩ :=
    crude F hs k D _ _ _ _ hNA h1k h2A hTA0 hTA hTA1 hLu hLl
  obtain ⟨cB1, cB2, cB3, cB4, cB5, cB6, cB7⟩ :=
    crude F hs k D _ _ _ _ hNB h1k h2B hTB0 hTB hTB1 hRu hRl
  have sAu := sm_shift (lmax A) (max (lmax A) (lmax B)) (1 - F.u) A
  have sBu := sm_shift (lmax B) (max (lmax A) (lmax B)) (1 - F.u) B
  have sAl := sm_shift (lmax A) (max (lmax A) (lmax B)) (1 + F.u) A
  have sBl := sm_shift (lmax B) (max (lmax A) (lmax B)) (1 + F.u) B
  have smax := lmax_append hA hB
  refine ⟨smax.symm, ?_, ?_, ?_⟩
  · rw [List.length_append]; push_cast
    have : (2:ℝ) ^ (D + (k + 1)) = 2 ^ (D + k) * 2 := by ring
    rw [this]; linarith
  · have hm := merge_up F cA1 cB1 hLu hRu cA6 hTA0 hTB0 cA4 cB4 cA3 cB3 a1 a2 a3 a4 a5 a6 a7
    rw [sAu, sBu] at hm
    refine le_of_le_of_eq hm ?_
    rw [smax, List.map_append, List.sum_append, List.length_append]
    push_cast; ring
  · have hpos : 0 ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) * (1 - F.ue) * (1 - F.u) *
        ((A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum
            * Real.exp ((lmax A - max (lmax A) (lmax B)) * (1 + F.u))
          + (B.map fun x => Real.exp ((x - lmax B) * (1 + F.u))).sum
            * Real.exp ((lmax B - max (lmax A) (lmax B)) * (1 + F.u)))
        - (3 / 2 * ((k:ℝ) + 1) * (A.length:ℝ) * F.ηe + 2 * ((A.length:ℝ) - 1) * F.η
          + (3 / 2 * ((k:ℝ) + 1) * (B.length:ℝ) * F.ηe + 2 * ((B.length:ℝ) - 1) * F.η)
          + 3 / 2 * ((A.length:ℝ) + (B.length:ℝ)) * F.ηe + 2 * F.η) := by
      rw [sAl, sBl]
      have hT1 := sm_ge_one (lmax (A ++ B)) (1 + F.u) (A ++ B) (lmax_mem (by simp [hA]))
      rw [smax, List.map_append, List.sum_append] at hT1
      have hg := gfact F.u F.ue hu hu1.le hue hue1.le (D + 2 * k + 1) (k + 2)
      have e : (1 - F.u) ^ (D + 2 * k + 1) * (1 - F.ue) ^ (k + 2)
          = (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) * (1 - F.ue) * (1 - F.u) := by ring
      rw [e] at hg; push_cast at hg
      have hgK0 : 0 ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) * (1 - F.ue) * (1 - F.u) :=
        mul_nonneg (mul_nonneg cA7 (by linarith)) (by linarith)
      obtain ⟨s1, s2, s3, s4, s5, s6⟩ :=
        smf F hs (k + 1) D ((A.length:ℝ) + (B.length:ℝ)) (by linarith) h1 h2
      push_cast at s2 s3
      have hmm := mul_le_mul_of_nonneg_left hT1 hgK0
      obtain ⟨gK, hgK⟩ : ∃ gK, gK
          = (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) * (1 - F.ue) * (1 - F.u) := ⟨_, rfl⟩
      rw [← hgK] at hg hmm ⊢
      have hg78 : 7 / 8 ≤ gK := by linarith
      have hεt : 3 / 2 * ((k:ℝ) + 1) * (A.length:ℝ) * F.ηe + 2 * ((A.length:ℝ) - 1) * F.η
          + (3 / 2 * ((k:ℝ) + 1) * (B.length:ℝ) * F.ηe + 2 * ((B.length:ℝ) - 1) * F.η)
          + 3 / 2 * ((A.length:ℝ) + (B.length:ℝ)) * F.ηe + 2 * F.η ≤ 7 / 8 := by
        linarith
      linarith
    have hm := merge_lo F cA1 cB1 cA2 cB2 hLl hRl cA5 cB5 (by linarith) (by linarith)
      a1 a2 a3 a4 a5 a6 a7 hpos
    rw [sAl, sBl] at hm
    refine le_of_eq_of_le ?_ hm
    rw [smax, List.map_append, List.sum_append, List.length_append]
    push_cast; ring

theorem inv (F : Rounding) (D : ℕ) (hs : small F) : ∀ (t : Tree ℝ) (k : ℕ), t.depth ≤ k →
    (∀ b ∈ t.leaves, b ≠ []) → ((k:ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    (t.flat.length:ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ st, Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    st.m = lmax t.flat ∧ (t.flat.length:ℝ) ≤ 2 ^ (D + k) ∧
    st.d ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue) ^ (k + 1) *
      ((t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum
        + (2 * ((k:ℝ) + 1) * (t.flat.length:ℝ) * F.ηe
          + 2 * ((t.flat.length:ℝ) - 1) * F.η)) ∧
    (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) *
      (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 + F.u))).sum
      - (3 / 2 * ((k:ℝ) + 1) * (t.flat.length:ℝ) * F.ηe
        + 2 * ((t.flat.length:ℝ) - 1) * F.η) ≤ st.d := by
  intro t
  induction t with
  | leaf b =>
    intro k _ hlv _ _ st hev
    cases hev with
    | leaf h => exact leaf_inv F D k b (hlv b (by simp [Tree.leaves])) st h
  | node l r ihl ihr =>
    intro k hk hlv h1 h2 st hev
    cases hev with
    | node hl hr hm =>
      simp only [Tree.depth] at hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have hlvl : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hlv b (by simp [Tree.leaves, hb])
      have hlvr : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hlv b (by simp [Tree.leaves, hb])
      have hA := flat_ne l hlvl
      have hB := flat_ne r hlvr
      have hNA := len_ge_one _ hA
      have hNB := len_ge_one _ hB
      have hu := F.hu; have hue := F.hue; have hul := F.hul
      have hηe := F.hηe; have hη := F.hη
      have hk' : (0:ℝ) ≤ k' := Nat.cast_nonneg _
      have hD : (0:ℝ) ≤ D := Nat.cast_nonneg _
      have h1' : ((k':ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 := by
        push_cast at h1; nlinarith
      have h2' : ((l.flat.length:ℝ) + (r.flat.length:ℝ)) * (F.η + F.ηe) ≤ F.u := by
        simpa [Tree.flat] using h2
      have h2l : (l.flat.length:ℝ) * (F.η + F.ηe) ≤ F.u := by
        nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ (r.flat.length:ℝ))
          (by linarith : 0 ≤ F.η + F.ηe)]
      have h2r : (r.flat.length:ℝ) * (F.η + F.ηe) ≤ F.u := by
        nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ (l.flat.length:ℝ))
          (by linarith : 0 ≤ F.η + F.ηe)]
      exact node_inv F D hs k' l.flat r.flat hA hB h1 h2 _ _ st
        (ihl k' (by omega) hlvl h1' h2l _ hl) (ihr k' (by omega) hlvr h1' h2r _ hr) hm

set_option maxHeartbeats 2000000 in
theorem fp_bound_aux : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((((101 : ℝ) / 100) * ((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ))) * F.u) + (((101 : ℝ) / 100) * (t.depth : ℝ) * F.ue) + (((101 : ℝ) / 100) * F.ue) + (((101 : ℝ) / 100) * (wmom 1 1 (lmax X) X) * F.u) + ((2 : ℝ) * (wmom 1 2 (lmax X) X) * (F.u ^ 2)) + ((2 : ℝ) * (X.length : ℝ) * F.ηe) + ((2 : ℝ) * (X.length : ℝ) * (t.depth : ℝ) * F.ηe) + ((4 : ℝ) * (X.length : ℝ) * F.η)) := by
  intro F D lo hi X hX _ hs hn t ht hlv hdep st hev
  subst ht
  obtain ⟨hm, hlen, hup, hlo⟩ := inv F D hs t t.depth le_rfl hlv hdep hn st hev
  have hN := len_ge_one _ hX
  have hu := F.hu; have hu1 := F.hu1; have hue := F.hue; have hue1 := F.hue1
  have hηe := F.hηe; have hη := F.hη
  obtain ⟨s1, s2, s3, s4, s5, s6⟩ := smf F hs t.depth D _ hN hdep hn
  obtain ⟨su, sue, -, -, -⟩ := hs
  have hk : (0:ℝ) ≤ (t.depth:ℝ) := Nat.cast_nonneg _
  have hD : (0:ℝ) ≤ (D:ℝ) := Nat.cast_nonneg _
  have hSg := sum_exp_pos _ hX
  have hMmem := lmax_mem hX
  have hSgM : Real.exp (lmax t.flat) ≤ (t.flat.map Real.exp).sum :=
    List.single_le_sum (fun y hy => by
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp hy
      exact (Real.exp_pos x).le) _ (List.mem_map_of_mem hMmem)
  have hS1 : 1 ≤ (t.flat.map Real.exp).sum * Real.exp (-lmax t.flat) := by
    have := mul_le_mul_of_nonneg_right hSgM (Real.exp_pos (-lmax t.flat)).le
    rwa [← Real.exp_add, add_neg_cancel, Real.exp_zero] at this
  have hW1 := wmom_nonneg 1 1 (lmax t.flat) t.flat hX
  have hW2 := wmom_nonneg 1 2 (lmax t.flat) t.flat hX
  have hTp := tplus F.u hu su (D + t.depth) t.flat hX hlen (by push_cast; linarith)
  have hTm := tminus F.u t.flat hX
  have hTm1 := sm_ge_one (lmax t.flat) (1 + F.u) t.flat hMmem
  have hTp0 := sm_nonneg (fun x => Real.exp ((x - lmax t.flat) * (1 - F.u)))
    (fun _ => (Real.exp_pos _).le) t.flat
  have hG := Gexp F.u F.ue hu hue (D + 2 * t.depth) (t.depth + 1)
  have hg := gexp F.u F.ue hu (by linarith) hue sue (D + 2 * t.depth) (t.depth + 1)
  have hg78 := gfact F.u F.ue hu hu1.le hue hue1.le (D + 2 * t.depth) (t.depth + 1)
  have hg0 : 0 ≤ (1 - F.u) ^ (D + 2 * t.depth) * (1 - F.ue) ^ (t.depth + 1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  push_cast at hTp hG hg hg78
  have hz : znorm st = st.d * Real.exp (lmax t.flat) := by
    unfold znorm; rw [hm, one_div_div, zero_sub, Real.exp_neg, div_inv_eq_mul]
  rw [hz]
  have hEM : Real.exp (-lmax t.flat) * Real.exp (lmax t.flat) = 1 := by
    rw [← Real.exp_add]; simp
  have hE0 := Real.exp_pos (lmax t.flat)
  generalize (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue) ^ (t.depth + 1) = G at *
  generalize (1 - F.u) ^ (D + 2 * t.depth) * (1 - F.ue) ^ (t.depth + 1) = g at *
  generalize (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 - F.u))).sum = Tp at *
  generalize (t.flat.map fun x => Real.exp ((x - lmax t.flat) * (1 + F.u))).sum = Tm at *
  generalize wmom 1 1 (lmax t.flat) t.flat = W1 at *
  generalize wmom 1 2 (lmax t.flat) t.flat = W2 at *
  generalize Real.exp (-lmax t.flat) = EM at *
  generalize Real.exp (lmax t.flat) = E at *
  generalize (t.flat.map Real.exp).sum = Sg at *
  generalize (t.flat.length:ℝ) = N at *
  generalize (t.depth:ℝ) = k at *
  have hkN : 0 ≤ (k + 1) * N * F.ηe := by linarith [mul_nonneg hk s5]
  have hNη : 0 ≤ (N - 1) * F.η := mul_nonneg (by linarith) hη
  obtain ⟨P, hP⟩ : ∃ P, P = ((D:ℝ) + 2 * k) * F.u + (k + 1) * F.ue := ⟨_, rfl⟩
  obtain ⟨εp, hεp⟩ : ∃ εp, εp = 2 * (k + 1) * N * F.ηe + 2 * (N - 1) * F.η := ⟨_, rfl⟩
  obtain ⟨εm, hεm⟩ : ∃ εm, εm = 3 / 2 * (k + 1) * N * F.ηe + 2 * (N - 1) * F.η := ⟨_, rfl⟩
  obtain ⟨R, hR⟩ : ∃ R, R = F.u * W1 + F.u ^ 2 * W2 + ((D:ℝ) + k) * F.u / 100 + εp :=
    ⟨_, rfl⟩
  rw [← hP] at hG hg hg78 s2
  rw [← hεp] at hup
  rw [← hεm] at hlo
  have hεp0 : 0 ≤ εp := by rw [hεp]; linarith
  have hεm0 : 0 ≤ εm := by rw [hεm]; linarith
  have hεm18 : εm ≤ 1 / 8 := by rw [hεm]; linarith
  obtain ⟨S, hSd⟩ : ∃ S, S = Sg * EM := ⟨_, rfl⟩
  rw [← hSd] at hS1 hTp hTm
  have hSE : S * E = Sg := by rw [hSd, mul_assoc, hEM, mul_one]
  have hS0 : 0 ≤ S := by linarith
  have hU : st.d ≤ S * Real.exp (P + R) := by
    have hju : 0 ≤ ((D:ℝ) + k) * F.u / 100 :=
      div_nonneg (mul_nonneg (by linarith) hu) (by norm_num)
    have e1 : Tp + εp ≤ S * (1 + R) := by
      rw [hR]
      nlinarith [mul_nonneg (sub_nonneg.mpr hS1) (add_nonneg hju hεp0)]
    have e2 : 1 + R ≤ Real.exp R := by linarith [Real.add_one_le_exp R]
    calc st.d ≤ G * (Tp + εp) := hup
      _ ≤ Real.exp P * (S * Real.exp R) :=
        mul_le_mul hG (e1.trans (mul_le_mul_of_nonneg_left e2 hS0)) (by linarith)
          (Real.exp_pos _).le
      _ = _ := by rw [Real.exp_add]; ring
  have hL : S * Real.exp (-(F.u * W1 + 101 / 100 * P + 4 / 3 * εm)) ≤ st.d := by
    have e1 := lemB εm hεm0 hεm18
    have hgT : 7 / 8 ≤ g * Tm := by nlinarith [mul_le_mul_of_nonneg_left hTm1 hg0]
    have hY0 : 0 ≤ S * Real.exp (-(F.u * W1)) := mul_nonneg hS0 (Real.exp_pos _).le
    have e2 : S * Real.exp (-(F.u * W1)) * g * (1 - 8 / 7 * εm) ≤ g * Tm - εm := by
      have a : g * Tm * (1 - 8 / 7 * εm) ≤ g * Tm - εm := by
        nlinarith [mul_nonneg (sub_nonneg.mpr hgT) hεm0]
      have b : S * Real.exp (-(F.u * W1)) * g * (1 - 8 / 7 * εm)
          ≤ Tm * g * (1 - 8 / 7 * εm) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hTm hg0) (by linarith)
      linarith
    calc S * Real.exp (-(F.u * W1 + 101 / 100 * P + 4 / 3 * εm))
        = S * Real.exp (-(F.u * W1)) * Real.exp (-(101 / 100 * P))
            * Real.exp (-(4 / 3 * εm)) := by
          rw [show -(F.u * W1 + 101 / 100 * P + 4 / 3 * εm)
            = -(F.u * W1) + -(101 / 100 * P) + -(4 / 3 * εm) by ring,
            Real.exp_add, Real.exp_add]; ring
      _ ≤ S * Real.exp (-(F.u * W1)) * g * (1 - 8 / 7 * εm) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hg hY0) e1 (Real.exp_pos _).le
            (mul_nonneg hY0 hg0)
      _ ≤ g * Tm - εm := e2
      _ ≤ st.d := hlo
  have hU' : st.d * E ≤ Sg * Real.exp (P + R) := by
    calc st.d * E ≤ S * Real.exp (P + R) * E := mul_le_mul_of_nonneg_right hU hE0.le
      _ = S * E * Real.exp (P + R) := by ring
      _ = _ := by rw [hSE]
  have hL' : Sg * Real.exp (-(F.u * W1 + 101 / 100 * P + 4 / 3 * εm)) ≤ st.d * E := by
    calc Sg * Real.exp (-(F.u * W1 + 101 / 100 * P + 4 / 3 * εm))
        = S * Real.exp (-(F.u * W1 + 101 / 100 * P + 4 / 3 * εm)) * E := by
          rw [← hSE]; ring
      _ ≤ st.d * E := mul_le_mul_of_nonneg_right hL hE0.le
  have hWu := mul_nonneg hW1 hu
  have hWu2 := mul_nonneg hW2 (sq_nonneg F.u)
  have hku := mul_nonneg hk hu
  have hkue := mul_nonneg hk hue
  refine (logsand _ _ _ _ hSg hL' hU').trans (max_le ?_ ?_)
  · rw [hP, hεm]; linarith
  · rw [hR, hP, hεp]; linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((((101 : ℝ) / 100) * ((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ))) * F.u) + (((101 : ℝ) / 100) * (t.depth : ℝ) * F.ue) + (((101 : ℝ) / 100) * F.ue) + (((101 : ℝ) / 100) * (wmom 1 1 (lmax X) X) * F.u) + ((2 : ℝ) * (wmom 1 2 (lmax X) X) * (F.u ^ 2)) + ((2 : ℝ) * (X.length : ℝ) * F.ηe) + ((2 : ℝ) * (X.length : ℝ) * (t.depth : ℝ) * F.ηe) + ((4 : ℝ) * (X.length : ℝ) * F.η)) := by
  exact fp_bound_aux

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
