import FPStatements

namespace Discovery.FP.FA4Loop

open Discovery

-- helper lemmas here

lemma sum_lin_le (l : List ℝ) (f g h : ℝ → ℝ) (a b c : ℝ)
    (H : ∀ x ∈ l, f x ≤ a * g x + b * h x + c) :
    (l.map f).sum ≤ a * (l.map g).sum + b * (l.map h).sum + c * (l.length : ℝ) := by
  induction l with
  | nil => simp
  | cons x l ih =>
    have h1 := H x (by simp)
    have h2 := ih (fun y hy => H y (by simp [hy]))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    linarith

lemma sum_lin_ge (l : List ℝ) (f g h : ℝ → ℝ) (a b c : ℝ)
    (H : ∀ x ∈ l, a * g x + b * h x + c ≤ f x) :
    a * (l.map g).sum + b * (l.map h).sum + c * (l.length : ℝ) ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    have h1 := H x (by simp)
    have h2 := ih (fun y hy => H y (by simp [hy]))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    linarith

lemma sum_shift (l : List ℝ) (c m L : ℝ) :
    Real.exp (-c * (L - m)) * (l.map fun x => Real.exp (-c * (m - x))).sum
      = (l.map fun x => Real.exp (-c * (L - x))).sum := by
  rw [← List.sum_map_mul_left]
  congr 1
  apply List.map_congr_left
  intro x _
  rw [← Real.exp_add]; congr 1; ring

lemma one_le_sum_exp (l : List ℝ) (c m : ℝ) (hm : m ∈ l) :
    1 ≤ (l.map fun x => Real.exp (-c * (m - x))).sum := by
  have h := List.single_le_sum (l := l.map fun x => Real.exp (-c * (m - x)))
    (fun y hy => by
      obtain ⟨x, _, rfl⟩ := List.mem_map.1 hy
      exact (Real.exp_pos _).le)
    (Real.exp (-c * (m - m))) (List.mem_map.2 ⟨m, hm, rfl⟩)
  simpa using h

lemma exp_le_sum (l : List ℝ) (m : ℝ) (hm : m ∈ l) : Real.exp m ≤ (l.map Real.exp).sum :=
  List.single_le_sum (fun y hy => by
      obtain ⟨x, _, rfl⟩ := List.mem_map.1 hy
      exact (Real.exp_pos _).le) _ (List.mem_map.2 ⟨m, hm, rfl⟩)

lemma sum_exp_nonneg (l : List ℝ) (f : ℝ → ℝ) : 0 ≤ (l.map fun x => Real.exp (f x)).sum :=
  List.sum_nonneg (fun y hy => by
    obtain ⟨x, _, rfl⟩ := List.mem_map.1 hy
    exact (Real.exp_pos _).le)

lemma exp_neg_le (y c : ℝ) (hc : 0 ≤ c) (h : 1 ≤ c * (1 + y)) : Real.exp (-y) ≤ c := by
  have h1 : Real.exp (-y) * Real.exp y = 1 := by rw [← Real.exp_add]; simp
  have h2 : 1 ≤ c * Real.exp y := by
    have := mul_le_mul_of_nonneg_left (Real.add_one_le_exp y) hc
    linarith
  have h3 := mul_le_mul_of_nonneg_left h2 (Real.exp_pos (-y)).le
  have h4 : Real.exp (-y) * (c * Real.exp y) = c * (Real.exp (-y) * Real.exp y) := by ring
  rw [h4, h1] at h3
  linarith

lemma exp_eighth : Real.exp (1 / 8) ≤ 8 / 7 := by
  have := exp_neg_le (-(1 / 8)) (8 / 7) (by norm_num) (by norm_num)
  rwa [neg_neg] at this

lemma exp_sixteenth : Real.exp (1 / 16) ≤ 16 / 15 := by
  have := exp_neg_le (-(1 / 16)) (16 / 15) (by norm_num) (by norm_num)
  rwa [neg_neg] at this

lemma pow_le_exp (x : ℝ) (hx : 0 ≤ x) (n : ℕ) : (1 + x) ^ n ≤ Real.exp ((n : ℝ) * x) := by
  rw [Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp x]) n

lemma exp_le_pow (x : ℝ) (hx : 0 ≤ x) (hx2 : x ≤ 1 / 2) (n : ℕ) :
    Real.exp (-((n : ℝ) * (x + 2 * x ^ 2))) ≤ (1 - x) ^ n := by
  have h : Real.exp (-(x + 2 * x ^ 2)) ≤ 1 - x := by
    apply exp_neg_le _ _ (by linarith)
    nlinarith [mul_nonneg (mul_nonneg hx hx) (sub_nonneg.2 hx2)]
  rw [show -((n : ℝ) * (x + 2 * x ^ 2)) = (n : ℝ) * (-(x + 2 * x ^ 2)) by ring, Real.exp_nat_mul]
  exact pow_le_pow_left₀ (Real.exp_pos _).le h n

lemma bern (x : ℝ) (hx1 : x ≤ 1) (n : ℕ) : 1 - (n : ℝ) * x ≤ (1 - x) ^ n := by
  have := one_add_mul_le_pow (show (-2 : ℝ) ≤ -x by linarith) n
  rw [← sub_eq_add_neg] at this
  linarith

lemma exp4 (a b c d : ℝ) :
    Real.exp (a + b + c + d) = Real.exp a * Real.exp b * Real.exp c * Real.exp d := by
  rw [Real.exp_add, Real.exp_add, Real.exp_add]

lemma exp5 (a b c d e : ℝ) :
    Real.exp (a + b + c + d + e)
      = Real.exp a * Real.exp b * Real.exp c * Real.exp d * Real.exp e := by
  rw [Real.exp_add, Real.exp_add, Real.exp_add, Real.exp_add]

lemma kfacts (u ue k0 : ℝ) (D j : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hj : (j : ℝ) ≤ k0)
    (hK : (k0 + 1 + D) * (u + ue) ≤ 1 / 16) :
    (j : ℝ) * u ≤ 1 / 16 ∧ ((D + 2 * j : ℕ) : ℝ) * u + ((j + 1 : ℕ) : ℝ) * ue ≤ 1 / 8 := by
  have h1 : 0 ≤ (k0 - j) * (u + ue) := mul_nonneg (by linarith) (by linarith)
  have h2 : 0 ≤ (j : ℝ) * u := by positivity
  have h3 : 0 ≤ (D : ℝ) * u := by positivity
  have h4 : 0 ≤ (j : ℝ) * ue := by positivity
  have h5 : 0 ≤ (D : ℝ) * ue := by positivity
  push_cast
  constructor <;> nlinarith

lemma nXeta (u η ηe tau n0 nX : ℝ) (hη : 0 ≤ η) (hηe : 0 ≤ ηe) (h0 : 0 ≤ tau)
    (hN : n0 * Real.exp tau * (η + ηe) ≤ u) (hn0 : 0 ≤ nX) (hn : nX ≤ n0) : nX * ηe ≤ u := by
  have e1 : 1 ≤ Real.exp tau := Real.one_le_exp h0
  have h1 : nX * ηe ≤ n0 * ηe := mul_le_mul_of_nonneg_right hn hηe
  have h2 : n0 * ηe * 1 ≤ n0 * ηe * Real.exp tau :=
    mul_le_mul_of_nonneg_left e1 (mul_nonneg (by linarith) hηe)
  have h3 : 0 ≤ n0 * Real.exp tau * η :=
    mul_nonneg (mul_nonneg (by linarith) (Real.exp_pos _).le) hη
  nlinarith

/-- The running sum is at most `4/3 · n e^τ`, so one rescale costs at most `4/3 u` absolutely. -/
lemma dbound (u ue η ηe tau n0 k0 : ℝ) (D j : ℕ) (S nX d : ℝ)
    (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (h0 : 0 ≤ tau) (hut : u * tau ≤ 1 / 16)
    (hN : n0 * Real.exp tau * (η + ηe) ≤ u) (hK : (k0 + 1 + D) * (u + ue) ≤ 1 / 16)
    (hj : (j : ℝ) ≤ k0) (hn1 : 1 ≤ nX) (hn : nX ≤ n0) (hS0 : 0 ≤ S)
    (hS : S ≤ nX * Real.exp ((1 - u) * tau))
    (hd : d ≤ (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) *
      (Real.exp (2 * u * tau) * S + nX * ηe + 4 / 3 * j * u)) :
    d * ηe + η ≤ 4 / 3 * u := by
  obtain ⟨hju, hK2⟩ := kfacts u ue k0 D j hu hue hj hK
  have e1 : 1 ≤ Real.exp tau := Real.one_le_exp h0
  have hn0 : 0 ≤ n0 := by linarith
  have hnX0 : 0 ≤ nX := by linarith
  have hN1 : 1 ≤ n0 * Real.exp tau := by nlinarith
  have hA : (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) ≤ 8 / 7 := by
    have a1 := pow_le_exp u hu (D + 2 * j)
    have a2 := pow_le_exp ue hue (j + 1)
    have a3 : (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) ≤
        Real.exp (((D + 2 * j : ℕ) : ℝ) * u) * Real.exp (((j + 1 : ℕ) : ℝ) * ue) :=
      mul_le_mul a1 a2 (by positivity) (Real.exp_pos _).le
    rw [← Real.exp_add] at a3
    exact a3.trans ((Real.exp_le_exp.2 hK2).trans exp_eighth)
  have hES : Real.exp (2 * u * tau) * S ≤ n0 * Real.exp tau * (16 / 15) := by
    have b1 : Real.exp (2 * u * tau) * S ≤
        Real.exp (2 * u * tau) * (nX * Real.exp ((1 - u) * tau)) :=
      mul_le_mul_of_nonneg_left hS (Real.exp_pos _).le
    have b0 : Real.exp (2 * u * tau) * Real.exp ((1 - u) * tau)
        = Real.exp tau * Real.exp (u * tau) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have b2 : Real.exp (2 * u * tau) * (nX * Real.exp ((1 - u) * tau))
        = nX * (Real.exp tau * Real.exp (u * tau)) := by
      rw [← b0]; ring
    have b3 : Real.exp (u * tau) ≤ 16 / 15 := (Real.exp_le_exp.2 hut).trans exp_sixteenth
    have b4 : nX * (Real.exp tau * Real.exp (u * tau)) ≤ n0 * (Real.exp tau * (16 / 15)) :=
      mul_le_mul hn (mul_le_mul_of_nonneg_left b3 (Real.exp_pos _).le) (by positivity) hn0
    linarith
  have hE1 : nX * ηe ≤ u := nXeta u η ηe tau n0 nX hη hηe h0 hN hnX0 hn
  have hE2 : 4 / 3 * (j : ℝ) * u ≤ 1 / 12 := by linarith
  have hbr0 : 0 ≤ Real.exp (2 * u * tau) * S + nX * ηe + 4 / 3 * j * u := by positivity
  set N := n0 * Real.exp tau with hNdef
  have hbr : Real.exp (2 * u * tau) * S + nX * ηe + 4 / 3 * j * u
      ≤ N * (16 / 15) + 1 / 256 + 1 / 12 := by linarith
  have hd2 : d ≤ 8 / 7 * (N * (16 / 15) + 1 / 256 + 1 / 12) :=
    hd.trans (mul_le_mul hA hbr hbr0 (by norm_num))
  have hd3 : d ≤ 4 / 3 * N := by linarith
  have t1 : d * ηe ≤ 4 / 3 * N * ηe := mul_le_mul_of_nonneg_right hd3 hηe
  have t2 : η ≤ 4 / 3 * N * η := by nlinarith
  have t3 : 4 / 3 * N * (η + ηe) ≤ 4 / 3 * u := by linarith
  linarith

/-- The main part of the lower bound stays above `49/64`, the absolute part below `1/256 + 1/12`. -/
lemma lowpos (u ue η ηe tau n0 k0 : ℝ) (D j : ℕ) (S nX : ℝ)
    (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue) (hue' : ue ≤ 1 / 64)
    (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (h0 : 0 ≤ tau) (hut : u * tau ≤ 1 / 16)
    (hN : n0 * Real.exp tau * (η + ηe) ≤ u) (hK : (k0 + 1 + D) * (u + ue) ≤ 1 / 16)
    (hj : (j : ℝ) ≤ k0) (hn0 : 0 ≤ nX) (hn : nX ≤ n0) (hS : 1 ≤ S) :
    49 / 64 ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) * (Real.exp (-(2 * u * tau)) * S) ∧
      nX * ηe + 4 / 3 * j * u ≤ 1 / 256 + 1 / 12 := by
  obtain ⟨hju, hK2⟩ := kfacts u ue k0 D j hu hue hj hK
  have hE1 : nX * ηe ≤ u := nXeta u η ηe tau n0 nX hη hηe h0 hN hn0 hn
  refine ⟨?_, by linarith⟩
  have b1 := bern u (by linarith) (D + 2 * j)
  have b2 := bern ue (by linarith) (j + 1)
  have ha : 0 ≤ ((D + 2 * j : ℕ) : ℝ) * u := by positivity
  have hb : 0 ≤ ((j + 1 : ℕ) : ℝ) * ue := by positivity
  have b3 : (1 - ((D + 2 * j : ℕ) : ℝ) * u) * (1 - ((j + 1 : ℕ) : ℝ) * ue)
      ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) :=
    mul_le_mul b1 b2 (by linarith) (pow_nonneg (by linarith) _)
  have b4 : 7 / 8 ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) := by
    nlinarith [mul_nonneg ha hb]
  have b5 : 7 / 8 ≤ Real.exp (-(2 * u * tau)) := by
    have := Real.add_one_le_exp (-(2 * u * tau))
    linarith
  have b6 : 7 / 8 ≤ Real.exp (-(2 * u * tau)) * S := by
    nlinarith [Real.exp_pos (-(2 * u * tau))]
  have := mul_le_mul b4 b6 (by norm_num) (by linarith)
  linarith

/-- The second-order term of the data error: one element costs at most `u²`. -/
lemma R1 (u g : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hg : 0 ≤ g) :
    Real.exp (-(1 - u) * g) ≤ Real.exp (-g) * (1 + u * g) + u ^ 2 := by
  have ht : 0 ≤ u * g := mul_nonneg hu hg
  have hE1 : Real.exp (u * g) * Real.exp (-(u * g)) = 1 := by rw [← Real.exp_add]; simp
  have h0 : Real.exp (u * g) ≤ 1 + u * g * Real.exp (u * g) := by
    have := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-(u * g))) (Real.exp_pos (u * g)).le
    linarith
  have h1 : Real.exp (u * g) ≤ 1 + u * g + (u * g) ^ 2 * Real.exp (u * g) := by
    have := mul_le_mul_of_nonneg_left h0 ht
    linarith
  have hprod : Real.exp (-(1 - u) * g) = Real.exp (-g) * Real.exp (u * g) := by
    rw [← Real.exp_add]; congr 1; ring
  have hz : 0 ≤ (1 - u) * g / 2 := by
    have : 0 ≤ (1 - u) * g := mul_nonneg (by linarith) hg
    linarith
  have h2 : g ≤ Real.exp ((1 - u) * g / 2) := by
    have q := Real.quadratic_le_exp_of_nonneg hz
    have : 0 ≤ u * g := ht
    nlinarith [sq_nonneg ((1 - u) * g / 2 - 7 / 5), mul_nonneg hg (sub_nonneg.2 hu')]
  have h3 : g ^ 2 ≤ Real.exp ((1 - u) * g) := by
    have e : Real.exp ((1 - u) * g) = Real.exp ((1 - u) * g / 2) * Real.exp ((1 - u) * g / 2) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [e]
    nlinarith
  have hEy : Real.exp ((1 - u) * g) * (Real.exp (-g) * Real.exp (u * g)) = 1 := by
    rw [← Real.exp_add, ← Real.exp_add]
    have : (1 - u) * g + (-g + u * g) = 0 := by ring
    rw [this, Real.exp_zero]
  have hpp : 0 ≤ Real.exp (-g) * Real.exp (u * g) := by positivity
  have k1 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (-g)).le
  have k2 := mul_le_mul_of_nonneg_right h3 hpp
  have k3 := mul_le_mul_of_nonneg_left k2 (sq_nonneg u)
  rw [hprod]
  nlinarith

/-- One step of the loop, upper side, in real numbers. -/
lemma combU (u ue : ℝ) (D j : ℕ) (T1 T2 T3 c d1 w d' δ : ℝ) (hu : 0 ≤ u) (hu1 : u < 1)
    (hue : 0 ≤ ue) (hT1 : 0 ≤ T1) (hT2 : 0 ≤ T2) (hT3 : 0 ≤ T3) (hc : 0 ≤ c)
    (hd1 : d1 ≤ (1 + u) * (1 + ue) * ((1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) * T1)
      + (1 + u) * c)
    (hw : w ≤ (1 + u) ^ D * ((1 + ue) * T2 + T3)) (hδ : |δ| ≤ u)
    (hd : d' = (d1 + w) * (1 + δ)) :
    d' ≤ (1 + u) ^ (D + 2 * (j + 1)) * (1 + ue) ^ (j + 1 + 1) * (T1 + T2 + T3 + c) := by
  have e1 : (1 + u) ^ (D + 2 * (j + 1)) = (1 + u) ^ D * ((1 + u) ^ j) ^ 2 * (1 + u) ^ 2 := by ring
  have e2 : (1 + ue) ^ (j + 1 + 1) = (1 + ue) ^ j * (1 + ue) ^ 2 := by ring
  have e3 : (1 + u) ^ (D + 2 * j) = (1 + u) ^ D * ((1 + u) ^ j) ^ 2 := by ring
  have e4 : (1 + ue) ^ (j + 1) = (1 + ue) ^ j * (1 + ue) := by ring
  rw [e3, e4] at hd1
  rw [e1, e2]
  have hp : 1 ≤ (1 + u) ^ D := one_le_pow₀ (by linarith)
  have ha : 1 ≤ (1 + u) ^ j := one_le_pow₀ (by linarith)
  have hb : 1 ≤ (1 + ue) ^ j := one_le_pow₀ (by linarith)
  generalize (1 + u) ^ D = p at *
  generalize (1 + u) ^ j = a at *
  generalize (1 + ue) ^ j = b at *
  have hp0 : 0 ≤ p := by linarith
  have ha0 : 0 ≤ a := by linarith
  have hb0 : 0 ≤ b := by linarith
  have ha2 : 1 ≤ a ^ 2 := one_le_pow₀ ha
  have hab : 1 ≤ a ^ 2 * b := one_le_mul_of_one_le_of_one_le ha2 hb
  have hue1 : (1 : ℝ) ≤ 1 + ue := by linarith
  have hu1' : (1 : ℝ) ≤ 1 + u := by linarith
  have g1 : 1 ≤ p * a ^ 2 * (1 + ue) ^ 2 * b := by
    have := one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le hp hab)
      (one_le_pow₀ hue1 (n := 2))
    linarith
  have g2 : 1 ≤ a ^ 2 * (1 + u) * (1 + ue) * b := by
    have := one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le hab hu1') hue1
    linarith
  have g3 : 1 ≤ a ^ 2 * (1 + u) * (1 + ue) ^ 2 * b := by
    have := one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le hab hu1')
      (one_le_pow₀ hue1 (n := 2))
    linarith
  have n1 : 0 ≤ (1 + u) ^ 2 * c * (p * a ^ 2 * (1 + ue) ^ 2 * b - 1) :=
    mul_nonneg (by positivity) (by linarith)
  have n2 : 0 ≤ (1 + u) * p * (1 + ue) * T2 * (a ^ 2 * (1 + u) * (1 + ue) * b - 1) :=
    mul_nonneg (by positivity) (by linarith)
  have n3 : 0 ≤ (1 + u) * p * T3 * (a ^ 2 * (1 + u) * (1 + ue) ^ 2 * b - 1) :=
    mul_nonneg (by positivity) (by linarith)
  have hY0 : 0 ≤ (1 + u) * (1 + ue) * (p * a ^ 2 * (b * (1 + ue)) * T1) + (1 + u) * c
      + p * ((1 + ue) * T2 + T3) := by positivity
  have hy : d1 + w ≤ (1 + u) * (1 + ue) * (p * a ^ 2 * (b * (1 + ue)) * T1) + (1 + u) * c
      + p * ((1 + ue) * T2 + T3) := by linarith
  obtain ⟨hδ1, hδ2⟩ := abs_le.1 hδ
  have hstep : d' ≤ (1 + u) * ((1 + u) * (1 + ue) * (p * a ^ 2 * (b * (1 + ue)) * T1)
      + (1 + u) * c + p * ((1 + ue) * T2 + T3)) := by
    rw [hd]
    by_cases hs : 0 ≤ d1 + w
    · have m1 := mul_le_mul_of_nonneg_left (show 1 + δ ≤ 1 + u by linarith) hs
      have m2 := mul_le_mul_of_nonneg_right hy (show 0 ≤ 1 + u by linarith)
      linarith
    · have m1 : (d1 + w) * (1 + δ) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
      have m2 := mul_nonneg (show 0 ≤ 1 + u by linarith) hY0
      linarith
  linarith

/-- One step of the loop, lower side, in real numbers. -/
lemma combL (u ue : ℝ) (D j : ℕ) (V1 V2 T3 E c d1 w d' δ : ℝ) (hu : 0 ≤ u) (hu1 : u < 1)
    (hue : 0 ≤ ue) (hue1 : ue < 1) (hV2 : 0 ≤ V2) (hT3 : 0 ≤ T3)
    (hE : 0 ≤ E) (hc : 0 ≤ c)
    (hd1 : (1 - u) * (1 - ue) * ((1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) * V1) - E - c ≤ d1)
    (hw : (1 - u) ^ D * ((1 - ue) * V2 - T3) ≤ w) (hδ : |δ| ≤ u)
    (hd : d' = (d1 + w) * (1 + δ))
    (hpos : 0 ≤ (1 - u) ^ (D + 2 * (j + 1)) * (1 - ue) ^ (j + 1 + 1) * (V1 + V2) - (E + T3 + c)) :
    (1 - u) ^ (D + 2 * (j + 1)) * (1 - ue) ^ (j + 1 + 1) * (V1 + V2) - (E + T3 + c) ≤ d' := by
  have e1 : (1 - u) ^ (D + 2 * (j + 1)) = (1 - u) ^ D * ((1 - u) ^ j) ^ 2 * (1 - u) ^ 2 := by ring
  have e2 : (1 - ue) ^ (j + 1 + 1) = (1 - ue) ^ j * (1 - ue) ^ 2 := by ring
  have e3 : (1 - u) ^ (D + 2 * j) = (1 - u) ^ D * ((1 - u) ^ j) ^ 2 := by ring
  have e4 : (1 - ue) ^ (j + 1) = (1 - ue) ^ j * (1 - ue) := by ring
  rw [e3, e4] at hd1
  rw [e1, e2] at hpos ⊢
  have hu0 : 0 ≤ 1 - u := by linarith
  have hue0 : 0 ≤ 1 - ue := by linarith
  have hp : (1 - u) ^ D ≤ 1 := pow_le_one₀ hu0 (by linarith)
  have ha : (1 - u) ^ j ≤ 1 := pow_le_one₀ hu0 (by linarith)
  have hb : (1 - ue) ^ j ≤ 1 := pow_le_one₀ hue0 (by linarith)
  have hp0 : 0 ≤ (1 - u) ^ D := pow_nonneg hu0 _
  have ha0 : 0 ≤ (1 - u) ^ j := pow_nonneg hu0 _
  have hb0 : 0 ≤ (1 - ue) ^ j := pow_nonneg hue0 _
  generalize (1 - u) ^ D = p at *
  generalize (1 - u) ^ j = a at *
  generalize (1 - ue) ^ j = b at *
  have ha2 : a ^ 2 ≤ 1 := pow_le_one₀ ha0 ha
  have g2 : a ^ 2 * (1 - u) * (1 - ue) * b ≤ 1 := by
    have t1 : a ^ 2 * (1 - u) ≤ 1 := by
      have := mul_le_mul ha2 (show 1 - u ≤ 1 by linarith) hu0 zero_le_one
      linarith
    have t2 : a ^ 2 * (1 - u) * (1 - ue) ≤ 1 := by
      have := mul_le_mul t1 (show 1 - ue ≤ 1 by linarith) hue0 zero_le_one
      linarith
    have := mul_le_mul t2 hb hb0 zero_le_one
    linarith
  have g3 : (1 - u) * p ≤ 1 := by
    have := mul_le_mul (show 1 - u ≤ 1 by linarith) hp hp0 zero_le_one
    linarith
  have n1 : 0 ≤ u * (E + c) := by positivity
  have n2 : 0 ≤ (1 - u) * p * (1 - ue) * V2 * (1 - a ^ 2 * (1 - u) * (1 - ue) * b) :=
    mul_nonneg (by positivity) (by linarith)
  have n3 : 0 ≤ T3 * (1 - (1 - u) * p) := mul_nonneg hT3 (by linarith)
  have m1 := mul_le_mul_of_nonneg_left (add_le_add hd1 hw) hu0
  have key : p * a ^ 2 * (1 - u) ^ 2 * (b * (1 - ue) ^ 2) * (V1 + V2) - (E + T3 + c)
      ≤ (1 - u) * (d1 + w) := by linarith
  have hy : 0 ≤ d1 + w := by
    by_contra hneg
    have hneg := not_le.1 hneg
    have := mul_neg_of_pos_of_neg (show 0 < 1 - u by linarith) hneg
    linarith
  obtain ⟨hδ1, hδ2⟩ := abs_le.1 hδ
  have m2 := mul_le_mul_of_nonneg_left (show 1 - u ≤ 1 + δ by linarith) hy
  rw [hd]
  linarith

/-- A block's float sum against a reference `r` that every element exceeds by at most `tau`. -/
lemma fsum_term (F : Discovery.Rounding) (D : ℕ) (tau r : ℝ) (A : List ℝ) (w : ℝ)
    (h0 : 0 ≤ tau) (hA : ∀ x ∈ A, x ≤ r + tau)
    (h : Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    w ≤ (1 + F.u) ^ D * ((1 + F.ue) * (Real.exp (2 * F.u * tau) *
          (A.map fun x => Real.exp (-(1 - F.u) * (r - x))).sum) + (A.length : ℝ) * F.ηe) ∧
    (1 - F.u) ^ D * ((1 - F.ue) * (Real.exp (-(2 * F.u * tau)) *
          (A.map fun x => Real.exp (-(1 + F.u) * (r - x))).sum) - (A.length : ℝ) * F.ηe) ≤ w := by
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  obtain ⟨h1, h2⟩ := Discovery.fsum_bounds F D _
    (fun x => max 0 (Real.exp (x - r - F.u * |x - r|) * (1 - F.ue) - F.ηe))
    (fun x => Real.exp (x - r + F.u * |x - r|) * (1 + F.ue) + F.ηe)
    (fun x => le_max_left _ _)
    (by
      rintro x y ⟨q1, q2, hq1, hq2, rfl⟩
      have ha := abs_le.1 (F.add_err hq1)
      obtain ⟨e1, e2, e3⟩ := F.exp_bounds hq2
      have hl : Real.exp (x - r - F.u * |x - r|) ≤ Real.exp q1 :=
        Real.exp_le_exp.2 (by linarith [ha.1])
      have hr : Real.exp q1 ≤ Real.exp (x - r + F.u * |x - r|) :=
        Real.exp_le_exp.2 (by linarith [ha.2])
      have m1 := mul_le_mul_of_nonneg_right hl (show 0 ≤ 1 - F.ue by linarith)
      have m2 := mul_le_mul_of_nonneg_right hr (show 0 ≤ 1 + F.ue by linarith)
      constructor
      · exact max_le e3 (by linarith)
      · linarith)
    A w h
  have hab : ∀ x ∈ A, F.u * |x - r| ≤ F.u * (2 * tau + r - x) := fun x hx =>
    mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith, by linarith [hA x hx]⟩) hu
  have hs1 := sum_lin_le A
    (fun x => Real.exp (x - r + F.u * |x - r|) * (1 + F.ue) + F.ηe)
    (fun x => Real.exp (-(1 - F.u) * (r - x))) (fun x => Real.exp (-(1 - F.u) * (r - x)))
    ((1 + F.ue) * Real.exp (2 * F.u * tau)) 0 F.ηe (fun x hx => by
      have k : Real.exp (x - r + F.u * |x - r|)
          ≤ Real.exp (2 * F.u * tau) * Real.exp (-(1 - F.u) * (r - x)) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.2 (by linarith [hab x hx])
      have := mul_le_mul_of_nonneg_right k (show 0 ≤ 1 + F.ue by linarith)
      show Real.exp (x - r + F.u * |x - r|) * (1 + F.ue) + F.ηe ≤
        (1 + F.ue) * Real.exp (2 * F.u * tau) * Real.exp (-(1 - F.u) * (r - x))
          + 0 * Real.exp (-(1 - F.u) * (r - x)) + F.ηe
      linarith)
  have hs2 := sum_lin_ge A
    (fun x => max 0 (Real.exp (x - r - F.u * |x - r|) * (1 - F.ue) - F.ηe))
    (fun x => Real.exp (-(1 + F.u) * (r - x))) (fun x => Real.exp (-(1 + F.u) * (r - x)))
    ((1 - F.ue) * Real.exp (-(2 * F.u * tau))) 0 (-F.ηe) (fun x hx => by
      have k : Real.exp (-(2 * F.u * tau)) * Real.exp (-(1 + F.u) * (r - x))
          ≤ Real.exp (x - r - F.u * |x - r|) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.2 (by linarith [hab x hx])
      have := mul_le_mul_of_nonneg_right k (show 0 ≤ 1 - F.ue by linarith)
      show (1 - F.ue) * Real.exp (-(2 * F.u * tau)) * Real.exp (-(1 + F.u) * (r - x))
          + 0 * Real.exp (-(1 + F.u) * (r - x)) + -F.ηe ≤
        max 0 (Real.exp (x - r - F.u * |x - r|) * (1 - F.ue) - F.ηe)
      exact le_max_of_le_right (by linarith))
  have p1 : 0 ≤ (1 + F.u) ^ D := pow_nonneg (by linarith) _
  have p2 : 0 ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
  have t1 := mul_le_mul_of_nonneg_left hs1 p1
  have t2 := mul_le_mul_of_nonneg_left hs2 p2
  constructor
  · linarith
  · linarith

set_option maxHeartbeats 1600000 in
/-- The loop invariant: the reference is an element within `tau` of the running maximum, and the
running sum is within explicit multiplicative and absolute errors of the exact one. -/
theorem inv (F : Discovery.Rounding) (D : ℕ) (tau n0 k0 : ℝ) (h0 : 0 ≤ tau)
    (hut : F.u * tau ≤ 1 / 16) (hu' : F.u ≤ 1 / 256) (hue' : F.ue ≤ 1 / 64)
    (hN : n0 * Real.exp tau * (F.η + F.ηe) ≤ F.u)
    (hK : (k0 + 1 + D) * (F.u + F.ue) ≤ 1 / 16) :
    ∀ (Bs : List (List ℝ)) (st : LoopState), FFold F D tau Bs st →
      (∀ b ∈ Bs, b ≠ []) → (Bs.flatten.length : ℝ) ≤ n0 → (Bs.length : ℝ) ≤ k0 + 1 →
      ∃ j : ℕ, Bs.length = j + 1 ∧ st.m ∈ Bs.flatten ∧ (∀ x ∈ Bs.flatten, x ≤ st.m + tau) ∧
        st.d ≤ (1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
          (Real.exp (2 * F.u * tau) *
              (Bs.flatten.map fun x => Real.exp (-(1 - F.u) * (st.m - x))).sum
            + (Bs.flatten.length : ℝ) * F.ηe + 4 / 3 * j * F.u) ∧
        (1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1) *
          (Real.exp (-(2 * F.u * tau)) *
              (Bs.flatten.map fun x => Real.exp (-(1 + F.u) * (st.m - x))).sum)
            - ((Bs.flatten.length : ℝ) * F.ηe + 4 / 3 * j * F.u) ≤ st.d := by
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  intro Bs st h
  induction h with
  | @first A st hf =>
    intro hne hlen hk
    have hfl : [A].flatten = A := by simp
    rw [hfl] at hlen ⊢
    have hneA : A ≠ [] := hne A (by simp)
    obtain ⟨hm, hsum⟩ := hf
    have hA : ∀ x ∈ A, x ≤ st.m + tau := fun x hx => by
      rw [hm]; linarith [le_lmax hx]
    obtain ⟨w1, w2⟩ := fsum_term F D tau st.m A st.d h0 hA hsum
    have hs1 := sum_exp_nonneg A (fun x => -(1 - F.u) * (st.m - x))
    have hs2 := sum_exp_nonneg A (fun x => -(1 + F.u) * (st.m - x))
    have hA0 : (0 : ℝ) ≤ (A.length : ℝ) := Nat.cast_nonneg _
    have p1 : 0 ≤ (1 + F.u) ^ D := pow_nonneg (by linarith) _
    have p2 : 0 ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
    have p3 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    refine ⟨0, rfl, by rw [hm]; exact lmax_mem hneA, hA, ?_, ?_⟩
    · simp only [mul_zero, add_zero, zero_add, pow_one, Nat.cast_zero, zero_mul]
      have := mul_nonneg (mul_nonneg p1 hue) (mul_nonneg hA0 hηe)
      linarith
    · simp only [mul_zero, add_zero, zero_add, pow_one, Nat.cast_zero, zero_mul]
      have := mul_nonneg (mul_nonneg hA0 hηe) (sub_nonneg.2 p3)
      linarith
  | @step Bs A s st hfold hstep ih =>
    intro hne hlen hk
    have hfl : (Bs ++ [A]).flatten = Bs.flatten ++ A := by simp
    rw [hfl] at hlen ⊢
    have hneA : A ≠ [] := hne A (by simp)
    simp only [List.length_append, List.length_singleton, Nat.cast_add, Nat.cast_one]
      at hlen hk
    have hA0 : (0 : ℝ) ≤ (A.length : ℝ) := Nat.cast_nonneg _
    obtain ⟨j, hj, hmem, hle, hup, hlo⟩ :=
      ih (fun b hb => hne b (by simp [hb])) (by linarith) (by linarith)
    refine ⟨j + 1, by simp [hj], ?_⟩
    have hjB : (Bs.length : ℝ) = j + 1 := by rw [hj]; push_cast; ring
    have hjk : (j : ℝ) + 1 ≤ k0 := by linarith
    generalize hXdef : Bs.flatten = X at *
    have hXpos : (1 : ℝ) ≤ (X.length : ℝ) := by
      exact_mod_cast List.length_pos_of_mem hmem
    have hX0 : (0 : ℝ) ≤ (X.length : ℝ) := by linarith
    have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg _
    have hSup : (X.map fun x => Real.exp (-(1 - F.u) * (s.m - x))).sum
        ≤ (X.length : ℝ) * Real.exp ((1 - F.u) * tau) := by
      have := sum_lin_le X (fun x => Real.exp (-(1 - F.u) * (s.m - x))) (fun _ => 0)
        (fun _ => 0) 0 0 (Real.exp ((1 - F.u) * tau)) (fun x hx => by
          have : Real.exp (-(1 - F.u) * (s.m - x)) ≤ Real.exp ((1 - F.u) * tau) :=
            Real.exp_le_exp.2 (by
              linarith [mul_nonneg (show 0 ≤ 1 - F.u by linarith)
                (show 0 ≤ tau + s.m - x by linarith [hle x hx])])
          show Real.exp (-(1 - F.u) * (s.m - x)) ≤
            0 * (0 : ℝ) + 0 * 0 + Real.exp ((1 - F.u) * tau)
          linarith)
      linarith
    have hSup0 := sum_exp_nonneg X (fun x => -(1 - F.u) * (s.m - x))
    have hSlo0 := sum_exp_nonneg X (fun x => -(1 + F.u) * (s.m - x))
    have hSlo := one_le_sum_exp X (1 + F.u) s.m hmem
    have hP2 := dbound F.u F.ue F.η F.ηe tau n0 k0 D j _ (X.length) s.d hu hu' hue hη hηe
      h0 hut hN hK (by linarith) hXpos (by linarith) hSup0 hSup hup
    obtain ⟨hl1, hl2⟩ := lowpos F.u F.ue F.η F.ηe tau n0 k0 D j _ (X.length) hu hu' hue hue'
      hη hηe h0 hut hN hK (by linarith) hX0 (by linarith) hSlo
    have hd0 : 0 ≤ s.d := by linarith
    have hAj : 0 ≤ (1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) := by positivity
    have hAj' : 0 ≤ (1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1) :=
      mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
    have hR : 0 ≤ (X.length : ℝ) * F.ηe + 4 / 3 * j * F.u := by positivity
    have hu0 : 0 ≤ 1 - F.u := by linarith
    have hue0 : 0 ≤ 1 - F.ue := by linarith
    obtain ⟨r, d1, w, hcase, hw, hadd, hm⟩ := hstep
    subst hm
    have hC : st.m ∈ X ++ A ∧ (∀ x ∈ X, x ≤ st.m + tau) ∧ (∀ x ∈ A, x ≤ st.m + tau) ∧
        d1 ≤ (1 + F.u) * (1 + F.ue) * ((1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
          (Real.exp (2 * F.u * tau) * (X.map fun x => Real.exp (-(1 - F.u) * (st.m - x))).sum
            + (X.length : ℝ) * F.ηe + 4 / 3 * j * F.u)) + (1 + F.u) * (4 / 3 * F.u) ∧
        (1 - F.u) * (1 - F.ue) * ((1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1) *
          (Real.exp (-(2 * F.u * tau)) *
            (X.map fun x => Real.exp (-(1 + F.u) * (st.m - x))).sum))
          - ((X.length : ℝ) * F.ηe + 4 / 3 * j * F.u) - 4 / 3 * F.u ≤ d1 := by
      rcases hcase with ⟨hgt, hr, q1, q2, hq1, hq2, hmul⟩ | ⟨hle', hr, hd1⟩
      · rw [← hr] at hgt hq1
        refine ⟨List.mem_append_right _ (by rw [hr]; exact lmax_mem hneA),
          fun x hx => by linarith [hle x hx],
          fun x hx => by have := le_lmax hx; rw [← hr] at this; linarith, ?_⟩
        obtain ⟨δ1, hδ1, rfl⟩ := hq1
        obtain ⟨e1, e2, e3⟩ := F.exp_bounds hq2
        obtain ⟨δ, e, hδ, he, hd1, hsign⟩ := hmul
        have hΔ : 0 ≤ st.m - s.m := by linarith
        obtain ⟨hδ1a, hδ1b⟩ := abs_le.1 hδ1
        obtain ⟨hδa, hδb⟩ := abs_le.1 hδ
        obtain ⟨hea, heb⟩ := abs_le.1 he
        have hqa : (s.m - st.m) * (1 + δ1) ≤ -(1 - F.u) * (st.m - s.m) := by
          linarith [mul_nonneg hΔ (show 0 ≤ δ1 + F.u by linarith)]
        have hqb : -(1 + F.u) * (st.m - s.m) ≤ (s.m - st.m) * (1 + δ1) := by
          linarith [mul_nonneg hΔ (show 0 ≤ F.u - δ1 by linarith)]
        have ha := Real.exp_le_exp.2 hqa
        have ha' := Real.exp_le_exp.2 hqb
        have ha1 : Real.exp (-(1 - F.u) * (st.m - s.m)) ≤ 1 :=
          Real.exp_le_one_iff.2 (by linarith [mul_nonneg hu0 hΔ])
        have ha1' : Real.exp (-(1 + F.u) * (st.m - s.m)) ≤ 1 :=
          Real.exp_le_one_iff.2 (by linarith [mul_nonneg (show 0 ≤ 1 + F.u by linarith) hΔ])
        have hsh := sum_shift X (1 - F.u) s.m st.m
        have hsh' := sum_shift X (1 + F.u) s.m st.m
        have hap := Real.exp_pos (-(1 - F.u) * (st.m - s.m))
        have hap' := Real.exp_pos (-(1 + F.u) * (st.m - s.m))
        rw [← hsh, ← hsh']
        generalize Real.exp (-(1 - F.u) * (st.m - s.m)) = a at *
        generalize Real.exp (-(1 + F.u) * (st.m - s.m)) = a' at *
        generalize Real.exp ((s.m - st.m) * (1 + δ1)) = eq at *
        generalize (X.map fun x => Real.exp (-(1 - F.u) * (s.m - x))).sum = S at *
        generalize (X.map fun x => Real.exp (-(1 + F.u) * (s.m - x))).sum = S' at *
        have hP0 : 0 ≤ s.d * q2 := mul_nonneg hd0 e3
        have f0 : d1 ≤ (1 + F.u) * (s.d * q2) + F.η := by
          rw [hd1]; linarith [mul_nonneg hP0 (show 0 ≤ F.u - δ by linarith)]
        have f0' : (1 - F.u) * (s.d * q2) - F.η ≤ d1 := by
          rw [hd1]; linarith [mul_nonneg hP0 (show 0 ≤ δ + F.u by linarith)]
        have f1 : s.d * q2 ≤ s.d * (a * (1 + F.ue) + F.ηe) :=
          mul_le_mul_of_nonneg_left (by
            linarith [mul_le_mul_of_nonneg_right ha (show 0 ≤ 1 + F.ue by linarith)]) hd0
        have f1' : s.d * (a' * (1 - F.ue) - F.ηe) ≤ s.d * q2 :=
          mul_le_mul_of_nonneg_left (by
            linarith [mul_le_mul_of_nonneg_right ha' hue0]) hd0
        constructor
        · have h1 := mul_le_mul_of_nonneg_left hup hap.le
          have nA := mul_nonneg (mul_nonneg hAj hR) (sub_nonneg.2 ha1)
          have h2 : a * s.d ≤ (1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
              (Real.exp (2 * F.u * tau) * (a * S) + (X.length : ℝ) * F.ηe + 4 / 3 * j * F.u) := by
            linarith
          have f2 := mul_le_mul_of_nonneg_left h2
            (show 0 ≤ (1 + F.u) * (1 + F.ue) by positivity)
          have f3 := mul_le_mul_of_nonneg_left hP2 (show 0 ≤ 1 + F.u by linarith)
          have f4 := mul_le_mul_of_nonneg_left f1 (show 0 ≤ 1 + F.u by linarith)
          have nη := mul_nonneg hu hη
          linarith
        · have h1 := mul_le_mul_of_nonneg_left hlo hap'.le
          have c0 : 0 ≤ (1 - F.u) * (1 - F.ue) := mul_nonneg hu0 hue0
          have c1 : (1 - F.u) * (1 - F.ue) ≤ 1 := by linarith [mul_nonneg hue hu0]
          have c2 : (1 - F.u) * (1 - F.ue) * a' ≤ 1 := by
            have := mul_le_mul c1 ha1' hap'.le zero_le_one
            linarith
          have g2 := mul_le_mul_of_nonneg_left h1 c0
          have g3 := mul_le_mul_of_nonneg_left f1' hu0
          have nR := mul_nonneg hR (sub_nonneg.2 c2)
          have nd := mul_nonneg (mul_nonneg hu hd0) hηe
          linarith
      · rw [hr, hd1]
        refine ⟨List.mem_append_left _ hmem, hle,
          fun x hx => by linarith [le_lmax hx], ?_, ?_⟩
        · have hY : 0 ≤ (1 + F.u) ^ (D + 2 * j) * (1 + F.ue) ^ (j + 1) *
              (Real.exp (2 * F.u * tau) * (X.map fun x => Real.exp (-(1 - F.u) * (s.m - x))).sum
                + (X.length : ℝ) * F.ηe + 4 / 3 * j * F.u) := by positivity
          have n1 := mul_nonneg hu hY
          have n2 := mul_nonneg hue hY
          have n3 := mul_nonneg (mul_nonneg hu hue) hY
          have n4 := mul_nonneg hu hu
          linarith
        · have hY : 0 ≤ (1 - F.u) ^ (D + 2 * j) * (1 - F.ue) ^ (j + 1) *
              (Real.exp (-(2 * F.u * tau)) *
                (X.map fun x => Real.exp (-(1 + F.u) * (s.m - x))).sum) :=
            mul_nonneg hAj' (mul_nonneg (Real.exp_pos _).le hSlo0)
          have n1 := mul_nonneg hu hY
          have n2 := mul_nonneg (mul_nonneg hue hu0) hY
          linarith
    obtain ⟨hC1, hC2, hC3, hC4, hC5⟩ := hC
    obtain ⟨w1, w2⟩ := fsum_term F D tau st.m A w h0 hC3 hw
    obtain ⟨δ, hδ, hd⟩ := hadd
    have hs1 := sum_exp_nonneg X (fun x => -(1 - F.u) * (st.m - x))
    have hs2 := sum_exp_nonneg A (fun x => -(1 - F.u) * (st.m - x))
    have hs3 := sum_exp_nonneg A (fun x => -(1 + F.u) * (st.m - x))
    refine ⟨hC1, ?_, ?_, ?_⟩
    · intro x hx
      rcases List.mem_append.1 hx with h | h
      · exact hC2 x h
      · exact hC3 x h
    · have key := combU F.u F.ue D j _ _ _ (4 / 3 * F.u) d1 w st.d δ hu hu1 hue
        (by positivity) (mul_nonneg (Real.exp_pos _).le hs2) (mul_nonneg hA0 hηe)
        (by positivity) hC4 w1 hδ hd
      simp only [List.map_append, List.sum_append, List.length_append]
      refine key.trans (le_of_eq ?_)
      push_cast
      ring
    · have hposS := one_le_sum_exp (X ++ A) (1 + F.u) st.m hC1
      obtain ⟨p1, p2⟩ := lowpos F.u F.ue F.η F.ηe tau n0 k0 D (j + 1) _
        ((X.length : ℝ) + A.length) hu hu' hue hue' hη hηe h0 hut hN hK
        (by push_cast; linarith) (by linarith) hlen hposS
      simp only [List.map_append, List.sum_append] at p1
      push_cast at p2
      have key := combL F.u F.ue D j
        (Real.exp (-(2 * F.u * tau)) * (X.map fun x => Real.exp (-(1 + F.u) * (st.m - x))).sum)
        (Real.exp (-(2 * F.u * tau)) * (A.map fun x => Real.exp (-(1 + F.u) * (st.m - x))).sum)
        ((A.length : ℝ) * F.ηe) ((X.length : ℝ) * F.ηe + 4 / 3 * j * F.u) (4 / 3 * F.u)
        d1 w st.d δ hu hu1 hue hue1
        (mul_nonneg (Real.exp_pos _).le hs3) (mul_nonneg hA0 hηe) hR (by positivity)
        hC5 w2 hδ hd (by linarith)
      simp only [List.map_append, List.sum_append, List.length_append]
      refine le_trans (le_of_eq ?_) key
      push_cast
      ring

/-- The final real-number estimate, upper side. -/
lemma final_up (u ue ηe tau G Z n m d Sp : ℝ) (D j : ℕ)
    (hu : 0 ≤ u) (hue : 0 ≤ ue) (h0 : 0 ≤ tau) (hG : 0 ≤ G) (hn : 0 ≤ n)
    (hZm : Real.exp m ≤ Z)
    (hE : n * ηe ≤ u) (hηe : 0 ≤ ηe) (hSp0 : 0 ≤ Sp)
    (hSp : Sp ≤ Real.exp (-m) * Z * (1 + u * G + n * u ^ 2))
    (hd : d ≤ (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) *
      (Real.exp (2 * u * tau) * Sp + n * ηe + 4 / 3 * j * u)) :
    d * Real.exp m ≤ Z * Real.exp (u * G + 2 * u * tau + n * u ^ 2
      + ((D : ℝ) + 4 * j + 3) * u + 17 * (1 / 16) * ((j : ℝ) + 1) * ue) := by
  have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg _
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hZ0 : 0 < Z := lt_of_lt_of_le (Real.exp_pos _) hZm
  have hmm : Real.exp (-m) * Real.exp m = 1 := by rw [← Real.exp_add]; simp
  have hA : (1 + u) ^ (D + 2 * j) * (1 + ue) ^ (j + 1) ≤
      Real.exp (((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue) := by
    have a1 := pow_le_exp u hu (D + 2 * j)
    have a2 := pow_le_exp ue hue (j + 1)
    have a3 := mul_le_mul a1 a2 (by positivity) (Real.exp_pos _).le
    rw [← Real.exp_add] at a3
    push_cast at a3
    exact a3
  have hexpG : 1 + u * G + n * u ^ 2 ≤ Real.exp (u * G + n * u ^ 2) := by
    have := Real.add_one_le_exp (u * G + n * u ^ 2)
    linarith
  have hemZ : 1 ≤ Real.exp (-m) * Z := by
    have := mul_le_mul_of_nonneg_left hZm (Real.exp_pos (-m)).le
    linarith
  have h2 : 1 ≤ Real.exp (2 * u * tau) := Real.one_le_exp (by positivity)
  have h3 : 1 ≤ Real.exp (u * G + n * u ^ 2) := Real.one_le_exp (by positivity)
  have hQ1 : 1 ≤ Real.exp (2 * u * tau) * (Real.exp (-m) * Z * Real.exp (u * G + n * u ^ 2)) :=
    one_le_mul_of_one_le_of_one_le h2 (one_le_mul_of_one_le_of_one_le hemZ h3)
  have hSp2 : Sp ≤ Real.exp (-m) * Z * Real.exp (u * G + n * u ^ 2) :=
    hSp.trans (mul_le_mul_of_nonneg_left hexpG (by positivity))
  have hQ : Real.exp (2 * u * tau) * Sp ≤
      Real.exp (2 * u * tau) * (Real.exp (-m) * Z * Real.exp (u * G + n * u ^ 2)) :=
    mul_le_mul_of_nonneg_left hSp2 (Real.exp_pos _).le
  have hE0 : 0 ≤ u + 4 / 3 * j * u := by positivity
  have hexpE : 1 + (u + 4 / 3 * j * u) ≤ Real.exp (u + 4 / 3 * j * u) := by
    have := Real.add_one_le_exp (u + 4 / 3 * j * u)
    linarith
  obtain ⟨Q, hQdef⟩ : ∃ Q, Q = Real.exp (2 * u * tau) *
      (Real.exp (-m) * Z * Real.exp (u * G + n * u ^ 2)) := ⟨_, rfl⟩
  rw [← hQdef] at hQ hQ1
  have hbr : Real.exp (2 * u * tau) * Sp + n * ηe + 4 / 3 * j * u
      ≤ Q * Real.exp (u + 4 / 3 * j * u) := by
    have t1 := mul_nonneg (show 0 ≤ Q - 1 by linarith) hE0
    have t2 := mul_le_mul_of_nonneg_left hexpE (show 0 ≤ Q by linarith)
    linarith
  have hd2 : d ≤ Real.exp (((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue) *
      (Q * Real.exp (u + 4 / 3 * j * u)) :=
    hd.trans (mul_le_mul hA hbr (by positivity) (Real.exp_pos _).le)
  have hd3 := mul_le_mul_of_nonneg_right hd2 (Real.exp_pos m).le
  have heq : Real.exp (((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue) *
      (Q * Real.exp (u + 4 / 3 * j * u)) * Real.exp m
      = Z * Real.exp ((((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue) + 2 * u * tau
          + (u * G + n * u ^ 2) + (u + 4 / 3 * j * u)) := by
    rw [exp4, hQdef]
    linear_combination (Real.exp (((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue) *
      Real.exp (2 * u * tau) * Z * Real.exp (u * G + n * u ^ 2) *
      Real.exp (u + 4 / 3 * j * u)) * hmm
  rw [heq] at hd3
  refine hd3.trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hZ0.le)
  linarith [mul_nonneg hj0 hu, mul_nonneg hj0 hue]

/-- The final real-number estimate, lower side. -/
lemma final_lo (u ue ηe tau G Z n m d Sm : ℝ) (D j : ℕ)
    (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue) (hue' : ue ≤ 1 / 64) (hn : 0 ≤ n)
    (hηe : 0 ≤ ηe) (hZ0 : 0 < Z)
    (hK2 : ((D : ℝ) + 2 * j) * u + ((j : ℝ) + 1) * ue ≤ 1 / 8)
    (hE : n * ηe ≤ u)
    (hp1 : 49 / 64 ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) *
      (Real.exp (-(2 * u * tau)) * Sm))
    (hp2 : n * ηe + 4 / 3 * j * u ≤ 1 / 256 + 1 / 12)
    (hSm : Real.exp (-m) * Real.exp (-(u * G)) * Z ≤ Sm)
    (hd : (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) * (Real.exp (-(2 * u * tau)) * Sm)
      - (n * ηe + 4 / 3 * j * u) ≤ d) :
    Z * Real.exp (-(u * G + 2 * u * tau + n * u ^ 2
      + ((D : ℝ) + 4 * j + 3) * u + 17 * (1 / 16) * ((j : ℝ) + 1) * ue)) ≤ d * Real.exp m := by
  have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg _
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hmm : Real.exp (-m) * Real.exp m = 1 := by rw [← Real.exp_add]; simp
  have hA0 : 0 ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  have c3 : Real.exp (-(((D : ℝ) + 2 * j) * (u + 2 * u ^ 2))) *
      Real.exp (-(((j : ℝ) + 1) * (ue + 2 * ue ^ 2)))
      ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) := by
    have c1 := exp_le_pow u hu (by linarith) (D + 2 * j)
    have c2 := exp_le_pow ue hue (by linarith) (j + 1)
    have c3 := mul_le_mul c1 c2 (Real.exp_pos _).le (pow_nonneg (by linarith) _)
    push_cast at c3
    exact c3
  have hE0 : 0 ≤ n * ηe + 4 / 3 * j * u := by positivity
  have hr2 : Real.exp (-(3 / 2 * (n * ηe + 4 / 3 * j * u)))
      ≤ 1 - 64 / 49 * (n * ηe + 4 / 3 * j * u) := by
    apply exp_neg_le _ _ (by linarith)
    nlinarith [mul_nonneg hE0 (show 0 ≤ 19 / 98 - 96 / 49 * (n * ηe + 4 / 3 * j * u) by linarith)]
  have hmono : Real.exp (-(3 / 2 * (u + 4 / 3 * j * u)))
      ≤ Real.exp (-(3 / 2 * (n * ηe + 4 / 3 * j * u))) := Real.exp_le_exp.2 (by linarith)
  have hL : Real.exp (-(((D : ℝ) + 2 * j) * (u + 2 * u ^ 2))) *
      Real.exp (-(((j : ℝ) + 1) * (ue + 2 * ue ^ 2))) *
      (Real.exp (-(2 * u * tau)) * (Real.exp (-m) * Real.exp (-(u * G)) * Z))
      ≤ (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) * (Real.exp (-(2 * u * tau)) * Sm) :=
    mul_le_mul c3 (mul_le_mul_of_nonneg_left hSm (Real.exp_pos _).le) (by positivity) hA0
  obtain ⟨L, hLdef⟩ : ∃ L, L = Real.exp (-(((D : ℝ) + 2 * j) * (u + 2 * u ^ 2))) *
      Real.exp (-(((j : ℝ) + 1) * (ue + 2 * ue ^ 2))) *
      (Real.exp (-(2 * u * tau)) * (Real.exp (-m) * Real.exp (-(u * G)) * Z)) := ⟨_, rfl⟩
  rw [← hLdef] at hL
  have hL0 : 0 ≤ L := by rw [hLdef]; positivity
  generalize (1 - u) ^ (D + 2 * j) * (1 - ue) ^ (j + 1) * (Real.exp (-(2 * u * tau)) * Sm) = Mn
    at hp1 hd hL
  generalize n * ηe + 4 / 3 * j * u = E at hE0 hr2 hmono hp2 hd
  have s1 : Mn * (1 - 64 / 49 * E) ≤ d := by
    have := mul_nonneg hE0 (show 0 ≤ Mn - 49 / 64 by linarith)
    linarith
  have s2 : Mn * Real.exp (-(3 / 2 * (u + 4 / 3 * j * u))) ≤ Mn * (1 - 64 / 49 * E) :=
    mul_le_mul_of_nonneg_left (hmono.trans hr2) (by linarith)
  have s3 : L * Real.exp (-(3 / 2 * (u + 4 / 3 * j * u)))
      ≤ Mn * Real.exp (-(3 / 2 * (u + 4 / 3 * j * u))) :=
    mul_le_mul_of_nonneg_right hL (Real.exp_pos _).le
  have s4 : L * Real.exp (-(3 / 2 * (u + 4 / 3 * j * u))) * Real.exp m ≤ d * Real.exp m :=
    mul_le_mul_of_nonneg_right (by linarith) (Real.exp_pos _).le
  have heq : L * Real.exp (-(3 / 2 * (u + 4 / 3 * j * u))) * Real.exp m
      = Z * Real.exp (-(((D : ℝ) + 2 * j) * (u + 2 * u ^ 2))
          + -(((j : ℝ) + 1) * (ue + 2 * ue ^ 2)) + -(2 * u * tau) + -(u * G)
          + -(3 / 2 * (u + 4 / 3 * j * u))) := by
    rw [exp5, hLdef]
    linear_combination (Real.exp (-(((D : ℝ) + 2 * j) * (u + 2 * u ^ 2))) *
      Real.exp (-(((j : ℝ) + 1) * (ue + 2 * ue ^ 2))) * Real.exp (-(2 * u * tau)) *
      Real.exp (-(u * G)) * Z * Real.exp (-(3 / 2 * (u + 4 / 3 * j * u)))) * hmm
  rw [heq] at s4
  refine le_trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hZ0.le) s4
  have q0 : 0 ≤ ((j : ℝ) + 1) * ue := by positivity
  have q1 := mul_le_mul_of_nonneg_right (show ((D : ℝ) + 2 * j) * u ≤ 1 / 8 by linarith) hu
  have q2 := mul_le_mul_of_nonneg_left hue' q0
  have q3 : 0 ≤ n * u ^ 2 := by positivity
  linarith [mul_nonneg hj0 hu]

theorem fp_main : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((2 : ℝ) * F.u * tau) + ((X.length : ℝ) * (F.u ^ 2)) + (((D : ℝ) + ((4 : ℝ) * ((Bs.length : ℝ) - 1)) + (3 : ℝ)) * F.u) + (((17 : ℝ) * ((1 : ℝ) / 16)) * (((Bs.length : ℝ) - 1) + (1 : ℝ)) * F.ue)) := by
  intro F D tau Bs X h0 hut hne hne' hX hs hN hK st hfold
  subst hX
  obtain ⟨hu', hue', hul', hη', hηe'⟩ := hs
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  have hul := F.hul
  have hBpos : (1 : ℝ) ≤ (Bs.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.2 hne
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hK' : ((Bs.length : ℝ) - 1 + 1 + D) * (F.u + F.ue) ≤ 1 / 16 := by
    have := mul_le_mul_of_nonneg_left (show F.u + F.ue ≤ F.u + F.ue + F.ul by linarith)
      (show 0 ≤ (Bs.length : ℝ) + D by linarith)
    have e : (Bs.length : ℝ) - 1 + 1 + D = Bs.length + D := by ring
    rw [e]; linarith
  obtain ⟨j, hj, hmem, hle, hup, hlo⟩ := inv F D tau (Bs.flatten.length) ((Bs.length : ℝ) - 1)
    h0 hut hu' hue' hN hK' Bs st hfold hne' le_rfl (by linarith)
  have hjB : (Bs.length : ℝ) = j + 1 := by rw [hj]; push_cast; ring
  rw [hjB] at hK' ⊢
  generalize Bs.flatten = X at *
  have hXne : X ≠ [] := List.ne_nil_of_mem hmem
  have hn0 : (0 : ℝ) ≤ (X.length : ℝ) := Nat.cast_nonneg _
  have hmM : st.m ≤ lmax X := le_lmax hmem
  have hxM : ∀ x ∈ X, x ≤ lmax X := fun x hx => le_lmax hx
  have hZm := exp_le_sum X st.m hmem
  have hZM := exp_le_sum X (lmax X) (lmax_mem hXne)
  have hZpos : 0 < (X.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hZm
  have hW0 : 0 ≤ (X.map fun x => Real.exp x * (lmax X - x)).sum :=
    List.sum_nonneg (fun y hy => by
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
      exact mul_nonneg (Real.exp_pos _).le (by linarith [hxM x hx]))
  have hG0 : 0 ≤ gapG X := div_nonneg hW0 hZpos.le
  have hGZ : gapG X * (X.map Real.exp).sum
      = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG
    exact div_mul_cancel₀ _ hZpos.ne'
  have hSlo := sum_lin_ge X (fun x => Real.exp (-(1 + F.u) * (st.m - x))) Real.exp
    (fun x => Real.exp x * (lmax X - x))
    (Real.exp (-st.m) * Real.exp (-(F.u * gapG X)) * (1 + F.u * gapG X))
    (-(Real.exp (-st.m) * Real.exp (-(F.u * gapG X)) * F.u)) 0 (fun x hx => by
      have k1 := Real.add_one_le_exp (F.u * gapG X - F.u * (lmax X - x))
      have k2 : Real.exp (-st.m) * Real.exp x * (Real.exp (-(F.u * gapG X)) *
          Real.exp (F.u * gapG X - F.u * (lmax X - x)))
          ≤ Real.exp (-(1 + F.u) * (st.m - x)) := by
        rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
        exact Real.exp_le_exp.2 (by linarith [mul_nonneg hu (sub_nonneg.2 hmM)])
      have k3 := mul_le_mul_of_nonneg_left k1
        (show 0 ≤ Real.exp (-st.m) * Real.exp x * Real.exp (-(F.u * gapG X)) by positivity)
      show Real.exp (-st.m) * Real.exp (-(F.u * gapG X)) * (1 + F.u * gapG X) * Real.exp x
        + -(Real.exp (-st.m) * Real.exp (-(F.u * gapG X)) * F.u) * (Real.exp x * (lmax X - x))
        + 0 ≤ Real.exp (-(1 + F.u) * (st.m - x))
      linarith)
  have hSup := sum_lin_le X (fun x => Real.exp (-(1 - F.u) * (st.m - x))) Real.exp
    (fun x => Real.exp x * (lmax X - x))
    (Real.exp (-st.m)) (Real.exp (-st.m) * F.u) (Real.exp (lmax X - st.m) * F.u ^ 2)
    (fun x hx => by
      have hg : 0 ≤ lmax X - x := by linarith [hxM x hx]
      have r1 := R1 F.u (lmax X - x) hu hu' hg
      have r2 := mul_le_mul_of_nonneg_left r1 (Real.exp_pos (lmax X - st.m)).le
      have k1 : Real.exp (-(1 - F.u) * (st.m - x))
          ≤ Real.exp (lmax X - st.m) * Real.exp (-(1 - F.u) * (lmax X - x)) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.2 (by linarith [mul_nonneg hu (sub_nonneg.2 hmM)])
      have k2 : Real.exp (lmax X - st.m) * Real.exp (-(lmax X - x))
          = Real.exp (-st.m) * Real.exp x := by
        rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
      have k3 : Real.exp (lmax X - st.m) *
          (Real.exp (-(lmax X - x)) * (1 + F.u * (lmax X - x)) + F.u ^ 2)
          = Real.exp (-st.m) * Real.exp x * (1 + F.u * (lmax X - x))
            + Real.exp (lmax X - st.m) * F.u ^ 2 := by
        rw [← k2]; ring
      show Real.exp (-(1 - F.u) * (st.m - x)) ≤ Real.exp (-st.m) * Real.exp x
        + Real.exp (-st.m) * F.u * (Real.exp x * (lmax X - x))
        + Real.exp (lmax X - st.m) * F.u ^ 2
      linarith)
  have hMm' : Real.exp (lmax X - st.m) ≤ Real.exp (-st.m) * (X.map Real.exp).sum := by
    have := mul_le_mul_of_nonneg_left hZM (Real.exp_pos (-st.m)).le
    rw [← Real.exp_add] at this
    rw [show lmax X - st.m = -st.m + lmax X by ring]
    exact this
  have hSm1 := one_le_sum_exp X (1 + F.u) st.m hmem
  have hSp0 := sum_exp_nonneg X (fun x => -(1 - F.u) * (st.m - x))
  have hE : (X.length : ℝ) * F.ηe ≤ F.u :=
    nXeta F.u F.η F.ηe tau _ _ hη hηe h0 hN hn0 le_rfl
  obtain ⟨hK1, hK2⟩ := kfacts F.u F.ue j D j hu hue le_rfl (by
    have e : (j : ℝ) + 1 - 1 + 1 + D = j + 1 + D := by ring
    rw [e] at hK'
    exact hK')
  push_cast at hK2
  obtain ⟨p1, p2⟩ := lowpos F.u F.ue F.η F.ηe tau (X.length) j D j _ (X.length) hu hu' hue hue'
    hη hηe h0 hut hN (by
      have e : (j : ℝ) + 1 - 1 + 1 + D = j + 1 + D := by ring
      rw [e] at hK'
      exact hK') le_rfl hn0 le_rfl hSm1
  rw [← hGZ] at hSlo hSup
  have hSm : Real.exp (-st.m) * Real.exp (-(F.u * gapG X)) * (X.map Real.exp).sum
      ≤ (X.map fun x => Real.exp (-(1 + F.u) * (st.m - x))).sum := by linarith
  have hSp : (X.map fun x => Real.exp (-(1 - F.u) * (st.m - x))).sum
      ≤ Real.exp (-st.m) * (X.map Real.exp).sum
        * (1 + F.u * gapG X + (X.length : ℝ) * F.u ^ 2) := by
    have := mul_le_mul_of_nonneg_right hMm'
      (show 0 ≤ F.u ^ 2 * (X.length : ℝ) by positivity)
    linarith
  have hupp := final_up F.u F.ue F.ηe tau (gapG X) _ (X.length) st.m st.d _ D j hu hue h0 hG0
    hn0 hZm hE hηe hSp0 hSp hup
  have hlow := final_lo F.u F.ue F.ηe tau (gapG X) _ (X.length) st.m st.d _ D j hu hu' hue hue'
    hn0 hηe hZpos (by linarith) hE p1 p2 hSm hlo
  generalize (X.map Real.exp).sum = Z at *
  have hR : F.u * gapG X + 2 * F.u * tau + (X.length : ℝ) * F.u ^ 2
      + ((D : ℝ) + 4 * ((j : ℝ) + 1 - 1) + 3) * F.u
      + 17 * (1 / 16) * ((j : ℝ) + 1 - 1 + 1) * F.ue
      = F.u * gapG X + 2 * F.u * tau + (X.length : ℝ) * F.u ^ 2
      + ((D : ℝ) + 4 * j + 3) * F.u + 17 * (1 / 16) * ((j : ℝ) + 1) * F.ue := by ring
  rw [hR]
  generalize F.u * gapG X + 2 * F.u * tau + (X.length : ℝ) * F.u ^ 2
      + ((D : ℝ) + 4 * j + 3) * F.u + 17 * (1 / 16) * ((j : ℝ) + 1) * F.ue = R at *
  have hdm : 0 < st.d * Real.exp st.m :=
    lt_of_lt_of_le (mul_pos hZpos (Real.exp_pos _)) hlow
  rw [abs_le]
  constructor
  · have := Real.log_le_log (mul_pos hZpos (Real.exp_pos _)) hlow
    rw [Real.log_mul hZpos.ne' (Real.exp_pos _).ne', Real.log_exp] at this
    linarith
  · have := Real.log_le_log hdm hupp
    rw [Real.log_mul hZpos.ne' (Real.exp_pos _).ne', Real.log_exp] at this
    linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((2 : ℝ) * F.u * tau) + ((X.length : ℝ) * (F.u ^ 2)) + (((D : ℝ) + ((4 : ℝ) * ((Bs.length : ℝ) - 1)) + (3 : ℝ)) * F.u) + (((17 : ℝ) * ((1 : ℝ) / 16)) * (((Bs.length : ℝ) - 1) + (1 : ℝ)) * F.ue)) := by
  exact fp_main

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FA4Loop
