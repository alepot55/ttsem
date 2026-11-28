import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- helper lemmas here

theorem h_sum_mono (f g : ℝ → ℝ) (l : List ℝ) (h : ∀ x ∈ l, f x ≤ g x) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h y (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem h_sum_affine (f : ℝ → ℝ) (c e : ℝ) (l : List ℝ) :
    (l.map fun x => c * f x + e).sum = c * (l.map f).sum + e * l.length := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, ih]
    ring

theorem h_sum_nonneg (f : ℝ → ℝ) (l : List ℝ) (h : ∀ x ∈ l, 0 ≤ f x) :
    0 ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h y (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem h_le_sum_of_mem (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) (l : List ℝ) (a : ℝ) (h : a ∈ l) :
    f a ≤ (l.map f).sum := by
  induction l with
  | nil => simp at h
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons]
    have hs : 0 ≤ (l.map f).sum := h_sum_nonneg f l (fun x _ => hf x)
    rcases List.mem_cons.1 h with h' | h'
    · rw [h']; linarith
    · have := ih h'
      have := hf y
      linarith

theorem h_sum_le_length (f : ℝ → ℝ) (l : List ℝ) (h : ∀ x ∈ l, f x ≤ 1) :
    (l.map f).sum ≤ l.length := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have h1 := h y (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem h_sum_scale (f g : ℝ → ℝ) (c : ℝ) (l : List ℝ) (h : ∀ x, f x * c = g x) :
    (l.map f).sum * c = (l.map g).sum := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ih, h]

theorem h_Sm_ge_one (c : ℝ) (l : List ℝ) (hl : l ≠ []) :
    1 ≤ (l.map fun x => Real.exp (c * (x - lmax l))).sum := by
  have := h_le_sum_of_mem (fun x => Real.exp (c * (x - lmax l))) (fun x => (Real.exp_pos _).le) l
    (lmax l) (lmax_mem hl)
  simpa using this

theorem h_term_upper (u g : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hg : 0 ≤ g) :
    Real.exp (u * g) ≤ 1 + u * g + u ^ 2 * Real.exp g := by
  have ht : 0 ≤ u * g := mul_nonneg hu hg
  have hE := Real.exp_pos (u * g)
  have h1 : Real.exp (u * g) - 1 ≤ u * g * Real.exp (u * g) := by
    have h := Real.add_one_le_exp (-(u * g))
    have h2 : Real.exp (-(u * g)) * Real.exp (u * g) = 1 := by rw [← Real.exp_add]; simp
    have h3 := mul_le_mul_of_nonneg_right h hE.le
    linarith
  have h3 : Real.exp (u * g) ≤ 1 + u * g + (u * g) ^ 2 * Real.exp (u * g) := by
    have := mul_le_mul_of_nonneg_left h1 ht
    linarith
  have hs0 : 0 ≤ (1 - u) * g := mul_nonneg (by linarith) hg
  have hug : u * g ≤ 1 / 256 * g := mul_le_mul_of_nonneg_right hu1 hg
  have hq := Real.quadratic_le_exp_of_nonneg (by linarith : (0:ℝ) ≤ (1 - u) * g / 2)
  have hge : g ≤ Real.exp ((1 - u) * g / 2) := by
    nlinarith [sq_nonneg (1 - 7 / 20 * ((1 - u) * g)), sq_nonneg ((1 - u) * g)]
  have hgg : g * g ≤ Real.exp ((1 - u) * g) := by
    have h := mul_le_mul hge hge hg (Real.exp_pos _).le
    have e : Real.exp ((1 - u) * g / 2) * Real.exp ((1 - u) * g / 2) = Real.exp ((1 - u) * g) := by
      rw [← Real.exp_add]; congr 1; ring
    linarith
  have eg : Real.exp g = Real.exp ((1 - u) * g) * Real.exp (u * g) := by
    rw [← Real.exp_add]; congr 1; ring
  have h4 : g * g * Real.exp (u * g) ≤ Real.exp g := by
    rw [eg]; exact mul_le_mul_of_nonneg_right hgg hE.le
  have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg u)
  have h6 : (u * g) ^ 2 * Real.exp (u * g) = u ^ 2 * (g * g * Real.exp (u * g)) := by ring
  linarith

theorem h_sum_lower (u M G : ℝ) (l : List ℝ) :
    Real.exp (-(u * G)) * ((1 + u * G) * (l.map Real.exp).sum
        - u * (l.map fun x => Real.exp x * (M - x)).sum)
      ≤ (l.map fun x => Real.exp (x - u * (M - x))).sum := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons]
    have key := Real.add_one_le_exp (u * G - u * (M - y))
    have e : Real.exp (y - u * (M - y))
        = Real.exp y * Real.exp (-(u * G)) * Real.exp (u * G - u * (M - y)) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have pos := mul_pos (Real.exp_pos y) (Real.exp_pos (-(u * G)))
    have t := mul_le_mul_of_nonneg_left key pos.le
    rw [e]
    linarith

theorem h_sum_upper (u M : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (l : List ℝ) (h : ∀ x ∈ l, x ≤ M) :
    (l.map fun x => Real.exp (x + u * (M - x))).sum
      ≤ (l.map Real.exp).sum + u * (l.map fun x => Real.exp x * (M - x)).sum
        + l.length * (u ^ 2 * Real.exp M) := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have hy := h y (by simp)
    have ih' := ih (fun x hx => h x (by simp [hx]))
    have tu := h_term_upper u (M - y) hu hu1 (by linarith)
    have e1 : Real.exp (y + u * (M - y)) = Real.exp y * Real.exp (u * (M - y)) := Real.exp_add _ _
    have e2 : Real.exp y * Real.exp (M - y) = Real.exp M := by
      rw [← Real.exp_add]; congr 1; ring
    have e3 : Real.exp y * (u ^ 2 * Real.exp (M - y)) = u ^ 2 * Real.exp M := by
      rw [← e2]; ring
    have t := mul_le_mul_of_nonneg_left tu (Real.exp_pos y).le
    rw [e1]
    linarith

theorem h_pow_le_exp (u : ℝ) (hu : 0 ≤ u) (k : ℕ) : (1 + u) ^ k ≤ Real.exp (k * u) := by
  rw [Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp u]) k

theorem h_exp_le_pow (u : ℝ) (hu : 0 ≤ u) (hu1 : u < 1) (k : ℕ) :
    Real.exp (-(k * (u / (1 - u)))) ≤ (1 - u) ^ k := by
  have h1 : 0 < 1 - u := by linarith
  have h2 : Real.exp (-(u / (1 - u))) ≤ 1 - u := by
    have h := Real.add_one_le_exp (u / (1 - u))
    have h3 : (1 - u) * (u / (1 - u) + 1) = 1 := by field_simp; ring
    have h4 : Real.exp (-(u / (1 - u))) * Real.exp (u / (1 - u)) = 1 := by
      rw [← Real.exp_add]; simp
    have h5 := mul_le_mul_of_nonneg_left h h1.le
    rw [h3] at h5
    have h6 : 0 < Real.exp (-(u / (1 - u))) := Real.exp_pos _
    have h8 := mul_le_mul_of_nonneg_left h5 h6.le
    calc Real.exp (-(u / (1 - u))) = Real.exp (-(u / (1 - u))) * 1 := (mul_one _).symm
      _ ≤ Real.exp (-(u / (1 - u))) * ((1 - u) * Real.exp (u / (1 - u))) := h8
      _ = (1 - u) * (Real.exp (-(u / (1 - u))) * Real.exp (u / (1 - u))) := by ring
      _ = 1 - u := by rw [h4, mul_one]
  have h7 : -((k : ℝ) * (u / (1 - u))) = k * (-(u / (1 - u))) := by ring
  rw [h7, Real.exp_nat_mul]
  exact pow_le_pow_left₀ (Real.exp_pos _).le h2 k

theorem h_P_le (u ue : ℝ) (D K : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) :
    (1 + u) ^ (D + 2 * K) * (1 + ue) ^ (K + 1)
      ≤ Real.exp (((D : ℝ) + 2 * K) * u + ((K : ℝ) + 1) * ue) := by
  have a1 := h_pow_le_exp u hu (D + 2 * K)
  have a2 := h_pow_le_exp ue hue (K + 1)
  rw [Real.exp_add]
  push_cast at a1 a2
  exact mul_le_mul a1 a2 (pow_nonneg (by linarith) _) (Real.exp_pos _).le

theorem h_Q_ge (u ue : ℝ) (D K : ℕ) (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hue : 0 ≤ ue)
    (hue1 : ue ≤ 1/64) (hK : ((K : ℝ) + D + 1) * (u + ue) ≤ 1/16) :
    Real.exp (-(((D : ℝ) + 2 * K + 1) * u + 17 * (1/16) * ((K : ℝ) + 1) * ue))
      ≤ (1 - u) ^ (D + 2 * K) * (1 - ue) ^ (K + 1) := by
  have a1 := h_exp_le_pow u hu (by linarith) (D + 2 * K)
  have a2 := h_exp_le_pow ue hue (by linarith) (K + 1)
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have hKK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have p1 := mul_nonneg hD hu
  have p2 := mul_nonneg hKK hue
  have p3 := mul_nonneg hD hue
  have p4 := mul_nonneg hKK hu
  have h1u : 0 < 1 - u := by linarith
  have h1ue : 0 < 1 - ue := by linarith
  have b1 : ((D + 2 * K : ℕ) : ℝ) * (u / (1 - u)) ≤ ((D : ℝ) + 2 * K + 1) * u := by
    push_cast
    rw [← mul_div_assoc, div_le_iff₀ h1u]
    have hk1 : ((D : ℝ) + 2 * K + 1) * u ≤ 1 := by linarith
    have := mul_le_mul_of_nonneg_right hk1 hu
    linarith
  have b2 : ((K + 1 : ℕ) : ℝ) * (ue / (1 - ue)) ≤ 17 * (1/16) * ((K : ℝ) + 1) * ue := by
    push_cast
    have b3 : ue / (1 - ue) ≤ 17 * (1/16) * ue := by
      rw [div_le_iff₀ h1ue]
      have := mul_le_mul_of_nonneg_right hue1 hue
      linarith
    have := mul_le_mul_of_nonneg_left b3 (by linarith : (0 : ℝ) ≤ (K : ℝ) + 1)
    linarith
  calc Real.exp (-(((D : ℝ) + 2 * K + 1) * u + 17 * (1/16) * ((K : ℝ) + 1) * ue))
      ≤ Real.exp (-(((D + 2 * K : ℕ) : ℝ) * (u / (1 - u)))
          + -(((K + 1 : ℕ) : ℝ) * (ue / (1 - ue)))) := Real.exp_le_exp.2 (by linarith)
    _ = Real.exp (-(((D + 2 * K : ℕ) : ℝ) * (u / (1 - u))))
          * Real.exp (-(((K + 1 : ℕ) : ℝ) * (ue / (1 - ue)))) := Real.exp_add _ _
    _ ≤ _ := mul_le_mul a1 a2 (Real.exp_pos _).le (pow_nonneg h1u.le _)

theorem h_consts (u ue : ℝ) (D K : ℕ) (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hue : 0 ≤ ue)
    (hue1 : ue ≤ 1/64) (hK : ((K : ℝ) + D + 1) * (u + ue) ≤ 1/16) :
    1 ≤ (1 + u) ^ (D + 2 * K) * (1 + ue) ^ (K + 1) ∧
    (1 + u) ^ (D + 2 * K) * (1 + ue) ^ (K + 1) ≤ 8/7 ∧
    7/8 ≤ (1 - u) ^ (D + 2 * K) * (1 - ue) ^ (K + 1) ∧
    (1 - u) ^ (D + 2 * K) * (1 - ue) ^ (K + 1) ≤ 1 := by
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have hKK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have p1 := mul_nonneg hD hu
  have p2 := mul_nonneg hKK hue
  have p3 := mul_nonneg hD hue
  have p4 := mul_nonneg hKK hu
  have c2 : ((D : ℝ) + 2 * K + 1) * u + 17 * (1/16) * ((K : ℝ) + 1) * ue ≤ 1/8 := by linarith
  have c1 : ((D : ℝ) + 2 * K) * u + ((K : ℝ) + 1) * ue ≤ 1/8 := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  · have h := h_P_le u ue D K hu hue
    have e1 : Real.exp (1/8 : ℝ) ≤ 8/7 := by
      have h1 := Real.add_one_le_exp (-(1/8) : ℝ)
      have h2 : Real.exp (-(1/8) : ℝ) * Real.exp (1/8 : ℝ) = 1 := by
        rw [← Real.exp_add]; simp
      have := mul_le_mul_of_nonneg_right h1 (Real.exp_pos (1/8 : ℝ)).le
      linarith
    exact h.trans ((Real.exp_le_exp.2 c1).trans e1)
  · have h := h_Q_ge u ue D K hu hu1 hue hue1 hK
    have h1 := Real.add_one_le_exp
      (-(((D : ℝ) + 2 * K + 1) * u + 17 * (1/16) * ((K : ℝ) + 1) * ue))
    linarith
  · exact mul_le_one₀ (pow_le_one₀ (by linarith) (by linarith)) (pow_nonneg (by linarith) _)
      (pow_le_one₀ (by linarith) (by linarith))

theorem h_leafU {p R S n a ue ηe : ℝ} (hp : 0 ≤ p) (hR : 1 ≤ R) (hS : 0 ≤ S) (hn : 0 ≤ n)
    (hue : 0 ≤ ue) (hηe : 0 ≤ ηe) (ha : ηe ≤ a) :
    p * ((1 + ue) * S + ηe * n) ≤ p * (1 + ue) * R * (S + a * n) := by
  have ha0 : 0 ≤ a := le_trans hηe ha
  have t1 := mul_le_mul_of_nonneg_right ha hn
  have t2 : 0 ≤ ue * (a * n) := mul_nonneg hue (mul_nonneg ha0 hn)
  have h1 : (1 + ue) * S + ηe * n ≤ (1 + ue) * (S + a * n) := by linarith
  have h0 : 0 ≤ (1 + ue) * (S + a * n) :=
    mul_nonneg (by linarith) (add_nonneg hS (mul_nonneg ha0 hn))
  have h2 : (1 + ue) * (S + a * n) ≤ R * ((1 + ue) * (S + a * n)) := le_mul_of_one_le_left h0 hR
  calc p * ((1 + ue) * S + ηe * n) ≤ p * (R * ((1 + ue) * (S + a * n))) :=
        mul_le_mul_of_nonneg_left (h1.trans h2) hp
    _ = _ := by ring

theorem h_leafL {q R S n a ue ηe : ℝ} (hq : 0 ≤ q) (hq1 : q ≤ 1) (hR : 0 ≤ R) (hR1 : R ≤ 1)
    (hS : 0 ≤ S) (hn : 0 ≤ n) (hue : 0 ≤ ue) (hue1 : ue ≤ 1) (hηe : 0 ≤ ηe) (ha : ηe ≤ a) :
    q * (1 - ue) * R * S - a * n ≤ q * ((1 - ue) * S + (-ηe) * n) := by
  have h0 : 0 ≤ q * (1 - ue) * S := mul_nonneg (mul_nonneg hq (by linarith)) hS
  have h1 : q * (1 - ue) * S * R ≤ q * (1 - ue) * S := mul_le_of_le_one_right h0 hR1
  have h2 : q * (ηe * n) ≤ ηe * n := mul_le_of_le_one_left (mul_nonneg hηe hn) hq1
  have h3 := mul_le_mul_of_nonneg_right ha hn
  linarith

theorem h_leaf (F : Rounding) (D : ℕ) (hs : small F) (A : List ℝ) (st : State_a)
    (h : fblock_a F D A st) (K : ℕ) :
    st.m = lmax A ∧
    st.d ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) *
        ((A.map fun x => Real.exp ((1 - F.u) * (x - lmax A))).sum
          + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * A.length) ∧
    (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) *
        (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A))).sum
          - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * A.length ≤ st.d := by
  obtain ⟨hu256, hue64, -, -, -⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨v_m, v_d, r1, r2, hr1, hvm, hsum, hvd, hst⟩ := h
  subst hvm
  subst hr1
  subst hvd
  subst hst
  have hterm : ∀ x y, (∃ q1 q2, F.add (x - lmax A) q1 ∧ F.exp q1 q2 ∧ y = q2) →
      max 0 (Real.exp ((x - lmax A) - F.u * |x - lmax A|) * (1 - F.ue) - F.ηe) ≤ y ∧
      y ≤ Real.exp ((x - lmax A) + F.u * |x - lmax A|) * (1 + F.ue) + F.ηe := by
    rintro x y ⟨q1, q2, ⟨δ, hδ, rfl⟩, hexp, rfl⟩
    obtain ⟨hl, hh, h0⟩ := F.exp_bounds hexp
    have hd : |(x - lmax A) * δ| ≤ F.u * |x - lmax A| := by
      rw [abs_mul]
      calc |x - lmax A| * |δ| ≤ |x - lmax A| * F.u := mul_le_mul_of_nonneg_left hδ (abs_nonneg _)
        _ = _ := mul_comm _ _
    obtain ⟨hd1, hd2⟩ := abs_le.1 hd
    have e1 : Real.exp ((x - lmax A) * (1 + δ)) ≤ Real.exp ((x - lmax A) + F.u * |x - lmax A|) :=
      Real.exp_le_exp.2 (by linarith)
    have e2 : Real.exp ((x - lmax A) - F.u * |x - lmax A|) ≤ Real.exp ((x - lmax A) * (1 + δ)) :=
      Real.exp_le_exp.2 (by linarith)
    have hue1 : 0 ≤ 1 - F.ue := by linarith
    constructor
    · apply max_le h0
      have := mul_le_mul_of_nonneg_right e2 hue1
      linarith
    · have := mul_le_mul_of_nonneg_right e1 (by linarith : (0 : ℝ) ≤ 1 + F.ue)
      linarith
  obtain ⟨hlo, hhi⟩ := fsum_bounds F D _ _ _ (fun x => le_max_left _ _) hterm A _ hsum
  have hmem : ∀ x ∈ A, x ≤ lmax A := fun x hx => le_lmax hx
  have hSp0 : 0 ≤ (A.map fun x => Real.exp ((1 - F.u) * (x - lmax A))).sum :=
    h_sum_nonneg _ A (fun x _ => (Real.exp_pos _).le)
  have hSm0 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A))).sum :=
    h_sum_nonneg _ A (fun x _ => (Real.exp_pos _).le)
  have hn0 : (0 : ℝ) ≤ A.length := Nat.cast_nonneg _
  have hKK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have ha : F.ηe ≤ 2 * ((K : ℝ) + 1) * (F.η + F.ηe) := by
    have := mul_nonneg hKK (by linarith : (0 : ℝ) ≤ F.η + F.ηe)
    linarith
  have s1 : (A.map fun x => Real.exp ((x - lmax A) + F.u * |x - lmax A|) * (1 + F.ue) + F.ηe).sum
      ≤ (1 + F.ue) * (A.map fun x => Real.exp ((1 - F.u) * (x - lmax A))).sum
        + F.ηe * A.length := by
    refine le_trans (h_sum_mono _ _ A ?_)
      (le_of_eq (h_sum_affine (fun x => Real.exp ((1 - F.u) * (x - lmax A))) (1 + F.ue) F.ηe A))
    intro x hx
    have : (x - lmax A) + F.u * |x - lmax A| = (1 - F.u) * (x - lmax A) := by
      rw [abs_of_nonpos (by linarith [hmem x hx])]; ring
    simp only [this]
    linarith
  have s2 : (1 - F.ue) * (A.map fun x => Real.exp ((1 + F.u) * (x - lmax A))).sum
        + (-F.ηe) * A.length
      ≤ (A.map fun x =>
          max 0 (Real.exp ((x - lmax A) - F.u * |x - lmax A|) * (1 - F.ue) - F.ηe)).sum := by
    refine le_trans
      (ge_of_eq (h_sum_affine (fun x => Real.exp ((1 + F.u) * (x - lmax A))) (1 - F.ue) (-F.ηe) A))
      (h_sum_mono _ _ A ?_)
    intro x hx
    have : (x - lmax A) - F.u * |x - lmax A| = (1 + F.u) * (x - lmax A) := by
      rw [abs_of_nonpos (by linarith [hmem x hx])]; ring
    simp only [this]
    apply le_max_of_le_right
    linarith
  refine ⟨rfl, ?_, ?_⟩
  · show v_d ≤ _
    have hP : (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1)
        = (1 + F.u) ^ D * (1 + F.ue) * ((1 + F.u) ^ (2 * K) * (1 + F.ue) ^ K) := by
      rw [pow_add, pow_succ]; ring
    rw [hP]
    have hR : 1 ≤ (1 + F.u) ^ (2 * K) * (1 + F.ue) ^ K :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
    have hp : 0 ≤ (1 + F.u) ^ D := pow_nonneg (by linarith) _
    exact hhi.trans ((mul_le_mul_of_nonneg_left s1 hp).trans
      (h_leafU hp hR hSp0 hn0 hue hηe ha))
  · show _ ≤ v_d
    have hQ : (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1)
        = (1 - F.u) ^ D * (1 - F.ue) * ((1 - F.u) ^ (2 * K) * (1 - F.ue) ^ K) := by
      rw [pow_add, pow_succ]; ring
    rw [hQ]
    have hR0 : 0 ≤ (1 - F.u) ^ (2 * K) * (1 - F.ue) ^ K :=
      mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
    have hR1 : (1 - F.u) ^ (2 * K) * (1 - F.ue) ^ K ≤ 1 :=
      mul_le_one₀ (pow_le_one₀ (by linarith) (by linarith)) (pow_nonneg (by linarith) _)
        (pow_le_one₀ (by linarith) (by linarith))
    have hq : 0 ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
    have hq1 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    exact (h_leafL hq hq1 hR0 hR1 hSm0 hn0 hue (by linarith) hηe ha).trans
      ((mul_le_mul_of_nonneg_left s2 hq).trans hlo)

theorem h_half_real {u ue η ηe P Q Sp Sm Ep Em a n d r2 δ e : ℝ}
    (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hue : 0 ≤ ue) (hue1 : ue ≤ 1/64) (hηe : 0 ≤ ηe)
    (hP1 : 1 ≤ P) (hP2 : P ≤ 8/7) (hQ7 : 7/8 ≤ Q) (hQ1 : Q ≤ 1)
    (hn : 1 ≤ n) (hSp0 : 0 ≤ Sp) (hSpn : Sp ≤ n) (hSm : 1 ≤ Sm)
    (han0 : 0 ≤ a * n) (han : a * n ≤ 1/8)
    (hEp : 0 < Ep) (hEp1 : Ep ≤ 1) (hEm : 0 < Em) (hEm1 : Em ≤ 1)
    (hdU : d ≤ P * (Sp + a * n)) (hdL : Q * Sm - a * n ≤ d)
    (hr0 : 0 ≤ r2) (hrU : r2 ≤ Ep * (1 + ue) + ηe) (hrL : Em * (1 - ue) - ηe ≤ r2)
    (hδ : |δ| ≤ u) (he : |e| ≤ η) :
    d * r2 * (1 + δ) + e ≤ P * (1 + ue) * (1 + u) * (Sp * Ep + a * n) + 2 * (1 + u) * n * ηe + η ∧
    Q * (1 - ue) * (1 - u) * (Sm * Em) - a * n - 2 * n * ηe - η ≤ d * r2 * (1 + δ) + e := by
  obtain ⟨hδ1, hδ2⟩ := abs_le.1 hδ
  obtain ⟨he1, he2⟩ := abs_le.1 he
  have hd0 : 0 ≤ d := by
    have := mul_le_mul hQ7 hSm zero_le_one (by linarith : (0 : ℝ) ≤ Q)
    linarith
  have hd2 : d ≤ 2 * n := by
    have := mul_le_mul hP2 (by linarith : Sp + a * n ≤ n + 1/8) (by linarith) (by norm_num : (0:ℝ) ≤ 8/7)
    linarith
  have hx0 : 0 ≤ d * r2 := mul_nonneg hd0 hr0
  have hue0 : 0 ≤ 1 - ue := by linarith
  have hx1 : d * r2 ≤ d * (Ep * (1 + ue) + ηe) := mul_le_mul_of_nonneg_left hrU hd0
  have hx2 : d * (Ep * (1 + ue)) ≤ P * (Sp + a * n) * (Ep * (1 + ue)) :=
    mul_le_mul_of_nonneg_right hdU (mul_nonneg hEp.le (by linarith))
  have hx3 : d * ηe ≤ 2 * n * ηe := mul_le_mul_of_nonneg_right hd2 hηe
  have hx4 : a * n * Ep ≤ a * n := mul_le_of_le_one_right han0 hEp1
  have hx5 : P * (1 + ue) * (a * n * Ep) ≤ P * (1 + ue) * (a * n) :=
    mul_le_mul_of_nonneg_left hx4 (mul_nonneg (by linarith) (by linarith))
  have hB : d * r2 ≤ P * (1 + ue) * (Sp * Ep + a * n) + 2 * n * ηe := by linarith
  have hy1 : d * (Em * (1 - ue) - ηe) ≤ d * r2 := mul_le_mul_of_nonneg_left hrL hd0
  have hy2 : (Q * Sm - a * n) * (Em * (1 - ue)) ≤ d * (Em * (1 - ue)) :=
    mul_le_mul_of_nonneg_right hdL (mul_nonneg hEm.le hue0)
  have hy4 : a * n * (Em * (1 - ue)) ≤ a * n :=
    mul_le_of_le_one_right han0 (mul_le_one₀ hEm1 hue0 (by linarith))
  have hC : Q * (1 - ue) * (Sm * Em) - a * n - 2 * n * ηe ≤ d * r2 := by linarith
  have hnη : 0 ≤ n * ηe := mul_nonneg (by linarith) hηe
  constructor
  · have t1 : d * r2 * δ ≤ d * r2 * u := mul_le_mul_of_nonneg_left hδ2 hx0
    have t2 := mul_le_mul_of_nonneg_right hB (by linarith : (0 : ℝ) ≤ 1 + u)
    linarith
  · have t1 : d * r2 * (-u) ≤ d * r2 * δ := mul_le_mul_of_nonneg_left hδ1 hx0
    have t2 := mul_le_mul_of_nonneg_right hC (by linarith : (0 : ℝ) ≤ 1 - u)
    have t3 : 0 ≤ u * (a * n + 2 * (n * ηe)) := mul_nonneg hu (by linarith)
    linarith

theorem h_half (F : Rounding) (D K : ℕ) (hs : small F) (L : List ℝ) (hL : L ≠ [])
    (d m r1 r2 r3 : ℝ) (hm : lmax L ≤ m)
    (hU : d ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) *
        ((L.map fun x => Real.exp ((1 - F.u) * (x - lmax L))).sum
          + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length))
    (hLo : (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) *
        (L.map fun x => Real.exp ((1 + F.u) * (x - lmax L))).sum
          - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length ≤ d)
    (hlen : (L.length : ℝ) * (F.η + F.ηe) ≤ F.u)
    (hK : ((K : ℝ) + D + 1) * (F.u + F.ue) ≤ 1/16)
    (h1 : F.add (lmax L - m) r1) (h2 : F.exp r1 r2) (h3 : F.mul (d * r2) r3) :
    r3 ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) * (1 + F.ue) * (1 + F.u) *
        ((L.map fun x => Real.exp ((1 - F.u) * (x - m))).sum
          + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length)
        + 2 * (1 + F.u) * L.length * F.ηe + F.η ∧
    (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) * (1 - F.ue) * (1 - F.u) *
        (L.map fun x => Real.exp ((1 + F.u) * (x - m))).sum
        - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length - 2 * L.length * F.ηe - F.η ≤ r3 := by
  obtain ⟨hu256, hue64, -, -, -⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨hP1, hP2, hQ1, hQ2⟩ := h_consts F.u F.ue D K hu hu256 hue hue64 hK
  have hn1 : (1 : ℝ) ≤ L.length := by
    have : 0 < L.length := List.length_pos_iff.2 hL
    exact_mod_cast this
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have hKK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have hSp0 : 0 ≤ (L.map fun x => Real.exp ((1 - F.u) * (x - lmax L))).sum :=
    h_sum_nonneg _ L (fun x _ => (Real.exp_pos _).le)
  have hSpn : (L.map fun x => Real.exp ((1 - F.u) * (x - lmax L))).sum ≤ L.length := by
    apply h_sum_le_length
    intro x hx
    apply Real.exp_le_one_iff.2
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ 1 - F.u) (sub_nonneg.2 (le_lmax hx))
    linarith
  have hSm1 := h_Sm_ge_one (1 + F.u) L hL
  have hηη : 0 ≤ F.η + F.ηe := by linarith
  have han0 : 0 ≤ 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length :=
    mul_nonneg (mul_nonneg (by linarith) hηη) (by linarith)
  have han : 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length ≤ 1/8 := by
    have t1 := mul_le_mul_of_nonneg_left hlen (by linarith : (0 : ℝ) ≤ (K : ℝ) + 1)
    have t2 := mul_nonneg hD hu
    have t3 : 0 ≤ ((K : ℝ) + D + 1) * F.ue := mul_nonneg (by linarith) hue
    linarith
  have hg : 0 ≤ m - lmax L := by linarith
  have hEp1 : Real.exp ((1 - F.u) * (lmax L - m)) ≤ 1 := by
    apply Real.exp_le_one_iff.2
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ 1 - F.u) hg
    linarith
  have hEm1 : Real.exp ((1 + F.u) * (lmax L - m)) ≤ 1 := by
    apply Real.exp_le_one_iff.2
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ 1 + F.u) hg
    linarith
  obtain ⟨δ, hδ, rfl⟩ := h1
  obtain ⟨hδ1, hδ2⟩ := abs_le.1 hδ
  obtain ⟨hl, hh, h0⟩ := F.exp_bounds h2
  have e1 : Real.exp ((lmax L - m) * (1 + δ)) ≤ Real.exp ((1 - F.u) * (lmax L - m)) := by
    apply Real.exp_le_exp.2
    have := mul_nonneg hg (by linarith : (0 : ℝ) ≤ δ + F.u)
    linarith
  have e2 : Real.exp ((1 + F.u) * (lmax L - m)) ≤ Real.exp ((lmax L - m) * (1 + δ)) := by
    apply Real.exp_le_exp.2
    have := mul_nonneg hg (by linarith : (0 : ℝ) ≤ F.u - δ)
    linarith
  have hrU : r2 ≤ Real.exp ((1 - F.u) * (lmax L - m)) * (1 + F.ue) + F.ηe := by
    have := mul_le_mul_of_nonneg_right e1 (by linarith : (0 : ℝ) ≤ 1 + F.ue)
    linarith
  have hrL : Real.exp ((1 + F.u) * (lmax L - m)) * (1 - F.ue) - F.ηe ≤ r2 := by
    have := mul_le_mul_of_nonneg_right e2 (by linarith : (0 : ℝ) ≤ 1 - F.ue)
    linarith
  obtain ⟨δ', e, hδ', he, rfl, -⟩ := h3
  have shP : (L.map fun x => Real.exp ((1 - F.u) * (x - lmax L))).sum
      * Real.exp ((1 - F.u) * (lmax L - m))
      = (L.map fun x => Real.exp ((1 - F.u) * (x - m))).sum := by
    apply h_sum_scale
    intro x
    rw [← Real.exp_add]; congr 1; ring
  have shM : (L.map fun x => Real.exp ((1 + F.u) * (x - lmax L))).sum
      * Real.exp ((1 + F.u) * (lmax L - m))
      = (L.map fun x => Real.exp ((1 + F.u) * (x - m))).sum := by
    apply h_sum_scale
    intro x
    rw [← Real.exp_add]; congr 1; ring
  have R := h_half_real hu hu256 hue hue64 hηe hP1 hP2 hQ1 hQ2 hn1 hSp0 hSpn hSm1 han0 han
    (Real.exp_pos _) hEp1 (Real.exp_pos _) hEm1 hU hLo h0 hrU hrL hδ' he
  rw [shP, shM] at R
  exact R

theorem h_node_real {u ue η ηe P Q SpL SpR SmL SmR a n1 n2 r3 r6 δ : ℝ}
    (hu : 0 ≤ u) (hu1 : u ≤ 1/256) (hue : 0 ≤ ue) (hue1 : ue ≤ 1/64) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (hP1 : 1 ≤ P) (hQ0 : 0 ≤ Q) (hQ7 : 7/8 ≤ Q * (1 - ue) * (1 - u) * (1 - u))
    (hn1 : 1 ≤ n1) (hn2 : 1 ≤ n2) (hSm : 1 ≤ SmL + SmR)
    (ha0 : 0 ≤ a) (han : (a + 2 * (η + ηe)) * (n1 + n2) ≤ 1/8)
    (h3U : r3 ≤ P * (1 + ue) * (1 + u) * (SpL + a * n1) + 2 * (1 + u) * n1 * ηe + η)
    (h6U : r6 ≤ P * (1 + ue) * (1 + u) * (SpR + a * n2) + 2 * (1 + u) * n2 * ηe + η)
    (h3L : Q * (1 - ue) * (1 - u) * SmL - a * n1 - 2 * n1 * ηe - η ≤ r3)
    (h6L : Q * (1 - ue) * (1 - u) * SmR - a * n2 - 2 * n2 * ηe - η ≤ r6)
    (hδ : |δ| ≤ u) :
    (r3 + r6) * (1 + δ) ≤ P * (1 + ue) * (1 + u) * (1 + u) *
        (SpL + SpR + (a + 2 * (η + ηe)) * (n1 + n2)) ∧
    Q * (1 - ue) * (1 - u) * (1 - u) * (SmL + SmR) - (a + 2 * (η + ηe)) * (n1 + n2)
      ≤ (r3 + r6) * (1 + δ) := by
  obtain ⟨hδ1, hδ2⟩ := abs_le.1 hδ
  have hN : 1 ≤ n1 + n2 := by linarith
  have hQ' : 0 ≤ Q * (1 - ue) * (1 - u) :=
    mul_nonneg (mul_nonneg hQ0 (by linarith)) (by linarith)
  have hQu : 0 ≤ Q * (1 - ue) * (1 - u) * u := mul_nonneg hQ' hu
  have hQ'7 : 7/8 ≤ Q * (1 - ue) * (1 - u) := by linarith
  have hQS : 7/8 ≤ Q * (1 - ue) * (1 - u) * (SmL + SmR) := by
    have := mul_le_mul hQ'7 hSm zero_le_one hQ'
    linarith
  have hηN : η ≤ η * (n1 + n2) := le_mul_of_one_le_right hη hN
  have hLB : Q * (1 - ue) * (1 - u) * (SmL + SmR) - (a + 2 * (η + ηe)) * (n1 + n2) ≤ r3 + r6 := by
    linarith
  have hs0 : 0 ≤ r3 + r6 := by linarith
  have hP' : 1 + u ≤ P * (1 + ue) * (1 + u) := by
    have : 1 ≤ P * (1 + ue) := one_le_mul_of_one_le_of_one_le hP1 (by linarith)
    exact le_mul_of_one_le_left (by linarith) this
  have hηeN : 0 ≤ 2 * ηe * (n1 + n2) := mul_nonneg (by linarith) (by linarith)
  have hηN0 : 0 ≤ 2 * η * (n1 + n2) := mul_nonneg (by linarith) (by linarith)
  have t1 := mul_le_mul_of_nonneg_right hP' hηeN
  have t2 : 2 * η * (n1 + n2) ≤ P * (1 + ue) * (1 + u) * (2 * η * (n1 + n2)) :=
    le_mul_of_one_le_left hηN0 (by linarith)
  have hS : r3 + r6 ≤ P * (1 + ue) * (1 + u) * (SpL + SpR + (a + 2 * (η + ηe)) * (n1 + n2)) := by
    linarith
  constructor
  · have t3 : (r3 + r6) * δ ≤ (r3 + r6) * u := mul_le_mul_of_nonneg_left hδ2 hs0
    have t4 := mul_le_mul_of_nonneg_right hS (by linarith : (0 : ℝ) ≤ 1 + u)
    linarith
  · have t3 : (r3 + r6) * (-u) ≤ (r3 + r6) * δ := mul_le_mul_of_nonneg_left hδ1 hs0
    have t4 := mul_le_mul_of_nonneg_right hLB (by linarith : (0 : ℝ) ≤ 1 - u)
    have t5 : 0 ≤ u * ((a + 2 * (η + ηe)) * (n1 + n2)) :=
      mul_nonneg hu (mul_nonneg (by linarith) (by linarith))
    linarith

theorem h_node (F : Rounding) (D K : ℕ) (hs : small F) (L R : List ℝ) (hL : L ≠ []) (hR : R ≠ [])
    (a c st : State_a) (ham : a.m = lmax L) (hcm : c.m = lmax R)
    (haU : a.d ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) *
        ((L.map fun x => Real.exp ((1 - F.u) * (x - lmax L))).sum
          + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length))
    (haL : (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) *
        (L.map fun x => Real.exp ((1 + F.u) * (x - lmax L))).sum
          - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * L.length ≤ a.d)
    (hcU : c.d ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) *
        ((R.map fun x => Real.exp ((1 - F.u) * (x - lmax R))).sum
          + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * R.length))
    (hcL : (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) *
        (R.map fun x => Real.exp ((1 + F.u) * (x - lmax R))).sum
          - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * R.length ≤ c.d)
    (hlen : ((L ++ R).length : ℝ) * (F.η + F.ηe) ≤ F.u)
    (hK : (((K + 1 : ℕ) : ℝ) + D + 1) * (F.u + F.ue) ≤ 1/16)
    (hm : fmerge_a F a c st) :
    st.m = lmax (L ++ R) ∧
    st.d ≤ (1 + F.u) ^ (D + 2 * (K + 1)) * (1 + F.ue) ^ (K + 1 + 1) *
        (((L ++ R).map fun x => Real.exp ((1 - F.u) * (x - lmax (L ++ R)))).sum
          + 2 * (((K + 1 : ℕ) : ℝ) + 1) * (F.η + F.ηe) * (L ++ R).length) ∧
    (1 - F.u) ^ (D + 2 * (K + 1)) * (1 - F.ue) ^ (K + 1 + 1) *
        ((L ++ R).map fun x => Real.exp ((1 + F.u) * (x - lmax (L ++ R)))).sum
          - 2 * (((K + 1 : ℕ) : ℝ) + 1) * (F.η + F.ηe) * (L ++ R).length ≤ st.d := by
  have hs' := hs
  obtain ⟨hu256, hue64, -, -, -⟩ := hs'
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hηη : 0 ≤ F.η + F.ηe := by linarith
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have hKK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have hnL : (1 : ℝ) ≤ L.length := by
    have : 0 < L.length := List.length_pos_iff.2 hL
    exact_mod_cast this
  have hnR : (1 : ℝ) ≤ R.length := by
    have : 0 < R.length := List.length_pos_iff.2 hR
    exact_mod_cast this
  have hlen' : ((L.length : ℝ) + R.length) * (F.η + F.ηe) ≤ F.u := by
    have := hlen
    rw [List.length_append] at this
    push_cast at this
    exact this
  have hlenL : (L.length : ℝ) * (F.η + F.ηe) ≤ F.u := by
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ R.length) hηη
    linarith
  have hlenR : (R.length : ℝ) * (F.η + F.ηe) ≤ F.u := by
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ L.length) hηη
    linarith
  have hK1 : ((K : ℝ) + 1 + D + 1) * (F.u + F.ue) ≤ 1/16 := by
    have := hK
    push_cast at this
    exact this
  have hK' : ((K : ℝ) + D + 1) * (F.u + F.ue) ≤ 1/16 := by linarith
  obtain ⟨hP1, hP2, hQ1, hQ2⟩ := h_consts F.u F.ue D K hu hu256 hue hue64 hK'
  obtain ⟨-, -, hQ1', -⟩ := h_consts F.u F.ue D (K + 1) hu hu256 hue hue64 hK
  obtain ⟨v_m, v_d, r1, r2, r3, r4, r5, r6, r7, hvm, h1, h2, h3, h4, h5, h6, h7, hvd, hst⟩ := hm
  rw [ham, hcm] at hvm
  have hmA : lmax (L ++ R) = v_m := by rw [hvm]; exact lmax_append hL hR
  rw [ham] at h1
  rw [hcm] at h4
  have HL := h_half F D K hs L hL a.d v_m r1 r2 r3 (by rw [hvm]; exact le_max_left _ _)
    haU haL hlenL hK' h1 h2 h3
  have HR := h_half F D K hs R hR c.d v_m r4 r5 r6 (by rw [hvm]; exact le_max_right _ _)
    hcU hcL hlenR hK' h4 h5 h6
  obtain ⟨δ, hδ, h7e⟩ := h7
  have hSm := h_Sm_ge_one (1 + F.u) (L ++ R) (by simp [hL])
  rw [hmA, List.map_append, List.sum_append] at hSm
  have han : (2 * ((K : ℝ) + 1) * (F.η + F.ηe) + 2 * (F.η + F.ηe))
      * ((L.length : ℝ) + R.length) ≤ 1/8 := by
    have t1 := mul_le_mul_of_nonneg_left hlen' (by linarith : (0 : ℝ) ≤ (K : ℝ) + 2)
    have t2 := mul_nonneg hD hu
    have t3 : 0 ≤ ((K : ℝ) + 1 + D + 1) * F.ue := mul_nonneg (by linarith) hue
    linarith
  have hQ7 : 7/8 ≤ (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) * (1 - F.ue) * (1 - F.u)
      * (1 - F.u) := by
    have e : (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) * (1 - F.ue) * (1 - F.u) * (1 - F.u)
        = (1 - F.u) ^ (D + 2 * (K + 1)) * (1 - F.ue) ^ (K + 1 + 1) := by ring
    rw [e]; exact hQ1'
  obtain ⟨kU, kL⟩ := h_node_real hu hu256 hue hue64 hη hηe hP1 (by linarith) hQ7 hnL hnR hSm
    (mul_nonneg (by linarith) hηη) han HL.1 HR.1 HL.2 HR.2 hδ
  subst hst
  refine ⟨hmA.symm, ?_, ?_⟩
  · show v_d ≤ _
    rw [hvd, h7e, hmA]
    refine kU.trans (le_of_eq ?_)
    simp only [List.map_append, List.sum_append, List.length_append]
    push_cast
    ring
  · show _ ≤ v_d
    rw [hvd, h7e, hmA]
    refine le_trans (le_of_eq ?_) kL
    simp only [List.map_append, List.sum_append, List.length_append]
    push_cast
    ring

theorem h_inv (F : Rounding) (D : ℕ) (hs : small F) :
    ∀ (t : Tree ℝ) (st : State_a), (∀ b ∈ t.leaves, b ≠ []) →
      Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      ∀ K : ℕ, t.depth ≤ K → (t.flat.length : ℝ) * (F.η + F.ηe) ≤ F.u →
        ((K : ℝ) + D + 1) * (F.u + F.ue) ≤ 1/16 →
        t.flat ≠ [] ∧ st.m = lmax t.flat ∧
        st.d ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) *
            ((t.flat.map fun x => Real.exp ((1 - F.u) * (x - lmax t.flat))).sum
              + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * t.flat.length) ∧
        (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) *
            (t.flat.map fun x => Real.exp ((1 + F.u) * (x - lmax t.flat))).sum
              - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * t.flat.length ≤ st.d := by
  intro t
  induction t with
  | leaf b =>
    intro st hne hev K _ _ _
    cases hev with
    | leaf hb =>
      exact ⟨hne b (by simp [Tree.leaves]), h_leaf F D hs b st hb K⟩
  | node l r ihl ihr =>
    intro st hne hev K hdep hlen hK
    cases hev with
    | @node _ _ a c _ hl hr hm =>
      have hηη : 0 ≤ F.η + F.ηe := by linarith [F.hη, F.hηe]
      change max l.depth r.depth + 1 ≤ K at hdep
      change ((l.flat ++ r.flat).length : ℝ) * (F.η + F.ηe) ≤ F.u at hlen
      cases K with
      | zero => omega
      | succ K' =>
        have hdl : l.depth ≤ K' := by
          have := le_max_left l.depth r.depth
          omega
        have hdr : r.depth ≤ K' := by
          have := le_max_right l.depth r.depth
          omega
        have hlen' : ((l.flat.length : ℝ) + r.flat.length) * (F.η + F.ηe) ≤ F.u := by
          have := hlen
          rw [List.length_append] at this
          push_cast at this
          exact this
        have hlenl : (l.flat.length : ℝ) * (F.η + F.ηe) ≤ F.u := by
          have := mul_nonneg (Nat.cast_nonneg r.flat.length : (0 : ℝ) ≤ _) hηη
          linarith
        have hlenr : (r.flat.length : ℝ) * (F.η + F.ηe) ≤ F.u := by
          have := mul_nonneg (Nat.cast_nonneg l.flat.length : (0 : ℝ) ≤ _) hηη
          linarith
        have hK' : ((K' : ℝ) + D + 1) * (F.u + F.ue) ≤ 1/16 := by
          have := hK
          push_cast at this
          have h0 : 0 ≤ F.u + F.ue := by linarith [F.hu, F.hue]
          linarith
        have hnel : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
        have hner : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
        obtain ⟨hLne, ham, haU, haL⟩ := ihl a hnel hl K' hdl hlenl hK'
        obtain ⟨hRne, hcm, hcU, hcL⟩ := ihr c hner hr K' hdr hlenr hK'
        have key := h_node F D K' hs l.flat r.flat hLne hRne a c st ham hcm haU haL hcU hcL
          hlen hK hm
        refine ⟨?_, key⟩
        show l.flat ++ r.flat ≠ []
        simp [hLne]

theorem h_final_real {u ue η ηe n Dr Kr P Q Sp Sm EM Z N d : ℝ}
    (hu : 0 ≤ u) (hue : 0 ≤ ue) (hη : 0 ≤ η) (hηe : 0 ≤ ηe) (hn : 1 ≤ n) (hDr : 0 ≤ Dr)
    (hKr : 0 ≤ Kr)
    (hlen : n * (η + ηe) ≤ u) (hK : (Kr + Dr + 1) * (u + ue) ≤ 1/16)
    (hP0 : 0 ≤ P)
    (hPexp : P ≤ Real.exp ((Dr + 2 * Kr) * u + (Kr + 1) * ue))
    (hQexp : Real.exp (-((Dr + 2 * Kr + 1) * u + 17 * (1/16) * (Kr + 1) * ue)) ≤ Q)
    (hQ7 : 7/8 ≤ Q)
    (hEM : 0 < EM) (hEMZ : EM ≤ Z) (hN : 0 ≤ N)
    (hTp : Sp * EM ≤ Z + u * N + n * (u ^ 2 * EM))
    (hTm : Real.exp (-(u * (N / Z))) * ((1 + u * (N / Z)) * Z - u * N) ≤ Sm * EM)
    (hSm : 1 ≤ Sm)
    (hU : d ≤ P * (Sp + 2 * (Kr + 1) * (η + ηe) * n))
    (hLo : Q * Sm - 2 * (Kr + 1) * (η + ηe) * n ≤ d) :
    |Real.log (d * EM) - Real.log Z| ≤ u * (N / Z) + n * u ^ 2 + (Dr + 2 * Kr + 1) * u
      + 17 * (1/16) * (Kr + 1) * ue + 4 * n * (Kr + 2) * (η + ηe) := by
  have hZ : 0 < Z := lt_of_lt_of_le hEM hEMZ
  have hG0 : 0 ≤ N / Z := div_nonneg hN hZ.le
  have hGZ : N / Z * Z = N := div_mul_cancel₀ N hZ.ne'
  generalize N / Z = G at hTm hG0 hGZ ⊢
  have hn0 : 0 ≤ n := by linarith
  have hηη : 0 ≤ η + ηe := by linarith
  have hne : 0 ≤ n * (η + ηe) := mul_nonneg hn0 hηη
  have hKne : 0 ≤ Kr * (n * (η + ηe)) := mul_nonneg hKr hne
  have hKu0 : 0 ≤ Kr * u := mul_nonneg hKr hu
  have hKu : (Kr + 1) * u ≤ 1/16 := by
    have h1 := mul_nonneg hDr hu
    have h2 : 0 ≤ (Kr + Dr + 1) * ue := mul_nonneg (by linarith) hue
    linarith
  have hβu : (Kr + 1) * (n * (η + ηe)) ≤ (Kr + 1) * u :=
    mul_le_mul_of_nonneg_left hlen (by linarith)
  obtain ⟨β, hβ⟩ : ∃ β, β = 2 * (Kr + 1) * (η + ηe) * n := ⟨_, rfl⟩
  obtain ⟨ε, hε⟩ : ∃ ε, ε = 4 * n * (Kr + 2) * (η + ηe) := ⟨_, rfl⟩
  rw [← hβ] at hU hLo
  rw [← hε]
  have hβ0 : 0 ≤ β := by rw [hβ]; linarith
  have hβ8 : β ≤ 1/8 := by rw [hβ]; linarith
  have hε2 : ε ≤ 1/2 := by rw [hε]; linarith
  have hεβ : 2 * β ≤ ε := by rw [hβ, hε]; linarith
  have hε0 : 0 ≤ ε := by linarith
  have hnu : 0 ≤ n * u ^ 2 := mul_nonneg hn0 (sq_nonneg u)
  have hGZ' : u * N = u * G * Z := by rw [← hGZ]; ring
  have hKue : 0 ≤ (Kr + 1) * ue := mul_nonneg (by linarith) hue
  -- upper
  have a1 : n * (u ^ 2 * EM) ≤ n * u ^ 2 * Z := by
    have := mul_le_mul_of_nonneg_left hEMZ hnu
    linarith
  have a2 : β * EM ≤ β * Z := mul_le_mul_of_nonneg_left hEMZ hβ0
  have s2 : Sp * EM + β * EM ≤ Z * (1 + u * G + n * u ^ 2 + β) := by linarith
  have s3 : 1 + u * G + n * u ^ 2 + β ≤ Real.exp (u * G + n * u ^ 2 + β) := by
    linarith [Real.add_one_le_exp (u * G + n * u ^ 2 + β)]
  have hW1 : d * EM ≤ Z * Real.exp (u * G + n * u ^ 2 + (Dr + 2 * Kr + 1) * u
      + 17 * (1/16) * (Kr + 1) * ue + ε) := by
    calc d * EM ≤ P * (Sp + β) * EM := mul_le_mul_of_nonneg_right hU hEM.le
      _ = P * (Sp * EM + β * EM) := by ring
      _ ≤ P * (Z * (1 + u * G + n * u ^ 2 + β)) := mul_le_mul_of_nonneg_left s2 hP0
      _ ≤ P * (Z * Real.exp (u * G + n * u ^ 2 + β)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left s3 hZ.le) hP0
      _ ≤ Real.exp ((Dr + 2 * Kr) * u + (Kr + 1) * ue) * (Z * Real.exp (u * G + n * u ^ 2 + β)) :=
          mul_le_mul_of_nonneg_right hPexp (mul_nonneg hZ.le (Real.exp_pos _).le)
      _ = Z * Real.exp ((Dr + 2 * Kr) * u + (Kr + 1) * ue + (u * G + n * u ^ 2 + β)) := by
          rw [Real.exp_add ((Dr + 2 * Kr) * u + (Kr + 1) * ue)]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) hZ.le
  -- lower
  have hQS : 7/8 ≤ Q * Sm := by
    have := mul_le_mul hQ7 hSm zero_le_one (by linarith : (0 : ℝ) ≤ Q)
    linarith
  have he1 : Real.exp (-ε) * Real.exp ε = 1 := by rw [← Real.exp_add]; simp
  have he2 : Real.exp (-ε) * (1 + ε) ≤ Real.exp (-ε) * Real.exp ε :=
    mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp ε]) (Real.exp_pos _).le
  have he3 : Real.exp (-ε) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have he4 : (1 - Real.exp (-ε)) * (1 + ε) ≤ (1 - Real.exp (-ε)) * (3/2) :=
    mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have he5 : 4/3 * β ≤ 1 - Real.exp (-ε) := by linarith
  have key : β ≤ Q * Sm * (1 - Real.exp (-ε)) := by
    have := mul_le_mul hQS he5 (by linarith) (by linarith)
    linarith
  have hTm' : Real.exp (-(u * G)) * Z ≤ Sm * EM := by
    have : (1 + u * G) * Z - u * N = Z := by linarith
    rw [this] at hTm
    exact hTm
  have hW2 : Z * Real.exp (-(u * G + n * u ^ 2 + (Dr + 2 * Kr + 1) * u
      + 17 * (1/16) * (Kr + 1) * ue + ε)) ≤ d * EM := by
    calc Z * Real.exp (-(u * G + n * u ^ 2 + (Dr + 2 * Kr + 1) * u
          + 17 * (1/16) * (Kr + 1) * ue + ε))
        ≤ Z * Real.exp (-((Dr + 2 * Kr + 1) * u + 17 * (1/16) * (Kr + 1) * ue)
            + (-ε + -(u * G))) :=
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) hZ.le
      _ = Real.exp (-((Dr + 2 * Kr + 1) * u + 17 * (1/16) * (Kr + 1) * ue))
            * (Real.exp (-ε) * (Real.exp (-(u * G)) * Z)) := by
          rw [Real.exp_add, Real.exp_add]; ring
      _ ≤ Q * (Real.exp (-ε) * (Sm * EM)) :=
          mul_le_mul hQexp (mul_le_mul_of_nonneg_left hTm' (Real.exp_pos _).le)
            (mul_nonneg (Real.exp_pos _).le (mul_nonneg (Real.exp_pos _).le hZ.le))
            (by linarith)
      _ = (Q * Sm * Real.exp (-ε)) * EM := by ring
      _ ≤ (Q * Sm - β) * EM := mul_le_mul_of_nonneg_right (by linarith) hEM.le
      _ ≤ d * EM := mul_le_mul_of_nonneg_right hLo hEM.le
  have hWpos : 0 < d * EM := lt_of_lt_of_le (mul_pos hZ (Real.exp_pos _)) hW2
  have l1 := Real.log_le_log hWpos hW1
  rw [Real.log_mul hZ.ne' (Real.exp_ne_zero _), Real.log_exp] at l1
  have l2 := Real.log_le_log (mul_pos hZ (Real.exp_pos _)) hW2
  rw [Real.log_mul hZ.ne' (Real.exp_ne_zero _), Real.log_exp] at l2
  rw [abs_le]
  constructor <;> linarith

theorem h_final (F : Rounding) (D K : ℕ) (hs : small F) (X : List ℝ) (hX : X ≠ [])
    (hlen : (X.length : ℝ) * (F.η + F.ηe) ≤ F.u)
    (hK : ((K : ℝ) + D + 1) * (F.u + F.ue) ≤ 1/16)
    (st : State_a) (hm : st.m = lmax X)
    (hU : st.d ≤ (1 + F.u) ^ (D + 2 * K) * (1 + F.ue) ^ (K + 1) *
        ((X.map fun x => Real.exp ((1 - F.u) * (x - lmax X))).sum
          + 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * X.length))
    (hLo : (1 - F.u) ^ (D + 2 * K) * (1 - F.ue) ^ (K + 1) *
        (X.map fun x => Real.exp ((1 + F.u) * (x - lmax X))).sum
          - 2 * ((K : ℝ) + 1) * (F.η + F.ηe) * X.length ≤ st.d) :
    |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤
      ((F.u * (gapG X)) + ((X.length : ℝ) * (F.u ^ 2))
        + (((D : ℝ) + ((2 : ℝ) * (K : ℝ)) + (1 : ℝ)) * F.u)
        + (((17 : ℝ) * ((1 : ℝ) / 16)) * ((K : ℝ) + (1 : ℝ)) * F.ue)
        + ((4 : ℝ) * (X.length : ℝ) * ((K : ℝ) + (2 : ℝ)) * (F.η + F.ηe))) := by
  have hs' := hs
  obtain ⟨hu256, hue64, -, -, -⟩ := hs'
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  obtain ⟨hP1, hP2, hQ1, hQ2⟩ := h_consts F.u F.ue D K hu hu256 hue hue64 hK
  have hn1 : (1 : ℝ) ≤ X.length := by
    have : 0 < X.length := List.length_pos_iff.2 hX
    exact_mod_cast this
  have hz : znorm st = st.d * Real.exp (lmax X) := by
    unfold znorm
    rw [one_div_div, zero_sub, Real.exp_neg, div_inv_eq_mul, hm]
  have hEMZ : Real.exp (lmax X) ≤ (X.map Real.exp).sum :=
    h_le_sum_of_mem Real.exp (fun x => (Real.exp_pos x).le) X (lmax X) (lmax_mem hX)
  have hN : 0 ≤ (X.map fun x => Real.exp x * (lmax X - x)).sum :=
    h_sum_nonneg _ X (fun x hx => mul_nonneg (Real.exp_pos x).le (sub_nonneg.2 (le_lmax hx)))
  have hTp := h_sum_upper F.u (lmax X) hu hu256 X (fun x hx => le_lmax hx)
  have hTm := h_sum_lower F.u (lmax X)
    ((X.map fun x => Real.exp x * (lmax X - x)).sum / (X.map Real.exp).sum) X
  have shP : (X.map fun x => Real.exp ((1 - F.u) * (x - lmax X))).sum * Real.exp (lmax X)
      = (X.map fun x => Real.exp (x + F.u * (lmax X - x))).sum := by
    apply h_sum_scale
    intro x
    rw [← Real.exp_add]; congr 1; ring
  have shM : (X.map fun x => Real.exp ((1 + F.u) * (x - lmax X))).sum * Real.exp (lmax X)
      = (X.map fun x => Real.exp (x - F.u * (lmax X - x))).sum := by
    apply h_sum_scale
    intro x
    rw [← Real.exp_add]; congr 1; ring
  rw [← shP] at hTp
  rw [← shM] at hTm
  have key := h_final_real hu hue hη hηe hn1 (Nat.cast_nonneg D) (Nat.cast_nonneg K) hlen hK
    (by linarith) (h_P_le F.u F.ue D K hu hue) (h_Q_ge F.u F.ue D K hu hu256 hue hue64 hK) hQ1
    (Real.exp_pos (lmax X)) hEMZ hN hTp hTm (h_Sm_ge_one (1 + F.u) X hX) hU hLo
  rw [hz]
  unfold gapG
  exact key

-- helper lemmas here
theorem gap_aux (M c : ℝ) (X : List ℝ) :
    (X.map fun x => Real.exp x * (M - x)).sum ≤
      c * (X.map Real.exp).sum + (X.length : ℝ) * Real.exp (M - c) - (X.map Real.exp).sum := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have h1 : (M - a - c) + 1 ≤ Real.exp (M - a - c) := Real.add_one_le_exp _
    have h2 : Real.exp a * Real.exp (M - a - c) = Real.exp (M - c) := by
      rw [← Real.exp_add]; congr 1; ring
    have h3 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos a).le
    nlinarith

theorem gap_exp_le (X : List ℝ) (hX : X ≠ []) :
    Real.exp (lmax X) ≤ (X.map Real.exp).sum := by
  apply List.single_le_sum
  · intro x hx
    obtain ⟨y, -, rfl⟩ := List.mem_map.1 hx
    exact (Real.exp_pos y).le
  · exact List.mem_map.2 ⟨_, lmax_mem hX, rfl⟩

theorem gap_main : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((X.length : ℝ) * (F.u ^ 2)) + (((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ)) + (1 : ℝ)) * F.u) + (((17 : ℝ) * ((1 : ℝ) / 16)) * ((t.depth : ℝ) + (1 : ℝ)) * F.ue) + ((4 : ℝ) * (X.length : ℝ) * ((t.depth : ℝ) + (2 : ℝ)) * (F.η + F.ηe))) := by
  intro F D lo hi X hX _ hs hlen t ht hne hK st hev
  subst ht
  have hK' : ((t.depth : ℝ) + D + 1) * (F.u + F.ue) ≤ 1 / 16 := by
    have h0 : (0 : ℝ) ≤ (t.depth : ℝ) + D + 1 := by positivity
    have := mul_nonneg h0 F.hul
    linarith
  obtain ⟨_, hm, hU, hLo⟩ := h_inv F D hs t st hne hev t.depth le_rfl hlen hK'
  exact h_final F D t.depth hs t.flat hX hlen hK' st hm hU hLo

theorem gap_le_log : ∀ (X : List ℝ), X ≠ [] →
    gapG X ≤ (Real.log (X.length : ℝ)) := by
  intro X hX
  have hn : (0 : ℝ) < (X.length : ℝ) := by
    have := List.length_pos_iff.2 hX
    exact_mod_cast this
  have hZ : 0 < (X.map Real.exp).sum :=
    lt_of_lt_of_le (Real.exp_pos _) (gap_exp_le X hX)
  have h := gap_aux (lmax X) (Real.log (X.length : ℝ)) X
  have h2 : (X.length : ℝ) * Real.exp (lmax X - Real.log (X.length : ℝ)) = Real.exp (lmax X) := by
    rw [Real.exp_sub, Real.exp_log hn]; field_simp
  rw [h2] at h
  have h3 := gap_exp_le X hX
  unfold gapG
  rw [div_le_iff₀ hZ]
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (Real.log (X.length : ℝ))) + ((X.length : ℝ) * (F.u ^ 2)) + (((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ)) + (1 : ℝ)) * F.u) + (((17 : ℝ) * ((1 : ℝ) / 16)) * ((t.depth : ℝ) + (1 : ℝ)) * F.ue) + ((4 : ℝ) * (X.length : ℝ) * ((t.depth : ℝ) + (2 : ℝ)) * (F.η + F.ηe))) := by
  intro F D lo hi X hX hlo hsmall htiny t hflat hleaves hdeep st hst
  have h1 := gap_main F D lo hi X hX hlo hsmall htiny t hflat hleaves hdeep st hst
  have h2 := mul_le_mul_of_nonneg_left (gap_le_log X hX) F.hu
  exact le_trans h1 (by linarith)

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
