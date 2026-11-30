import FPStatements

namespace Discovery.FP.AttentionOnline

open Discovery Discovery.Library.AttentionOnline

-- helper lemmas here

lemma sum_le_affine {E : Type*} (A : List E) (f g g2 : E → ℝ) (a a2 b : ℝ)
    (h : ∀ e ∈ A, f e ≤ a * g e + a2 * g2 e + b) :
    (A.map f).sum ≤ a * (A.map g).sum + a2 * (A.map g2).sum + A.length * b := by
  induction A with
  | nil => simp
  | cons x xs ih =>
    have h1 := h x (by simp)
    have h2 := ih (fun e he => h e (by simp [he]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    linarith

lemma sum_ge_affine {E : Type*} (A : List E) (f g g2 : E → ℝ) (a a2 b : ℝ)
    (h : ∀ e ∈ A, a * g e + a2 * g2 e + b ≤ f e) :
    a * (A.map g).sum + a2 * (A.map g2).sum + A.length * b ≤ (A.map f).sum := by
  induction A with
  | nil => simp
  | cons x xs ih =>
    have h1 := h x (by simp)
    have h2 := ih (fun e he => h e (by simp [he]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    linarith

lemma abs_sum_map_le {E : Type*} (A : List E) (c : E → ℝ) :
    |(A.map c).sum| ≤ (A.map fun x => |c x|).sum := by
  induction A with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (abs_add_le _ _).trans (by linarith)

lemma sum_map_nonneg {E : Type*} (A : List E) (f : E → ℝ) (h : ∀ e ∈ A, 0 ≤ f e) :
    0 ≤ (A.map f).sum := by
  apply List.sum_nonneg
  intro x hx
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hx
  exact h e he

lemma feval_abs {E : Type*} (F : Rounding) (term : E → ℝ → Prop) (c r : E → ℝ)
    (hterm : ∀ x y, term x y → |y - c x| ≤ r x) :
    ∀ (t : Tree E) (w : ℝ),
      Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
      ∀ D : ℕ, t.depth ≤ D →
      |w - (t.flat.map c).sum| ≤ (1 + F.u) ^ D * (t.flat.map fun x => r x + |c x|).sum
        - (t.flat.map fun x => |c x|).sum := by
  intro t w h
  induction h with
  | leaf hb =>
    intro D _
    obtain ⟨x, rfl, hx⟩ := hb
    have h1 := hterm x _ hx
    have h2 : (1:ℝ) ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith [F.hu])
    have h3 : 0 ≤ r x + |c x| := by linarith [(abs_nonneg _).trans h1, abs_nonneg (c x)]
    simp only [Tree.flat, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    nlinarith
  | @node l rt a b w hl hr hm ihl ihr =>
    intro D hD
    simp only [Tree.depth] at hD
    obtain ⟨D', rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
    have h1 := ihl D' (by omega)
    have h2 := ihr D' (by omega)
    obtain ⟨δ, hδ, rfl⟩ := hm
    have hu := F.hu
    simp only [Tree.flat, List.map_append, List.sum_append]
    have hAl := abs_sum_map_le l.flat c
    have hAr := abs_sum_map_le rt.flat c
    set Sl := (l.flat.map c).sum
    set Sr := (rt.flat.map c).sum
    set Al := (l.flat.map fun x => |c x|).sum
    set Ar := (rt.flat.map fun x => |c x|).sum
    set Rl := (l.flat.map fun x => r x + |c x|).sum
    set Rr := (rt.flat.map fun x => r x + |c x|).sum
    have e1 : (a + b) * (1 + δ) - (Sl + Sr) = ((a - Sl) + (b - Sr)) * (1 + δ) + δ * (Sl + Sr) := by
      ring
    have hd1 : |1 + δ| ≤ 1 + F.u := by
      rw [abs_le] at *; constructor <;> linarith [hδ.1, hδ.2]
    have b1 : |((a - Sl) + (b - Sr)) * (1 + δ)| ≤ (|a - Sl| + |b - Sr|) * (1 + F.u) := by
      rw [abs_mul]
      exact mul_le_mul (abs_add_le _ _) hd1 (abs_nonneg _) (by positivity)
    have b2 : |δ * (Sl + Sr)| ≤ F.u * (Al + Ar) := by
      rw [abs_mul]
      exact mul_le_mul hδ ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) hu
    rw [e1]
    refine (abs_add_le _ _).trans ?_
    have b3 : (|a - Sl| + |b - Sr|) * (1 + F.u) ≤
        ((1 + F.u) ^ D' * Rl - Al + ((1 + F.u) ^ D' * Rr - Ar)) * (1 + F.u) :=
      mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    have e2 : (1 + F.u) ^ (D' + 1) = (1 + F.u) ^ D' * (1 + F.u) := pow_succ _ _
    rw [e2]
    nlinarith

lemma fsum_abs {E : Type*} (F : Rounding) (D : ℕ) (term : E → ℝ → Prop) (c r : E → ℝ)
    (hterm : ∀ x y, term x y → |y - c x| ≤ r x) (A : List E) (w : ℝ)
    (h : fsum F D term A w) :
    |w - (A.map c).sum| ≤ (1 + F.u) ^ D * (A.map fun x => r x + |c x|).sum
        - (A.map fun x => |c x|).sum := by
  obtain ⟨t, rfl, _, hd, hev⟩ := h
  exact feval_abs F term c r hterm t w hev D hd

-- the key inequality behind symmetric closeness
lemma exp_key (u ue x : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hue0 : 0 ≤ ue) (hue1 : ue ≤ 1) :
    2 * Real.exp x ≤ (1 + u) * (1 + ue) * Real.exp (x + u * |x|)
      + (1 - u) * (1 - ue) * Real.exp (x - u * |x|) := by
  have ht : 1 ≤ Real.exp (u * |x|) := Real.one_le_exp (mul_nonneg hu0 (abs_nonneg _))
  have hs : Real.exp (u * |x|) * Real.exp (-(u * |x|)) = 1 := by
    rw [← Real.exp_add]; simp
  have hs0 : 0 < Real.exp (-(u * |x|)) := Real.exp_pos _
  have e1 : Real.exp (x + u * |x|) = Real.exp x * Real.exp (u * |x|) := Real.exp_add _ _
  have e2 : Real.exp (x - u * |x|) = Real.exp x * Real.exp (-(u * |x|)) := by
    rw [sub_eq_add_neg, Real.exp_add]
  rw [e1, e2]
  set t := Real.exp (u * |x|)
  set s := Real.exp (-(u * |x|))
  have hz : 0 < Real.exp x := Real.exp_pos _
  have hs1 : s ≤ 1 := by nlinarith
  have hb0 : 0 ≤ (1 - u) * (1 - ue) := mul_nonneg (by linarith) (by linarith)
  have hab : 0 ≤ (1 + u) * (1 + ue) - (1 - u) * (1 - ue) * s := by nlinarith [mul_nonneg hu0 hue0]
  have hmain : 2 ≤ (1 + u) * (1 + ue) * t + (1 - u) * (1 - ue) * s := by
    have h1 := mul_nonneg (sub_nonneg.2 ht) hab
    have h2 : (1 - u) * (1 - ue) * s * t = (1 - u) * (1 - ue) := by
      rw [mul_assoc, mul_comm s t, hs, mul_one]
    nlinarith [mul_nonneg hu0 hue0]
  nlinarith

lemma sub_round (F : Rounding) (x q : ℝ) (h : F.add x q) :
    x - F.u * |x| ≤ q ∧ q ≤ x + F.u * |x| := by
  have := F.add_err h
  rw [abs_le] at this
  constructor <;> linarith [this.1, this.2]

-- the rounded factor `r (1 + δ)` against its exact value `z`
lemma rho_bound (u ue ηe : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (_hue0 : 0 ≤ ue) (_hue1 : ue ≤ 1)
    (hηe : 0 ≤ ηe) (l z h r δ : ℝ)
    (hkey : 2 * z ≤ (1 + u) * (1 + ue) * h + (1 - u) * (1 - ue) * l)
    (hrlo : (1 - ue) * l - ηe ≤ r) (hrhi : r ≤ (1 + ue) * h + ηe) (hr0 : 0 ≤ r)
    (hδ : |δ| ≤ u) (_hl : 0 ≤ l) (_hh : 0 ≤ h) :
    |r * (1 + δ) - z| ≤ (1 + u) * ((1 + ue) * h + ηe) - z ∧ 0 ≤ r * (1 + δ) ∧
      r * (1 + δ) ≤ (1 + u) * ((1 + ue) * h + ηe) := by
  rw [abs_le] at hδ
  have h1 : r * (1 + δ) ≤ r * (1 + u) := mul_le_mul_of_nonneg_left (by linarith) hr0
  have h2 : r * (1 - u) ≤ r * (1 + δ) := mul_le_mul_of_nonneg_left (by linarith) hr0
  have h3 : r * (1 + u) ≤ ((1 + ue) * h + ηe) * (1 + u) :=
    mul_le_mul_of_nonneg_right hrhi (by linarith)
  have h4 : ((1 - ue) * l - ηe) * (1 - u) ≤ r * (1 - u) :=
    mul_le_mul_of_nonneg_right hrlo (by linarith)
  have h5 : 0 ≤ ηe * u := mul_nonneg hηe hu0
  refine ⟨?_, ?_, ?_⟩
  · rw [abs_le]; constructor <;> nlinarith
  · exact mul_nonneg hr0 (by linarith)
  · linarith

lemma add_up (u x U δ : ℝ) (hu1 : u ≤ 1) (hδ : |δ| ≤ u) (hx : x ≤ U) (hU : 0 ≤ U) :
    x * (1 + δ) ≤ (1 + u) * U := by
  rw [abs_le] at hδ
  rcases le_total 0 x with h | h
  · nlinarith [mul_le_mul_of_nonneg_left (show 1 + δ ≤ 1 + u by linarith) h]
  · nlinarith [mul_nonneg (neg_nonneg.2 h) (show 0 ≤ 1 + δ by linarith)]

lemma add_lo (u x X Y δ : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hδ : |δ| ≤ u) (hx : X - Y ≤ x)
    (hX : 0 ≤ X) (hY : 0 ≤ Y) :
    (1 - u) * X - (1 + u) * Y ≤ x * (1 + δ) := by
  rw [abs_le] at hδ
  rcases le_total 0 x with h | h
  · nlinarith [mul_le_mul_of_nonneg_left (show 1 - u ≤ 1 + δ by linarith) h,
      mul_nonneg hu0 hX, mul_nonneg hu0 hY]
  · nlinarith [mul_le_mul_of_nonneg_left (show 1 + δ ≤ 1 + u by linarith) (neg_nonneg.2 h),
      mul_nonneg hu0 hX, mul_nonneg hu0 hY]

set_option maxHeartbeats 800000 in
lemma side (u ue η ηe : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hue0 : 0 ≤ ue) (hue1 : ue ≤ 1)
    (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (T lam kk : ℝ) (hT : 1 ≤ T) (hlam0 : 0 ≤ lam) (hkk : 0 ≤ kk)
    (n p N pv qv sv V d o l z h : ℝ) (hn : 1 ≤ n) (hp0 : 0 ≤ p) (hpn : p ≤ n) (hN : 0 ≤ N)
    (hpv0 : 0 ≤ pv) (hpvV : pv ≤ V) (hsv : |sv| ≤ qv)
    (hl : 0 ≤ l) (hl1 : l ≤ 1) (hh0 : 0 ≤ h) (hh1 : h ≤ 1)
    (hkey : 2 * z ≤ (1 + u) * (1 + ue) * h + (1 - u) * (1 - ue) * l)
    (hd0 : 0 ≤ d) (hdU : d ≤ T * (p + (ηe * kk * n + η * (2 * n - 2))))
    (hdL : lam * N - T * (ηe * kk * n + η * (2 * n - 2)) ≤ d)
    (hO : |o - sv| ≤ (1 + u) * T * (pv + (ηe * kk * V + η * (3 * n - 2))) - qv)
    (r2 r3 r9 r10 : ℝ) (hr2lo : (1 - ue) * l - ηe ≤ r2) (hr2hi : r2 ≤ (1 + ue) * h + ηe)
    (hr20 : 0 ≤ r2) (hr9lo : (1 - ue) * l - ηe ≤ r9) (hr9hi : r9 ≤ (1 + ue) * h + ηe)
    (hr90 : 0 ≤ r9)
    (h3 : |r3 - d * r2| ≤ u * (d * r2) + η)
    (h10 : ∃ δ e, |δ| ≤ u ∧ |e| ≤ η ∧ r10 = o * r9 * (1 + δ) + e) :
    r3 ≤ (1 + u) * (1 + ue + ηe) * T * (p * h + (ηe * kk * n + η * (2 * n - 2)))
        + (1 + u) * T * ηe * n + η ∧
    (1 - u) * (1 - ue) * lam * (N * l)
        - (T * (1 + ηe) * (ηe * kk * n + η * (2 * n - 2)) + T * ηe * n + η) ≤ r3 ∧
    |r10 - sv * z| ≤ (1 + u) * (1 + ue) * ((1 + u) * T) * (pv * h)
        + (1 + u) * (1 + ue + ηe) * ((1 + u) * T) * (ηe * kk * V + η * (3 * n - 2))
        + (1 + u) * ηe * ((1 + u) * T) * V + η - qv * z := by
  have ha : 0 ≤ ηe * kk * n + η * (2 * n - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  set a := ηe * kk * n + η * (2 * n - 2) with ha_def
  have hV : 0 ≤ V := hpv0.trans hpvV
  have hab : 0 ≤ ηe * kk * V + η * (3 * n - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  set ab := ηe * kk * V + η * (3 * n - 2) with hab_def
  have hT0 : 0 ≤ T := by linarith
  rw [abs_le] at h3
  have hdr : 0 ≤ d * r2 := mul_nonneg hd0 hr20
  refine ⟨?_, ?_, ?_⟩
  · -- upper
    have h1 : d * r2 ≤ T * (p + a) * ((1 + ue) * h + ηe) :=
      mul_le_mul hdU hr2hi hr20 (mul_nonneg hT0 (by linarith))
    have h2 : (p + a) * ((1 + ue) * h + ηe) ≤ (1 + ue + ηe) * (p * h + a) + ηe * n := by
      have e : (1 + ue + ηe) * (p * h + a) + ηe * n - (p + a) * ((1 + ue) * h + ηe)
          = ηe * (p * h) + (1 + ue) * (a * (1 - h)) + ηe * (n - p) := by ring
      have : 0 ≤ ηe * (p * h) + (1 + ue) * (a * (1 - h)) + ηe * (n - p) := by
        have := mul_nonneg ha (sub_nonneg.2 hh1)
        have := mul_nonneg hηe (sub_nonneg.2 hpn)
        positivity
      linarith
    have h3' : T * ((p + a) * ((1 + ue) * h + ηe)) ≤ T * ((1 + ue + ηe) * (p * h + a) + ηe * n) :=
      mul_le_mul_of_nonneg_left h2 hT0
    have h4 : (1 + u) * (d * r2) ≤ (1 + u) * (T * ((1 + ue + ηe) * (p * h + a) + ηe * n)) :=
      mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    linarith [h3.2]
  · -- lower
    have hle : 0 ≤ (1 - ue) * l := mul_nonneg (by linarith) hl
    have hle1 : (1 - ue) * l ≤ 1 := by nlinarith
    have h1 : d * ((1 - ue) * l - ηe) ≤ d * r2 := mul_le_mul_of_nonneg_left hr2lo hd0
    have h2 : (lam * N - T * a) * ((1 - ue) * l) ≤ d * ((1 - ue) * l) :=
      mul_le_mul_of_nonneg_right hdL hle
    have h3' : T * a * ((1 - ue) * l) ≤ T * a := by
      have := mul_le_mul_of_nonneg_left hle1 (mul_nonneg hT0 ha); linarith
    have h4 : d * ηe ≤ T * (n + a) * ηe :=
      mul_le_mul_of_nonneg_right (hdU.trans (mul_le_mul_of_nonneg_left (by linarith) hT0)) hηe
    have hX : 0 ≤ (1 - ue) * lam * (N * l) := by
      have : 0 ≤ 1 - ue := by linarith
      positivity
    have hY : 0 ≤ T * (1 + ηe) * a + T * ηe * n := by positivity
    have h5 : (1 - ue) * lam * (N * l) - (T * (1 + ηe) * a + T * ηe * n) ≤ d * r2 := by
      linarith
    have h6 : (1 - u) * ((1 - ue) * lam * (N * l) - (T * (1 + ηe) * a + T * ηe * n))
        ≤ (1 - u) * (d * r2) := mul_le_mul_of_nonneg_left h5 (by linarith)
    have h7 := mul_nonneg hu0 hY
    linarith [h3.1]
  · obtain ⟨δ, e, hδ, he, rfl⟩ := h10
    obtain ⟨hρ1, hρ0, hρ2⟩ := rho_bound u ue ηe hu0 hu1 hue0 hue1 hηe l z h r9 δ hkey hr9lo
      hr9hi hr90 hδ hl hh0
    set ρ := r9 * (1 + δ) with hρ_def
    set R := (1 + u) * ((1 + ue) * h + ηe) with hR_def
    have hB : 0 ≤ (1 + u) * T * (pv + ab) - qv := (abs_nonneg _).trans hO
    have hqv : 0 ≤ qv := (abs_nonneg _).trans hsv
    have e1 : o * r9 * (1 + δ) + e - sv * z = (o - sv) * ρ + sv * (ρ - z) + e := by
      rw [hρ_def]; ring
    rw [e1]
    have b1 : |(o - sv) * ρ| ≤ ((1 + u) * T * (pv + ab) - qv) * R := by
      rw [abs_mul, abs_of_nonneg hρ0]
      exact mul_le_mul hO hρ2 hρ0 hB
    have b2 : |sv * (ρ - z)| ≤ qv * (R - z) := by
      rw [abs_mul]
      exact mul_le_mul hsv hρ1 (abs_nonneg _) hqv
    have b3 : |(o - sv) * ρ + sv * (ρ - z) + e| ≤ |(o - sv) * ρ| + |sv * (ρ - z)| + |e| :=
      by linarith [abs_add_le ((o - sv) * ρ + sv * (ρ - z)) e,
        abs_add_le ((o - sv) * ρ) (sv * (ρ - z))]
    have h2 : (pv + ab) * ((1 + ue) * h + ηe)
        ≤ (1 + ue) * (pv * h) + (1 + ue + ηe) * ab + ηe * V := by
      have e : (1 + ue) * (pv * h) + (1 + ue + ηe) * ab + ηe * V
            - (pv + ab) * ((1 + ue) * h + ηe)
          = ηe * (V - pv) + (1 + ue) * (ab * (1 - h)) := by ring
      have : 0 ≤ ηe * (V - pv) + (1 + ue) * (ab * (1 - h)) := by
        have := mul_nonneg hab (sub_nonneg.2 hh1)
        have := mul_nonneg hηe (sub_nonneg.2 hpvV)
        positivity
      linarith
    have h3' : (1 + u) * ((1 + u) * T) * ((pv + ab) * ((1 + ue) * h + ηe))
        ≤ (1 + u) * ((1 + u) * T) * ((1 + ue) * (pv * h) + (1 + ue + ηe) * ab + ηe * V) :=
      mul_le_mul_of_nonneg_left h2 (by positivity)
    have e2 : ((1 + u) * T * (pv + ab) - qv) * R + qv * (R - z)
        = (1 + u) * ((1 + u) * T) * ((pv + ab) * ((1 + ue) * h + ηe)) - qv * z := by
      rw [hR_def]; ring
    linarith

set_option maxHeartbeats 800000 in
lemma merge_real (u η ηe : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (A B C Tt lam1 P' A' E' kk : ℝ) (hA1 : 1 ≤ A) (hB0 : 0 ≤ B) (hBA : B ≤ A) (hC0 : 0 ≤ C)
    (hCA : C ≤ A) (hT0 : 0 ≤ Tt) (hTA : Tt ≤ A) (hlam1 : 0 ≤ lam1) (_hP0 : 0 ≤ P')
    (hPA : P' ≤ A') (_hE0 : 0 ≤ E') (hEA : E' ≤ A' * ηe) (hA'1 : 1 ≤ A') (hkk : 0 ≤ kk)
    (nL xL yL wL cL qL VL nR xR yR wR cR qR VR : ℝ)
    (hnL : 1 ≤ nL) (hxL : 0 ≤ xL) (hyL : 0 ≤ yL) (hwL : 0 ≤ wL) (hcL : |cL| ≤ qL) (hVL : 0 ≤ VL)
    (hnR : 1 ≤ nR) (hxR : 0 ≤ xR) (hyR : 0 ≤ yR) (hwR : 0 ≤ wR) (hcR : |cR| ≤ qR) (hVR : 0 ≤ VR)
    (r3 r10 r6 r13 r7 r14 : ℝ)
    (hL1 : r3 ≤ A * (xL + (ηe * kk * nL + η * (2 * nL - 2))) + B * ηe * nL + η)
    (hL2 : lam1 * yL - (C * (ηe * kk * nL + η * (2 * nL - 2)) + Tt * ηe * nL + η) ≤ r3)
    (hL3 : |r10 - cL| ≤ P' * wL + A' * (ηe * kk * VL + η * (3 * nL - 2)) + E' * VL + η - qL)
    (hR1 : r6 ≤ A * (xR + (ηe * kk * nR + η * (2 * nR - 2))) + B * ηe * nR + η)
    (hR2 : lam1 * yR - (C * (ηe * kk * nR + η * (2 * nR - 2)) + Tt * ηe * nR + η) ≤ r6)
    (hR3 : |r13 - cR| ≤ P' * wR + A' * (ηe * kk * VR + η * (3 * nR - 2)) + E' * VR + η - qR)
    (h7 : ∃ δ, |δ| ≤ u ∧ r7 = (r3 + r6) * (1 + δ))
    (h14 : ∃ δ, |δ| ≤ u ∧ r14 = (r10 + r13) * (1 + δ)) :
    r7 ≤ (1 + u) * (A * (xL + xR + (ηe * (kk + 1) * (nL + nR) + η * (2 * (nL + nR) - 2)))) ∧
    (1 - u) * (lam1 * (yL + yR))
        - (1 + u) * (A * (ηe * (kk + 1) * (nL + nR) + η * (2 * (nL + nR) - 2))) ≤ r7 ∧
    |r14 - (cL + cR)| ≤ (1 + u) * (A'
        * (wL + wR + (ηe * (kk + 1) * (VL + VR) + η * (3 * (nL + nR) - 2)))) - (qL + qR) := by
  have haL : 0 ≤ ηe * kk * nL + η * (2 * nL - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  have haR : 0 ≤ ηe * kk * nR + η * (2 * nR - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  have habL : 0 ≤ ηe * kk * VL + η * (3 * nL - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  have habR : 0 ≤ ηe * kk * VR + η * (3 * nR - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  have e1 : ηe * (kk + 1) * (nL + nR) + η * (2 * (nL + nR) - 2)
      = (ηe * kk * nL + η * (2 * nL - 2)) + (ηe * kk * nR + η * (2 * nR - 2))
        + (ηe * (nL + nR) + 2 * η) := by ring
  have e2 : ηe * (kk + 1) * (VL + VR) + η * (3 * (nL + nR) - 2)
      = (ηe * kk * VL + η * (3 * nL - 2)) + (ηe * kk * VR + η * (3 * nR - 2))
        + (ηe * (VL + VR) + 2 * η) := by ring
  rw [e1, e2]
  clear e1 e2
  generalize ηe * kk * nL + η * (2 * nL - 2) = aL at *
  generalize ηe * kk * nR + η * (2 * nR - 2) = aR at *
  generalize ηe * kk * VL + η * (3 * nL - 2) = abL at *
  generalize ηe * kk * VR + η * (3 * nR - 2) = abR at *
  have hen : 0 ≤ ηe * (nL + nR) := mul_nonneg hηe (by linarith)
  have heV : 0 ≤ ηe * (VL + VR) := mul_nonneg hηe (by linarith)
  have henL : B * ηe * nL + B * ηe * nR = B * (ηe * (nL + nR)) := by ring
  have henT : Tt * ηe * nL + Tt * ηe * nR = Tt * (ηe * (nL + nR)) := by ring
  have heVV : E' * VL + E' * VR ≤ A' * (ηe * (VL + VR)) := by
    have := mul_le_mul_of_nonneg_right hEA (show 0 ≤ VL + VR by linarith)
    linarith
  generalize ηe * (nL + nR) = en at *
  generalize ηe * (VL + VR) = eV at *
  obtain ⟨δ7, hδ7, rfl⟩ := h7
  obtain ⟨δ14, hδ14, rfl⟩ := h14
  have hA0 : 0 ≤ A := by linarith
  have hA'0 : 0 ≤ A' := by linarith
  have h1u : 0 ≤ 1 + u := by linarith
  refine ⟨?_, ?_, ?_⟩
  · have hU : 0 ≤ A * (xL + aL) + B * ηe * nL + η + (A * (xR + aR) + B * ηe * nR + η) := by
      have := mul_nonneg hB0 hen
      have h1 : 0 ≤ A * (xL + aL) := mul_nonneg hA0 (by linarith)
      have h2 : 0 ≤ A * (xR + aR) := mul_nonneg hA0 (by linarith)
      linarith
    have h1 := add_up u (r3 + r6) _ δ7 hu1 hδ7 (add_le_add hL1 hR1) hU
    have p1 := mul_nonneg (sub_nonneg.2 hBA) hen
    have p2 := mul_nonneg (sub_nonneg.2 hA1) hη
    have h2 : A * (xL + aL) + B * ηe * nL + η + (A * (xR + aR) + B * ηe * nR + η)
        ≤ A * (xL + xR + (aL + aR + (en + 2 * η))) := by linarith
    have h3 := mul_le_mul_of_nonneg_left h2 h1u
    linarith
  · have hX : 0 ≤ lam1 * (yL + yR) := mul_nonneg hlam1 (by linarith)
    have hY : 0 ≤ C * (aL + aR) + Tt * en + 2 * η := by
      have := mul_nonneg hC0 (add_nonneg haL haR)
      have := mul_nonneg hT0 hen
      linarith
    have h1 := add_lo u (r3 + r6) _ _ δ7 hu0 hu1 hδ7
      (show lam1 * (yL + yR) - (C * (aL + aR) + Tt * en + 2 * η) ≤ r3 + r6 by linarith) hX hY
    have p1 := mul_nonneg (sub_nonneg.2 hCA) (add_nonneg haL haR)
    have p2 := mul_nonneg (sub_nonneg.2 hTA) hen
    have p3 := mul_nonneg (sub_nonneg.2 hA1) hη
    have h2 : C * (aL + aR) + Tt * en + 2 * η ≤ A * (aL + aR + (en + 2 * η)) := by linarith
    have h3 := mul_le_mul_of_nonneg_left h2 h1u
    linarith
  · have hqL : 0 ≤ qL := (abs_nonneg _).trans hcL
    have hqR : 0 ≤ qR := (abs_nonneg _).trans hcR
    have e1 : (r10 + r13) * (1 + δ14) - (cL + cR)
        = ((r10 - cL) + (r13 - cR)) * (1 + δ14) + δ14 * (cL + cR) := by ring
    have hd1 : |1 + δ14| ≤ 1 + u := by
      rw [abs_le] at *; constructor <;> linarith [hδ14.1, hδ14.2]
    have b1 : |((r10 - cL) + (r13 - cR)) * (1 + δ14)| ≤ (|r10 - cL| + |r13 - cR|) * (1 + u) := by
      rw [abs_mul]
      exact mul_le_mul (abs_add_le _ _) hd1 (abs_nonneg _) (by positivity)
    have b2 : |δ14 * (cL + cR)| ≤ u * (qL + qR) := by
      rw [abs_mul]
      exact mul_le_mul hδ14 ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) hu0
    rw [e1]
    refine (abs_add_le _ _).trans ?_
    have b3 := mul_le_mul_of_nonneg_right (add_le_add hL3 hR3) h1u
    have p1 := mul_nonneg (sub_nonneg.2 hPA) (add_nonneg hwL hwR)
    have p3 := mul_nonneg (sub_nonneg.2 hA'1) hη
    have h2 : P' * wL + A' * abL + E' * VL + η + (P' * wR + A' * abR + E' * VR + η)
        ≤ A' * (wL + wR + (abL + abR + (eV + 2 * η))) := by linarith
    have h3 := mul_le_mul_of_nonneg_left h2 h1u
    linarith

lemma exp_up (u s m : ℝ) (h : s ≤ m) :
    Real.exp ((s - m) + u * |s - m|) = Real.exp (-((1 - u) * m)) * Real.exp ((1 - u) * s) := by
  rw [abs_of_nonpos (by linarith), ← Real.exp_add]; congr 1; ring

lemma exp_lo (u s m : ℝ) (h : s ≤ m) :
    Real.exp ((s - m) - u * |s - m|) = Real.exp (-((1 + u) * m)) * Real.exp ((1 + u) * s) := by
  rw [abs_of_nonpos (by linarith), ← Real.exp_add]; congr 1; ring

lemma exp_mid (s m : ℝ) : Real.exp (s - m) = Real.exp (-m) * Real.exp s := by
  rw [← Real.exp_add]; congr 1; ring

lemma list_facts (A : List (ℝ × ℝ)) (m u : ℝ) (hu1 : u ≤ 1)
    (hm : ∀ e ∈ A, e.1 ≤ m) :
    0 ≤ Real.exp (-((1 - u) * m)) * (A.map fun e => Real.exp ((1 - u) * e.1)).sum ∧
    Real.exp (-((1 - u) * m)) * (A.map fun e => Real.exp ((1 - u) * e.1)).sum ≤ A.length ∧
    0 ≤ Real.exp (-((1 + u) * m)) * (A.map fun e => Real.exp ((1 + u) * e.1)).sum ∧
    0 ≤ Real.exp (-((1 - u) * m)) * (A.map fun e => Real.exp ((1 - u) * e.1) * |e.2|).sum ∧
    Real.exp (-((1 - u) * m)) * (A.map fun e => Real.exp ((1 - u) * e.1) * |e.2|).sum
      ≤ (A.map fun e => |e.2|).sum ∧
    |Real.exp (-m) * (A.map fun e => Real.exp e.1 * e.2).sum|
      ≤ Real.exp (-m) * (A.map fun e => Real.exp e.1 * |e.2|).sum ∧
    0 ≤ (A.map fun e => |e.2|).sum := by
  have hE : Real.exp (-((1 - u) * m)) * Real.exp ((1 - u) * m) = 1 := by
    rw [← Real.exp_add]; simp
  have hE0 : 0 < Real.exp (-((1 - u) * m)) := Real.exp_pos _
  have h1 : 0 ≤ (A.map fun e => Real.exp ((1 - u) * e.1)).sum :=
    sum_map_nonneg _ _ (fun e _ => (Real.exp_pos _).le)
  have h3 : 0 ≤ (A.map fun e => Real.exp ((1 + u) * e.1)).sum :=
    sum_map_nonneg _ _ (fun e _ => (Real.exp_pos _).le)
  have h4 : 0 ≤ (A.map fun e => Real.exp ((1 - u) * e.1) * |e.2|).sum :=
    sum_map_nonneg _ _ (fun e _ => mul_nonneg (Real.exp_pos _).le (abs_nonneg _))
  have h7 : 0 ≤ (A.map fun e => |e.2|).sum := sum_map_nonneg _ _ (fun e _ => abs_nonneg _)
  have hmono : ∀ e ∈ A, Real.exp ((1 - u) * e.1) ≤ Real.exp ((1 - u) * m) := fun e he =>
    Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (hm e he) (by linarith))
  have h2 := sum_le_affine A (fun e => Real.exp ((1 - u) * e.1)) (fun _ => 0) (fun _ => 0) 0 0
    (Real.exp ((1 - u) * m)) (fun e he => by simpa using hmono e he)
  have h5 := sum_le_affine A (fun e => Real.exp ((1 - u) * e.1) * |e.2|) (fun e => |e.2|)
    (fun _ => 0) (Real.exp ((1 - u) * m)) 0 0 (fun e he => by
      have := mul_le_mul_of_nonneg_right (hmono e he) (abs_nonneg e.2)
      simpa using this)
  simp only [zero_mul, add_zero, zero_add, mul_zero] at h2 h5
  refine ⟨mul_nonneg hE0.le h1, ?_, mul_nonneg (Real.exp_pos _).le h3, mul_nonneg hE0.le h4,
    ?_, ?_, h7⟩
  · have := mul_le_mul_of_nonneg_left h2 hE0.le
    calc _ ≤ _ := this
      _ = (A.length : ℝ) * (Real.exp (-((1 - u) * m)) * Real.exp ((1 - u) * m)) := by ring
      _ = _ := by rw [hE, mul_one]
  · have := mul_le_mul_of_nonneg_left h5 hE0.le
    calc _ ≤ _ := this
      _ = (Real.exp (-((1 - u) * m)) * Real.exp ((1 - u) * m)) * (A.map fun e => |e.2|).sum := by
        ring
      _ = _ := by rw [hE, one_mul]
  · rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
    have := abs_sum_map_le A (fun e => Real.exp e.1 * e.2)
    simpa only [abs_mul, Real.abs_exp] using this

lemma exp_lmax_le (A : List (ℝ × ℝ)) (hA : A ≠ []) (κ : ℝ) :
    1 ≤ Real.exp (-(κ * lmax (A.map Prod.fst))) * (A.map fun e => Real.exp (κ * e.1)).sum := by
  have hne : A.map Prod.fst ≠ [] := by simpa using hA
  obtain ⟨e, he, hee⟩ := List.mem_map.1 (lmax_mem hne)
  have h1 : Real.exp (κ * e.1) ≤ (A.map fun e => Real.exp (κ * e.1)).sum := by
    apply List.single_le_sum
    · intro x hx
      obtain ⟨y, _, rfl⟩ := List.mem_map.1 hx
      exact (Real.exp_pos _).le
    · exact List.mem_map.2 ⟨e, he, rfl⟩
  rw [← hee]
  have h2 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (-(κ * e.1))).le
  rw [← Real.exp_add] at h2
  simpa using h2

lemma leaf_arith_o (b u ue ηe η pvn V n T kk : ℝ) (hb : 1 ≤ b) (hu : 0 ≤ u) (hue : 0 ≤ ue)
    (hηe : 0 ≤ ηe) (hη : 0 ≤ η) (hpvn : 0 ≤ pvn) (hV : 0 ≤ V) (hn : 1 ≤ n)
    (hT : b * (1 + ue + ηe) ≤ T) (hkk : 1 ≤ kk) :
    b * ((1 + u) * (1 + ue) * pvn + (1 + u) * ηe * V + n * η)
      ≤ (1 + u) * T * (pvn + (ηe * kk * V + η * (3 * n - 2))) := by
  have e : (1 + u) * (b * (1 + ue + ηe)) * (pvn + (ηe * V + η * n))
      - b * ((1 + u) * (1 + ue) * pvn + (1 + u) * ηe * V + n * η)
      = (1 + u) * b * (ηe * pvn + (ue + ηe) * ηe * V)
        + b * n * η * ((1 + u) * (1 + ue + ηe) - 1) := by ring
  have h0 : 0 ≤ (1 + u) * (1 + ue + ηe) - 1 := by nlinarith [mul_nonneg hu (add_nonneg hue hηe)]
  have h1 : 0 ≤ (1 + u) * b * (ηe * pvn + (ue + ηe) * ηe * V)
        + b * n * η * ((1 + u) * (1 + ue + ηe) - 1) := by positivity
  have hY : 0 ≤ pvn + (ηe * V + η * n) := by positivity
  have h2 : (1 + u) * (b * (1 + ue + ηe)) * (pvn + (ηe * V + η * n))
      ≤ (1 + u) * T * (pvn + (ηe * V + η * n)) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hT (by linarith)) hY
  have hT0 : 0 ≤ T := le_trans (by positivity) hT
  have h3 : (1 + u) * T * (pvn + (ηe * V + η * n))
      ≤ (1 + u) * T * (pvn + (ηe * kk * V + η * (3 * n - 2))) := by
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    nlinarith [mul_nonneg (mul_nonneg hηe hV) (sub_nonneg.2 hkk),
      mul_nonneg hη (sub_nonneg.2 hn)]
  linarith

lemma leaf_arith_dU (b ue ηe η pn n T kk : ℝ) (hb : 1 ≤ b) (hue : 0 ≤ ue)
    (hηe : 0 ≤ ηe) (hη : 0 ≤ η) (hpn : 0 ≤ pn) (hn : 1 ≤ n)
    (hT : b * (1 + ue + ηe) ≤ T) (hkk : 1 ≤ kk) :
    b * ((1 + ue) * pn + n * ηe) ≤ T * (pn + (ηe * kk * n + η * (2 * n - 2))) := by
  have e : (b * (1 + ue + ηe)) * (pn + ηe * n) - b * ((1 + ue) * pn + n * ηe)
      = b * (ηe * pn + (ue + ηe) * ηe * n) := by ring
  have h1 : 0 ≤ b * (ηe * pn + (ue + ηe) * ηe * n) := by positivity
  have hY : 0 ≤ pn + ηe * n := by positivity
  have h2 : (b * (1 + ue + ηe)) * (pn + ηe * n) ≤ T * (pn + ηe * n) :=
    mul_le_mul_of_nonneg_right hT hY
  have hT0 : 0 ≤ T := le_trans (by positivity) hT
  have h3 : T * (pn + ηe * n) ≤ T * (pn + (ηe * kk * n + η * (2 * n - 2))) := by
    apply mul_le_mul_of_nonneg_left _ hT0
    nlinarith [mul_nonneg (mul_nonneg hηe (show 0 ≤ n by linarith)) (sub_nonneg.2 hkk),
      mul_nonneg hη (sub_nonneg.2 hn)]
  linarith

lemma leaf_arith_dL (bl ue ηe η Nn n T lam kk : ℝ) (_hbl0 : 0 ≤ bl) (hbl1 : bl ≤ 1)
    (hηe : 0 ≤ ηe) (hη : 0 ≤ η) (hNn : 0 ≤ Nn) (hn : 1 ≤ n)
    (hT : 1 ≤ T) (hlam : lam ≤ bl * (1 - ue)) (hkk : 1 ≤ kk) :
    lam * Nn - T * (ηe * kk * n + η * (2 * n - 2)) ≤ bl * ((1 - ue) * Nn - n * ηe) := by
  have h1 : lam * Nn ≤ bl * (1 - ue) * Nn := mul_le_mul_of_nonneg_right hlam hNn
  have hen : 0 ≤ ηe * n := mul_nonneg hηe (by linarith)
  have h2 : bl * (n * ηe) ≤ ηe * n := by nlinarith
  have h3 : ηe * n ≤ ηe * kk * n + η * (2 * n - 2) := by
    nlinarith [mul_nonneg hen (sub_nonneg.2 hkk), mul_nonneg hη (sub_nonneg.2 hn)]
  have h4 : ηe * kk * n + η * (2 * n - 2) ≤ T * (ηe * kk * n + η * (2 * n - 2)) := by
    nlinarith [mul_nonneg (hen.trans h3) (sub_nonneg.2 hT)]
  linarith

lemma exp_round (F : Rounding) (x q1 q2 : ℝ) (ha : F.add x q1) (he : F.exp q1 q2) :
    (1 - F.ue) * Real.exp (x - F.u * |x|) - F.ηe ≤ q2 ∧
    q2 ≤ (1 + F.ue) * Real.exp (x + F.u * |x|) + F.ηe ∧ 0 ≤ q2 := by
  obtain ⟨h1, h2⟩ := sub_round F x q1 ha
  obtain ⟨h3, h4, h5⟩ := F.exp_bounds he
  have h6 : Real.exp (x - F.u * |x|) ≤ Real.exp q1 := Real.exp_le_exp.2 h1
  have h7 : Real.exp q1 ≤ Real.exp (x + F.u * |x|) := Real.exp_le_exp.2 h2
  have h8 := mul_le_mul_of_nonneg_left h6 (show 0 ≤ 1 - F.ue by linarith [F.hue1])
  have h9 := mul_le_mul_of_nonneg_left h7 (show 0 ≤ 1 + F.ue by linarith [F.hue])
  refine ⟨by linarith, by linarith, h5⟩

set_option maxHeartbeats 800000 in
lemma leaf_inv (F : Rounding) (D : ℕ) (A : List (ℝ × ℝ)) (st : State_a ℝ)
    (h : fblock_a F D A st) (T lam kk : ℝ)
    (hT : (1 + F.u) ^ D * (1 + F.ue + F.ηe) ≤ T)
    (hlam : lam ≤ (1 - F.u) ^ D * (1 - F.ue)) (hkk : 1 ≤ kk) (hA : A ≠ []) :
    st.m = lmax (A.map Prod.fst) ∧ 0 ≤ st.d ∧
    st.d ≤ T * (Real.exp (-((1 - F.u) * lmax (A.map Prod.fst)))
        * (A.map fun e => Real.exp ((1 - F.u) * e.1)).sum
      + (F.ηe * kk * (A.length : ℝ) + F.η * (2 * (A.length : ℝ) - 2))) ∧
    lam * (Real.exp (-((1 + F.u) * lmax (A.map Prod.fst)))
        * (A.map fun e => Real.exp ((1 + F.u) * e.1)).sum)
      - T * (F.ηe * kk * (A.length : ℝ) + F.η * (2 * (A.length : ℝ) - 2)) ≤ st.d ∧
    |st.o - Real.exp (-lmax (A.map Prod.fst)) * (A.map fun e => Real.exp e.1 * e.2).sum|
      ≤ (1 + F.u) * T * (Real.exp (-((1 - F.u) * lmax (A.map Prod.fst)))
          * (A.map fun e => Real.exp ((1 - F.u) * e.1) * |e.2|).sum
        + (F.ηe * kk * (A.map fun e => |e.2|).sum + F.η * (3 * (A.length : ℝ) - 2)))
        - Real.exp (-lmax (A.map Prod.fst)) * (A.map fun e => Real.exp e.1 * |e.2|).sum := by
  obtain ⟨v_m, v_d, v_o, r1, r2, r3, hr1, hvm, hd, hvd, ho, hvo, rfl⟩ := h
  subst hvm hvd hvo hr1
  have hu0 := F.hu
  have hu1 := F.hu1
  have hue0 := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  set m := lmax (A.map Prod.fst) with hm_def
  have hm : ∀ e ∈ A, e.1 ≤ m := fun e he => le_lmax (List.mem_map.2 ⟨e, he, rfl⟩)
  have hn : (1 : ℝ) ≤ (A.length : ℝ) := by
    have : 0 < A.length := List.length_pos_iff.2 hA
    exact_mod_cast this
  obtain ⟨f1, f2, f3, f4, f5, f6, f7⟩ := list_facts A m F.u hu1.le hm
  have hb : (1 : ℝ) ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith)
  have hbl0 : (0 : ℝ) ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
  have hbl1 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have hT1 : 1 ≤ T := by
    refine le_trans ?_ hT
    nlinarith
  -- the d sum
  have hdb := fsum_bounds F D _
    (fun x : ℝ × ℝ => max 0 ((1 - F.ue) * Real.exp ((x.1 - m) - F.u * |x.1 - m|) - F.ηe))
    (fun x : ℝ × ℝ => (1 + F.ue) * Real.exp ((x.1 - m) + F.u * |x.1 - m|) + F.ηe)
    (fun x => le_max_left _ _)
    (fun x y hxy => by
      obtain ⟨q1, q2, ha, he, hy⟩ := hxy
      rw [hy]
      obtain ⟨g1, g2, g3⟩ := exp_round F _ q1 q2 ha he
      exact ⟨max_le g3 g1, g2⟩) A v_d hd
  obtain ⟨hdlo, hdhi⟩ := hdb
  have hsum_hi := sum_le_affine A
    (fun x : ℝ × ℝ => (1 + F.ue) * Real.exp ((x.1 - m) + F.u * |x.1 - m|) + F.ηe)
    (fun e => Real.exp ((1 - F.u) * e.1)) (fun _ => 0)
    ((1 + F.ue) * Real.exp (-((1 - F.u) * m))) 0 F.ηe (fun e he => by
      show (1 + F.ue) * Real.exp ((e.1 - m) + F.u * |e.1 - m|) + F.ηe ≤ _
      rw [exp_up F.u e.1 m (hm e he)]
      apply le_of_eq; ring)
  have hsum_lo := sum_ge_affine A
    (fun x : ℝ × ℝ => max 0 ((1 - F.ue) * Real.exp ((x.1 - m) - F.u * |x.1 - m|) - F.ηe))
    (fun e => Real.exp ((1 + F.u) * e.1)) (fun _ => 0)
    ((1 - F.ue) * Real.exp (-((1 + F.u) * m))) 0 (-F.ηe) (fun e he => by
      show _ ≤ max 0 ((1 - F.ue) * Real.exp ((e.1 - m) - F.u * |e.1 - m|) - F.ηe)
      refine le_trans (le_of_eq ?_) (le_max_right _ _)
      rw [exp_lo F.u e.1 m (hm e he)]; ring)
  simp only [zero_mul, add_zero] at hsum_hi hsum_lo
  have hlo0 : 0 ≤ (A.map fun x : ℝ × ℝ =>
      max 0 ((1 - F.ue) * Real.exp ((x.1 - m) - F.u * |x.1 - m|) - F.ηe)).sum :=
    sum_map_nonneg _ _ (fun e _ => le_max_left _ _)
  -- the o sum
  have hob := fsum_abs F D _ (fun x : ℝ × ℝ => Real.exp (x.1 - m) * x.2)
    (fun x : ℝ × ℝ => (1 + F.u) * ((1 + F.ue) * Real.exp ((x.1 - m) + F.u * |x.1 - m|) + F.ηe)
      * |x.2| + F.η - Real.exp (x.1 - m) * |x.2|)
    (fun x y hxy => by
      obtain ⟨q1, q2, q3, ha, he, hmul, hy⟩ := hxy
      rw [hy]
      obtain ⟨g1, g2, g3⟩ := exp_round F _ q1 q2 ha he
      obtain ⟨δ, e, hδ, he', hq3, _⟩ := hmul
      rw [hq3]
      obtain ⟨k1, k2, k3⟩ := rho_bound F.u F.ue F.ηe hu0 hu1.le hue0 hue1.le hηe _ _ _ q2 δ
        (exp_key F.u F.ue (x.1 - m) hu0 hu1.le hue0 hue1.le) g1 g2 g3 hδ
        (Real.exp_pos _).le (Real.exp_pos _).le
      have e1 : q2 * x.2 * (1 + δ) + e - Real.exp (x.1 - m) * x.2
          = (q2 * (1 + δ) - Real.exp (x.1 - m)) * x.2 + e := by ring
      rw [e1]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul]
      have := mul_le_mul_of_nonneg_right k1 (abs_nonneg x.2)
      linarith) A v_o ho
  have hc1 : (A.map fun x : ℝ × ℝ => Real.exp (x.1 - m) * x.2).sum
      = Real.exp (-m) * (A.map fun e => Real.exp e.1 * e.2).sum := by
    rw [← List.sum_map_mul_left]
    congr 1
    apply List.map_congr_left
    intro e _
    rw [exp_mid]; ring
  have hc2 : (A.map fun x : ℝ × ℝ => |Real.exp (x.1 - m) * x.2|).sum
      = Real.exp (-m) * (A.map fun e => Real.exp e.1 * |e.2|).sum := by
    rw [← List.sum_map_mul_left]
    congr 1
    apply List.map_congr_left
    intro e _
    rw [abs_mul, Real.abs_exp, exp_mid]; ring
  have hsum_o := sum_le_affine A
    (fun x : ℝ × ℝ => (1 + F.u) * ((1 + F.ue) * Real.exp ((x.1 - m) + F.u * |x.1 - m|) + F.ηe)
      * |x.2| + F.η - Real.exp (x.1 - m) * |x.2| + |Real.exp (x.1 - m) * x.2|)
    (fun e => Real.exp ((1 - F.u) * e.1) * |e.2|) (fun e => |e.2|)
    ((1 + F.u) * (1 + F.ue) * Real.exp (-((1 - F.u) * m))) ((1 + F.u) * F.ηe) F.η
    (fun e he => by
      show (1 + F.u) * ((1 + F.ue) * Real.exp ((e.1 - m) + F.u * |e.1 - m|) + F.ηe)
        * |e.2| + F.η - Real.exp (e.1 - m) * |e.2| + |Real.exp (e.1 - m) * e.2| ≤ _
      rw [exp_up F.u e.1 m (hm e he), abs_mul, Real.abs_exp]
      apply le_of_eq; ring)
  rw [hc1, hc2] at hob
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · exact le_trans (mul_nonneg hbl0 hlo0) hdlo
  · have h1 := mul_le_mul_of_nonneg_left hsum_hi (show (0:ℝ) ≤ (1 + F.u) ^ D by positivity)
    have h2 := leaf_arith_dU ((1 + F.u) ^ D) F.ue F.ηe F.η _ (A.length : ℝ) T kk hb hue0 hηe hη
      f1 hn hT hkk
    show v_d ≤ _
    linarith
  · have h1 := mul_le_mul_of_nonneg_left hsum_lo hbl0
    have h2 := leaf_arith_dL ((1 - F.u) ^ D) F.ue F.ηe F.η _ (A.length : ℝ) T lam kk hbl0 hbl1
      hηe hη f3 hn hT1 hlam hkk
    show _ ≤ v_d
    linarith
  · have h1 := mul_le_mul_of_nonneg_left hsum_o (show (0:ℝ) ≤ (1 + F.u) ^ D by positivity)
    have h2 := leaf_arith_o ((1 + F.u) ^ D) F.u F.ue F.ηe F.η _ _ (A.length : ℝ) T kk hb hu0
      hue0 hηe hη f4 f7 hn hT hkk
    show |v_o - _| ≤ _
    linarith

lemma coef_facts (u ue ηe T : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hηe : 0 ≤ ηe) (hT : 1 ≤ T) :
    1 ≤ (1 + u) * (1 + ue + ηe) * T ∧ 0 ≤ (1 + u) * T ∧
    (1 + u) * T ≤ (1 + u) * (1 + ue + ηe) * T ∧ 0 ≤ T * (1 + ηe) ∧
    T * (1 + ηe) ≤ (1 + u) * (1 + ue + ηe) * T ∧ T ≤ (1 + u) * (1 + ue + ηe) * T ∧
    0 ≤ (1 + u) * (1 + ue) * ((1 + u) * T) ∧
    (1 + u) * (1 + ue) * ((1 + u) * T) ≤ (1 + u) * (1 + ue + ηe) * ((1 + u) * T) ∧
    0 ≤ (1 + u) * ηe * ((1 + u) * T) ∧
    (1 + u) * ηe * ((1 + u) * T) ≤ (1 + u) * (1 + ue + ηe) * ((1 + u) * T) * ηe ∧
    1 ≤ (1 + u) * (1 + ue + ηe) * ((1 + u) * T) := by
  have hT0 : 0 ≤ T := by linarith
  have h0 : 1 ≤ (1 + u) * (1 + ue + ηe) := by nlinarith [mul_nonneg hu (add_nonneg hue hηe)]
  have h1 : 1 ≤ (1 + u) * (1 + ue + ηe) * T := by nlinarith
  have h2 : 1 ≤ (1 + u) * T := by nlinarith
  refine ⟨h1, by positivity, ?_, by positivity, ?_, ?_, by positivity, ?_, by positivity, ?_, ?_⟩
  · have e : (1 + u) * (1 + ue + ηe) * T - (1 + u) * T = (1 + u) * T * (ue + ηe) := by ring
    have : 0 ≤ (1 + u) * T * (ue + ηe) := by positivity
    linarith
  · have e : (1 + u) * (1 + ue + ηe) * T - T * (1 + ηe) = T * (ue + u * (1 + ue + ηe)) := by ring
    have : 0 ≤ T * (ue + u * (1 + ue + ηe)) := by positivity
    linarith
  · nlinarith
  · have e : (1 + u) * (1 + ue + ηe) * ((1 + u) * T) - (1 + u) * (1 + ue) * ((1 + u) * T)
        = (1 + u) * ηe * ((1 + u) * T) := by ring
    have : 0 ≤ (1 + u) * ηe * ((1 + u) * T) := by positivity
    linarith
  · have e : (1 + u) * (1 + ue + ηe) * ((1 + u) * T) * ηe - (1 + u) * ηe * ((1 + u) * T)
        = (1 + u) * ηe * ((1 + u) * T) * (ue + ηe) := by ring
    have : 0 ≤ (1 + u) * ηe * ((1 + u) * T) * (ue + ηe) := by positivity
    linarith
  · nlinarith

lemma exp_shift (u a M : ℝ) (h : a ≤ M) :
    Real.exp (-((1 - u) * a)) * Real.exp ((a - M) + u * |a - M|) = Real.exp (-((1 - u) * M)) ∧
    Real.exp (-((1 + u) * a)) * Real.exp ((a - M) - u * |a - M|) = Real.exp (-((1 + u) * M)) ∧
    Real.exp (-a) * Real.exp (a - M) = Real.exp (-M) := by
  rw [abs_of_nonpos (by linarith)]
  refine ⟨?_, ?_, ?_⟩ <;> · rw [← Real.exp_add]; congr 1; ring

lemma exp_le_one_facts (u a M : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (h : a ≤ M) :
    Real.exp ((a - M) + u * |a - M|) ≤ 1 ∧ Real.exp ((a - M) - u * |a - M|) ≤ 1 := by
  rw [abs_of_nonpos (by linarith)]
  constructor
  · apply Real.exp_le_one_iff.2
    nlinarith [mul_nonneg (show 0 ≤ M - a by linarith) (show 0 ≤ 1 - u by linarith)]
  · apply Real.exp_le_one_iff.2
    nlinarith [mul_nonneg (show 0 ≤ M - a by linarith) hu0]

set_option maxHeartbeats 1600000 in
lemma tree_inv (F : Rounding) (D K0 : ℕ) (N0 : ℝ)
    (Hpos : ∀ k : ℕ, k ≤ K0 →
      (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
        * (F.ηe * ((k : ℝ) + 1) * N0 + F.η * (2 * N0))
      ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1)) :
    ∀ (t : Tree (ℝ × ℝ)) (st : State_a ℝ),
      Tree.FEval (fblock_a F D) (fmerge_a F) t st → (∀ b ∈ t.leaves, b ≠ []) →
      t.depth ≤ K0 → (t.flat.length : ℝ) ≤ N0 →
      t.flat ≠ [] ∧ st.m = lmax (t.flat.map Prod.fst) ∧ 0 ≤ st.d ∧
      ∀ k : ℕ, t.depth ≤ k →
        st.d ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
          * (Real.exp (-((1 - F.u) * st.m))
              * (t.flat.map fun e => Real.exp ((1 - F.u) * e.1)).sum
            + (F.ηe * ((k : ℝ) + 1) * (t.flat.length : ℝ)
              + F.η * (2 * (t.flat.length : ℝ) - 2))) ∧
        (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1)
          * (Real.exp (-((1 + F.u) * st.m))
              * (t.flat.map fun e => Real.exp ((1 + F.u) * e.1)).sum)
          - (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
            * (F.ηe * ((k : ℝ) + 1) * (t.flat.length : ℝ)
              + F.η * (2 * (t.flat.length : ℝ) - 2)) ≤ st.d ∧
        |st.o - Real.exp (-st.m) * (t.flat.map fun e => Real.exp e.1 * e.2).sum|
          ≤ (1 + F.u) * ((1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1))
            * (Real.exp (-((1 - F.u) * st.m))
                * (t.flat.map fun e => Real.exp ((1 - F.u) * e.1) * |e.2|).sum
              + (F.ηe * ((k : ℝ) + 1) * (t.flat.map fun e => |e.2|).sum
                + F.η * (3 * (t.flat.length : ℝ) - 2)))
            - Real.exp (-st.m) * (t.flat.map fun e => Real.exp e.1 * |e.2|).sum := by
  have hu0 := F.hu
  have hu1 := F.hu1
  have hue0 := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  have hβ : (1 : ℝ) ≤ 1 + F.u := by linarith
  have hα : (1 : ℝ) ≤ 1 + F.ue + F.ηe := by linarith
  have hTk : ∀ k : ℕ, (1 : ℝ) ≤ (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1) :=
    fun k => one_le_mul_of_one_le_of_one_le (one_le_pow₀ hβ) (one_le_pow₀ hα)
  have hlamk : ∀ k : ℕ, (0 : ℝ) ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) :=
    fun k => mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  intro t st h
  induction h with
  | @leaf b w hb =>
    intro hleaves _ _
    have hA : b ≠ [] := hleaves b (by simp [Tree.leaves])
    have hall : ∀ k : ℕ, _ := fun k => leaf_inv F D b w hb
      ((1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1))
      ((1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1)) ((k : ℝ) + 1)
      (mul_le_mul (pow_le_pow_right₀ hβ (by omega)) (le_self_pow₀ hα (by omega))
        (by positivity) (by positivity))
      (mul_le_mul (pow_le_pow_of_le_one (by linarith) (by linarith) (by omega))
        (pow_le_of_le_one (by linarith) (by linarith) (by omega))
        (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _))
      (by have : (0:ℝ) ≤ (k:ℝ) := Nat.cast_nonneg k
          linarith) hA
    obtain ⟨hm, hd0, -⟩ := hall 0
    refine ⟨hA, hm, hd0, ?_⟩
    intro k _
    obtain ⟨-, -, i1, i2, i3⟩ := hall k
    simp only [Tree.flat]
    rw [hm]
    exact ⟨i1, i2, i3⟩
  | @node l r a c w hl hr hmg ihl ihr =>
    intro hleaves hdep hlen
    simp only [Tree.leaves, List.mem_append] at hleaves
    simp only [Tree.depth] at hdep
    simp only [Tree.flat, List.length_append, Nat.cast_add] at hlen
    have hnl0 : (0 : ℝ) ≤ (l.flat.length : ℝ) := Nat.cast_nonneg _
    have hnr0 : (0 : ℝ) ≤ (r.flat.length : ℝ) := Nat.cast_nonneg _
    obtain ⟨hLne, hLm, hLd0, hLinv⟩ := ihl (fun b hb => hleaves b (Or.inl hb)) (by omega)
      (by linarith)
    obtain ⟨hRne, hRm, hRd0, hRinv⟩ := ihr (fun b hb => hleaves b (Or.inr hb)) (by omega)
      (by linarith)
    have hne : l.flat ++ r.flat ≠ [] := by simp [hLne]
    obtain ⟨v_m, v_d, v_o, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14,
      hvm, h1, h2, h3, h4, h5, h6, h7, hvd, h8, h9, h10, h11, h12, h13, h14, hvo, rfl⟩ := hmg
    have hM : max a.m c.m = lmax ((l.flat ++ r.flat).map Prod.fst) := by
      rw [lmax_map_append Prod.fst hLne hRne, hLm, hRm]
    have hnL : (1 : ℝ) ≤ (l.flat.length : ℝ) := by
      have : 0 < l.flat.length := List.length_pos_iff.2 hLne
      exact_mod_cast this
    have hnR : (1 : ℝ) ≤ (r.flat.length : ℝ) := by
      have : 0 < r.flat.length := List.length_pos_iff.2 hRne
      exact_mod_cast this
    have hmL : ∀ e ∈ l.flat, e.1 ≤ a.m := fun e he => by
      rw [hLm]; exact le_lmax (List.mem_map.2 ⟨e, he, rfl⟩)
    have hmR : ∀ e ∈ r.flat, e.1 ≤ c.m := fun e he => by
      rw [hRm]; exact le_lmax (List.mem_map.2 ⟨e, he, rfl⟩)
    obtain ⟨fL1, fL2, fL3, fL4, fL5, fL6, fL7⟩ := list_facts l.flat a.m F.u hu1.le hmL
    obtain ⟨fR1, fR2, fR3, fR4, fR5, fR6, fR7⟩ := list_facts r.flat c.m F.u hu1.le hmR
    subst hvm
    have hLM : a.m ≤ max a.m c.m := le_max_left _ _
    have hRM : c.m ≤ max a.m c.m := le_max_right _ _
    obtain ⟨sL1, sL2, sL3⟩ := exp_shift F.u a.m (max a.m c.m) hLM
    obtain ⟨sR1, sR2, sR3⟩ := exp_shift F.u c.m (max a.m c.m) hRM
    obtain ⟨oL1, oL2⟩ := exp_le_one_facts F.u a.m (max a.m c.m) hu0 hu1.le hLM
    obtain ⟨oR1, oR2⟩ := exp_le_one_facts F.u c.m (max a.m c.m) hu0 hu1.le hRM
    obtain ⟨gL1, gL2, gL3⟩ := exp_round F _ r1 r2 h1 h2
    obtain ⟨gL4, gL5, gL6⟩ := exp_round F _ r8 r9 h8 h9
    obtain ⟨gR1, gR2, gR3⟩ := exp_round F _ r4 r5 h4 h5
    obtain ⟨gR4, gR5, gR6⟩ := exp_round F _ r11 r12 h11 h12
    have m3 : |r3 - a.d * r2| ≤ F.u * (a.d * r2) + F.η := by
      have := F.mul_err h3
      rwa [abs_of_nonneg (mul_nonneg hLd0 gL3)] at this
    have m6 : |r6 - c.d * r5| ≤ F.u * (c.d * r5) + F.η := by
      have := F.mul_err h6
      rwa [abs_of_nonneg (mul_nonneg hRd0 gR3)] at this
    have m10 : ∃ δ e, |δ| ≤ F.u ∧ |e| ≤ F.η ∧ r10 = a.o * r9 * (1 + δ) + e := by
      obtain ⟨δ, e, hδ, he, heq, _⟩ := h10
      exact ⟨δ, e, hδ, he, heq⟩
    have m13 : ∃ δ e, |δ| ≤ F.u ∧ |e| ≤ F.η ∧ r13 = c.o * r12 * (1 + δ) + e := by
      obtain ⟨δ, e, hδ, he, heq, _⟩ := h13
      exact ⟨δ, e, hδ, he, heq⟩
    refine ⟨hne, hM, ?_⟩
    have key : ∀ P Q : Prop, Q → (Q → P) → P ∧ Q := fun _ _ q f => ⟨f q, q⟩
    apply key
    · intro k hk
      simp only [Tree.depth] at hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      obtain ⟨iL1, iL2, iL3⟩ := hLinv k' (by omega)
      obtain ⟨iR1, iR2, iR3⟩ := hRinv k' (by omega)
      have hkk : (0 : ℝ) ≤ (k' : ℝ) + 1 := by positivity
      have hT := hTk k'
      have hlam := hlamk k'
      obtain ⟨c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11⟩ :=
        coef_facts F.u F.ue F.ηe _ hu0 hue0 hηe hT
      have sdL := side F.u F.ue F.η F.ηe hu0 hu1.le hue0 hue1.le hη hηe _ _ _ hT hlam hkk
        _ _ _ _ _ _ _ _ _ _ _ _ hnL fL1 fL2 fL3 fL4 fL5 fL6
        (Real.exp_pos _).le oL2 (Real.exp_pos _).le oL1
        (exp_key F.u F.ue (a.m - max a.m c.m) hu0 hu1.le hue0 hue1.le)
        hLd0 iL1 iL2 iL3 r2 r3 r9 r10 gL1 gL2 gL3 gL4 gL5 gL6 m3 m10
      have sdR := side F.u F.ue F.η F.ηe hu0 hu1.le hue0 hue1.le hη hηe _ _ _ hT hlam hkk
        _ _ _ _ _ _ _ _ _ _ _ _ hnR fR1 fR2 fR3 fR4 fR5 fR6
        (Real.exp_pos _).le oR2 (Real.exp_pos _).le oR1
        (exp_key F.u F.ue (c.m - max a.m c.m) hu0 hu1.le hue0 hue1.le)
        hRd0 iR1 iR2 iR3 r5 r6 r12 r13 gR1 gR2 gR3 gR4 gR5 gR6 m6 m13
      obtain ⟨sdL1, sdL2, sdL3⟩ := sdL
      obtain ⟨sdR1, sdR2, sdR3⟩ := sdR
      have res := merge_real F.u F.η F.ηe hu0 hu1.le hη hηe _ _ _ _ _ _ _ _ _
        c1 c2 c3 c4 c5 (by linarith) c6
        (mul_nonneg (mul_nonneg (by linarith) (by linarith)) hlam) c7 c8 c9 c10 c11 hkk
        _ _ _ _ _ _ _ _ _ _ _ _ _ _
        hnL (mul_nonneg fL1 (Real.exp_pos _).le) (mul_nonneg fL3 (Real.exp_pos _).le)
        (mul_nonneg fL4 (Real.exp_pos _).le)
        (by rw [abs_mul, abs_of_pos (Real.exp_pos _)]
            exact mul_le_mul_of_nonneg_right fL6 (Real.exp_pos _).le) fL7
        hnR (mul_nonneg fR1 (Real.exp_pos _).le) (mul_nonneg fR3 (Real.exp_pos _).le)
        (mul_nonneg fR4 (Real.exp_pos _).le)
        (by rw [abs_mul, abs_of_pos (Real.exp_pos _)]
            exact mul_le_mul_of_nonneg_right fR6 (Real.exp_pos _).le) fR7
        r3 r10 r6 r13 v_d v_o sdL1 sdL2 sdL3 sdR1 sdR2 sdR3 ⟨_, h7.choose_spec.1, by
          rw [hvd]; exact h7.choose_spec.2⟩ ⟨_, h14.choose_spec.1, by
          rw [hvo]; exact h14.choose_spec.2⟩
      obtain ⟨res1, res2, res3⟩ := res
      rw [mul_right_comm _ _ (Real.exp ((a.m - max a.m c.m) + F.u * |a.m - max a.m c.m|)), sL1,
        mul_right_comm _ _ (Real.exp ((c.m - max a.m c.m) + F.u * |c.m - max a.m c.m|)), sR1]
        at res1
      rw [mul_right_comm _ _ (Real.exp ((a.m - max a.m c.m) - F.u * |a.m - max a.m c.m|)), sL2,
        mul_right_comm _ _ (Real.exp ((c.m - max a.m c.m) - F.u * |c.m - max a.m c.m|)), sR2]
        at res2
      rw [mul_right_comm _ _ (Real.exp ((a.m - max a.m c.m) + F.u * |a.m - max a.m c.m|)), sL1,
        mul_right_comm _ _ (Real.exp ((c.m - max a.m c.m) + F.u * |c.m - max a.m c.m|)), sR1,
        mul_right_comm _ _ (Real.exp (a.m - max a.m c.m)), sL3,
        mul_right_comm _ _ (Real.exp (c.m - max a.m c.m)), sR3,
        mul_right_comm _ _ (Real.exp (a.m - max a.m c.m)), sL3,
        mul_right_comm _ _ (Real.exp (c.m - max a.m c.m)), sR3] at res3
      simp only [Tree.flat, List.map_append, List.sum_append, List.length_append, Nat.cast_add]
      refine ⟨?_, ?_, ?_⟩
      · refine le_trans res1 (le_of_eq ?_)
        push_cast; ring
      · refine le_trans (le_of_eq ?_) res2
        push_cast; ring
      · rw [mul_add (Real.exp (-max a.m c.m))]
        refine le_trans res3 (le_of_eq ?_)
        push_cast; ring
    intro hall
    -- positivity of the merged denominator
    obtain ⟨p1, p2, -⟩ := hall (max l.depth r.depth + 1) (by simp [Tree.depth])
    have hN1 := exp_lmax_le (l.flat ++ r.flat) hne (1 + F.u)
    rw [← hM] at hN1
    have hP := Hpos (max l.depth r.depth + 1) hdep
    simp only [Tree.flat] at p2
    have hT := hTk (max l.depth r.depth + 1)
    have hlam := hlamk (max l.depth r.depth + 1)
    have q1 := mul_le_mul_of_nonneg_left hN1 hlam
    have hkk : (0 : ℝ) ≤ ((max l.depth r.depth + 1 : ℕ) : ℝ) + 1 := by positivity
    have q2 : F.ηe * (((max l.depth r.depth + 1 : ℕ) : ℝ) + 1)
          * (((l.flat ++ r.flat).length : ℕ) : ℝ)
        + F.η * (2 * (((l.flat ++ r.flat).length : ℕ) : ℝ) - 2)
        ≤ F.ηe * (((max l.depth r.depth + 1 : ℕ) : ℝ) + 1) * N0 + F.η * (2 * N0) := by
      have hlen' : (((l.flat ++ r.flat).length : ℕ) : ℝ) ≤ N0 := by
        rw [List.length_append, Nat.cast_add]; exact hlen
      have := mul_le_mul_of_nonneg_left hlen' (mul_nonneg hηe hkk)
      have := mul_le_mul_of_nonneg_left hlen' hη
      linarith
    have q3 := mul_le_mul_of_nonneg_left q2 (show (0:ℝ) ≤ _ from le_trans zero_le_one hT)
    show 0 ≤ v_d
    linarith

lemma depth_lt_length {E : Type*} : ∀ t : Tree E, (∀ b ∈ t.leaves, b ≠ []) →
    t.depth + 1 ≤ t.flat.length
  | Tree.leaf b, h => by
    have : b ≠ [] := h b (by simp [Tree.leaves])
    have := List.length_pos_iff.2 this
    simp only [Tree.depth, Tree.flat]; omega
  | Tree.node l r, h => by
    have hl := depth_lt_length l (fun b hb => h b (by simp [Tree.leaves, hb]))
    have hr := depth_lt_length r (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp only [Tree.depth, Tree.flat, List.length_append]
    omega

lemma exp_phi (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 3 / 16) :
    Real.exp x ≤ 1 + 1377 / 1250 * x := by
  have h := Real.exp_bound' h0 (by linarith) (n := 3) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h
  norm_num at h
  have hx2 : x ^ 2 ≤ 3 / 16 * x := by nlinarith
  have hx3 : x ^ 3 ≤ 9 / 256 * x := by nlinarith [mul_nonneg h0 (mul_nonneg h0 h0)]
  nlinarith

lemma exp_eighth (x : ℝ) (h1 : x ≤ 1 / 8) : Real.exp x ≤ 11333 / 10000 := by
  have h := Real.exp_bound' (x := 1 / 8) (by norm_num) (by norm_num) (n := 3) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h
  norm_num at h
  exact (Real.exp_le_exp.2 h1).trans (h.trans (by norm_num))

set_option maxHeartbeats 1600000 in
lemma final_real (u c Vmax S y d0 o0 d' o' w n η ηe kk : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hc2 : 2 * u ≤ c) (hc : c ≤ 1 / 8) (hkk1 : 1 ≤ kk)
    (hkku : kk * u ≤ c / 2) (hV : S ≤ Vmax) (hS0 : 0 ≤ S) (hy0 : 0 ≤ y) (hy : y ≤ 1 / 16)
    (hd0 : 1 ≤ d0) (ho0 : |o0| ≤ S * d0) (hn : 1 ≤ n) (hη : 0 ≤ η) (hηe : 0 ≤ ηe)
    (hnu : n * (η + ηe) ≤ u)
    (hdU : d' ≤ d0 + 1377 / 1250 * (y * d0 + (c - u) * d0)
      + 11333 / 10000 * (ηe * kk * n + η * (2 * n - 2)))
    (hdL : (1 - c + 2 * u) * (d0 - y * d0)
      - 11333 / 10000 * (ηe * kk * n + η * (2 * n - 2)) ≤ d')
    (hO : |o' - o0| ≤ 1377 / 1250 * (Vmax * (y * d0) + c * (S * d0))
      + 11333 / 10000 * (ηe * kk * n * Vmax + η * (3 * n - 2)))
    (hw : |w - o' / d'| ≤ u * |o' / d'| + η) :
    |w - o0 / d0| ≤ 3 * (Vmax * y + S * y + Vmax * n * u ^ 2 + S * c) + 5 * n * η
      + 3 * kk * n * ηe * Vmax + 3 * S * n * (η + kk * ηe) := by
  have hV0 : 0 ≤ Vmax := hS0.trans hV
  have hc0 : 0 ≤ c := by linarith
  have hkk0 : 0 ≤ kk := by linarith
  have hn0 : 0 ≤ n := by linarith
  have hnη : 0 ≤ n * η := mul_nonneg hn0 hη
  have hnηe : 0 ≤ n * ηe := mul_nonneg hn0 hηe
  have hz : n * η ≤ 1 / 256 := by nlinarith
  -- the denominator's absolute part
  have ha0 : 0 ≤ ηe * kk * n + η * (2 * n - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  have ha : ηe * kk * n + η * (2 * n - 2) ≤ 17 / 256 := by
    have h1 := mul_le_mul_of_nonneg_left hnu hkk0
    have h2 := mul_nonneg (sub_nonneg.2 hkk1) hnη
    nlinarith
  have hAo0 : 0 ≤ ηe * kk * n * Vmax + η * (3 * n - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  obtain ⟨a, haeq⟩ : ∃ a, a = ηe * kk * n + η * (2 * n - 2) := ⟨_, rfl⟩
  obtain ⟨Ao, hAoeq⟩ : ∃ Ao, Ao = ηe * kk * n * Vmax + η * (3 * n - 2) := ⟨_, rfl⟩
  rw [← haeq] at hdU hdL ha ha0
  rw [← hAoeq] at hO hAo0
  obtain ⟨ν, hνeq⟩ : ∃ ν, ν = (1 - c + 2 * u) * (1 - y) - 11333 / 10000 * a := ⟨_, rfl⟩
  have ν2 : 7 / 8 * (1 - y) - 753 / 10000 ≤ ν := by
    have := mul_nonneg (show 0 ≤ 1 / 8 - c + 2 * u by linarith) (show 0 ≤ 1 - y by linarith)
    rw [hνeq]; nlinarith
  have ν1 : 149 / 200 ≤ ν := by linarith
  have hdν : d0 * ν ≤ d' := by
    have := mul_nonneg (show 0 ≤ 11333 / 10000 * a by positivity) (sub_nonneg.2 hd0)
    rw [hνeq]; nlinarith
  have hd'pos : 0 < d' := by nlinarith
  have hd0pos : 0 < d0 := by linarith
  -- closeness of the two sums
  obtain ⟨Δo, hΔo⟩ : ∃ Δo, Δo = 1377 / 1250 * (Vmax * (y * d0) + c * (S * d0))
      + 11333 / 10000 * Ao := ⟨_, rfl⟩
  obtain ⟨Δd, hΔd⟩ : ∃ Δd, Δd = 1377 / 1250 * (y * d0 + (c - u) * d0)
      + 11333 / 10000 * a := ⟨_, rfl⟩
  rw [← hΔo] at hO
  have hΔo0 : 0 ≤ Δo := (abs_nonneg _).trans hO
  have hyd : 0 ≤ y * d0 := mul_nonneg hy0 (by linarith)
  have hdd : |d' - d0| ≤ Δd := by
    rw [abs_le]
    constructor
    · have h2 := mul_nonneg (show 0 ≤ c - 2 * u by linarith) hyd
      have h3 : 0 ≤ (c - u) * d0 := mul_nonneg (by linarith) (by linarith)
      have h4 : 0 ≤ u * d0 := mul_nonneg hu0 (by linarith)
      rw [hΔd]; linarith
    · rw [hΔd]; linarith
  have hΔd0 : 0 ≤ Δd := (abs_nonneg _).trans hdd
  have hSd : 0 ≤ S * d0 := mul_nonneg hS0 (by linarith)
  have ho' : |o'| ≤ S * d0 + Δo := by
    have := abs_sub_abs_le_abs_sub o' o0
    linarith
  have A1 : |o' / d'| ≤ (S * d0 + Δo) / d' := by
    rw [abs_div, abs_of_pos hd'pos]
    exact div_le_div_of_nonneg_right ho' hd'pos.le
  have A2 : |o' / d' - o0 / d0| ≤ (Δo + S * Δd) / d' := by
    have e : o' / d' - o0 / d0 = ((o' - o0) * d0 - o0 * (d' - d0)) / (d' * d0) := by
      field_simp; ring
    rw [e, abs_div, abs_of_pos (mul_pos hd'pos hd0pos)]
    have h1 : |(o' - o0) * d0 - o0 * (d' - d0)| ≤ Δo * d0 + S * d0 * Δd := by
      refine (abs_sub _ _).trans ?_
      rw [abs_mul, abs_mul, abs_of_pos hd0pos]
      have := mul_le_mul_of_nonneg_right hO hd0pos.le
      have := mul_le_mul ho0 hdd (abs_nonneg _) hSd
      linarith
    have h2 : (Δo + S * Δd) / d' = (Δo * d0 + S * d0 * Δd) / (d' * d0) := by
      field_simp
    rw [h2]
    exact div_le_div_of_nonneg_right h1 (mul_pos hd'pos hd0pos).le
  have hmain : |w - o0 / d0| ≤ ((1 + u) * Δo + u * (S * d0) + S * Δd) / d' + η := by
    have h1 : |w - o0 / d0| ≤ |w - o' / d'| + |o' / d' - o0 / d0| := by
      have := abs_add_le (w - o' / d') (o' / d' - o0 / d0)
      simpa using this
    have h2 := mul_le_mul_of_nonneg_left A1 hu0
    have h3 : ((1 + u) * Δo + u * (S * d0) + S * Δd) / d'
        = u * ((S * d0 + Δo) / d') + (Δo + S * Δd) / d' := by
      field_simp; ring
    linarith
  -- the six pieces
  have hVy : 0 ≤ Vmax * y := mul_nonneg hV0 hy0
  have k1 : (1 + u) * (11333 / 10000) ≤ 114 / 100 := by nlinarith
  have P1 : Vmax * y * ((1 + u) * (1377 / 1250)) ≤ Vmax * y * (3 * ν) :=
    mul_le_mul_of_nonneg_left (by nlinarith) hVy
  have P3 : S * ((1 + u) * (1377 / 1250) * c + u + 1377 / 1250 * (c - u)) ≤ S * (c * (3 * ν)) := by
    apply mul_le_mul_of_nonneg_left _ hS0
    have h1 := mul_nonneg hc0 (show 0 ≤ 1 / 256 - u by linarith)
    have h2 := mul_nonneg hc0 (show 0 ≤ ν - 149 / 200 by linarith)
    nlinarith
  have hX4 : 0 ≤ ηe * kk * n * Vmax := by positivity
  have P4 : ηe * kk * n * Vmax * ((1 + u) * (11333 / 10000)) ≤ ηe * kk * n * Vmax * (3 * ν) :=
    mul_le_mul_of_nonneg_left (by linarith) hX4
  have P5 : (1 + u) * (11333 / 10000) * (η * (3 * n - 2)) ≤ (5 * n - 1) * η * ν := by
    have h1 : 0 ≤ η * (3 * n - 2) := mul_nonneg hη (by linarith)
    have h2 := mul_le_mul_of_nonneg_right k1 h1
    have h3 : 0 ≤ (5 * n - 1) * η := mul_nonneg (by linarith) hη
    have h4 := mul_le_mul_of_nonneg_left ν1 h3
    nlinarith
  have hX6 : 0 ≤ S * (ηe * kk * n) := by positivity
  have P6 : S * (ηe * kk * n) * (11333 / 10000) ≤ S * (ηe * kk * n) * (3 * ν) :=
    mul_le_mul_of_nonneg_left (by linarith) hX6
  have P2 : S * (1377 / 1250 * y + 11333 / 10000 * (η * (2 * n - 2)))
      ≤ S * ((3 * y + 3 * (n * η)) * ν) := by
    apply mul_le_mul_of_nonneg_left _ hS0
    have h1 := mul_nonneg hy0 (show 0 ≤ 1 / 16 - y by linarith)
    have h2 := mul_nonneg hy0 (show 0 ≤ 1 / 256 - n * η by linarith)
    have h3 : (3 * y + 3 * (n * η)) * (7 / 8 * (1 - y) - 753 / 10000)
        ≤ (3 * y + 3 * (n * η)) * ν :=
      mul_le_mul_of_nonneg_left ν2 (by linarith)
    nlinarith
  -- assemble
  obtain ⟨R, hR⟩ : ∃ R, R = 3 * (Vmax * y + S * y + Vmax * n * u ^ 2 + S * c) + 5 * n * η
      + 3 * kk * n * ηe * Vmax + 3 * S * n * (η + kk * ηe) - η := ⟨_, rfl⟩
  have hR0 : 0 ≤ R := by
    have : 0 ≤ 3 * (Vmax * y + S * y + Vmax * n * u ^ 2 + S * c)
      + 3 * kk * n * ηe * Vmax + 3 * S * n * (η + kk * ηe) := by positivity
    have : 0 ≤ (5 * n - 1) * η := mul_nonneg (by linarith) hη
    rw [hR]; linarith
  have hBr : (1 + u) * (1377 / 1250) * (Vmax * y + c * S) + u * S
      + S * (1377 / 1250 * (y + c - u)) + (1 + u) * (11333 / 10000) * Ao
      + S * (11333 / 10000 * a) ≤ R * ν := by
    have h1 : 0 ≤ Vmax * n * u ^ 2 * ν := by
      have : 0 ≤ ν := by linarith
      positivity
    rw [hR, hAoeq, haeq]
    nlinarith
  have hNum : (1 + u) * Δo + u * (S * d0) + S * Δd ≤ R * d' := by
    have h1 : 0 ≤ (1 + u) * (11333 / 10000) * Ao + S * (11333 / 10000 * a) := by positivity
    have h2 := mul_nonneg h1 (sub_nonneg.2 hd0)
    have h3 := mul_le_mul_of_nonneg_left hBr hd0pos.le
    have h4 := mul_le_mul_of_nonneg_left hdν hR0
    rw [hΔo, hΔd]
    nlinarith
  have hfin : ((1 + u) * Δo + u * (S * d0) + S * Δd) / d' ≤ R := by
    rw [div_le_iff₀ hd'pos]; exact hNum
  rw [hR] at hfin
  linarith

lemma consts (F : Rounding) (D k : ℕ) (hηe : ((k : ℝ) + 1) * F.ηe ≤ F.u)
    (hc : ((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue ≤ 1 / 8) :
    (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
      ≤ Real.exp (((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue - F.u) ∧
    (1 + F.u) * ((1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1))
      ≤ Real.exp (((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue) ∧
    1 - (((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue - 2 * F.u)
      ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) := by
  have hu0 := F.hu
  have hu1 := F.hu1
  have hue0 := F.hue
  have hue1 := F.hue1
  have hηe0 := F.hηe
  have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg _
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have e1 : 1 + F.u ≤ Real.exp F.u := by linarith [Real.add_one_le_exp F.u]
  have e2 : (1 + F.u) ^ (D + 2 * k) ≤ Real.exp (((D + 2 * k : ℕ) : ℝ) * F.u) := by
    rw [Real.exp_nat_mul]; exact pow_le_pow_left₀ (by linarith) e1 _
  have e3 : (1 + F.ue + F.ηe) ^ (k + 1) ≤ Real.exp (((k + 1 : ℕ) : ℝ) * (F.ue + F.ηe)) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (F.ue + F.ηe)]) _
  have p1 : (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
      ≤ Real.exp (((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue - F.u) := by
    calc (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
        ≤ Real.exp (((D + 2 * k : ℕ) : ℝ) * F.u) * Real.exp (((k + 1 : ℕ) : ℝ) * (F.ue + F.ηe)) :=
          mul_le_mul e2 e3 (by positivity) (by positivity)
      _ = Real.exp (((D + 2 * k : ℕ) : ℝ) * F.u + ((k + 1 : ℕ) : ℝ) * (F.ue + F.ηe)) := by
          rw [Real.exp_add]
      _ ≤ _ := Real.exp_le_exp.2 (by push_cast; linarith)
  refine ⟨p1, ?_, ?_⟩
  · calc (1 + F.u) * ((1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1))
        ≤ Real.exp F.u
          * Real.exp (((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue - F.u) :=
          mul_le_mul e1 p1 (by positivity) (by positivity)
      _ = _ := by rw [← Real.exp_add]; congr 1; ring
  · have b1 := one_add_mul_le_pow (show (-2 : ℝ) ≤ -F.u by linarith) (D + 2 * k)
    have b2 := one_add_mul_le_pow (show (-2 : ℝ) ≤ -F.ue by linarith) (k + 1)
    rw [← sub_eq_add_neg] at b1 b2
    push_cast at b1 b2
    have hA : 0 ≤ ((D : ℝ) + 2 * k) * F.u := by positivity
    have hB : 0 ≤ ((k : ℝ) + 1) * F.ue := by positivity
    have h1 : 0 ≤ 1 + ((k : ℝ) + 1) * -F.ue := by linarith
    have h2 : (0:ℝ) ≤ (1 - F.u) ^ (D + 2 * k) := pow_nonneg (by linarith) _
    have h3 := mul_le_mul b1 b2 h1 h2
    nlinarith [mul_nonneg hA hB]

lemma term_up (u s M Tc c' : ℝ) (hs : s ≤ M) (hu0 : 0 ≤ u) (hg : u * (M - s) ≤ 1 / 16)
    (hT : Tc ≤ Real.exp c') (hc0 : 0 ≤ c') (hc : c' ≤ 1 / 8) :
    Tc * (Real.exp (-((1 - u) * M)) * Real.exp ((1 - u) * s))
      ≤ (Real.exp (-M) * (1 + 1377 / 1250 * c')) * Real.exp s
        + (1377 / 1250 * u * Real.exp (-M)) * (Real.exp s * (M - s)) + 0 := by
  have e1 : Real.exp (-((1 - u) * M)) * Real.exp ((1 - u) * s)
      = Real.exp (-M) * Real.exp s * Real.exp (u * (M - s)) := by
    rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have hg0 : 0 ≤ u * (M - s) := mul_nonneg hu0 (by linarith)
  have h1 : Tc * Real.exp (u * (M - s)) ≤ Real.exp (c' + u * (M - s)) := by
    rw [Real.exp_add]; exact mul_le_mul_of_nonneg_right hT (Real.exp_pos _).le
  have h2 := exp_phi (c' + u * (M - s)) (by linarith) (by linarith)
  have h4 := mul_le_mul_of_nonneg_left (h1.trans h2)
    (mul_nonneg (Real.exp_pos (-M)).le (Real.exp_pos s).le)
  rw [e1]; linarith

lemma term_lo (u s M : ℝ) :
    Real.exp (-M) * Real.exp s + (-(u * Real.exp (-M))) * (Real.exp s * (M - s)) + 0
      ≤ Real.exp (-((1 + u) * M)) * Real.exp ((1 + u) * s) := by
  have e1 : Real.exp (-((1 + u) * M)) * Real.exp ((1 + u) * s)
      = Real.exp (-M) * Real.exp s * Real.exp (-(u * (M - s))) := by
    rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have h := Real.add_one_le_exp (-(u * (M - s)))
  have h4 := mul_le_mul_of_nonneg_left h (mul_nonneg (Real.exp_pos (-M)).le (Real.exp_pos s).le)
  rw [e1]; linarith

set_option maxHeartbeats 3200000 in
theorem fp_bound_aux : fp_bound_statement := by
  intro F D lo hi X hX hrange Vmax hV hsmall hnu hrangeu t hflat hleaves hdepth st hev w hw
  subst hflat
  obtain ⟨hsu, hsue, hsul, hsη, hsηe⟩ := hsmall
  have hu0 := F.hu
  have hue0 := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hul := F.hul
  have hn1 : (1 : ℝ) ≤ (t.flat.length : ℝ) := by
    have : 0 < t.flat.length := List.length_pos_iff.2 hX
    exact_mod_cast this
  have hdl : (t.depth : ℝ) + 1 ≤ (t.flat.length : ℝ) := by
    exact_mod_cast depth_lt_length t hleaves
  have hdep0 : (0 : ℝ) ≤ (t.depth : ℝ) := Nat.cast_nonneg _
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hnη0 : 0 ≤ (t.flat.length : ℝ) * F.η := mul_nonneg (by linarith) hη
  have hnηe0 : 0 ≤ (t.flat.length : ℝ) * F.ηe := mul_nonneg (by linarith) hηe
  have hck : ∀ k : ℕ, k ≤ t.depth →
      ((D : ℝ) + 2 + 2 * k) * F.u + ((k : ℝ) + 1) * F.ue ≤ 1 / 8 ∧
      ((k : ℝ) + 1) * F.ηe ≤ F.u ∧ ((k : ℝ) + 1) * F.u ≤ 1 / 16 := by
    intro k hk
    have hk' : (k : ℝ) ≤ (t.depth : ℝ) := by exact_mod_cast hk
    have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg _
    have q1 := mul_nonneg hD0 hu0
    have q2 := mul_nonneg (sub_nonneg.2 hk') hu0
    have q3 := mul_nonneg (sub_nonneg.2 hk') hue0
    have q4 := mul_nonneg hdep0 hue0
    have q5 := mul_nonneg hD0 hue0
    have q6 := mul_nonneg (show (0:ℝ) ≤ (t.depth : ℝ) + D + 1 by linarith) hul
    have q7 := mul_le_mul_of_nonneg_right (show (k : ℝ) + 1 ≤ (t.flat.length : ℝ) by linarith) hηe
    refine ⟨by linarith, by linarith, by linarith⟩
  have Hpos : ∀ k : ℕ, k ≤ t.depth →
      (1 + F.u) ^ (D + 2 * k) * (1 + F.ue + F.ηe) ^ (k + 1)
        * (F.ηe * ((k : ℝ) + 1) * (t.flat.length : ℝ) + F.η * (2 * (t.flat.length : ℝ)))
      ≤ (1 - F.u) ^ (D + 2 * k) * (1 - F.ue) ^ (k + 1) := by
    intro k hk
    obtain ⟨hc_k, hηe_k, hku⟩ := hck k hk
    obtain ⟨cb1, -, cb3⟩ := consts F D k hηe_k hc_k
    have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg _
    have hT := cb1.trans (exp_eighth _ (by linarith))
    have hbr0 : 0 ≤ F.ηe * ((k : ℝ) + 1) * (t.flat.length : ℝ)
        + F.η * (2 * (t.flat.length : ℝ)) := by positivity
    have hbr : F.ηe * ((k : ℝ) + 1) * (t.flat.length : ℝ) + F.η * (2 * (t.flat.length : ℝ))
        ≤ 17 / 256 := by
      have h1 := mul_le_mul_of_nonneg_left hnu (show (0:ℝ) ≤ (k : ℝ) + 1 by linarith)
      have h2 := mul_nonneg hk0 hnη0
      nlinarith
    have h3 := mul_le_mul hT hbr hbr0 (by norm_num)
    have q1 := mul_nonneg hD0 hu0
    have q2 := mul_nonneg (show (0:ℝ) ≤ (k : ℝ) + 1 by linarith) hue0
    linarith
  obtain ⟨-, hm, hd0, hinv⟩ := tree_inv F D t.depth (t.flat.length : ℝ) Hpos t st hev hleaves
    le_rfl le_rfl
  obtain ⟨i1, i2, i3⟩ := hinv t.depth le_rfl
  rw [hm] at i1 i2 i3
  obtain ⟨hc, hηek, hkk16⟩ := hck t.depth le_rfl
  obtain ⟨cb1, cb2, cb3⟩ := consts F D t.depth hηek hc
  have hc2 : 2 * F.u ≤ ((D : ℝ) + 2 + 2 * t.depth) * F.u + ((t.depth : ℝ) + 1) * F.ue := by
    have q1 := mul_nonneg hD0 hu0
    have q2 := mul_nonneg hdep0 hu0
    have q3 := mul_nonneg (show (0:ℝ) ≤ (t.depth : ℝ) + 1 by linarith) hue0
    linarith
  have hkku : ((t.depth : ℝ) + 1) * F.u
      ≤ (((D : ℝ) + 2 + 2 * t.depth) * F.u + ((t.depth : ℝ) + 1) * F.ue) / 2 := by
    have q1 := mul_nonneg hD0 hu0
    have q3 := mul_nonneg (show (0:ℝ) ≤ (t.depth : ℝ) + 1 by linarith) hue0
    linarith
  have hT1 : (1 : ℝ) ≤ (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue + F.ηe) ^ (t.depth + 1) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  have hTle := cb1.trans (exp_eighth _ (by linarith))
  have hT'le := cb2.trans (exp_eighth _ hc)
  generalize hTdef : (1 + F.u) ^ (D + 2 * t.depth) * (1 + F.ue + F.ηe) ^ (t.depth + 1) = T
    at i1 i2 i3 cb1 cb2 hT1 hTle hT'le
  generalize hlamdef : (1 - F.u) ^ (D + 2 * t.depth) * (1 - F.ue) ^ (t.depth + 1) = lam
    at i2 cb3
  generalize hcdef : ((D : ℝ) + 2 + 2 * t.depth) * F.u + ((t.depth : ℝ) + 1) * F.ue = c
    at hc cb1 cb2 cb3 hc2 hkku
  -- the elements
  have hne' : t.flat.map Prod.fst ≠ [] := by simpa using hX
  obtain ⟨e0, he0, he0M⟩ := List.mem_map.1 (lmax_mem hne')
  have hMhi : lmax (t.flat.map Prod.fst) ≤ hi := by rw [← he0M]; exact (hrange e0 he0).2
  have hd0' := exp_lmax_le t.flat hX 1
  simp only [one_mul] at hd0'
  set M := lmax (t.flat.map Prod.fst) with hMdef
  have hmem : ∀ e ∈ t.flat, e.1 ≤ M := fun e he => le_lmax (List.mem_map.2 ⟨e, he, rfl⟩)
  have hg : ∀ e ∈ t.flat, F.u * (M - e.1) ≤ 1 / 16 := fun e he => by
    have := mul_le_mul_of_nonneg_left
      (show M - e.1 ≤ hi - lo by linarith [(hrange e he).1]) hu0
    linarith
  obtain ⟨f1, f2, f3, f4, f5, f6, f7⟩ := list_facts t.flat M F.u (by linarith) hmem
  have hE0 : 0 < Real.exp (-M) := Real.exp_pos _
  -- the three termwise comparisons
  have hC1 := sum_le_affine t.flat
    (fun e => T * (Real.exp (-((1 - F.u) * M)) * Real.exp ((1 - F.u) * e.1)))
    (fun e => Real.exp e.1) (fun e => Real.exp e.1 * (M - e.1))
    (Real.exp (-M) * (1 + 1377 / 1250 * (c - F.u))) (1377 / 1250 * F.u * Real.exp (-M)) 0
    (fun e he => term_up F.u e.1 M T (c - F.u) (hmem e he) hu0 (hg e he) cb1 (by linarith)
      (by linarith))
  rw [List.sum_map_mul_left, List.sum_map_mul_left] at hC1
  have hC3 := sum_le_affine t.flat
    (fun e => (1 + F.u) * T * (Real.exp (-((1 - F.u) * M))
      * (Real.exp ((1 - F.u) * e.1) * |e.2|)))
    (fun e => Real.exp e.1 * |e.2|) (fun e => Real.exp e.1 * (M - e.1))
    (Real.exp (-M) * (1 + 1377 / 1250 * c)) (1377 / 1250 * F.u * Real.exp (-M) * Vmax) 0
    (fun e he => by
      have h1 := term_up F.u e.1 M ((1 + F.u) * T) c (hmem e he) hu0 (hg e he) cb2
        (by linarith) hc
      have h2 := mul_le_mul_of_nonneg_right h1 (abs_nonneg e.2)
      have h3 : 0 ≤ 1377 / 1250 * F.u * Real.exp (-M) * (Real.exp e.1 * (M - e.1)) :=
        mul_nonneg (by positivity)
          (mul_nonneg (Real.exp_pos _).le (by linarith [hmem e he]))
      have h4 := mul_le_mul_of_nonneg_left (hV e he) h3
      show (1 + F.u) * T * (Real.exp (-((1 - F.u) * M))
        * (Real.exp ((1 - F.u) * e.1) * |e.2|)) ≤ _
      linarith)
  rw [List.sum_map_mul_left, List.sum_map_mul_left] at hC3
  have hC2 := sum_ge_affine t.flat
    (fun e => Real.exp (-((1 + F.u) * M)) * Real.exp ((1 + F.u) * e.1))
    (fun e => Real.exp e.1) (fun e => Real.exp e.1 * (M - e.1))
    (Real.exp (-M)) (-(F.u * Real.exp (-M))) 0 (fun e _ => term_lo F.u e.1 M)
  rw [List.sum_map_mul_left] at hC2
  have hVsum := sum_le_affine t.flat (fun e => |e.2|) (fun _ => 0) (fun _ => 0) 0 0 Vmax
    (fun e he => by simpa using hV e he)
  have hQv := sum_le_affine t.flat (fun e => Real.exp e.1 * |e.2|) (fun e => Real.exp e.1)
    (fun _ => 0) Vmax 0 0 (fun e he => by
      have := mul_le_mul_of_nonneg_left (hV e he) (Real.exp_pos e.1).le
      simp only [zero_mul, add_zero]; linarith)
  have hΓle := sum_le_affine t.flat (fun e => Real.exp e.1 * (M - e.1)) (fun e => Real.exp e.1)
    (fun _ => 0) (hi - lo) 0 0 (fun e he => by
      have := mul_le_mul_of_nonneg_left
        (show M - e.1 ≤ hi - lo by linarith [(hrange e he).1]) (Real.exp_pos e.1).le
      simp only [zero_mul, add_zero]; linarith)
  have hΓ0 : 0 ≤ (t.flat.map fun e => Real.exp e.1 * (M - e.1)).sum :=
    sum_map_nonneg _ _ (fun e he => mul_nonneg (Real.exp_pos _).le (by linarith [hmem e he]))
  have hQv0 : 0 ≤ (t.flat.map fun e => Real.exp e.1 * |e.2|).sum :=
    sum_map_nonneg _ _ (fun e _ => mul_nonneg (Real.exp_pos _).le (abs_nonneg _))
  simp only [zero_mul, add_zero, mul_zero] at hC1 hC2 hC3 hVsum hQv hΓle
  -- names for the sums
  have hG' : gapG (t.flat.map Prod.fst)
      = (t.flat.map fun e => Real.exp e.1 * (M - e.1)).sum
        / (t.flat.map fun e => Real.exp e.1).sum := by
    simp only [gapG, List.map_map]; rfl
  have hS' : attnScale t.flat = (t.flat.map fun e => Real.exp e.1 * |e.2|).sum
        / (t.flat.map fun e => Real.exp e.1).sum := rfl
  have hA' : attn t.flat = (t.flat.map fun e => Real.exp e.1 * e.2).sum
        / (t.flat.map fun e => Real.exp e.1).sum := rfl
  rw [hG', hS', hA']
  generalize (t.flat.map fun e => Real.exp e.1).sum = Q1 at *
  generalize (t.flat.map fun e => Real.exp e.1 * e.2).sum = Sv at *
  generalize (t.flat.map fun e => Real.exp e.1 * |e.2|).sum = Qv at *
  generalize (t.flat.map fun e => Real.exp e.1 * (M - e.1)).sum = Γ at *
  generalize (t.flat.map fun e => |e.2|).sum = V at *
  generalize (t.flat.map fun e => Real.exp ((1 - F.u) * e.1)).sum = P at *
  generalize (t.flat.map fun e => Real.exp ((1 + F.u) * e.1)).sum = N at *
  generalize (t.flat.map fun e => Real.exp ((1 - F.u) * e.1) * |e.2|).sum = Pv at *
  generalize (t.flat.length : ℝ) = n at *
  generalize (t.depth : ℝ) = dep at *
  have hQ1pos : 0 < Q1 := by
    by_contra h
    rw [not_lt] at h
    nlinarith [mul_nonneg hE0.le (neg_nonneg.2 h)]
  have hS0 : 0 ≤ Qv / Q1 := div_nonneg hQv0 hQ1pos.le
  have hSV : Qv / Q1 ≤ Vmax := by rw [div_le_iff₀ hQ1pos]; exact hQv
  have hG0 : 0 ≤ Γ / Q1 := div_nonneg hΓ0 hQ1pos.le
  have hGle : Γ / Q1 ≤ hi - lo := by rw [div_le_iff₀ hQ1pos]; exact hΓle
  have hy : F.u * (Γ / Q1) ≤ 1 / 16 := by
    have := mul_le_mul_of_nonneg_left hGle hu0
    linarith
  have hSd : Qv / Q1 * (Real.exp (-M) * Q1) = Real.exp (-M) * Qv := by
    field_simp
  have hyd : F.u * (Γ / Q1) * (Real.exp (-M) * Q1) = F.u * (Real.exp (-M) * Γ) := by
    field_simp
  have hV0 : 0 ≤ Vmax := hS0.trans hSV
  have hkk0 : 0 ≤ dep + 1 := by linarith
  have ha0 : 0 ≤ F.ηe * (dep + 1) * n + F.η * (2 * n - 2) :=
    add_nonneg (by positivity) (mul_nonneg hη (by linarith))
  have hT0 : 0 ≤ T := by linarith
  -- the three hypotheses of the closing lemma
  have hdU : st.d ≤ Real.exp (-M) * Q1 + 1377 / 1250 * (F.u * (Γ / Q1) * (Real.exp (-M) * Q1)
      + (c - F.u) * (Real.exp (-M) * Q1))
      + 11333 / 10000 * (F.ηe * (dep + 1) * n + F.η * (2 * n - 2)) := by
    have h1 := mul_le_mul_of_nonneg_right hTle ha0
    rw [hyd]
    linarith
  have hdL : (1 - c + 2 * F.u) * (Real.exp (-M) * Q1 - F.u * (Γ / Q1) * (Real.exp (-M) * Q1))
      - 11333 / 10000 * (F.ηe * (dep + 1) * n + F.η * (2 * n - 2)) ≤ st.d := by
    have h1 := mul_le_mul_of_nonneg_right hTle ha0
    have h2 : Real.exp (-M) * Q1 - F.u * (Γ / Q1) * (Real.exp (-M) * Q1)
        ≤ Real.exp (-((1 + F.u) * M)) * N := by rw [hyd]; linarith
    have h3 : 0 ≤ Real.exp (-M) * Q1 - F.u * (Γ / Q1) * (Real.exp (-M) * Q1) := by
      have := mul_nonneg (show 0 ≤ 1 - F.u * (Γ / Q1) by linarith)
        (show 0 ≤ Real.exp (-M) * Q1 by linarith)
      linarith
    have h4 : 0 ≤ lam := le_trans (by linarith) cb3
    have h5 := mul_le_mul (show 1 - c + 2 * F.u ≤ lam by linarith) h2 h3 h4
    linarith
  have hO : |st.o - Real.exp (-M) * Sv| ≤ 1377 / 1250 * (Vmax * (F.u * (Γ / Q1)
      * (Real.exp (-M) * Q1)) + c * (Qv / Q1 * (Real.exp (-M) * Q1)))
      + 11333 / 10000 * (F.ηe * (dep + 1) * n * Vmax + F.η * (3 * n - 2)) := by
    have hab0 : 0 ≤ F.ηe * (dep + 1) * V + F.η * (3 * n - 2) :=
      add_nonneg (by positivity) (mul_nonneg hη (by linarith))
    have h1 := mul_le_mul_of_nonneg_right hT'le hab0
    have h2 := mul_le_mul_of_nonneg_left hVsum (show 0 ≤ F.ηe * (dep + 1) by positivity)
    rw [hyd, hSd]
    linarith
  have ho0 : |Real.exp (-M) * Sv| ≤ Qv / Q1 * (Real.exp (-M) * Q1) := by rw [hSd]; exact f6
  obtain ⟨r1, hmul, rfl⟩ := hw
  have hw' := F.mul_err hmul
  have res := final_real F.u c Vmax (Qv / Q1) (F.u * (Γ / Q1)) (Real.exp (-M) * Q1)
    (Real.exp (-M) * Sv) st.d st.o w n F.η F.ηe (dep + 1) hu0 hsu hc2 hc (by linarith) hkku
    hSV hS0 (mul_nonneg hu0 hG0) hy hd0' ho0 hn1 hη hηe hnu hdU hdL hO hw'
  rw [mul_div_mul_left _ _ hE0.ne'] at res
  refine le_trans res (le_of_eq ?_)
  rw [← hcdef]
  ring

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ × ℝ)), X ≠ [] →
    (∀ e ∈ X, lo ≤ e.1 ∧ e.1 ≤ hi) → ∀ (Vmax : ℝ), (∀ e ∈ X, |e.2| ≤ Vmax) →
    small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (hi - lo) * F.u ≤ 1 / 16 →
    ∀ (t : Discovery.Tree (ℝ × ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : (State_a ℝ)), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_o F st w →
      |w - attn X| ≤ (((3 : ℝ) * ((Vmax * F.u * (gapG (X.map Prod.fst))) + ((attnScale X) * F.u * (gapG (X.map Prod.fst))) + (Vmax * (X.length : ℝ) * (F.u ^ 2)) + ((attnScale X) * ((((t.depth : ℝ) + (1 : ℝ)) * F.ue) + ((((2 : ℝ) * (t.depth : ℝ)) + (D : ℝ) + (2 : ℝ)) * F.u))))) + ((5 : ℝ) * (X.length : ℝ) * F.η) + ((3 : ℝ) * ((t.depth : ℝ) + (1 : ℝ)) * (X.length : ℝ) * F.ηe * Vmax) + ((3 : ℝ) * (attnScale X) * (X.length : ℝ) * (F.η + (((t.depth : ℝ) + (1 : ℝ)) * F.ηe)))) := by
  exact fp_bound_aux

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.AttentionOnline
