import FPStatements

namespace Discovery.FP.FA4KernelV

open Discovery

-- helper lemmas here

theorem sum_map_nonneg' {E : Type*} (f : E → ℝ) (hf : ∀ x, 0 ≤ f x) (l : List E) :
    0 ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    linarith [hf a]

theorem sum_map_le_sum_map {E : Type*} (f g : E → ℝ) (l : List E) (h : ∀ x ∈ l, f x ≤ g x) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem sum_map_lin {E : Type*} (f g : E → ℝ) (a b k : ℝ) (l : List E) :
    (l.map fun y => a * f y + b * g y + k).sum =
      a * (l.map f).sum + b * (l.map g).sum + (l.length : ℝ) * k := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]
    push_cast
    ring

theorem sum_aff_eq {E : Type*} (f : E → ℝ) (a k : ℝ) (l : List E) :
    (l.map fun y => f y * a + k).sum = (l.map f).sum * a + (l.length : ℝ) * k := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]
    push_cast
    ring

theorem sum_max_ge {E : Type*} (f : E → ℝ) (a k : ℝ) (l : List E) :
    (l.map f).sum * a - (l.length : ℝ) * k ≤ (l.map fun y => max (f y * a - k) 0).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have := le_max_left (f x * a - k) 0
    push_cast
    linarith

theorem sum_map_zero {E : Type*} (l : List E) : (l.map fun _ => (0:ℝ)).sum = 0 := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ring

theorem le_sum_map_of_mem {E : Type*} (f : E → ℝ) (hf : ∀ x, 0 ≤ f x) (l : List E) (m : E)
    (hm : m ∈ l) : f m ≤ (l.map f).sum := by
  induction l with
  | nil => simp at hm
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hm with h | h
    · subst h
      linarith [sum_map_nonneg' f hf l]
    · linarith [ih h, hf a]

theorem sum_map_le_length_mul {E : Type*} (f : E → ℝ) (K : ℝ) (l : List E)
    (h : ∀ x ∈ l, f x ≤ K) : (l.map f).sum ≤ (l.length : ℝ) * K := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    push_cast
    linarith

theorem sum_inl_cons (f g : ℝ → ℝ) (v : ℝ) (A : List ℝ) :
    ((Sum.inl v :: A.map Sum.inr).map (Sum.elim f g)).sum = f v + (A.map g).sum := by
  simp [List.map_map, Function.comp_def]

theorem exp_neg_le_one_sub (κ z : ℝ) (hz : 0 ≤ z) (hz1 : z ≤ 1) (hκ : 1 ≤ κ * (1 - z)) :
    Real.exp (-(κ * z)) ≤ 1 - z := by
  have h1 : 1 ≤ (1 - z) * Real.exp (κ * z) := by
    have := Real.add_one_le_exp (κ * z)
    have h0 : 0 ≤ 1 - z := by linarith
    have h2 : (1 - z) * (κ * z + 1) ≤ (1 - z) * Real.exp (κ * z) :=
      mul_le_mul_of_nonneg_left this h0
    nlinarith [mul_nonneg hz (sub_nonneg.mpr hκ)]
  have h3 : Real.exp (-(κ * z)) * ((1 - z) * Real.exp (κ * z)) = 1 - z := by
    have hpos := Real.exp_pos (κ * z)
    rw [Real.exp_neg]
    field_simp
  have h4 : 0 ≤ Real.exp (-(κ * z)) := (Real.exp_pos _).le
  have h5 := mul_le_mul_of_nonneg_left h1 h4
  rw [mul_one, h3] at h5
  exact h5

theorem node_arith (u δ σ PL GG HH : ℝ) (hu0 : 0 ≤ u) (hu1 : u < 1) (hδ : |δ| ≤ u)
    (hPL : 0 ≤ PL) (hGG : 0 ≤ GG) (hHH : 0 ≤ HH) (h1 : PL - GG ≤ σ) (h2 : σ ≤ HH) :
    (1 - u) * PL - (1 + u) * GG ≤ σ * (1 + δ) ∧ σ * (1 + δ) ≤ (1 + u) * HH := by
  obtain ⟨hδ1, hδ2⟩ := abs_le.mp hδ
  rcases le_total 0 σ with hσ | hσ
  · constructor
    · nlinarith [mul_nonneg hσ (by linarith : (0:ℝ) ≤ δ + u),
        mul_nonneg (by linarith : (0:ℝ) ≤ σ - PL + GG) (by linarith : (0:ℝ) ≤ 1 - u),
        mul_nonneg hGG hu0]
    · nlinarith [mul_nonneg hσ (by linarith : (0:ℝ) ≤ u - δ),
        mul_nonneg (by linarith : (0:ℝ) ≤ HH - σ) (by linarith : (0:ℝ) ≤ 1 + u)]
  · constructor
    · nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ -σ) (by linarith : (0:ℝ) ≤ u - δ),
        mul_nonneg (by linarith : (0:ℝ) ≤ σ - PL + GG) (by linarith : (0:ℝ) ≤ 1 + u),
        mul_nonneg hPL hu0]
    · nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ -σ) (by linarith : (0:ℝ) ≤ 1 + δ),
        mul_nonneg hHH (by linarith : (0:ℝ) ≤ 1 + u)]

theorem feval_bounds {E : Type*} (F : Rounding) (term : E → ℝ → Prop) (lo hi ng : E → ℝ)
    (hlo : ∀ x, 0 ≤ lo x) (hng : ∀ x, 0 ≤ ng x) (hhi : ∀ x, 0 ≤ hi x) :
    ∀ (t : Tree E) (w : ℝ),
      Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
      (∀ x ∈ t.flat, ∀ y, term x y → lo x - ng x ≤ y ∧ y ≤ hi x) →
      (1 - F.u) ^ t.depth * (t.flat.map lo).sum - (1 + F.u) ^ t.depth * (t.flat.map ng).sum ≤ w ∧
        w ≤ (1 + F.u) ^ t.depth * (t.flat.map hi).sum := by
  intro t w h
  induction h with
  | leaf hb =>
    intro hterm
    obtain ⟨x, rfl, hx⟩ := hb
    have := hterm x (by simp [Tree.flat]) _ hx
    simp only [Tree.depth, Tree.flat, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      pow_zero, one_mul, add_zero]
    exact this
  | @node l r a c w hl hr hm ihl ihr =>
    intro hterm
    have hu0 := F.hu
    have hu1 := F.hu1
    obtain ⟨hla, hlb⟩ := ihl (fun x hx => hterm x (by simp [Tree.flat, hx]))
    obtain ⟨hra, hrb⟩ := ihr (fun x hx => hterm x (by simp [Tree.flat, hx]))
    obtain ⟨δ, hδ, rfl⟩ := hm
    simp only [Tree.depth, Tree.flat, List.map_append, List.sum_append]
    have hLl := sum_map_nonneg' lo hlo l.flat
    have hLr := sum_map_nonneg' lo hlo r.flat
    have hGl := sum_map_nonneg' ng hng l.flat
    have hGr := sum_map_nonneg' ng hng r.flat
    have hHl := sum_map_nonneg' hi hhi l.flat
    have hHr := sum_map_nonneg' hi hhi r.flat
    have hpl : (1 - F.u) ^ (max l.depth r.depth) ≤ (1 - F.u) ^ l.depth :=
      pow_le_pow_of_le_one (by linarith) (by linarith) (le_max_left _ _)
    have hpr : (1 - F.u) ^ (max l.depth r.depth) ≤ (1 - F.u) ^ r.depth :=
      pow_le_pow_of_le_one (by linarith) (by linarith) (le_max_right _ _)
    have hgl : (1 + F.u) ^ l.depth ≤ (1 + F.u) ^ (max l.depth r.depth) :=
      pow_le_pow_right₀ (by linarith) (le_max_left _ _)
    have hgr : (1 + F.u) ^ r.depth ≤ (1 + F.u) ^ (max l.depth r.depth) :=
      pow_le_pow_right₀ (by linarith) (le_max_right _ _)
    have hpd : 0 ≤ (1 - F.u) ^ (max l.depth r.depth) := pow_nonneg (by linarith) _
    have hgd : 0 ≤ (1 + F.u) ^ (max l.depth r.depth) := pow_nonneg (by linarith) _
    have A1 := mul_le_mul_of_nonneg_right hpl hLl
    have A2 := mul_le_mul_of_nonneg_right hpr hLr
    have A3 := mul_le_mul_of_nonneg_right hgl hGl
    have A4 := mul_le_mul_of_nonneg_right hgr hGr
    have A5 := mul_le_mul_of_nonneg_right hgl hHl
    have A6 := mul_le_mul_of_nonneg_right hgr hHr
    have key := node_arith F.u δ (a + c)
      ((1 - F.u) ^ (max l.depth r.depth) * ((l.flat.map lo).sum + (r.flat.map lo).sum))
      ((1 + F.u) ^ (max l.depth r.depth) * ((l.flat.map ng).sum + (r.flat.map ng).sum))
      ((1 + F.u) ^ (max l.depth r.depth) * ((l.flat.map hi).sum + (r.flat.map hi).sum))
      hu0 hu1 hδ (mul_nonneg hpd (by linarith)) (mul_nonneg hgd (by linarith))
      (mul_nonneg hgd (by linarith)) (by rw [mul_add, mul_add]; linarith)
      (by rw [mul_add]; linarith)
    rw [pow_succ, pow_succ]
    constructor
    · have := key.1
      nlinarith [this]
    · have := key.2
      nlinarith [this]

theorem fsum_bounds3 {E : Type*} (F : Rounding) (D : ℕ) (term : E → ℝ → Prop) (lo hi ng : E → ℝ)
    (hlo : ∀ x, 0 ≤ lo x) (hng : ∀ x, 0 ≤ ng x) (hhi : ∀ x, 0 ≤ hi x)
    (A : List E) (w : ℝ)
    (hterm : ∀ x ∈ A, ∀ y, term x y → lo x - ng x ≤ y ∧ y ≤ hi x)
    (h : fsum F D term A w) :
    (1 - F.u) ^ D * (A.map lo).sum - (1 + F.u) ^ D * (A.map ng).sum ≤ w ∧
      w ≤ (1 + F.u) ^ D * (A.map hi).sum := by
  obtain ⟨t, rfl, -, hd, hev⟩ := h
  obtain ⟨h1, h2⟩ := feval_bounds F term lo hi ng hlo hng hhi t w hev hterm
  have hu0 := F.hu
  have hu1 := F.hu1
  have hp : (1 - F.u) ^ D ≤ (1 - F.u) ^ t.depth :=
    pow_le_pow_of_le_one (by linarith) (by linarith) hd
  have hg : (1 + F.u) ^ t.depth ≤ (1 + F.u) ^ D := pow_le_pow_right₀ (by linarith) hd
  have hL := sum_map_nonneg' lo hlo t.flat
  have hG := sum_map_nonneg' ng hng t.flat
  have hH := sum_map_nonneg' hi hhi t.flat
  have A1 := mul_le_mul_of_nonneg_right hp hL
  have A2 := mul_le_mul_of_nonneg_right hg hG
  have A3 := mul_le_mul_of_nonneg_right hg hH
  constructor <;> linarith

theorem fsum_bounds_init (F : Rounding) (D : ℕ) (term : ℝ → ℝ → Prop) (lo hi : ℝ → ℝ)
    (hlo : ∀ S, 0 ≤ lo S) (hhi : ∀ S, 0 ≤ hi S) (init : ℝ) (A : List ℝ) (w : ℝ)
    (hterm : ∀ S ∈ A, ∀ y, term S y → lo S - 0 ≤ y ∧ y ≤ hi S)
    (h : fsum F D (fun e y => Sum.elim (fun v => y = v) (fun S => term S y) e)
      (Sum.inl init :: A.map Sum.inr) w) :
    (1 - F.u) ^ D * (max init 0 + (A.map lo).sum) - (1 + F.u) ^ D * max (-init) 0 ≤ w ∧
      w ≤ (1 + F.u) ^ D * (max init 0 + (A.map hi).sum) := by
  have hterm' : ∀ e ∈ (Sum.inl init :: A.map Sum.inr : List (ℝ ⊕ ℝ)), ∀ y,
      Sum.elim (fun v => y = v) (fun S => term S y) e →
      Sum.elim (fun v => max v 0) lo e - Sum.elim (fun v => max (-v) 0) (fun _ => 0) e ≤ y ∧
        y ≤ Sum.elim (fun v => max v 0) hi e := by
    intro e he y hy
    rcases e with v | S
    · have hyv : y = v := hy
      rw [hyv]
      show max v 0 - max (-v) 0 ≤ v ∧ v ≤ max v 0
      refine ⟨?_, le_max_left _ _⟩
      rcases le_total 0 v with h0 | h0
      · rw [max_eq_left h0, max_eq_right (by linarith)]; linarith
      · rw [max_eq_right h0, max_eq_left (by linarith)]; linarith
    · have hS : S ∈ A := by simpa using he
      exact hterm S hS y hy
  have hb := fsum_bounds3 F D (fun e y => Sum.elim (fun v => y = v) (fun S => term S y) e)
    (Sum.elim (fun v => max v 0) lo) (Sum.elim (fun v => max v 0) hi)
    (Sum.elim (fun v => max (-v) 0) (fun _ => 0))
    (by
      intro e
      rcases e with v | S
      · show (0:ℝ) ≤ max v 0
        exact le_max_right _ _
      · exact hlo S)
    (by
      intro e
      rcases e with v | S
      · show (0:ℝ) ≤ max (-v) 0
        exact le_max_right _ _
      · exact le_refl (0:ℝ))
    (by
      intro e
      rcases e with v | S
      · show (0:ℝ) ≤ max v 0
        exact le_max_right _ _
      · exact hhi S)
    (Sum.inl init :: A.map Sum.inr) w hterm' h
  rw [sum_inl_cons, sum_inl_cons, sum_inl_cons, sum_map_zero, add_zero] at hb
  exact hb

theorem kterm_bounds (F : Rounding) (ueE c p S y M ρ T β : ℝ)
    (hueE0 : 0 ≤ ueE) (hueE : ueE ≤ 1 / 64)
    (hP : |p * Real.log 2 - M| ≤ ρ) (hx : S * c * Real.log 2 - M ≤ T) (hβ : F.u ≤ β)
    (hT : 0 ≤ T) (h : kterm F ueE c p S y) :
    0 ≤ y ∧
      Real.exp ((1 + β) * (S * c * Real.log 2 - M)) *
          Real.exp (-(ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE)) - F.ηe ≤ y ∧
      y ≤ Real.exp ((1 - β) * (S * c * Real.log 2 - M)) *
          Real.exp (ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE) + F.ηe := by
  obtain ⟨xx, ⟨δ1, hδ1, rfl⟩, δ2, e2, hδ2, he2, rfl, hy⟩ := h
  have hu0 := F.hu
  obtain ⟨hP1, hP2⟩ := abs_le.mp hP
  obtain ⟨hd1, hd2⟩ := abs_le.mp hδ1
  obtain ⟨hd3, hd4⟩ := abs_le.mp hδ2
  obtain ⟨he3, he4⟩ := abs_le.mp he2
  have hρ : 0 ≤ ρ := le_trans (abs_nonneg _) hP
  obtain ⟨ee, hee⟩ : ∃ ee, ee = (S * c - p) * (1 + δ1) * Real.log 2 := ⟨_, rfl⟩
  rw [← hee] at hy ⊢
  obtain ⟨X, hX⟩ : ∃ X, X = S * c * Real.log 2 - M := ⟨_, rfl⟩
  rw [← hX] at hx ⊢
  obtain ⟨q, hq⟩ : ∃ q, q = M - p * Real.log 2 := ⟨_, rfl⟩
  have hq1 : q ≤ ρ := by linarith
  have hq2 : -ρ ≤ q := by linarith
  have he : ee = X + q + δ1 * (X + q) := by rw [hee, hX, hq]; ring
  have h2 : F.u * |X| ≤ (F.u + β) * T - β * X := by
    rcases le_total 0 X with hX0 | hX0
    · rw [abs_of_nonneg hX0]
      nlinarith [mul_le_mul_of_nonneg_left hx (by linarith : (0:ℝ) ≤ F.u + β)]
    · rw [abs_of_nonpos hX0]
      nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ β - F.u) (by linarith : (0:ℝ) ≤ -X),
        mul_nonneg (by linarith : (0:ℝ) ≤ F.u + β) hT]
  have h1 : |δ1 * (X + q)| ≤ F.u * (|X| + ρ) := by
    rw [abs_mul]
    have hqa : |q| ≤ ρ := abs_le.mpr ⟨hq2, hq1⟩
    have : |X + q| ≤ |X| + ρ := (abs_add_le _ _).trans (by linarith)
    exact mul_le_mul hδ1 this (abs_nonneg _) hu0
  obtain ⟨h1a, h1b⟩ := abs_le.mp h1
  obtain ⟨c1, hc1⟩ : ∃ c1, c1 = ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE := ⟨_, rfl⟩
  rw [← hc1]
  have hup : ee + 64 / 63 * ueE ≤ (1 - β) * X + c1 := by rw [he, hc1]; nlinarith
  have hdn : (1 + β) * X + -c1 ≤ ee + -(64 / 63 * ueE) := by rw [he, hc1]; nlinarith
  have hE := Real.exp_pos ee
  have k1 : 1 + δ2 ≤ Real.exp (64 / 63 * ueE) := by
    have := Real.add_one_le_exp (64 / 63 * ueE); linarith
  have k2 := mul_le_mul_of_nonneg_left k1 hE.le
  have k3 : Real.exp ee * Real.exp (64 / 63 * ueE) ≤ Real.exp ((1 - β) * X) * Real.exp c1 := by
    rw [← Real.exp_add, ← Real.exp_add]; exact Real.exp_le_exp.mpr hup
  have k4 : Real.exp (-(64 / 63 * ueE)) ≤ 1 + δ2 := by
    have := exp_neg_le_one_sub (64 / 63) ueE hueE0 (by linarith) (by linarith); linarith
  have k5 := mul_le_mul_of_nonneg_left k4 hE.le
  have k6 : Real.exp ((1 + β) * X) * Real.exp (-c1) ≤ Real.exp ee * Real.exp (-(64 / 63 * ueE)) := by
    rw [← Real.exp_add, ← Real.exp_add]; exact Real.exp_le_exp.mpr hdn
  exact ⟨hy, by linarith, by linarith⟩

theorem p_err (F : Rounding) (m c p Lv : ℝ) (hLv : |m * c * Real.log 2| ≤ Lv)
    (h : F.mul (m * c) p) :
    |p * Real.log 2 - m * c * Real.log 2| ≤ F.u * Lv + F.η * Real.log 2 := by
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := h
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have : (m * c * (1 + δ) + e) * Real.log 2 - m * c * Real.log 2 =
      m * c * Real.log 2 * δ + e * Real.log 2 := by ring
  rw [this]
  calc |m * c * Real.log 2 * δ + e * Real.log 2|
      ≤ |m * c * Real.log 2 * δ| + |e * Real.log 2| := abs_add_le _ _
    _ ≤ Lv * F.u + F.η * Real.log 2 := by
        have h1 : |m * c * Real.log 2 * δ| ≤ Lv * F.u := by
          rw [abs_mul]
          exact mul_le_mul hLv hδ (abs_nonneg _) (le_trans (abs_nonneg _) hLv)
        have h2 : |e * Real.log 2| ≤ F.η * Real.log 2 := by
          rw [abs_mul, abs_of_nonneg hL]
          exact mul_le_mul_of_nonneg_right he hL
        exact add_le_add h1 h2
    _ = _ := by ring

theorem prod_bounds (u δ' δ : ℝ) (hu0 : 0 ≤ u) (hu1 : u < 1) (h1 : |δ'| ≤ u) (h2 : |δ| ≤ u) :
    (1 - u) ^ 2 ≤ (1 + δ') * (1 + δ) ∧ (1 + δ') * (1 + δ) ≤ (1 + u) ^ 2 := by
  obtain ⟨hd1, hd2⟩ := abs_le.mp h1
  obtain ⟨hd3, hd4⟩ := abs_le.mp h2
  constructor
  · nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ δ' + u) (by linarith : (0:ℝ) ≤ δ + u),
      mul_nonneg (by linarith : (0:ℝ) ≤ 1 - u) (by linarith : (0:ℝ) ≤ δ' + u),
      mul_nonneg (by linarith : (0:ℝ) ≤ 1 - u) (by linarith : (0:ℝ) ≤ δ + u)]
  · nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ 1 + u) (by linarith : (0:ℝ) ≤ u - δ'),
      mul_nonneg (by linarith : (0:ℝ) ≤ 1 + δ') (by linarith : (0:ℝ) ≤ u - δ)]

theorem norescale_gap (F : Rounding) (c tau2 T sm mn a1 a : ℝ) (hc : 0 < c) (hmn : sm ≤ mn)
    (hT : (tau2 + F.η) * Real.log 2 ≤ T * (1 - F.u) ^ 2)
    (ha1 : F.add (sm - mn) a1) (ha : F.mul (a1 * c) a) (hta : -tau2 ≤ a) :
    (mn - sm) * c * Real.log 2 ≤ T := by
  obtain ⟨δ', hδ', rfl⟩ := ha1
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := ha
  have hu0 := F.hu
  have hu1 := F.hu1
  obtain ⟨he1, he2⟩ := abs_le.mp he
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hd0 : 0 ≤ (mn - sm) * c := mul_nonneg (by linarith) hc.le
  obtain ⟨hprod, -⟩ := prod_bounds F.u δ' δ hu0 hu1 hδ' hδ
  have h1 : (mn - sm) * c * ((1 + δ') * (1 + δ)) ≤ tau2 + F.η := by
    have : (mn - sm) * c * ((1 + δ') * (1 + δ)) = -((sm - mn) * (1 + δ') * c * (1 + δ)) := by ring
    linarith
  have h2 := mul_le_mul_of_nonneg_left hprod hd0
  have h3 : (mn - sm) * c * Real.log 2 * (1 - F.u) ^ 2 ≤ T * (1 - F.u) ^ 2 := by
    have := mul_le_mul_of_nonneg_right (h2.trans h1) hL
    linarith
  have hpos : 0 < (1 - F.u) ^ 2 := pow_pos (by linarith) 2
  exact le_of_mul_le_mul_right h3 hpos

set_option maxHeartbeats 1000000 in
theorem rescale_bounds (F : Rounding) (ueR c sm mn sl a1 a α init αs v SL SH SL' SH' : ℝ)
    (hc : 0 < c) (hmn : sm ≤ mn) (hueR0 : 0 ≤ ueR) (hueR : ueR ≤ 1 / 64)
    (hv : Real.exp (-v) ≤ 1 - F.u) (huv : F.u ≤ v)
    (hsl : 0 ≤ sl) (hSH0 : 0 ≤ SH)
    (hlo : Real.exp (-αs) * SL ≤ sl) (hhi : sl ≤ Real.exp αs * SH)
    (hSL : SL' ≤ SL * Real.exp (-((mn - sm) * c * Real.log 2 * (1 + F.u) ^ 2)))
    (hSH : SH * Real.exp (-((mn - sm) * c * Real.log 2 * (1 - F.u) ^ 2)) ≤ SH')
    (ha1 : F.add (sm - mn) a1) (ha : F.mul (a1 * c) a) (hα : fex2 ueR F.ηe a α)
    (hinit : F.mul (sl * α) init) :
    Real.exp (-(αs + (F.η * Real.log 2 + 64 / 63 * ueR + v))) * SL' - (sl * F.ηe + F.η) ≤ init ∧
    init ≤ Real.exp (αs + (F.η * Real.log 2 + 64 / 63 * ueR + v)) * SH' +
      (sl * F.ηe * (1 + F.u) + F.η) ∧
    -F.η ≤ init := by
  obtain ⟨δ', hδ', rfl⟩ := ha1
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := ha
  obtain ⟨δ3, e3, hδ3, he3, hαeq, hα0⟩ := hα
  obtain ⟨δ4, e4, hδ4, he4, hieq, -⟩ := hinit
  have hu0 := F.hu
  have hu1 := F.hu1
  have hη0 := F.hη
  have hηe0 := F.hηe
  obtain ⟨hd5, hd6⟩ := abs_le.mp hδ3
  obtain ⟨hd7, hd8⟩ := abs_le.mp hδ4
  obtain ⟨he1, he2⟩ := abs_le.mp he
  obtain ⟨he5, he6⟩ := abs_le.mp he3
  obtain ⟨he7, he8⟩ := abs_le.mp he4
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  obtain ⟨d, hd⟩ : ∃ d, d = (mn - sm) * c * Real.log 2 := ⟨_, rfl⟩
  rw [← hd] at hSL hSH
  have hd0 : 0 ≤ d := by
    rw [hd]; exact mul_nonneg (mul_nonneg (by linarith) hc.le) hL
  obtain ⟨aL, haL⟩ : ∃ aL, aL = ((sm - mn) * (1 + δ') * c * (1 + δ) + e) * Real.log 2 :=
    ⟨_, rfl⟩
  rw [← haL] at hαeq
  have haL' : aL = -(d * ((1 + δ') * (1 + δ))) + e * Real.log 2 := by rw [haL, hd]; ring
  obtain ⟨hprod1, hprod2⟩ := prod_bounds F.u δ' δ hu0 hu1 hδ' hδ
  have hA1 : aL ≤ -(d * (1 - F.u) ^ 2) + F.η * Real.log 2 := by
    rw [haL']
    exact add_le_add (neg_le_neg (mul_le_mul_of_nonneg_left hprod1 hd0))
      (mul_le_mul_of_nonneg_right he2 hL)
  have hA2 : -(d * (1 + F.u) ^ 2) - F.η * Real.log 2 ≤ aL := by
    rw [haL']
    have h1 := mul_le_mul_of_nonneg_left hprod2 hd0
    have h2 := mul_le_mul_of_nonneg_right he1 hL
    linarith only [h1, h2]
  obtain ⟨KU, hKU⟩ : ∃ KU, KU = Real.exp (-(d * (1 - F.u) ^ 2)) := ⟨_, rfl⟩
  obtain ⟨KL, hKL⟩ : ∃ KL, KL = Real.exp (-(d * (1 + F.u) ^ 2)) := ⟨_, rfl⟩
  rw [← hKU] at hSH
  rw [← hKL] at hSL
  obtain ⟨r1, hr1⟩ : ∃ r1, r1 = F.η * Real.log 2 + 64 / 63 * ueR := ⟨_, rfl⟩
  have hKU0 : 0 ≤ KU := by rw [hKU]; exact (Real.exp_pos _).le
  have hKL0 : 0 ≤ KL := by rw [hKL]; exact (Real.exp_pos _).le
  have u1 : α ≤ KU * Real.exp r1 + F.ηe := by
    rw [hαeq]
    have k1 : 1 + δ3 ≤ Real.exp (64 / 63 * ueR) := by
      have := Real.add_one_le_exp (64 / 63 * ueR); linarith
    have k2 := mul_le_mul_of_nonneg_left k1 (Real.exp_pos aL).le
    have k3 : Real.exp aL * Real.exp (64 / 63 * ueR) ≤ KU * Real.exp r1 := by
      rw [hKU, ← Real.exp_add, ← Real.exp_add]
      exact Real.exp_le_exp.mpr (by rw [hr1]; linarith)
    linarith
  have l1 : KL * Real.exp (-r1) - F.ηe ≤ α := by
    rw [hαeq]
    have k1 : Real.exp (-(64 / 63 * ueR)) ≤ 1 + δ3 := by
      have := exp_neg_le_one_sub (64 / 63) ueR hueR0 (by linarith) (by linarith); linarith
    have k2 := mul_le_mul_of_nonneg_left k1 (Real.exp_pos aL).le
    have k3 : KL * Real.exp (-r1) ≤ Real.exp aL * Real.exp (-(64 / 63 * ueR)) := by
      rw [hKL, ← Real.exp_add, ← Real.exp_add]
      exact Real.exp_le_exp.mpr (by rw [hr1]; linarith)
    linarith
  have hP0 : 0 ≤ sl * α := mul_nonneg hsl hα0
  have hV : 1 + F.u ≤ Real.exp v := by
    have := Real.add_one_le_exp v; linarith
  have hR0 : 0 ≤ Real.exp (-r1) := (Real.exp_pos _).le
  have hR1 : 0 ≤ Real.exp r1 := (Real.exp_pos _).le
  refine ⟨?_, ?_, ?_⟩
  · have t1 : sl * α * (1 - F.u) ≤ sl * α * (1 + δ4) :=
      mul_le_mul_of_nonneg_left (by linarith) hP0
    have t2 : sl * (KL * Real.exp (-r1) - F.ηe) ≤ sl * α := mul_le_mul_of_nonneg_left l1 hsl
    have t3 := mul_le_mul_of_nonneg_right t2 (by linarith : (0:ℝ) ≤ 1 - F.u)
    have t4 : Real.exp (-αs) * SL' ≤ sl * KL := by
      have h1 := mul_le_mul_of_nonneg_left hSL (Real.exp_pos (-αs)).le
      have h2 := mul_le_mul_of_nonneg_right hlo hKL0
      linarith
    have t5 := mul_le_mul_of_nonneg_right t4
      (mul_nonneg hR0 (Real.exp_pos (-v)).le)
    have t6 : sl * KL * Real.exp (-r1) * Real.exp (-v) ≤ sl * KL * Real.exp (-r1) * (1 - F.u) :=
      mul_le_mul_of_nonneg_left hv (mul_nonneg (mul_nonneg hsl hKL0) hR0)
    have t7 : 0 ≤ sl * F.ηe * F.u := mul_nonneg (mul_nonneg hsl hηe0) hu0
    have e : Real.exp (-(αs + (F.η * Real.log 2 + 64 / 63 * ueR + v))) =
        Real.exp (-αs) * (Real.exp (-r1) * Real.exp (-v)) := by
      rw [← Real.exp_add, ← Real.exp_add, hr1]; congr 1; ring
    rw [e, hieq]
    linarith
  · have t1 : sl * α * (1 + δ4) ≤ sl * α * (1 + F.u) :=
      mul_le_mul_of_nonneg_left (by linarith) hP0
    have t2 : sl * α ≤ sl * (KU * Real.exp r1 + F.ηe) := mul_le_mul_of_nonneg_left u1 hsl
    have t3 := mul_le_mul_of_nonneg_right t2 (by linarith : (0:ℝ) ≤ 1 + F.u)
    have hSH'0 : 0 ≤ SH' := le_trans (mul_nonneg hSH0 hKU0) hSH
    have t4 : sl * KU ≤ Real.exp αs * SH' := by
      have h1 := mul_le_mul_of_nonneg_left hSH (Real.exp_pos αs).le
      have h2 := mul_le_mul_of_nonneg_right hhi hKU0
      linarith
    have t5 := mul_le_mul_of_nonneg_right t4
      (mul_nonneg hR1 (by linarith : (0:ℝ) ≤ 1 + F.u))
    have t6 : Real.exp αs * SH' * Real.exp r1 * (1 + F.u) ≤
        Real.exp αs * SH' * Real.exp r1 * Real.exp v :=
      mul_le_mul_of_nonneg_left hV
        (mul_nonneg (mul_nonneg (Real.exp_pos αs).le hSH'0) hR1)
    have e : Real.exp (αs + (F.η * Real.log 2 + 64 / 63 * ueR + v)) =
        Real.exp αs * (Real.exp r1 * Real.exp v) := by
      rw [← Real.exp_add, ← Real.exp_add, hr1]
    rw [e, hieq]
    linarith
  · rw [hieq]
    have : 0 ≤ sl * α * (1 + δ4) := mul_nonneg hP0 (by linarith)
    linarith

set_option maxHeartbeats 1000000 in
theorem block_combine (u ηe η0 v c1 s a n I J l SOlo SOhi SAlo SAhi TAlo TAhi α' : ℝ) (D : ℕ)
    (hu0 : 0 ≤ u) (hu1 : u < 1) (hηe : 0 ≤ ηe) (hη0 : 0 ≤ η0) (ha : 0 ≤ a) (hn : 0 ≤ n)
    (hv : Real.exp (-v) ≤ 1 - u) (huv : u ≤ v)
    (hκ3 : (1 + u) ^ D ≤ 8 / 7 * (1 - u) ^ D)
    (hc1 : 0 ≤ c1) (hs : c1 ≤ s) (hs4 : s ≤ 1 / 4)
    (hz : a + n * ηe + 8 / 7 * η0 ≤ 1 / 12)
    (hα' : s + D * v + 3 / 2 * (a + n * ηe + 8 / 7 * η0) ≤ α')
    (hSAlo : 0 ≤ SAlo) (hSAhi : 0 ≤ SAhi)
    (hSlo : 1 ≤ SOlo + SAlo) (hShi : 1 ≤ SOhi + SAhi)
    (hJ : J ≤ η0)
    (hI1 : Real.exp (-s) * SOlo - a ≤ I) (hI2 : I ≤ Real.exp s * SOhi + a)
    (hTlo : Real.exp (-c1) * SAlo - n * ηe ≤ TAlo) (hThi : TAhi ≤ Real.exp c1 * SAhi + n * ηe)
    (h1 : (1 - u) ^ D * (I + TAlo) - (1 + u) ^ D * J ≤ l) (h2 : l ≤ (1 + u) ^ D * (I + TAhi)) :
    Real.exp (-α') * (SOlo + SAlo) ≤ l ∧ l ≤ Real.exp α' * (SOhi + SAhi) := by
  obtain ⟨z', hz'⟩ : ∃ z', z' = a + n * ηe := ⟨_, rfl⟩
  obtain ⟨z, hzdef⟩ : ∃ z, z = a + n * ηe + 8 / 7 * η0 := ⟨_, rfl⟩
  rw [← hzdef] at hz hα'
  have hnη : 0 ≤ n * ηe := mul_nonneg hn hηe
  have hz'0 : 0 ≤ z' := by linarith
  have hzz : z' ≤ z := by linarith
  have hz0 : 0 ≤ z := by linarith
  have hs0 : 0 ≤ s := by linarith
  have hEs : 1 ≤ Real.exp s := by
    have := Real.add_one_le_exp s; linarith
  have hEns : 3 / 4 ≤ Real.exp (-s) := by
    have := Real.add_one_le_exp (-s); linarith
  have hEc : Real.exp c1 ≤ Real.exp s := Real.exp_le_exp.mpr hs
  have hEnc : Real.exp (-s) ≤ Real.exp (-c1) := Real.exp_le_exp.mpr (by linarith)
  have hpD : 0 ≤ (1 - u) ^ D := pow_nonneg (by linarith) _
  have hgD : 0 ≤ (1 + u) ^ D := pow_nonneg (by linarith) _
  have hS1 : 0 ≤ SOlo + SAlo := by linarith
  have hS2 : 0 ≤ SOhi + SAhi := by linarith
  constructor
  · have L1 : Real.exp (-s) * (SOlo + SAlo) - z' ≤ I + TAlo := by
      have := mul_le_mul_of_nonneg_right hEnc hSAlo
      linarith
    have L2 : (1 + u) ^ D * J ≤ 8 / 7 * (1 - u) ^ D * η0 := by
      have t1 := mul_le_mul_of_nonneg_left hJ hgD
      have t2 := mul_le_mul_of_nonneg_right hκ3 hη0
      linarith
    have L3 : (1 - u) ^ D * (Real.exp (-s) * (SOlo + SAlo) - z) ≤ l := by
      have := mul_le_mul_of_nonneg_left L1 hpD
      have e : (1 - u) ^ D * (Real.exp (-s) * (SOlo + SAlo) - z) =
          (1 - u) ^ D * (Real.exp (-s) * (SOlo + SAlo) - z') - 8 / 7 * (1 - u) ^ D * η0 := by
        rw [hzdef, hz']; ring
      linarith
    have hq : 1 ≤ Real.exp (-s) * (SOlo + SAlo) * (4 / 3) := by
      have := mul_le_mul hEns hSlo (by norm_num) (Real.exp_pos (-s)).le
      linarith
    have L4 : Real.exp (-s) * (SOlo + SAlo) * (1 - 4 / 3 * z) ≤
        Real.exp (-s) * (SOlo + SAlo) - z := by
      have := mul_le_mul_of_nonneg_left hq hz0
      linarith
    have L5 : Real.exp (-(3 / 2 * z)) ≤ 1 - 4 / 3 * z := by
      have := exp_neg_le_one_sub (9 / 8) (4 / 3 * z) (by linarith) (by linarith) (by linarith)
      have e : -(9 / 8 * (4 / 3 * z)) = -(3 / 2 * z) := by ring
      rw [e] at this
      exact this
    have L6 : Real.exp (-(D * v)) ≤ (1 - u) ^ D := by
      have := pow_le_pow_left₀ (Real.exp_pos (-v)).le hv D
      have e : Real.exp (-(D * v)) = Real.exp (-v) ^ D := by
        rw [← Real.exp_nat_mul]; congr 1; ring
      rw [e]; exact this
    have hES : 0 ≤ Real.exp (-s) * (SOlo + SAlo) := mul_nonneg (Real.exp_pos _).le hS1
    calc Real.exp (-α') * (SOlo + SAlo)
        ≤ Real.exp (-(s + D * v + 3 / 2 * z)) * (SOlo + SAlo) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith)) hS1
      _ = Real.exp (-(D * v)) * (Real.exp (-s) * (SOlo + SAlo) * Real.exp (-(3 / 2 * z))) := by
          rw [show -(s + D * v + 3 / 2 * z) = -(D * v) + (-s) + -(3 / 2 * z) by ring,
            Real.exp_add, Real.exp_add]; ring
      _ ≤ (1 - u) ^ D * (Real.exp (-s) * (SOlo + SAlo) * Real.exp (-(3 / 2 * z))) :=
          mul_le_mul_of_nonneg_right L6 (mul_nonneg hES (Real.exp_pos _).le)
      _ ≤ (1 - u) ^ D * (Real.exp (-s) * (SOlo + SAlo) - z) :=
          mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left L5 hES).trans L4) hpD
      _ ≤ l := L3
  · have U1 : I + TAhi ≤ Real.exp s * (SOhi + SAhi) + z' := by
      have := mul_le_mul_of_nonneg_right hEc hSAhi
      linarith
    have hES : 1 ≤ Real.exp s * (SOhi + SAhi) := by
      have := mul_le_mul hEs hShi (by norm_num) (Real.exp_pos s).le
      linarith
    have U2 : Real.exp s * (SOhi + SAhi) + z' ≤ Real.exp s * (SOhi + SAhi) * (1 + z') := by
      have := mul_le_mul_of_nonneg_right hES hz'0
      linarith
    have U3 : 1 + z' ≤ Real.exp (3 / 2 * z) := by
      have := Real.add_one_le_exp (3 / 2 * z); linarith
    have U4 : (1 + u) ^ D ≤ Real.exp (D * v) := by
      have h1 : 1 + u ≤ Real.exp v := by
        have := Real.add_one_le_exp v; linarith
      have := pow_le_pow_left₀ (by linarith : (0:ℝ) ≤ 1 + u) h1 D
      rw [Real.exp_nat_mul]; exact this
    have hW : 0 ≤ Real.exp s * (SOhi + SAhi) := by linarith
    calc l ≤ (1 + u) ^ D * (I + TAhi) := h2
      _ ≤ (1 + u) ^ D * (Real.exp s * (SOhi + SAhi) * Real.exp (3 / 2 * z)) :=
          mul_le_mul_of_nonneg_left
            (U1.trans (U2.trans (mul_le_mul_of_nonneg_left U3 hW))) hgD
      _ ≤ Real.exp (D * v) * (Real.exp s * (SOhi + SAhi) * Real.exp (3 / 2 * z)) :=
          mul_le_mul_of_nonneg_right U4 (mul_nonneg hW (Real.exp_pos _).le)
      _ = Real.exp (s + D * v + 3 / 2 * z) * (SOhi + SAhi) := by
          rw [Real.exp_add, Real.exp_add]; ring
      _ ≤ Real.exp α' * (SOhi + SAhi) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hα') hS2

theorem sum_shift_hi (Xo : List ℝ) (c sm mn β u : ℝ) (hc : 0 < c) (hmn : sm ≤ mn)
    (hβ : 1 - β ≤ (1 - u) ^ 2) :
    (Xo.map fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - sm * c * Real.log 2))).sum *
        Real.exp (-((mn - sm) * c * Real.log 2 * (1 - u) ^ 2)) ≤
      (Xo.map fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - mn * c * Real.log 2))).sum := by
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hd0 : 0 ≤ (mn - sm) * c * Real.log 2 := mul_nonneg (mul_nonneg (by linarith) hc.le) hL
  rw [← List.sum_map_mul_right]
  apply sum_map_le_sum_map
  intro S _
  show Real.exp ((1 - β) * (S * c * Real.log 2 - sm * c * Real.log 2)) *
      Real.exp (-((mn - sm) * c * Real.log 2 * (1 - u) ^ 2)) ≤
    Real.exp ((1 - β) * (S * c * Real.log 2 - mn * c * Real.log 2))
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  have := mul_le_mul_of_nonneg_left hβ hd0
  linarith

theorem sum_shift_lo (Xo : List ℝ) (c sm mn β u : ℝ) (hc : 0 < c) (hmn : sm ≤ mn)
    (hβ : (1 + u) ^ 2 ≤ 1 + β) :
    (Xo.map fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - mn * c * Real.log 2))).sum ≤
      (Xo.map fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - sm * c * Real.log 2))).sum *
        Real.exp (-((mn - sm) * c * Real.log 2 * (1 + u) ^ 2)) := by
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hd0 : 0 ≤ (mn - sm) * c * Real.log 2 := mul_nonneg (mul_nonneg (by linarith) hc.le) hL
  rw [← List.sum_map_mul_right]
  apply sum_map_le_sum_map
  intro S _
  show Real.exp ((1 + β) * (S * c * Real.log 2 - mn * c * Real.log 2)) ≤
    Real.exp ((1 + β) * (S * c * Real.log 2 - sm * c * Real.log 2)) *
      Real.exp (-((mn - sm) * c * Real.log 2 * (1 + u) ^ 2))
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  have := mul_le_mul_of_nonneg_left hβ hd0
  linarith

theorem block_terms (F : Rounding) (ueE c p m ρ T β c1 : ℝ) (A : List ℝ)
    (hueE0 : 0 ≤ ueE) (hueE : ueE ≤ 1 / 64)
    (hP : |p * Real.log 2 - m * c * Real.log 2| ≤ ρ)
    (hTA : ∀ S ∈ A, S * c * Real.log 2 - m * c * Real.log 2 ≤ T) (hβ : F.u ≤ β) (hT : 0 ≤ T)
    (hc1 : c1 = ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE) :
    (∀ S ∈ A, ∀ y, kterm F ueE c p S y →
      max (Real.exp ((1 + β) * (S * c * Real.log 2 - m * c * Real.log 2)) * Real.exp (-c1)
        - F.ηe) 0 - 0 ≤ y ∧
      y ≤ Real.exp ((1 - β) * (S * c * Real.log 2 - m * c * Real.log 2)) * Real.exp c1 + F.ηe) ∧
    Real.exp (-c1) *
        (A.map fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - m * c * Real.log 2))).sum
        - (A.length : ℝ) * F.ηe ≤
      (A.map fun S => max (Real.exp ((1 + β) * (S * c * Real.log 2 - m * c * Real.log 2))
        * Real.exp (-c1) - F.ηe) 0).sum ∧
    (A.map fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - m * c * Real.log 2))
        * Real.exp c1 + F.ηe).sum ≤
      Real.exp c1 *
        (A.map fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - m * c * Real.log 2))).sum
        + (A.length : ℝ) * F.ηe := by
  refine ⟨?_, ?_, ?_⟩
  · intro S hS y hy
    obtain ⟨h0, h1, h2⟩ := kterm_bounds F ueE c p S y (m * c * Real.log 2) ρ T β hueE0 hueE hP
      (hTA S hS) hβ hT hy
    rw [← hc1] at h1 h2
    exact ⟨by rw [sub_zero]; exact max_le h1 h0, h2⟩
  · have := sum_max_ge
      (fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - m * c * Real.log 2)))
      (Real.exp (-c1)) F.ηe A
    rw [mul_comm]
    exact this
  · have := sum_aff_eq
      (fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - m * c * Real.log 2)))
      (Real.exp c1) F.ηe A
    rw [mul_comm (Real.exp c1)]
    exact le_of_eq this

set_option maxHeartbeats 2000000 in
theorem kfirst_inv (F : Rounding) (ueE c : ℝ) (D : ℕ) (Lv ρ T β v Nn E0 c1 w : ℝ)
    (hc : 0 < c) (hueE0 : 0 ≤ ueE) (hueE : ueE ≤ 1 / 64)
    (hρ : ρ = F.u * Lv + F.η * Real.log 2) (hT0 : 0 ≤ T) (hβu : F.u ≤ β)
    (hv : Real.exp (-v) ≤ 1 - F.u) (huv : F.u ≤ v)
    (hκ3 : (1 + F.u) ^ D ≤ 8 / 7 * (1 - F.u) ^ D)
    (hE0 : Nn * Real.exp T * (F.η + F.ηe) ≤ E0) (hE0s : E0 ≤ 1 / 48)
    (hc1 : c1 = ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE) (hc14 : c1 ≤ 1 / 4)
    (hw : w = 3 / 2 * F.ηe)
    (A : List ℝ) (st : KState) (hA : A ≠ []) (hLvA : |lmax A * c * Real.log 2| ≤ Lv)
    (hN : (A.length : ℝ) ≤ Nn) (hf : kfirst F ueE c D A st) :
    st.m ∈ A ∧ (∀ S ∈ A, S * c * Real.log 2 - st.m * c * Real.log 2 ≤ T) ∧ st.k = 0 ∧
      |st.p * Real.log 2 - st.m * c * Real.log 2| ≤ ρ ∧
      Real.exp (-(c1 + D * v + (A.length : ℝ) * w)) *
          (A.map fun S =>
            Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum ≤ st.l ∧
      st.l ≤ Real.exp (c1 + D * v + (A.length : ℝ) * w) *
          (A.map fun S =>
            Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
  obtain ⟨hm, hk, hp, hsum⟩ := hf
  have hu0 := F.hu
  have hu1 := F.hu1
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hmA : st.m ∈ A := by rw [hm]; exact lmax_mem hA
  have hTA : ∀ S ∈ A, S * c * Real.log 2 - st.m * c * Real.log 2 ≤ T := by
    intro S hS
    have h1 : S ≤ st.m := by rw [hm]; exact le_lmax hS
    have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h1 hc.le) hL
    linarith
  have hPe := p_err F st.m c st.p Lv (by rw [hm]; exact hLvA) hp
  rw [← hρ] at hPe
  have hρ0 : 0 ≤ ρ := le_trans (abs_nonneg _) hPe
  have hc10 : 0 ≤ c1 := by
    rw [hc1]
    have h1 := mul_nonneg hρ0 (by linarith : (0:ℝ) ≤ 1 + F.u)
    have h2 := mul_nonneg (by linarith : (0:ℝ) ≤ F.u + β) hT0
    linarith
  obtain ⟨hterm, hTlo, hThi⟩ :=
    block_terms F ueE c st.p st.m ρ T β c1 A hueE0 hueE hPe hTA hβu hT0 hc1
  have hb := fsum_bounds3 F D (fun s y => kterm F ueE c st.p s y)
    (fun S => max (Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))
      * Real.exp (-c1) - F.ηe) 0)
    (fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))
      * Real.exp c1 + F.ηe)
    (fun _ => 0) (fun S => le_max_right _ _) (fun _ => le_refl 0)
    (fun S => add_nonneg (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le) hηe0)
    A st.l hterm hsum
  rw [sum_map_zero, mul_zero, sub_zero] at hb
  obtain ⟨hb1, hb2⟩ := hb
  have hn0 : (0:ℝ) ≤ A.length := Nat.cast_nonneg _
  have hNn0 : 0 ≤ Nn := by linarith
  have hET : 1 ≤ Real.exp T := by
    have := Real.add_one_le_exp T; linarith
  have hnη : (A.length : ℝ) * F.ηe ≤ E0 := by
    have h1 : (A.length : ℝ) * F.ηe ≤ Nn * F.ηe := mul_le_mul_of_nonneg_right hN hηe0
    have h2 : Nn * F.ηe * 1 ≤ Nn * F.ηe * Real.exp T :=
      mul_le_mul_of_nonneg_left hET (mul_nonneg hNn0 hηe0)
    have h3 : 0 ≤ Nn * Real.exp T * F.η := mul_nonneg (mul_nonneg hNn0 (by linarith)) hη0
    linarith
  have hS1 : (1:ℝ) ≤ (A.map fun S =>
      Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
    have := le_sum_map_of_mem
      (fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2)))
      (fun S => (Real.exp_pos _).le) A st.m hmA
    simp only [sub_self, mul_zero, Real.exp_zero] at this
    exact this
  have hS2 : (1:ℝ) ≤ (A.map fun S =>
      Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
    have := le_sum_map_of_mem
      (fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2)))
      (fun S => (Real.exp_pos _).le) A st.m hmA
    simp only [sub_self, mul_zero, Real.exp_zero] at this
    exact this
  have key := block_combine F.u F.ηe 0 v c1 c1 0 (A.length : ℝ) 0 0 st.l 0 0 _ _ _ _
    (c1 + D * v + (A.length : ℝ) * w) D hu0 hu1 hηe0 (le_refl 0) (le_refl 0) hn0 hv huv hκ3
    hc10 (le_refl c1) hc14 (by linarith) (by rw [hw]; linarith)
    (sum_map_nonneg' _ (fun S => (Real.exp_pos _).le) _)
    (sum_map_nonneg' _ (fun S => (Real.exp_pos _).le) _)
    (by rw [zero_add]; exact hS1) (by rw [zero_add]; exact hS2) (le_refl 0)
    (by simp) (by simp) hTlo hThi
    (by rw [zero_add, mul_zero, sub_zero]; exact hb1) (by rw [zero_add]; exact hb2)
  rw [zero_add, zero_add] at key
  exact ⟨hmA, hTA, hk, hPe, key.1, key.2⟩

-- the variant's block: the block's terms add along a tree of depth at most D, then the carried
-- sum is added once, rounded; the carried sum's exponent must already cover c1 + D·v
set_option maxHeartbeats 1000000 in
theorem block_combine_v (u ηe η0 v c1 s a n init r l SOlo SOhi SAlo SAhi TAlo TAhi α' : ℝ)
    (D : ℕ) (hu0 : 0 ≤ u) (hu1 : u < 1) (hηe : 0 ≤ ηe) (hη0 : 0 ≤ η0) (ha : 0 ≤ a) (hn : 0 ≤ n)
    (hv : Real.exp (-v) ≤ 1 - u) (huv : u ≤ v)
    (hc1 : 0 ≤ c1) (hs : c1 + D * v ≤ s) (hs4 : s ≤ 1 / 4)
    (hz : a + n * ηe + 8 / 7 * η0 ≤ 1 / 12)
    (hα' : s + v + 3 / 2 * (a + n * ηe + 8 / 7 * η0) ≤ α')
    (hSAlo : 0 ≤ SAlo) (hSAhi : 0 ≤ SAhi)
    (hSlo : 1 ≤ SOlo + SAlo) (hShi : 1 ≤ SOhi + SAhi)
    (hJ : max (-init) 0 ≤ η0)
    (hI1 : Real.exp (-s) * SOlo - a ≤ max init 0) (hI2 : max init 0 ≤ Real.exp s * SOhi + a)
    (hTlo : Real.exp (-c1) * SAlo - n * ηe ≤ TAlo) (hThi : TAhi ≤ Real.exp c1 * SAhi + n * ηe)
    (hr1 : (1 - u) ^ D * TAlo ≤ r) (hr2 : r ≤ (1 + u) ^ D * TAhi)
    (hadd : ∃ δ, |δ| ≤ u ∧ l = (init + r) * (1 + δ)) :
    Real.exp (-α') * (SOlo + SAlo) ≤ l ∧ l ≤ Real.exp α' * (SOhi + SAhi) := by
  obtain ⟨δ, hδ, hl⟩ := hadd
  obtain ⟨z, hzdef⟩ : ∃ z, z = a + n * ηe + 8 / 7 * η0 := ⟨_, rfl⟩
  rw [← hzdef] at hz hα'
  have hnη : 0 ≤ n * ηe := mul_nonneg hn hηe
  have hz0 : 0 ≤ z := by linarith
  have hv0 : 0 ≤ v := by linarith
  have hDv : 0 ≤ (D : ℝ) * v := mul_nonneg (Nat.cast_nonneg _) hv0
  have hs0 : 0 ≤ s := by linarith
  have hEs : 1 ≤ Real.exp s := by
    have := Real.add_one_le_exp s; linarith
  have hEns : 3 / 4 ≤ Real.exp (-s) := by
    have := Real.add_one_le_exp (-s); linarith
  have hEs43 : Real.exp s ≤ 4 / 3 := by
    have h1 := Real.add_one_le_exp (-s)
    have h2 : Real.exp s * Real.exp (-s) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [mul_nonneg (Real.exp_pos s).le (by linarith : (0:ℝ) ≤ Real.exp (-s) - 3 / 4)]
  have hpD : 0 ≤ (1 - u) ^ D := pow_nonneg (by linarith) _
  have hgD : 0 ≤ (1 + u) ^ D := pow_nonneg (by linarith) _
  have hpD1 : (1 - u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have L6 : Real.exp (-(D * v)) ≤ (1 - u) ^ D := by
    have := pow_le_pow_left₀ (Real.exp_pos (-v)).le hv D
    have e : Real.exp (-(D * v)) = Real.exp (-v) ^ D := by
      rw [← Real.exp_nat_mul]; congr 1; ring
    rw [e]; exact this
  have U4 : (1 + u) ^ D ≤ Real.exp (D * v) := by
    have h1 : 1 + u ≤ Real.exp v := by
      have := Real.add_one_le_exp v; linarith
    have := pow_le_pow_left₀ (by linarith : (0:ℝ) ≤ 1 + u) h1 D
    rw [Real.exp_nat_mul]; exact this
  have hlo_c : Real.exp (-s) ≤ (1 - u) ^ D * Real.exp (-c1) := by
    have e : Real.exp (-s) ≤ Real.exp (-(D * v)) * Real.exp (-c1) := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith)
    have := mul_le_mul_of_nonneg_right L6 (Real.exp_pos (-c1)).le
    linarith
  have hhi_c : (1 + u) ^ D * Real.exp c1 ≤ Real.exp s := by
    have e : Real.exp (D * v) * Real.exp c1 ≤ Real.exp s := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith)
    have := mul_le_mul_of_nonneg_right U4 (Real.exp_pos c1).le
    linarith
  have hgD43 : (1 + u) ^ D ≤ 4 / 3 := by
    have h1 : Real.exp (D * v) ≤ Real.exp s := Real.exp_le_exp.mpr (by linarith)
    linarith
  have hIJ : init = max init 0 - max (-init) 0 := by
    rcases le_total 0 init with h0 | h0
    · rw [max_eq_left h0, max_eq_right (by linarith)]; ring
    · rw [max_eq_right h0, max_eq_left (by linarith)]; ring
  have hJ0 : 0 ≤ max (-init) 0 := le_max_right _ _
  have hS1 : 0 ≤ SOlo + SAlo := by linarith
  have hS2 : 0 ≤ SOhi + SAhi := by linarith
  -- the sum before its rounding, from below
  have Llo : Real.exp (-s) * (SOlo + SAlo) - z ≤ init + r := by
    have t1 := mul_le_mul_of_nonneg_left hTlo hpD
    have e1 : (1 - u) ^ D * (Real.exp (-c1) * SAlo - n * ηe) =
        (1 - u) ^ D * Real.exp (-c1) * SAlo - (1 - u) ^ D * (n * ηe) := by ring
    have t2 : Real.exp (-s) * SAlo ≤ (1 - u) ^ D * Real.exp (-c1) * SAlo :=
      mul_le_mul_of_nonneg_right hlo_c hSAlo
    have t3 : (1 - u) ^ D * (n * ηe) ≤ n * ηe := by
      have := mul_le_mul_of_nonneg_right hpD1 hnη
      linarith
    have e2 : Real.exp (-s) * (SOlo + SAlo) = Real.exp (-s) * SOlo + Real.exp (-s) * SAlo := by
      ring
    have hη07 : η0 ≤ 8 / 7 * η0 := by linarith
    linarith
  -- and from above
  have Lhi : init + r ≤ Real.exp s * (SOhi + SAhi) + (a + 4 / 3 * (n * ηe)) := by
    have t1 := mul_le_mul_of_nonneg_left hThi hgD
    have e1 : (1 + u) ^ D * (Real.exp c1 * SAhi + n * ηe) =
        (1 + u) ^ D * Real.exp c1 * SAhi + (1 + u) ^ D * (n * ηe) := by ring
    have t2 : (1 + u) ^ D * Real.exp c1 * SAhi ≤ Real.exp s * SAhi :=
      mul_le_mul_of_nonneg_right hhi_c hSAhi
    have t3 : (1 + u) ^ D * (n * ηe) ≤ 4 / 3 * (n * ηe) := mul_le_mul_of_nonneg_right hgD43 hnη
    have e2 : Real.exp s * (SOhi + SAhi) = Real.exp s * SOhi + Real.exp s * SAhi := by ring
    linarith
  have hES0 : 0 ≤ Real.exp (-s) * (SOlo + SAlo) := mul_nonneg (Real.exp_pos _).le hS1
  have hq : 1 ≤ Real.exp (-s) * (SOlo + SAlo) * (4 / 3) := by
    have := mul_le_mul hEns hSlo (by norm_num) (Real.exp_pos (-s)).le
    linarith
  have hpos : 0 ≤ init + r := by linarith
  have hδl : -u ≤ δ := by
    have := neg_abs_le δ; linarith
  have hδu : δ ≤ u := le_trans (le_abs_self δ) hδ
  constructor
  · have L4 : Real.exp (-s) * (SOlo + SAlo) * (1 - 4 / 3 * z) ≤
        Real.exp (-s) * (SOlo + SAlo) - z := by
      have := mul_le_mul_of_nonneg_left hq hz0
      linarith
    have L5 : Real.exp (-(3 / 2 * z)) ≤ 1 - 4 / 3 * z := by
      have := exp_neg_le_one_sub (9 / 8) (4 / 3 * z) (by linarith) (by linarith) (by linarith)
      have e : -(9 / 8 * (4 / 3 * z)) = -(3 / 2 * z) := by ring
      rw [e] at this
      exact this
    have M1 : Real.exp (-s) * (SOlo + SAlo) * Real.exp (-(3 / 2 * z)) ≤ init + r :=
      ((mul_le_mul_of_nonneg_left L5 hES0).trans L4).trans Llo
    have M2 : (init + r) * (1 - u) ≤ l := by
      rw [hl]; exact mul_le_mul_of_nonneg_left (by linarith) hpos
    have M3 : Real.exp (-v) * (init + r) ≤ (init + r) * (1 - u) := by
      rw [mul_comm]; exact mul_le_mul_of_nonneg_left hv hpos
    have M4 : Real.exp (-v) * (Real.exp (-s) * (SOlo + SAlo) * Real.exp (-(3 / 2 * z))) ≤
        Real.exp (-v) * (init + r) := mul_le_mul_of_nonneg_left M1 (Real.exp_pos _).le
    calc Real.exp (-α') * (SOlo + SAlo)
        ≤ Real.exp (-(s + v + 3 / 2 * z)) * (SOlo + SAlo) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith)) hS1
      _ = Real.exp (-v) * (Real.exp (-s) * (SOlo + SAlo) * Real.exp (-(3 / 2 * z))) := by
          rw [show -(s + v + 3 / 2 * z) = -v + (-s) + -(3 / 2 * z) by ring,
            Real.exp_add, Real.exp_add]; ring
      _ ≤ l := by linarith
  · have hESh : 1 ≤ Real.exp s * (SOhi + SAhi) := by
      have := mul_le_mul hEs hShi (by norm_num) (Real.exp_pos s).le
      linarith
    have hz'' : 0 ≤ a + 4 / 3 * (n * ηe) := by linarith
    have U2 : Real.exp s * (SOhi + SAhi) + (a + 4 / 3 * (n * ηe)) ≤
        Real.exp s * (SOhi + SAhi) * (1 + (a + 4 / 3 * (n * ηe))) := by
      have := mul_le_mul_of_nonneg_right hESh hz''
      linarith
    have U3 : 1 + (a + 4 / 3 * (n * ηe)) ≤ Real.exp (3 / 2 * z) := by
      have := Real.add_one_le_exp (3 / 2 * z); linarith
    have hW : 0 ≤ Real.exp s * (SOhi + SAhi) := by linarith
    have M1 : init + r ≤ Real.exp s * (SOhi + SAhi) * Real.exp (3 / 2 * z) :=
      Lhi.trans (U2.trans (mul_le_mul_of_nonneg_left U3 hW))
    have M2 : l ≤ (init + r) * (1 + u) := by
      rw [hl]; exact mul_le_mul_of_nonneg_left (by linarith) hpos
    have M3 : (init + r) * (1 + u) ≤ (init + r) * Real.exp v := by
      have h1 : 1 + u ≤ Real.exp v := by
        have := Real.add_one_le_exp v; linarith
      exact mul_le_mul_of_nonneg_left h1 hpos
    have M4 : (init + r) * Real.exp v ≤
        Real.exp s * (SOhi + SAhi) * Real.exp (3 / 2 * z) * Real.exp v :=
      mul_le_mul_of_nonneg_right M1 (Real.exp_pos _).le
    calc l ≤ Real.exp s * (SOhi + SAhi) * Real.exp (3 / 2 * z) * Real.exp v := by linarith
      _ = Real.exp (s + v + 3 / 2 * z) * (SOhi + SAhi) := by
          rw [Real.exp_add, Real.exp_add]; ring
      _ ≤ Real.exp α' * (SOhi + SAhi) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hα') hS2

set_option maxHeartbeats 4000000 in
theorem kstepV_inv (F : Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ)
    (Lv ρ T β v Nn E0 c1 q w αs : ℝ)
    (hc : 0 < c) (hueE0 : 0 ≤ ueE) (hueE : ueE ≤ 1 / 64) (hueR0 : 0 ≤ ueR) (hueR : ueR ≤ 1 / 64)
    (hu8 : F.u ≤ 1 / 8)
    (hρ : ρ = F.u * Lv + F.η * Real.log 2)
    (hT0 : 0 ≤ T) (hT : (tau2 + F.η) * Real.log 2 ≤ T * (1 - F.u) ^ 2)
    (hβu : F.u ≤ β) (hβ1 : β ≤ 1) (hβa : (1 + F.u) ^ 2 ≤ 1 + β) (hβb : 1 - β ≤ (1 - F.u) ^ 2)
    (hv : Real.exp (-v) ≤ 1 - F.u) (huv : F.u ≤ v)
    (hκ3 : (1 + F.u) ^ D ≤ 8 / 7 * (1 - F.u) ^ D)
    (hE0 : Nn * Real.exp T * (F.η + F.ηe) ≤ E0) (hE0s : E0 ≤ 1 / 48)
    (hc1 : c1 = ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE)
    (hq : q = F.η * Real.log 2 + 64 / 63 * ueR + v + 4 * E0)
    (hw : w = 3 / 2 * F.ηe)
    (Xo A : List ℝ) (s st : KState) (hA : A ≠ [])
    (hLvA : ∀ x ∈ Xo ++ A, s.m ≤ x → |x * c * Real.log 2| ≤ Lv)
    (hN : (Xo.length : ℝ) + (A.length : ℝ) ≤ Nn)
    (im : s.m ∈ Xo) (iT : ∀ S ∈ Xo, S * c * Real.log 2 - s.m * c * Real.log 2 ≤ T)
    (hαs1 : c1 + D * v ≤ αs) (hαs2 : αs + q ≤ 1 / 4)
    (ilo : Real.exp (-αs) * (Xo.map fun S =>
      Real.exp ((1 + β) * (S * c * Real.log 2 - s.m * c * Real.log 2))).sum ≤ s.l)
    (ihi : s.l ≤ Real.exp αs * (Xo.map fun S =>
      Real.exp ((1 - β) * (S * c * Real.log 2 - s.m * c * Real.log 2))).sum)
    (hstep : kstepV F ueE ueR c tau2 D s A st) :
    st.m ∈ Xo ++ A ∧ s.m ≤ st.m ∧
      (∀ S ∈ Xo ++ A, S * c * Real.log 2 - st.m * c * Real.log 2 ≤ T) ∧
      (st.k = s.k ∨ st.k = s.k + 1) ∧
      |st.p * Real.log 2 - st.m * c * Real.log 2| ≤ ρ ∧
      Real.exp (-(αs + v + ((st.k : ℝ) - (s.k : ℝ)) * q + (A.length : ℝ) * w)) *
          ((Xo ++ A).map fun S =>
            Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum ≤ st.l ∧
      st.l ≤ Real.exp (αs + v + ((st.k : ℝ) - (s.k : ℝ)) * q + (A.length : ℝ) * w) *
          ((Xo ++ A).map fun S =>
            Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
  obtain ⟨mn, a1, a, init, r, hmn, ha1, ha, hcase, hp, hsum, hadd⟩ := hstep
  have hu0 := F.hu
  have hu1 := F.hu1
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hsm_le : s.m ≤ mn := by rw [hmn]; exact le_max_left _ _
  have hlmaxA : lmax A ≤ mn := by rw [hmn]; exact le_max_right _ _
  have hn0 : (0:ℝ) ≤ A.length := Nat.cast_nonneg _
  have hXo1 : (1:ℝ) ≤ Xo.length := by exact_mod_cast List.length_pos_of_mem im
  have hNn1 : 1 ≤ Nn := by linarith
  have hNn0 : 0 ≤ Nn := by linarith
  have hET : 1 ≤ Real.exp T := by
    have := Real.add_one_le_exp T; linarith
  obtain ⟨W, hW⟩ : ∃ W, W = Nn * Real.exp T := ⟨_, rfl⟩
  rw [← hW] at hE0
  have hWN : Nn ≤ W := by
    rw [hW]
    have := mul_le_mul_of_nonneg_left hET hNn0
    linarith
  have hW1 : 1 ≤ W := by linarith
  have hηW : F.η ≤ W * F.η := by
    have := mul_le_mul_of_nonneg_right hW1 hη0
    linarith
  have hWη0 : 0 ≤ W * F.η := mul_nonneg (by linarith) hη0
  have hWηe0 : 0 ≤ W * F.ηe := mul_nonneg (by linarith) hηe0
  have hE0' : W * F.η + W * F.ηe ≤ E0 := by linarith
  have hE00 : 0 ≤ E0 := by linarith
  have hnη : (A.length : ℝ) * F.ηe ≤ W * F.ηe :=
    mul_le_mul_of_nonneg_right (by linarith) hηe0
  have hv0 : 0 ≤ v := by linarith
  have hηL0 : 0 ≤ F.η * Real.log 2 := mul_nonneg hη0 hL
  have hr_q : F.η * Real.log 2 + 64 / 63 * ueR + v ≤ q := by rw [hq]; linarith
  have hr0 : 0 ≤ F.η * Real.log 2 + 64 / 63 * ueR + v := by linarith
  have hβ0 : 0 ≤ β := by linarith
  obtain ⟨SOL, hSOL⟩ : ∃ x, x = (Xo.map fun S =>
      Real.exp ((1 + β) * (S * c * Real.log 2 - s.m * c * Real.log 2))).sum := ⟨_, rfl⟩
  obtain ⟨SOH, hSOH⟩ : ∃ x, x = (Xo.map fun S =>
      Real.exp ((1 - β) * (S * c * Real.log 2 - s.m * c * Real.log 2))).sum := ⟨_, rfl⟩
  rw [← hSOL] at ilo
  rw [← hSOH] at ihi
  have hSOL1 : 1 ≤ SOL := by
    rw [hSOL]
    have := le_sum_map_of_mem
      (fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - s.m * c * Real.log 2)))
      (fun S => (Real.exp_pos _).le) Xo s.m im
    simp only [sub_self, mul_zero, Real.exp_zero] at this
    exact this
  have hSOH0 : 0 ≤ SOH := by
    rw [hSOH]; exact sum_map_nonneg' _ (fun S => (Real.exp_pos _).le) _
  have hsl : 0 < s.l := lt_of_lt_of_le (mul_pos (Real.exp_pos _) (by linarith)) ilo
  have hαs4 : αs ≤ 1 / 4 := by linarith
  have hexp4 : Real.exp αs ≤ 4 / 3 := by
    have h1 := Real.add_one_le_exp (-αs)
    have h2 : Real.exp αs * Real.exp (-αs) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [mul_nonneg (Real.exp_pos αs).le
      (by linarith : (0:ℝ) ≤ Real.exp (-αs) - 3 / 4)]
  have hSOHle : SOH ≤ (Xo.length : ℝ) * Real.exp T := by
    rw [hSOH]
    apply sum_map_le_length_mul
    intro S hS
    apply Real.exp_le_exp.mpr
    have h1 := iT S hS
    nlinarith [mul_nonneg
      (by linarith : (0:ℝ) ≤ T - (S * c * Real.log 2 - s.m * c * Real.log 2))
      (by linarith : (0:ℝ) ≤ 1 - β), mul_nonneg hβ0 hT0]
  have hslW : s.l ≤ 4 / 3 * W := by
    have h1 : Real.exp αs * SOH ≤ 4 / 3 * SOH := mul_le_mul_of_nonneg_right hexp4 hSOH0
    have h2 : (Xo.length : ℝ) * Real.exp T ≤ Nn * Real.exp T :=
      mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    rw [hW]; linarith
  have hax : s.l * F.ηe * (1 + F.u) + F.η ≤ 3 / 2 * E0 := by
    have h1 : s.l * F.ηe * (1 + F.u) ≤ 4 / 3 * W * F.ηe * (9 / 8) :=
      mul_le_mul (mul_le_mul_of_nonneg_right hslW hηe0) (by linarith) (by linarith)
        (mul_nonneg (by linarith) hηe0)
    linarith
  have hax' : s.l * F.ηe + F.η ≤ 3 / 2 * E0 := by
    have : 0 ≤ s.l * F.ηe * F.u := mul_nonneg (mul_nonneg hsl.le hηe0) hu0
    linarith
  have pkg : st.m ∈ Xo ++ A ∧ s.m ≤ st.m ∧
      (∀ S ∈ A, S * c * Real.log 2 - st.m * c * Real.log 2 ≤ T) ∧
      (st.k = s.k ∨ st.k = s.k + 1) ∧
      ∃ sx ax ex : ℝ, 0 ≤ ax ∧ 0 ≤ ex ∧ c1 + D * v ≤ sx ∧ sx ≤ 1 / 4 ∧
        ax + (A.length : ℝ) * F.ηe + 8 / 7 * ex ≤ 1 / 12 ∧
        sx + v + 3 / 2 * (ax + (A.length : ℝ) * F.ηe + 8 / 7 * ex) ≤
          αs + v + ((st.k : ℝ) - (s.k : ℝ)) * q + (A.length : ℝ) * w ∧
        Real.exp (-sx) * (Xo.map fun S =>
          Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum - ax
            ≤ max init 0 ∧
        max init 0 ≤ Real.exp sx * (Xo.map fun S =>
          Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum + ax ∧
        max (-init) 0 ≤ ex := by
    rcases hcase with ⟨hstm, hstk, α, hα, hinit⟩ | ⟨hta, hstm, hstk, hinit⟩
    · have hSL := sum_shift_lo Xo c s.m mn β F.u hc hsm_le hβa
      have hSH := sum_shift_hi Xo c s.m mn β F.u hc hsm_le hβb
      rw [← hSOL] at hSL
      rw [← hSOH] at hSH
      obtain ⟨rl, rh, rn⟩ := rescale_bounds F ueR c s.m mn s.l a1 a α init αs v SOL SOH _ _
        hc hsm_le hueR0 hueR hv huv hsl.le hSOH0 ilo ihi hSL hSH ha1 ha hα hinit
      rw [hstm]
      refine ⟨?_, hsm_le, ?_, Or.inr hstk, αs + (F.η * Real.log 2 + 64 / 63 * ueR + v),
        3 / 2 * E0, F.η, by linarith, hη0, by linarith, by linarith, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hmn]
        rcases max_choice s.m (lmax A) with h | h
        · rw [h]; exact List.mem_append_left _ im
        · rw [h]; exact List.mem_append_right _ (lmax_mem hA)
      · intro S hS
        have h1 : S ≤ mn := (le_lmax hS).trans hlmaxA
        have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h1 hc.le) hL
        linarith
      · linarith
      · have hk' : (st.k : ℝ) - (s.k : ℝ) = 1 := by rw [hstk]; push_cast; ring
        rw [hk', hw]; linarith
      · have := le_max_left init 0
        linarith
      · apply max_le
        · linarith
        · have : 0 ≤ Real.exp (αs + (F.η * Real.log 2 + 64 / 63 * ueR + v)) *
              (Xo.map fun S =>
                Real.exp ((1 - β) * (S * c * Real.log 2 - mn * c * Real.log 2))).sum :=
            mul_nonneg (Real.exp_pos _).le (sum_map_nonneg' _ (fun S => (Real.exp_pos _).le) _)
          linarith
      · exact max_le (by linarith) hη0
    · rw [hstm]
      have hgap := norescale_gap F c tau2 T s.m mn a1 a hc hsm_le hT ha1 ha hta
      refine ⟨List.mem_append_left _ im, le_refl _, ?_, Or.inl hstk, αs, 0, 0, le_refl 0,
        le_refl 0, hαs1, hαs4, ?_, ?_, ?_, ?_, ?_⟩
      · intro S hS
        have h1 : S ≤ mn := (le_lmax hS).trans hlmaxA
        have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h1 hc.le) hL
        linarith
      · linarith
      · have hk' : (st.k : ℝ) - (s.k : ℝ) = 0 := by rw [hstk]; ring
        rw [hk', hw]; linarith
      · rw [hinit, ← hSOL, max_eq_left hsl.le]; linarith
      · rw [hinit, ← hSOH, max_eq_left hsl.le]; linarith
      · rw [hinit, max_eq_right (by linarith)]
  obtain ⟨hmem, hsmst, hTA, hkk, sx, ax, ex, hax0, hex0, hsx1, hsx4, hz, hα', hI1, hI2, hJ⟩ := pkg
  have hPe := p_err F st.m c st.p Lv (hLvA _ hmem hsmst) hp
  rw [← hρ] at hPe
  have hρ0 : 0 ≤ ρ := le_trans (abs_nonneg _) hPe
  have hc10 : 0 ≤ c1 := by
    rw [hc1]
    have h1 := mul_nonneg hρ0 (by linarith : (0:ℝ) ≤ 1 + F.u)
    have h2 := mul_nonneg (by linarith : (0:ℝ) ≤ F.u + β) hT0
    linarith
  have hTall : ∀ S ∈ Xo ++ A, S * c * Real.log 2 - st.m * c * Real.log 2 ≤ T := by
    intro S hS
    rcases List.mem_append.mp hS with h | h
    · have h1 := iT S h
      have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hsmst hc.le) hL
      linarith
    · exact hTA S h
  obtain ⟨hterm, hTlo, hThi⟩ :=
    block_terms F ueE c st.p st.m ρ T β c1 A hueE0 hueE hPe hTA hβu hT0 hc1
  have hb := fsum_bounds3 F D (fun S y => kterm F ueE c st.p S y)
    (fun S => max (Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))
      * Real.exp (-c1) - F.ηe) 0)
    (fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))
      * Real.exp c1 + F.ηe)
    (fun _ => 0)
    (fun S => le_max_right _ _)
    (fun _ => le_refl 0)
    (fun S => add_nonneg (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le) hηe0)
    A r hterm hsum
  rw [sum_map_zero, mul_zero, sub_zero] at hb
  have hSlo : (1:ℝ) ≤ (Xo.map fun S =>
        Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum +
      (A.map fun S =>
        Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
    have := le_sum_map_of_mem
      (fun S => Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2)))
      (fun S => (Real.exp_pos _).le) (Xo ++ A) st.m hmem
    rw [List.map_append, List.sum_append] at this
    simp only [sub_self, mul_zero, Real.exp_zero] at this
    exact this
  have hShi : (1:ℝ) ≤ (Xo.map fun S =>
        Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum +
      (A.map fun S =>
        Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
    have := le_sum_map_of_mem
      (fun S => Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2)))
      (fun S => (Real.exp_pos _).le) (Xo ++ A) st.m hmem
    rw [List.map_append, List.sum_append] at this
    simp only [sub_self, mul_zero, Real.exp_zero] at this
    exact this
  have key := block_combine_v F.u F.ηe ex v c1 sx ax (A.length : ℝ) init r st.l _ _ _ _ _ _
    (αs + v + ((st.k : ℝ) - (s.k : ℝ)) * q + (A.length : ℝ) * w) D hu0 hu1 hηe0 hex0 hax0
    hn0 hv huv hc10 hsx1 hsx4 hz hα'
    (sum_map_nonneg' _ (fun S => (Real.exp_pos _).le) _)
    (sum_map_nonneg' _ (fun S => (Real.exp_pos _).le) _)
    hSlo hShi hJ hI1 hI2 hTlo hThi hb.1 hb.2 hadd
  refine ⟨hmem, hsmst, hTall, hkk, hPe, ?_, ?_⟩
  · rw [List.map_append, List.sum_append]; exact key.1
  · rw [List.map_append, List.sum_append]; exact key.2

theorem kfold_ne_nil_lm {F : Rounding} {ueE ueR c tau2 : ℝ} {D : ℕ} {Bs : List (List ℝ)}
    {st : KState} (h : KFoldV F ueE ueR c tau2 D Bs st) : Bs ≠ [] := by
  cases h <;> simp

set_option maxHeartbeats 4000000 in
theorem kfold_inv_v (F : Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ)
    (Lv ρ T β v Bn Nn E0 c1 q w m1 M : ℝ)
    (hc : 0 < c) (hueE0 : 0 ≤ ueE) (hueE : ueE ≤ 1 / 64) (hueR0 : 0 ≤ ueR) (hueR : ueR ≤ 1 / 64)
    (hu8 : F.u ≤ 1 / 8) (hLv0 : 0 ≤ Lv)
    (hρ : ρ = F.u * Lv + F.η * Real.log 2)
    (hT0 : 0 ≤ T) (hT : (tau2 + F.η) * Real.log 2 ≤ T * (1 - F.u) ^ 2)
    (hβu : F.u ≤ β) (hβ1 : β ≤ 1) (hβa : (1 + F.u) ^ 2 ≤ 1 + β) (hβb : 1 - β ≤ (1 - F.u) ^ 2)
    (hv : Real.exp (-v) ≤ 1 - F.u) (huv : F.u ≤ v)
    (hκ3 : (1 + F.u) ^ D ≤ 8 / 7 * (1 - F.u) ^ D)
    (hNn : 1 ≤ Nn) (hE0 : Nn * Real.exp T * (F.η + F.ηe) ≤ E0) (hE0s : E0 ≤ 1 / 48)
    (hc1 : c1 = ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE)
    (hq : q = F.η * Real.log 2 + 64 / 63 * ueR + v + 4 * E0)
    (hw : w = 3 / 2 * F.ηe)
    (hsmax : c1 + D * v + Bn * v + Bn * q + Nn * w ≤ 1 / 4)
    (hLvm : ∀ x, m1 ≤ x → x ≤ M → |x * c * Real.log 2| ≤ Lv) :
    ∀ (Bs : List (List ℝ)) (st : KState), KFoldV F ueE ueR c tau2 D Bs st →
      (∀ b ∈ Bs, b ≠ []) → (∀ S ∈ Bs.flatten, S ≤ M) → m1 ≤ lmax (Bs.headD []) →
      (Bs.length : ℝ) ≤ Bn → (Bs.flatten.length : ℝ) ≤ Nn →
      st.m ∈ Bs.flatten ∧ m1 ≤ st.m ∧
      (∀ S ∈ Bs.flatten, S * c * Real.log 2 - st.m * c * Real.log 2 ≤ T) ∧
      (st.k : ℝ) + 1 ≤ (Bs.length : ℝ) ∧
      |st.p * Real.log 2 - st.m * c * Real.log 2| ≤ ρ ∧
      Real.exp (-(c1 + D * v + ((Bs.length : ℝ) - 1) * v + (st.k : ℝ) * q
          + (Bs.flatten.length : ℝ) * w)) *
          (Bs.flatten.map fun S =>
            Real.exp ((1 + β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum ≤ st.l ∧
      st.l ≤ Real.exp (c1 + D * v + ((Bs.length : ℝ) - 1) * v + (st.k : ℝ) * q
          + (Bs.flatten.length : ℝ) * w) *
          (Bs.flatten.map fun S =>
            Real.exp ((1 - β) * (S * c * Real.log 2 - st.m * c * Real.log 2))).sum := by
  have hu0 := F.hu
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hL : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hv0 : 0 ≤ v := by linarith
  have hDv : 0 ≤ (D : ℝ) * v := mul_nonneg (Nat.cast_nonneg _) hv0
  have hET : 0 ≤ Real.exp T := (Real.exp_pos T).le
  have hE00 : 0 ≤ E0 :=
    le_trans (mul_nonneg (mul_nonneg (by linarith) hET) (by linarith)) hE0
  have hηL0 : 0 ≤ F.η * Real.log 2 := mul_nonneg hη0 hL
  have hq0 : 0 ≤ q := by rw [hq]; linarith
  have hw0 : 0 ≤ w := by rw [hw]; linarith
  have hρ0 : 0 ≤ ρ := by
    rw [hρ]
    have := mul_nonneg hu0 hLv0
    linarith
  have hc10 : 0 ≤ c1 := by
    rw [hc1]
    have h1 := mul_nonneg hρ0 (by linarith : (0:ℝ) ≤ 1 + F.u)
    have h2 := mul_nonneg (by linarith : (0:ℝ) ≤ F.u + β) hT0
    linarith
  intro Bs st h
  induction h with
  | @first A st hf =>
    intro hne hM hm1 hB hN
    have hfl : [A].flatten = A := by simp
    rw [hfl] at hM hN ⊢
    have hm1' : m1 ≤ lmax A := by simpa using hm1
    have hA : A ≠ [] := hne A (by simp)
    have hB1 : (1:ℝ) ≤ Bn := by simpa using hB
    have hc14 : c1 ≤ 1 / 4 := by
      have h1 := mul_nonneg (by linarith : (0:ℝ) ≤ Bn) hv0
      have h2 := mul_nonneg (by linarith : (0:ℝ) ≤ Bn) hq0
      have h3 := mul_nonneg (by linarith : (0:ℝ) ≤ Nn) hw0
      linarith
    obtain ⟨r1, r2, r3, r4, r5, r6⟩ := kfirst_inv F ueE c D Lv ρ T β v Nn E0 c1 w hc hueE0 hueE
      hρ hT0 hβu hv huv hκ3 hE0 hE0s hc1 hc14 hw A st hA (hLvm _ hm1' (hM _ (lmax_mem (hne A (by simp))))) hN hf
    have e : c1 + D * v + ((([A] : List (List ℝ)).length : ℝ) - 1) * v + (st.k : ℝ) * q
        + (A.length : ℝ) * w = c1 + D * v + (A.length : ℝ) * w := by
      rw [r3]; simp
    rw [e]
    exact ⟨r1, by rw [hf.1]; exact hm1', r2, by rw [r3]; simp, r4, r5, r6⟩
  | @step Bs A s st hprev hstep ih =>
    intro hne hM hm1 hB hN
    have hfl : (Bs ++ [A]).flatten = Bs.flatten ++ A := by simp
    rw [hfl] at hM hN ⊢
    have hBne : Bs ≠ [] := kfold_ne_nil_lm hprev
    have hm1B : m1 ≤ lmax (Bs.headD []) := by
      obtain ⟨b, bs, rfl⟩ := List.exists_cons_of_ne_nil hBne
      simpa using hm1
    have hlenB : (((Bs ++ [A]).length : ℕ) : ℝ) = (Bs.length : ℝ) + 1 := by simp
    have hlenN : (((Bs.flatten ++ A).length : ℕ) : ℝ)
        = (Bs.flatten.length : ℝ) + (A.length : ℝ) := by simp
    rw [hlenB] at hB ⊢
    rw [hlenN] at hN ⊢
    have hA : A ≠ [] := hne A (by simp)
    have hn0 : (0:ℝ) ≤ A.length := Nat.cast_nonneg _
    obtain ⟨im, im1, iT, ik, -, ilo, ihi⟩ := ih (fun b hb => hne b (by simp [hb]))
      (fun S hS => hM S (List.mem_append_left _ hS)) hm1B (by linarith) (by linarith)
    have hk0 : (0:ℝ) ≤ s.k := Nat.cast_nonneg _
    have hlen0 : (0:ℝ) ≤ Bs.length := Nat.cast_nonneg _
    have hNs0 : (0:ℝ) ≤ Bs.flatten.length := Nat.cast_nonneg _
    have hlen1 : (0:ℝ) ≤ (Bs.length : ℝ) - 1 := by linarith
    have hαs1 : c1 + D * v ≤ c1 + D * v + ((Bs.length : ℝ) - 1) * v + (s.k : ℝ) * q
        + (Bs.flatten.length : ℝ) * w := by
      have h1 := mul_nonneg hlen1 hv0
      have h2 := mul_nonneg hk0 hq0
      have h3 := mul_nonneg hNs0 hw0
      linarith
    have hαs2 : (c1 + D * v + ((Bs.length : ℝ) - 1) * v + (s.k : ℝ) * q
        + (Bs.flatten.length : ℝ) * w) + q ≤ 1 / 4 := by
      have h1 : ((Bs.length : ℝ) - 1) * v ≤ Bn * v :=
        mul_le_mul_of_nonneg_right (by linarith) hv0
      have h2 : ((s.k : ℝ) + 1) * q ≤ Bn * q := mul_le_mul_of_nonneg_right (by linarith) hq0
      have h3 : (Bs.flatten.length : ℝ) * w ≤ Nn * w :=
        mul_le_mul_of_nonneg_right (by linarith) hw0
      linarith
    obtain ⟨r1, r1b, r2, r3, r4, r5, r6⟩ := kstepV_inv F ueE ueR c tau2 D Lv ρ T β v Nn E0 c1 q w
      (c1 + D * v + ((Bs.length : ℝ) - 1) * v + (s.k : ℝ) * q + (Bs.flatten.length : ℝ) * w)
      hc hueE0 hueE hueR0 hueR hu8 hρ hT0 hT hβu hβ1 hβa hβb hv huv hκ3 hE0 hE0s hc1 hq hw
      Bs.flatten A s st hA (fun x hx hsx => hLvm x (le_trans im1 hsx) (hM x hx)) hN im iT hαs1
      hαs2 ilo ihi hstep
    have e : c1 + D * v + ((Bs.length : ℝ) - 1) * v + (s.k : ℝ) * q
        + (Bs.flatten.length : ℝ) * w + v + ((st.k : ℝ) - (s.k : ℝ)) * q + (A.length : ℝ) * w
        = c1 + D * v + ((Bs.length : ℝ) + 1 - 1) * v + (st.k : ℝ) * q
          + ((Bs.flatten.length : ℝ) + (A.length : ℝ)) * w := by ring
    rw [e] at r5 r6
    refine ⟨r1, le_trans im1 r1b, r2, ?_, r4, r5, r6⟩
    rcases r3 with h | h
    · rw [h]; linarith
    · rw [h]; push_cast; linarith

theorem exp_sq_bound (t : ℝ) (ht : 0 ≤ t) : Real.exp t - 1 - t ≤ t ^ 2 * Real.exp t := by
  have he : 1 ≤ Real.exp t := by
    have := Real.add_one_le_exp t; linarith
  rcases le_total t 1 with h | h
  · have h1 := Real.abs_exp_sub_one_sub_id_le (x := t) (by rw [abs_of_nonneg ht]; exact h)
    have h2 := (abs_le.mp h1).2
    have h3 := mul_le_mul_of_nonneg_left he (sq_nonneg t)
    linarith
  · have h1 : 1 ≤ t ^ 2 := by nlinarith
    have h3 := mul_le_mul_of_nonneg_right h1 (Real.exp_pos t).le
    linarith

theorem exp_one_ge : (2695 : ℝ) / 1000 ≤ Real.exp 1 := by
  have h1 : (1 : ℝ) + 1 / 64 ≤ Real.exp (1 / 64) := by
    have := Real.add_one_le_exp (1 / 64 : ℝ); linarith
  have h2 := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1 + 1 / 64) h1 64
  have h3 : Real.exp (1 / 64) ^ 64 = Real.exp 1 := by
    rw [← Real.exp_nat_mul]; congr 1; norm_num
  rw [h3] at h2
  have h4 : (2695 : ℝ) / 1000 ≤ (1 + 1 / 64) ^ 64 := by norm_num
  linarith

theorem log_two_le : Real.log 2 ≤ 7 / 10 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  have h1 : (1 : ℝ) + 7 / 640 ≤ Real.exp (7 / 640) := by
    have := Real.add_one_le_exp (7 / 640 : ℝ); linarith
  have h2 := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1 + 7 / 640) h1 64
  have h3 : Real.exp (7 / 640) ^ 64 = Real.exp (7 / 10) := by
    rw [← Real.exp_nat_mul]; congr 1; norm_num
  rw [h3] at h2
  have h4 : (2 : ℝ) ≤ (1 + 7 / 640) ^ 64 := by norm_num
  linarith

theorem sq_le_exp (h : ℝ) (hh : 0 ≤ h) : 9 / 5 * h ^ 2 ≤ Real.exp h := by
  have e1 := exp_one_ge
  have h1 := Real.add_one_le_exp (h / 2 - 1)
  have h2 : Real.exp (h / 2) = Real.exp 1 * Real.exp (h / 2 - 1) := by
    rw [← Real.exp_add]; congr 1; ring
  have h3 : 2695 / 2000 * h ≤ Real.exp (h / 2) := by
    rw [h2]
    have := mul_le_mul (by linarith : (2695 / 1000 : ℝ) ≤ Real.exp 1)
      (by linarith : h / 2 ≤ Real.exp (h / 2 - 1)) (by linarith) (Real.exp_pos 1).le
    linarith
  have h4 : Real.exp h = Real.exp (h / 2) * Real.exp (h / 2) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [h4]
  have := mul_le_mul h3 h3 (by linarith) (Real.exp_pos (h / 2)).le
  nlinarith [sq_nonneg h]

theorem conv_pt (β g : ℝ) (hβ0 : 0 ≤ β) (hβ : β ≤ 1 / 100) (hg : 0 ≤ g) :
    Real.exp (β * g) ≤ 1 + β * g + 3 / 5 * β ^ 2 * Real.exp g := by
  have h1 := exp_sq_bound (β * g) (mul_nonneg hβ0 hg)
  have h2 := sq_le_exp ((1 - β) * g) (mul_nonneg (by linarith) hg)
  have h3 : Real.exp g = Real.exp (β * g) * Real.exp ((1 - β) * g) := by
    rw [← Real.exp_add]; congr 1; ring
  have hb : 1 ≤ 27 / 25 * (1 - β) ^ 2 := by nlinarith
  have h4 : g ^ 2 ≤ 3 / 5 * Real.exp ((1 - β) * g) := by
    have := mul_le_mul_of_nonneg_left hb (sq_nonneg g)
    nlinarith
  have h5 : (β * g) ^ 2 * Real.exp (β * g) ≤ 3 / 5 * β ^ 2 * Real.exp g := by
    rw [h3]
    have := mul_le_mul_of_nonneg_left h4 (mul_nonneg (sq_nonneg β) (Real.exp_pos (β * g)).le)
    nlinarith
  linarith

theorem gapG_nonneg (Y : List ℝ) : 0 ≤ gapG Y := by
  unfold gapG
  apply div_nonneg
  · have := sum_map_le_sum_map (fun _ => (0:ℝ)) (fun x => Real.exp x * (lmax Y - x)) Y
      (fun x hx => mul_nonneg (Real.exp_pos x).le (sub_nonneg.mpr (le_lmax hx)))
    rw [sum_map_zero] at this
    exact this
  · exact sum_map_nonneg' Real.exp (fun x => (Real.exp_pos x).le) Y

theorem conv_sum (Y : List ℝ) (β : ℝ) (hY : Y ≠ []) (hβ0 : 0 ≤ β) (hβ : β ≤ 1 / 100) :
    (Y.map fun y => Real.exp (y + β * (lmax Y - y))).sum ≤
      (Y.map Real.exp).sum * (1 + β * gapG Y + 3 / 5 * (Y.length : ℝ) * β ^ 2) := by
  have hmx : Real.exp (lmax Y) ≤ (Y.map Real.exp).sum :=
    le_sum_map_of_mem Real.exp (fun x => (Real.exp_pos x).le) Y (lmax Y) (lmax_mem hY)
  have hZ : 0 < (Y.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hmx
  have hG : (Y.map Real.exp).sum * gapG Y = (Y.map fun x => Real.exp x * (lmax Y - x)).sum := by
    unfold gapG
    have hZne := hZ.ne'
    field_simp
  have h1 := sum_map_le_sum_map (fun y => Real.exp (y + β * (lmax Y - y)))
    (fun y => 1 * Real.exp y + β * (Real.exp y * (lmax Y - y))
      + 3 / 5 * β ^ 2 * Real.exp (lmax Y)) Y (by
      intro y hy
      show Real.exp (y + β * (lmax Y - y)) ≤ 1 * Real.exp y + β * (Real.exp y * (lmax Y - y))
        + 3 / 5 * β ^ 2 * Real.exp (lmax Y)
      have hg : 0 ≤ lmax Y - y := sub_nonneg.mpr (le_lmax hy)
      have h := conv_pt β (lmax Y - y) hβ0 hβ hg
      have e1 : Real.exp (y + β * (lmax Y - y)) = Real.exp y * Real.exp (β * (lmax Y - y)) :=
        Real.exp_add _ _
      have e2 : Real.exp (lmax Y) = Real.exp y * Real.exp (lmax Y - y) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [e1, e2]
      have := mul_le_mul_of_nonneg_left h (Real.exp_pos y).le
      linarith)
  have h2 := sum_map_lin Real.exp (fun y => Real.exp y * (lmax Y - y)) 1 β
    (3 / 5 * β ^ 2 * Real.exp (lmax Y)) Y
  have h3 := h1.trans (le_of_eq h2)
  have h4 : (Y.length : ℝ) * (3 / 5 * β ^ 2 * Real.exp (lmax Y)) ≤
      (Y.length : ℝ) * (3 / 5 * β ^ 2 * (Y.map Real.exp).sum) :=
    mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left hmx (by positivity)) (Nat.cast_nonneg _)
  rw [← hG] at h3
  calc (Y.map fun y => Real.exp (y + β * (lmax Y - y))).sum
      ≤ 1 * (Y.map Real.exp).sum + β * ((Y.map Real.exp).sum * gapG Y)
        + (Y.length : ℝ) * (3 / 5 * β ^ 2 * (Y.map Real.exp).sum) := by linarith
    _ = _ := by ring

theorem jensen_sum (Y : List ℝ) (β : ℝ) (hY : Y ≠ []) :
    (Y.map Real.exp).sum * Real.exp (-(β * gapG Y)) ≤
      (Y.map fun y => Real.exp (y - β * (lmax Y - y))).sum := by
  have hmx : Real.exp (lmax Y) ≤ (Y.map Real.exp).sum :=
    le_sum_map_of_mem Real.exp (fun x => (Real.exp_pos x).le) Y (lmax Y) (lmax_mem hY)
  have hZ : 0 < (Y.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hmx
  have hG : (Y.map Real.exp).sum * gapG Y = (Y.map fun x => Real.exp x * (lmax Y - x)).sum := by
    unfold gapG
    have hZne := hZ.ne'
    field_simp
  obtain ⟨K, hK⟩ : ∃ K, K = Real.exp (-(β * gapG Y)) := ⟨_, rfl⟩
  have hK0 : 0 ≤ K := by rw [hK]; exact (Real.exp_pos _).le
  rw [← hK]
  have h1 := sum_map_le_sum_map
    (fun y => (K * (1 + β * gapG Y)) * Real.exp y + (-(K * β)) * (Real.exp y * (lmax Y - y)) + 0)
    (fun y => Real.exp (y - β * (lmax Y - y))) Y (by
      intro y hy
      show (K * (1 + β * gapG Y)) * Real.exp y + (-(K * β)) * (Real.exp y * (lmax Y - y)) + 0
        ≤ Real.exp (y - β * (lmax Y - y))
      have h := Real.add_one_le_exp (-(β * (lmax Y - y)) - -(β * gapG Y))
      have e1 : Real.exp (y - β * (lmax Y - y)) =
          Real.exp y * (K * Real.exp (-(β * (lmax Y - y)) - -(β * gapG Y))) := by
        rw [hK, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
      rw [e1]
      have := mul_le_mul_of_nonneg_left h (mul_nonneg (Real.exp_pos y).le hK0)
      linarith)
  have h2 := sum_map_lin Real.exp (fun y => Real.exp y * (lmax Y - y)) (K * (1 + β * gapG Y))
    (-(K * β)) 0 Y
  have h3 := (le_of_eq h2.symm).trans h1
  rw [← hG] at h3
  calc (Y.map Real.exp).sum * K
      = K * (1 + β * gapG Y) * (Y.map Real.exp).sum
        + -(K * β) * ((Y.map Real.exp).sum * gapG Y) + (Y.length : ℝ) * 0 := by ring
    _ ≤ _ := h3

set_option maxHeartbeats 2000000 in
theorem final_bound (c : ℝ) (X : List ℝ) (m l p α β ρ : ℝ) (hm : m ∈ X) (hβ0 : 0 ≤ β)
    (hβ : β ≤ 1 / 100)
    (hlo : Real.exp (-α) * (X.map fun S =>
      Real.exp ((1 + β) * (S * c * Real.log 2 - m * c * Real.log 2))).sum ≤ l)
    (hhi : l ≤ Real.exp α * (X.map fun S =>
      Real.exp ((1 - β) * (S * c * Real.log 2 - m * c * Real.log 2))).sum)
    (hp : |p * Real.log 2 - m * c * Real.log 2| ≤ ρ) :
    |p * Real.log 2 + Real.log l - Real.log (((nat c X).map Real.exp).sum)| ≤
      ρ + α + β * gapG (nat c X) + 3 / 5 * (X.length : ℝ) * β ^ 2 := by
  obtain ⟨Y, hY⟩ : ∃ Y, Y = nat c X := ⟨_, rfl⟩
  rw [← hY]
  have hYm : m * c * Real.log 2 ∈ Y := by
    rw [hY]; unfold nat; exact List.mem_map.mpr ⟨m, hm, rfl⟩
  have hYne : Y ≠ [] := List.ne_nil_of_mem hYm
  have hlen : (Y.length : ℝ) = (X.length : ℝ) := by
    rw [hY]; unfold nat; simp
  have s1 : (X.map fun S =>
      Real.exp ((1 + β) * (S * c * Real.log 2 - m * c * Real.log 2))).sum =
      (Y.map fun y => Real.exp ((1 + β) * (y - m * c * Real.log 2))).sum := by
    rw [hY]; simp only [nat, List.map_map, Function.comp_def]
  have s2 : (X.map fun S =>
      Real.exp ((1 - β) * (S * c * Real.log 2 - m * c * Real.log 2))).sum =
      (Y.map fun y => Real.exp ((1 - β) * (y - m * c * Real.log 2))).sum := by
    rw [hY]; simp only [nat, List.map_map, Function.comp_def]
  rw [s1] at hlo
  rw [s2] at hhi
  have hMmx : m * c * Real.log 2 ≤ lmax Y := le_lmax hYm
  obtain ⟨M, hM⟩ : ∃ M, M = m * c * Real.log 2 := ⟨_, rfl⟩
  rw [← hM] at hlo hhi hp hMmx
  have hupper : (Y.map fun y => Real.exp ((1 - β) * (y - M))).sum ≤
      Real.exp (-M) * (Y.map fun y => Real.exp (y + β * (lmax Y - y))).sum := by
    rw [← List.sum_map_mul_left]
    apply sum_map_le_sum_map
    intro y hy
    show Real.exp ((1 - β) * (y - M)) ≤ Real.exp (-M) * Real.exp (y + β * (lmax Y - y))
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have := mul_le_mul_of_nonneg_left hMmx hβ0
    linarith
  have hlower : Real.exp (-M) * (Y.map fun y => Real.exp (y - β * (lmax Y - y))).sum ≤
      (Y.map fun y => Real.exp ((1 + β) * (y - M))).sum := by
    rw [← List.sum_map_mul_left]
    apply sum_map_le_sum_map
    intro y hy
    show Real.exp (-M) * Real.exp (y - β * (lmax Y - y)) ≤ Real.exp ((1 + β) * (y - M))
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have := mul_le_mul_of_nonneg_left hMmx hβ0
    linarith
  have hc := conv_sum Y β hYne hβ0 hβ
  have hj := jensen_sum Y β hYne
  rw [hlen] at hc
  have hmx : Real.exp (lmax Y) ≤ (Y.map Real.exp).sum :=
    le_sum_map_of_mem Real.exp (fun x => (Real.exp_pos x).le) Y (lmax Y) (lmax_mem hYne)
  have hZ : 0 < (Y.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hmx
  obtain ⟨Z, hZd⟩ : ∃ Z, Z = (Y.map Real.exp).sum := ⟨_, rfl⟩
  rw [← hZd] at hc hj hZ ⊢
  obtain ⟨G, hGd⟩ : ∃ G, G = gapG Y := ⟨_, rfl⟩
  rw [← hGd] at hc hj ⊢
  obtain ⟨t, ht⟩ : ∃ t, t = β * G + 3 / 5 * (X.length : ℝ) * β ^ 2 := ⟨_, rfl⟩
  have hU : l ≤ Real.exp (α - M + t) * Z := by
    have h1 : 1 + β * G + 3 / 5 * (X.length : ℝ) * β ^ 2 ≤ Real.exp t := by
      have := Real.add_one_le_exp t; rw [ht] at this ⊢; linarith
    have h2 := mul_le_mul_of_nonneg_left h1 hZ.le
    have h3 := mul_le_mul_of_nonneg_left (hupper.trans
      (mul_le_mul_of_nonneg_left (hc.trans h2) (Real.exp_pos (-M)).le)) (Real.exp_pos α).le
    have e : Real.exp (α - M + t) * Z = Real.exp α * (Real.exp (-M) * (Z * Real.exp t)) := by
      rw [show α - M + t = α + -M + t by ring, Real.exp_add, Real.exp_add]; ring
    rw [e]
    exact hhi.trans h3
  have hLo : Real.exp (-α - M - β * G) * Z ≤ l := by
    have h3 := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left hj
      (Real.exp_pos (-M)).le).trans hlower) (Real.exp_pos (-α)).le
    have e : Real.exp (-α - M - β * G) * Z =
        Real.exp (-α) * (Real.exp (-M) * (Z * Real.exp (-(β * G)))) := by
      rw [show -α - M - β * G = -α + -M + -(β * G) by ring, Real.exp_add, Real.exp_add]; ring
    rw [e]
    exact h3.trans hlo
  have hl : 0 < l := lt_of_lt_of_le (mul_pos (Real.exp_pos _) hZ) hLo
  have hlogU : Real.log l ≤ (α - M + t) + Real.log Z := by
    have := Real.log_le_log hl hU
    rw [Real.log_mul (Real.exp_pos _).ne' hZ.ne', Real.log_exp] at this
    exact this
  have hlogL : (-α - M - β * G) + Real.log Z ≤ Real.log l := by
    have := Real.log_le_log (mul_pos (Real.exp_pos _) hZ) hLo
    rw [Real.log_mul (Real.exp_pos _).ne' hZ.ne', Real.log_exp] at this
    exact this
  obtain ⟨hp1, hp2⟩ := abs_le.mp hp
  have ht0 : 0 ≤ 3 / 5 * (X.length : ℝ) * β ^ 2 :=
    mul_nonneg (mul_nonneg (by norm_num) (Nat.cast_nonneg _)) (sq_nonneg β)
  rw [abs_le]
  constructor
  · linarith
  · linarith

set_option maxHeartbeats 12000000 in
theorem fp_bound_aux : ∀ (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) (Bs : List (List ℝ)) (X : List ℝ),
    0 < c → 0 ≤ tau2 → 0 ≤ ueE → ueE ≤ 1 / 128 → 0 ≤ ueR → ueR ≤ 1 / 64 →
    Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X → small F →
    F.u * (tau2 + lvl c X + 1) ≤ 1 / 16 →
    (X.length : ℝ) * Real.exp (2 * tau2 + 1) * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) * (D + 3) + 2) * (F.u + ueR) ≤ 1 / 16 →
    ∀ (st : KState), KFoldV F ueE ueR c tau2 D Bs st →
      |st.p * Real.log 2 + Real.log st.l - Real.log (((nat c X).map Real.exp).sum)| ≤
        (64 / 63) * (2 * F.u * gapG (nat c X) + 3 * F.u * (tau2 * Real.log 2) + 2 * F.u * lvlm c Bs X +
          ((D : ℝ) + (Bs.length : ℝ) + 3 * (st.k : ℝ) + 1) * F.u +
          (st.k : ℝ) * ueR + ueE) + 4 * (X.length : ℝ) * F.u ^ 2 := by
  intro F ueE ueR c tau2 D Bs X hc htau hueE0 hueE128 hueR0 hueR hBs hne hX hsmall h1 h2 h3 st hK
  have hueE : ueE ≤ 1 / 64 := by linarith
  subst hX
  obtain ⟨hu, -, -, hη, hηe⟩ := hsmall
  have hu0 := F.hu
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hL0 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hLlt : Real.log 2 ≤ 7 / 10 := log_two_le
  obtain ⟨b0, hb0⟩ := List.exists_mem_of_ne_nil Bs hBs
  obtain ⟨s0, hs0⟩ := List.exists_mem_of_ne_nil b0 (hne b0 hb0)
  have hs0X : s0 ∈ Bs.flatten := List.mem_flatten.mpr ⟨b0, hb0, hs0⟩
  have hLvmem : ∀ S ∈ Bs.flatten, |S * c * Real.log 2| ≤ lvl c Bs.flatten := by
    intro S hS
    unfold lvl nat
    apply le_lmax
    rw [List.map_map]
    exact List.mem_map.mpr ⟨S, hS, rfl⟩
  have hG0 := gapG_nonneg (nat c Bs.flatten)
  have hB1 : (1:ℝ) ≤ (Bs.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hBs
  have hN1 : (1:ℝ) ≤ (Bs.flatten.length : ℝ) := by
    exact_mod_cast List.length_pos_of_mem hs0X
  obtain ⟨Lv, hLvd⟩ : ∃ Lv, Lv = lvl c Bs.flatten := ⟨_, rfl⟩
  obtain ⟨G, hGd⟩ : ∃ G, G = gapG (nat c Bs.flatten) := ⟨_, rfl⟩
  obtain ⟨B, hBd⟩ : ∃ B : ℝ, B = (Bs.length : ℝ) := ⟨_, rfl⟩
  obtain ⟨N, hNd⟩ : ∃ N : ℝ, N = (Bs.flatten.length : ℝ) := ⟨_, rfl⟩
  rw [← hLvd] at h1 hLvmem
  rw [← hGd] at hG0
  rw [← hBd] at h3 hB1
  rw [← hNd] at h2 hN1
  rw [← hGd, ← hBd, ← hNd]
  have hLv0 : 0 ≤ Lv := le_trans (abs_nonneg _) (hLvmem s0 hs0X)
  obtain ⟨Lm, hLmd⟩ : ∃ Lm, Lm = lvlm c Bs Bs.flatten := ⟨_, rfl⟩
  rw [← hLmd]
  have hLmLv : Lm ≤ Lv := by
    obtain ⟨b, bs, hBeq⟩ := List.exists_cons_of_ne_nil hBs
    have hb : b ∈ Bs := by rw [hBeq]; exact List.mem_cons_self
    have hhead : Bs.headD [] = b := by rw [hBeq]; rfl
    rw [hLmd]
    unfold lvlm
    rw [hhead]
    apply max_le
    · exact hLvmem _ (List.mem_flatten.mpr ⟨b, hb, lmax_mem (hne b hb)⟩)
    · exact hLvmem _ (lmax_mem (List.ne_nil_of_mem hs0X))
  have hLm0 : 0 ≤ Lm := by
    rw [hLmd]
    unfold lvlm
    exact le_trans (abs_nonneg _) (le_max_left _ _)
  have hLvmx : ∀ x, lmax (Bs.headD []) ≤ x → x ≤ lmax Bs.flatten →
      |x * c * Real.log 2| ≤ Lm := by
    intro x h1x h2x
    have a1 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h1x hc.le) hL0.le
    have a2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h2x hc.le) hL0.le
    rw [hLmd]
    unfold lvlm
    rw [abs_le]
    constructor
    · have b1 := neg_abs_le (lmax (Bs.headD []) * c * Real.log 2)
      have b2 := le_max_left |lmax (Bs.headD []) * c * Real.log 2| |lmax Bs.flatten * c * Real.log 2|
      linarith
    · have b1 := le_abs_self (lmax Bs.flatten * c * Real.log 2)
      have b2 := le_max_right |lmax (Bs.headD []) * c * Real.log 2| |lmax Bs.flatten * c * Real.log 2|
      linarith
  have hB0 : 0 ≤ B := by linarith
  have hN0 : 0 ≤ N := by linarith
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
  obtain ⟨β, hβ⟩ : ∃ β, β = 2 * F.u + F.u ^ 2 := ⟨_, rfl⟩
  obtain ⟨T, hT⟩ : ∃ T, T = (tau2 + F.η) * Real.log 2 * (1 + 3 * F.u) := ⟨_, rfl⟩
  obtain ⟨ρ, hρ⟩ : ∃ ρ, ρ = F.u * Lm + F.η * Real.log 2 := ⟨_, rfl⟩
  obtain ⟨v, hv⟩ : ∃ v, v = 256 / 255 * F.u := ⟨_, rfl⟩
  obtain ⟨c1, hc1⟩ : ∃ c1, c1 = ρ * (1 + F.u) + (F.u + β) * T + 64 / 63 * ueE := ⟨_, rfl⟩
  obtain ⟨q, hq⟩ : ∃ q, q = F.η * Real.log 2 + 64 / 63 * ueR + v + 4 * (3 / 8 * F.u) :=
    ⟨_, rfl⟩
  obtain ⟨w, hw⟩ : ∃ w, w = 3 / 2 * F.ηe := ⟨_, rfl⟩
  have hη100 : F.η ≤ 1 / 100 := le_trans hη (by norm_num)
  have husq : F.u ^ 2 ≤ 1 / 256 * F.u := by
    have := mul_nonneg hu0 (by linarith : (0:ℝ) ≤ 1 / 256 - F.u)
    nlinarith
  have hK1 : Real.log 2 * (1 + 3 * F.u) ≤ 71 / 100 := by
    have := mul_le_mul hLlt (by linarith : 1 + 3 * F.u ≤ 259 / 256) (by linarith)
      (by norm_num : (0:ℝ) ≤ 7 / 10)
    linarith
  have hts : 0 ≤ tau2 + F.η := by linarith
  have hT0 : 0 ≤ T := by
    rw [hT]; exact mul_nonneg (mul_nonneg hts hL0.le) (by linarith)
  have hTle : T ≤ 71 / 100 * (tau2 + F.η) := by
    have := mul_le_mul_of_nonneg_left hK1 hts
    rw [hT]; linarith
  have hTT : (tau2 + F.η) * Real.log 2 ≤ T * (1 - F.u) ^ 2 := by
    have hk0 : (0:ℝ) ≤ 1 - 5 * F.u + 3 * F.u ^ 2 := by nlinarith [sq_nonneg F.u]
    have hk : 1 ≤ (1 + 3 * F.u) * (1 - F.u) ^ 2 := by
      have := mul_nonneg hu0 hk0
      nlinarith
    have := mul_le_mul_of_nonneg_left hk (mul_nonneg hts hL0.le)
    rw [hT]; linarith
  have hβu : F.u ≤ β := by rw [hβ]; nlinarith [sq_nonneg F.u]
  have hβ100 : β ≤ 1 / 100 := by rw [hβ]; linarith
  have hβ0 : 0 ≤ β := by linarith
  have hβa : (1 + F.u) ^ 2 ≤ 1 + β := by rw [hβ]; nlinarith
  have hβb : 1 - β ≤ (1 - F.u) ^ 2 := by rw [hβ]; nlinarith [sq_nonneg F.u]
  have hvexp : Real.exp (-v) ≤ 1 - F.u := by
    rw [hv]; exact exp_neg_le_one_sub (256 / 255) F.u hu0 (by linarith) (by linarith)
  have huv : F.u ≤ v := by rw [hv]; linarith
  have m1 : 0 ≤ B * D * F.u := mul_nonneg (mul_nonneg hB0 hD0) hu0
  have m2 : 0 ≤ B * D * ueE := mul_nonneg (mul_nonneg hB0 hD0) hueE0
  have m3 : 0 ≤ B * D * ueR := mul_nonneg (mul_nonneg hB0 hD0) hueR0
  have m4 : 0 ≤ B * F.u := mul_nonneg hB0 hu0
  have m5 : 0 ≤ B * ueE := mul_nonneg hB0 hueE0
  have m6 : 0 ≤ B * ueR := mul_nonneg hB0 hueR0
  have h3' : B * D * F.u + B * D * ueR + 3 * (B * F.u)
      + 3 * (B * ueR) + 2 * F.u + 2 * ueR ≤ 1 / 16 := by
    calc B * D * F.u + B * D * ueR + 3 * (B * F.u)
        + 3 * (B * ueR) + 2 * F.u + 2 * ueR
        = (B * (D + 3) + 2) * (F.u + ueR) := by ring
      _ ≤ 1 / 16 := h3
  have hDu : (D : ℝ) * F.u ≤ 1 / 16 := by
    have := mul_nonneg (mul_nonneg (by linarith : (0:ℝ) ≤ B - 1) hD0) hu0
    nlinarith
  have hDu0 : 0 ≤ (D : ℝ) * F.u := mul_nonneg hD0 hu0
  have hκ3 : (1 + F.u) ^ D ≤ 8 / 7 * (1 - F.u) ^ D := by
    have hx : (D : ℝ) * F.u + D * v ≤ 251 / 2000 := by
      have e : (D : ℝ) * v = 256 / 255 * (D * F.u) := by rw [hv]; ring
      rw [e]; linarith
    have hx0 : 0 ≤ (D : ℝ) * F.u + D * v := by
      have e : (D : ℝ) * v = 256 / 255 * (D * F.u) := by rw [hv]; ring
      rw [e]; linarith
    have hexp : Real.exp ((D : ℝ) * F.u + D * v) ≤ 8 / 7 := by
      have h := Real.abs_exp_sub_one_sub_id_le (x := (D : ℝ) * F.u + D * v)
        (by rw [abs_of_nonneg hx0]; linarith)
      have h' := (abs_le.mp h).2
      have hxx : ((D : ℝ) * F.u + D * v) ^ 2 ≤ (251 / 2000) ^ 2 := pow_le_pow_left₀ hx0 hx 2
      have : ((251 : ℝ) / 2000) ^ 2 ≤ 16 / 1000 := by norm_num
      linarith
    have a1 : (1 + F.u) ^ D ≤ Real.exp (D * F.u) := by
      have h1 : 1 + F.u ≤ Real.exp F.u := by
        have := Real.add_one_le_exp F.u; linarith
      have := pow_le_pow_left₀ (by linarith : (0:ℝ) ≤ 1 + F.u) h1 D
      rw [Real.exp_nat_mul]; exact this
    have a2 : Real.exp (-(D * v)) ≤ (1 - F.u) ^ D := by
      have := pow_le_pow_left₀ (Real.exp_pos (-v)).le hvexp D
      have e : Real.exp (-(D * v)) = Real.exp (-v) ^ D := by
        rw [← Real.exp_nat_mul]; congr 1; ring
      rw [e]; exact this
    have a3 : Real.exp (D * F.u) = Real.exp (D * F.u + D * v) * Real.exp (-(D * v)) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [a3] at a1
    have a4 := mul_le_mul hexp a2 (Real.exp_pos _).le (by norm_num : (0:ℝ) ≤ 8 / 7)
    linarith
  have he99 : Real.exp (-(99 / 100)) ≤ 3 / 8 := by
    have e1 := exp_one_ge
    have e2 := Real.add_one_le_exp (-(1 / 100 : ℝ))
    have e3 : Real.exp (99 / 100) = Real.exp 1 * Real.exp (-(1 / 100)) := by
      rw [← Real.exp_add]; congr 1; norm_num
    have e4 : (8:ℝ) / 3 ≤ Real.exp (99 / 100) := by
      rw [e3]
      have := mul_le_mul (by linarith : (2695 / 1000 : ℝ) ≤ Real.exp 1)
        (by linarith : (99 / 100 : ℝ) ≤ Real.exp (-(1 / 100))) (by norm_num)
        (Real.exp_pos 1).le
      linarith
    have e5 : Real.exp (-(99 / 100)) * Real.exp (99 / 100) = 1 := by
      rw [← Real.exp_add]; simp
    nlinarith [mul_nonneg (Real.exp_pos (-(99 / 100))).le
      (by linarith : (0:ℝ) ≤ Real.exp (99 / 100) - 8 / 3)]
  have hexpT : Real.exp T ≤ 3 / 8 * Real.exp (2 * tau2 + 1) := by
    have : T ≤ (2 * tau2 + 1) + -(99 / 100) := by linarith
    have h := Real.exp_le_exp.mpr this
    rw [Real.exp_add] at h
    have := mul_le_mul_of_nonneg_left he99 (Real.exp_pos (2 * tau2 + 1)).le
    linarith
  have hs : 0 ≤ F.η + F.ηe := by linarith
  have hE0 : N * Real.exp T * (F.η + F.ηe) ≤ 3 / 8 * F.u := by
    have a := mul_le_mul_of_nonneg_left hexpT hN0
    have b := mul_le_mul_of_nonneg_right a hs
    have e : N * (3 / 8 * Real.exp (2 * tau2 + 1)) * (F.η + F.ηe)
        = 3 / 8 * (N * Real.exp (2 * tau2 + 1) * (F.η + F.ηe)) := by ring
    rw [e] at b
    linarith
  have hET : 1 ≤ Real.exp T := by
    have := Real.add_one_le_exp T; linarith
  have hη38 : F.η + F.ηe ≤ 3 / 8 * F.u := by
    have h1' : 1 ≤ N * Real.exp T := one_le_mul_of_one_le_of_one_le hN1 hET
    have := mul_le_mul_of_nonneg_right h1' hs
    linarith
  have hNηe : N * F.ηe ≤ 3 / 8 * F.u := by
    have a : N * F.ηe * 1 ≤ N * F.ηe * Real.exp T :=
      mul_le_mul_of_nonneg_left hET (mul_nonneg hN0 hηe0)
    have b : 0 ≤ N * Real.exp T * F.η := mul_nonneg (mul_nonneg hN0 (by linarith)) hη0
    have e : N * Real.exp T * (F.η + F.ηe) = N * Real.exp T * F.η + N * F.ηe * Real.exp T := by
      ring
    linarith
  have hηL : F.η * Real.log 2 ≤ F.η := by
    have := mul_le_mul_of_nonneg_left (by linarith : Real.log 2 ≤ 1) hη0
    linarith
  have hηL0 : 0 ≤ F.η * Real.log 2 := mul_nonneg hη0 hL0.le
  have hLvu : 0 ≤ F.u * Lm := mul_nonneg hu0 hLm0
  have hLmu : F.u * Lm ≤ F.u * Lv := mul_le_mul_of_nonneg_left hLmLv hu0
  have hρ0 : 0 ≤ ρ := by rw [hρ]; linarith
  have hutau : 0 ≤ F.u * tau2 := mul_nonneg hu0 htau
  have P4 : ρ * (2 + F.u) ≤ 128 / 63 * (F.u * Lm) + 3 / 2 * F.η := by
    have a := mul_nonneg hLvu (by linarith : (0:ℝ) ≤ 2 / 63 - F.u)
    have b : Real.log 2 * (2 + F.u) ≤ 3 / 2 := by
      have := mul_le_mul hLlt (by linarith : 2 + F.u ≤ 513 / 256) (by linarith)
        (by norm_num : (0:ℝ) ≤ 7 / 10)
      linarith
    have c' := mul_le_mul_of_nonneg_left b hη0
    rw [hρ]
    nlinarith
  have hk : (3 + F.u) * (1 + 3 * F.u) ≤ 64 / 21 := by nlinarith
  have hutL : 0 ≤ F.u * (tau2 * Real.log 2) := mul_nonneg hu0 (mul_nonneg htau hL0.le)
  have P1 : (F.u + β) * T ≤ 64 / 21 * (F.u * (tau2 * Real.log 2)) + 1 / 50 * F.η := by
    have e : (F.u + β) * T = (F.u * (tau2 * Real.log 2)) * ((3 + F.u) * (1 + 3 * F.u))
        + F.η * (F.u * Real.log 2 * ((3 + F.u) * (1 + 3 * F.u))) := by
      rw [hβ, hT]; ring
    have a := mul_le_mul_of_nonneg_left hk hutL
    have b : F.u * Real.log 2 * ((3 + F.u) * (1 + 3 * F.u)) ≤ 1 / 50 := by
      have b1 : F.u * Real.log 2 ≤ 1 / 256 * (7 / 10) :=
        mul_le_mul hu hLlt hL0.le (by norm_num)
      have b2 := mul_le_mul b1 hk
        (mul_nonneg (by linarith) (by linarith)) (by norm_num)
      linarith
    have c' := mul_le_mul_of_nonneg_left b hη0
    rw [e]; linarith
  have a3 : F.u * (tau2 * Real.log 2) ≤ 7 / 10 * (F.u * tau2) := by
    have := mul_le_mul_of_nonneg_left hLlt hutau
    linarith
  have h1' : F.u * tau2 + F.u * Lv + F.u ≤ 1 / 16 := by linarith
  have hsmax : c1 + D * v + B * v + B * q + N * w ≤ 1 / 4 := by
    have e1 : D * v + B * v ≤ 256 / 255 * (B * D * F.u) + 256 / 255 * (B * F.u) := by
      have hDB : (D : ℝ) * F.u ≤ B * D * F.u := by
        have := mul_le_mul_of_nonneg_right (by linarith : (1:ℝ) ≤ B) hDu0
        linarith
      rw [hv]; nlinarith
    have e2 : B * q = B * (F.η * Real.log 2) + 64 / 63 * (B * ueR)
        + (256 / 255 + 3 / 2) * (B * F.u) := by rw [hq, hv]; ring
    have e3 : N * w = 3 / 2 * (N * F.ηe) := by rw [hw]; ring
    have a1 : B * (F.η * Real.log 2) ≤ B * (3 / 8 * F.u) :=
      mul_le_mul_of_nonneg_left (by linarith) hB0
    have a2 : ρ * (1 + F.u) ≤ ρ * (2 + F.u) := mul_le_mul_of_nonneg_left (by linarith) hρ0
    rw [hc1, e2, e3]
    linarith
  have hE0s : 3 / 8 * F.u ≤ 1 / 48 := by linarith
  have hLvmem' := hLvmem
  obtain ⟨im, -, iT, ik, iP, ilo, ihi⟩ := kfold_inv_v F ueE ueR c tau2 D Lm ρ T β v B N
    (3 / 8 * F.u) c1 q w (lmax (Bs.headD [])) (lmax Bs.flatten) hc hueE0 hueE hueR0 hueR
    (by linarith) hLm0 hρ hT0 hTT hβu
    (by linarith) hβa hβb hvexp huv hκ3 hN1 hE0 hE0s hc1 hq hw hsmax hLvmx Bs st hK hne
    (fun S hS => le_lmax hS) (le_refl _) (le_of_eq hBd.symm) (le_of_eq hNd.symm)
  rw [← hBd, ← hNd] at ilo ihi
  rw [← hBd] at ik
  have fb := final_bound c Bs.flatten st.m st.l st.p _ β ρ im hβ0 hβ100 ilo ihi iP
  rw [← hGd, ← hNd] at fb
  refine fb.trans ?_
  have hk0 : (0:ℝ) ≤ st.k := Nat.cast_nonneg _
  have e1 : D * v + (B - 1) * v = 256 / 255 * (D * F.u) + 256 / 255 * ((B - 1) * F.u) := by
    rw [hv]; ring
  have hB1u : 0 ≤ (B - 1) * F.u := mul_nonneg (by linarith) hu0
  have e2 : (st.k : ℝ) * q = (st.k : ℝ) * (F.η * Real.log 2) + 64 / 63 * ((st.k : ℝ) * ueR)
      + (256 / 255 + 3 / 2) * ((st.k : ℝ) * F.u) := by rw [hq, hv]; ring
  have e3 : N * w = 3 / 2 * (N * F.ηe) := by rw [hw]; ring
  have a1 : (st.k : ℝ) * (F.η * Real.log 2) ≤ (st.k : ℝ) * (3 / 8 * F.u) :=
    mul_le_mul_of_nonneg_left (by linarith) hk0
  have a2 : (st.k : ℝ) * F.u ≤ (B - 1) * F.u := mul_le_mul_of_nonneg_right (by linarith) hu0
  have a4 : 0 ≤ (st.k : ℝ) * ueR := mul_nonneg hk0 hueR0
  have a5 : 0 ≤ (st.k : ℝ) * F.u := mul_nonneg hk0 hu0
  have P2 : β * G ≤ 128 / 63 * (F.u * G) := by
    have := mul_nonneg (mul_nonneg hu0 hG0) (by linarith : (0:ℝ) ≤ 2 / 63 - F.u)
    rw [hβ]; nlinarith
  have P3 : 3 / 5 * N * β ^ 2 ≤ 4 * N * F.u ^ 2 := by
    have hb0 : (0:ℝ) ≤ 20 / 3 - (2 + F.u) ^ 2 := by nlinarith
    have hb2 : β ^ 2 ≤ 20 / 3 * F.u ^ 2 := by
      have := mul_nonneg (sq_nonneg F.u) hb0
      rw [hβ]; nlinarith
    have := mul_le_mul_of_nonneg_left hb2 (mul_nonneg (by norm_num : (0:ℝ) ≤ 3 / 5) hN0)
    linarith
  rw [hc1, e2, e3]
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) (Bs : List (List ℝ)) (X : List ℝ),
    0 < c → 0 ≤ tau2 → 0 ≤ ueE → ueE ≤ 1 / 128 → 0 ≤ ueR → ueR ≤ 1 / 64 →
    Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X → small F →
    F.u * (tau2 + lvl c X + 1) ≤ 1 / 16 →
    (X.length : ℝ) * Real.exp (2 * tau2 + 1) * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) * (D + 3) + 2) * (F.u + ueR) ≤ 1 / 16 →
    ∀ (st : KState), KFoldV F ueE ueR c tau2 D Bs st →
      |st.p * Real.log 2 + Real.log st.l - Real.log (((nat c X).map Real.exp).sum)| ≤
        (64 / 63) * (2 * F.u * gapG (nat c X) + 3 * F.u * (tau2 * Real.log 2) + 2 * F.u * lvlm c Bs X +
          ((D : ℝ) + (Bs.length : ℝ) + 3 * (st.k : ℝ) + 1) * F.u +
          (st.k : ℝ) * ueR + ueE) + 4 * (X.length : ℝ) * F.u ^ 2 := by
  exact fp_bound_aux

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FA4KernelV
