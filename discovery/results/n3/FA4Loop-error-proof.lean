import FPStatements

namespace Discovery.FP.FA4Loop

open Discovery

lemma sc_up (g u : ℝ) (hg : 0 ≤ g) (hu : 0 ≤ u) (hu4 : u ≤ 1 / 256) :
    Real.exp (-g + u * g) ≤ Real.exp (-g) * (1 + u * g) + u ^ 2 := by
  have ht : 0 ≤ u * g := mul_nonneg hu hg
  have e1 : Real.exp (u * g) * Real.exp (-(u * g)) = 1 := by
    rw [← Real.exp_add]; simp
  have e2 : 1 - u * g ≤ Real.exp (-(u * g)) := by
    have := Real.add_one_le_exp (-(u * g)); linarith
  have ep : 0 < Real.exp (u * g) := Real.exp_pos _
  have h0 : Real.exp (u * g) - 1 ≤ u * g * Real.exp (u * g) := by
    nlinarith [mul_le_mul_of_nonneg_left e2 ep.le]
  have h1 : Real.exp (u * g) ≤ 1 + u * g + (u * g) ^ 2 * Real.exp (u * g) := by
    nlinarith [mul_le_mul_of_nonneg_left h0 ht]
  have hz : Real.exp 1 * ((1 - u) * g / 2) ≤ Real.exp ((1 - u) * g / 2) := by
    have := Real.add_one_le_exp ((1 - u) * g / 2 - 1)
    have e3 : Real.exp ((1 - u) * g / 2) = Real.exp ((1 - u) * g / 2 - 1) * Real.exp 1 := by
      rw [← Real.exp_add]; ring_nf
    rw [e3]; nlinarith [Real.exp_pos (1 : ℝ)]
  have he : (2.25 : ℝ) ≤ Real.exp 1 := by
    have h := Real.add_one_le_exp (1 / 2 : ℝ)
    have e : Real.exp 1 = Real.exp (1 / 2) * Real.exp (1 / 2) := by
      rw [← Real.exp_add]; norm_num
    rw [e]; nlinarith
  have hgz : g ≤ Real.exp ((1 - u) * g / 2) := by
    have h34 : 0 ≤ (1 - u) * g / 2 := by
      have : 0 ≤ (1 - u) * g := mul_nonneg (by linarith) hg
      linarith
    have : 2.25 * ((1 - u) * g / 2) ≤ Real.exp 1 * ((1 - u) * g / 2) :=
      mul_le_mul_of_nonneg_right he h34
    have h5 : g ≤ 2.25 * ((1 - u) * g / 2) := by nlinarith
    linarith
  have e4 : Real.exp (-g + u * g) * (Real.exp ((1 - u) * g / 2) * Real.exp ((1 - u) * g / 2)) = 1 := by
    rw [← Real.exp_add, ← Real.exp_add]; ring_nf; simp
  have hp : 0 < Real.exp (-g + u * g) := Real.exp_pos _
  have h2 : g ^ 2 * Real.exp (-g + u * g) ≤ 1 := by
    have : g * g ≤ Real.exp ((1 - u) * g / 2) * Real.exp ((1 - u) * g / 2) :=
      mul_le_mul hgz hgz hg (Real.exp_pos _).le
    nlinarith [mul_le_mul_of_nonneg_left this hp.le]
  have e5 : Real.exp (-g + u * g) = Real.exp (-g) * Real.exp (u * g) := Real.exp_add _ _
  have hn : 0 < Real.exp (-g) := Real.exp_pos _
  have h6 := mul_le_mul_of_nonneg_left h1 hn.le
  have h7 : Real.exp (-g) * ((u * g) ^ 2 * Real.exp (u * g)) = u ^ 2 * (g ^ 2 * Real.exp (-g + u * g)) := by
    rw [e5]; ring
  have h8 : u ^ 2 * (g ^ 2 * Real.exp (-g + u * g)) ≤ u ^ 2 * 1 :=
    mul_le_mul_of_nonneg_left h2 (sq_nonneg u)
  rw [e5]; nlinarith

lemma mem_le_sum (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) (X : List ℝ) (x : ℝ) (hx : x ∈ X) :
    f x ≤ (X.map f).sum := by
  induction X with
  | nil => simp at hx
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have hl : 0 ≤ (l.map f).sum := List.sum_nonneg (by
      intro y hy; obtain ⟨z, _, rfl⟩ := List.mem_map.1 hy; exact hf z)
    rcases List.mem_cons.1 hx with h | h
    · subst h; linarith
    · have := ih h; linarith [hf a]

lemma sum_le_len (f : ℝ → ℝ) (c : ℝ) (X : List ℝ) (h : ∀ x ∈ X, f x ≤ c) :
    (X.map f).sum ≤ (X.length : ℝ) * c := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have := h a (List.mem_cons_self ..)
    linarith

lemma J_up (u M : ℝ) (hu : 0 ≤ u) (hu4 : u ≤ 1 / 256) (X : List ℝ) (h : ∀ x ∈ X, x ≤ M) :
    (X.map fun x => Real.exp (x + u * (M - x))).sum ≤
      (X.map Real.exp).sum + u * (X.map fun x => Real.exp x * (M - x)).sum
        + (X.length : ℝ) * u ^ 2 * Real.exp M := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha := h a (List.mem_cons_self ..)
    have hs := sc_up (M - a) u (by linarith) hu hu4
    have e1 : Real.exp (a + u * (M - a)) = Real.exp M * Real.exp (-(M - a) + u * (M - a)) := by
      rw [← Real.exp_add]; ring_nf
    have e2 : Real.exp a = Real.exp M * Real.exp (-(M - a)) := by
      rw [← Real.exp_add]; ring_nf
    have := mul_le_mul_of_nonneg_left hs (Real.exp_pos M).le
    rw [e1]
    have e3 : Real.exp a + u * (Real.exp a * (M - a)) =
        Real.exp M * (Real.exp (-(M - a)) * (1 + u * (M - a))) := by rw [e2]; ring
    nlinarith

lemma J_low (u M c : ℝ) (X : List ℝ) :
    Real.exp (-c) * ((1 + c) * (X.map Real.exp).sum - u * (X.map fun x => Real.exp x * (M - x)).sum)
      ≤ (X.map fun x => Real.exp (x - u * (M - x))).sum := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := Real.add_one_le_exp (c - u * (M - a))
    have e1 : Real.exp (a - u * (M - a)) = Real.exp (-c) * (Real.exp a * Real.exp (c - u * (M - a))) := by
      rw [← Real.exp_add, ← Real.exp_add]; ring_nf
    have h2 : Real.exp (-c) * (Real.exp a * (c - u * (M - a) + 1)) ≤ Real.exp (a - u * (M - a)) := by
      rw [e1]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 (Real.exp_pos _).le)
        (Real.exp_pos _).le
    nlinarith

lemma expo_lo (u r c x : ℝ) (hu : 0 ≤ u) (hx : x ≤ r + c) (hc : 0 ≤ c) :
    -(2 * u * c) + (1 + u) * x ≤ (x - r) - u * |x - r| + (1 + u) * r := by
  rcases abs_cases (x - r) with ⟨h, _⟩ | ⟨h, _⟩
  · rw [h]; nlinarith [mul_nonneg hu (by linarith : (0 : ℝ) ≤ r + c - x)]
  · rw [h]; nlinarith [mul_nonneg hu hc]

lemma expo_hi (u r c x : ℝ) (hu : 0 ≤ u) (hx : x ≤ r + c) (hc : 0 ≤ c) :
    (x - r) + u * |x - r| + (1 - u) * r ≤ 2 * u * c + (1 - u) * x := by
  rcases abs_cases (x - r) with ⟨h, _⟩ | ⟨h, _⟩
  · rw [h]; nlinarith [mul_nonneg hu (by linarith : (0 : ℝ) ≤ r + c - x)]
  · rw [h]; nlinarith [mul_nonneg hu hc]

lemma blk_lo (u ue ηe r c : ℝ) (hu : 0 ≤ u) (hue : ue ≤ 1) (hc : 0 ≤ c) (A : List ℝ)
    (hA : ∀ x ∈ A, x ≤ r + c) :
    (1 - ue) * Real.exp (-(2 * u * c)) * (A.map fun x => Real.exp ((1 + u) * x)).sum
        - (A.length : ℝ) * ηe * Real.exp ((1 + u) * r) ≤
      (A.map fun x => max 0 (Real.exp ((x - r) - u * |x - r|) * (1 - ue) - ηe)).sum
        * Real.exp ((1 + u) * r) := by
  induction A with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have := ih (fun x hx => hA x (List.mem_cons_of_mem _ hx))
    have ha := hA a (List.mem_cons_self ..)
    have h1 : Real.exp (-(2 * u * c)) * Real.exp ((1 + u) * a) ≤
        Real.exp ((a - r) - u * |a - r|) * Real.exp ((1 + u) * r) := by
      rw [← Real.exp_add, ← Real.exp_add]
      exact Real.exp_le_exp.2 (expo_lo u r c a hu ha hc)
    have h2 : Real.exp ((a - r) - u * |a - r|) * (1 - ue) - ηe ≤
        max 0 (Real.exp ((a - r) - u * |a - r|) * (1 - ue) - ηe) := le_max_right _ _
    have h3 := mul_le_mul_of_nonneg_right h2 (Real.exp_pos ((1 + u) * r)).le
    have h4 := mul_le_mul_of_nonneg_left h1 (by linarith : (0 : ℝ) ≤ 1 - ue)
    nlinarith

lemma blk_hi (u ue ηe r c : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hc : 0 ≤ c) (A : List ℝ)
    (hA : ∀ x ∈ A, x ≤ r + c) :
    (A.map fun x => Real.exp ((x - r) + u * |x - r|) * (1 + ue) + ηe).sum
        * Real.exp ((1 - u) * r) ≤
      (1 + ue) * Real.exp (2 * u * c) * (A.map fun x => Real.exp ((1 - u) * x)).sum
        + (A.length : ℝ) * ηe * Real.exp ((1 - u) * r) := by
  induction A with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have := ih (fun x hx => hA x (List.mem_cons_of_mem _ hx))
    have ha := hA a (List.mem_cons_self ..)
    have h1 : Real.exp ((a - r) + u * |a - r|) * Real.exp ((1 - u) * r) ≤
        Real.exp (2 * u * c) * Real.exp ((1 - u) * a) := by
      rw [← Real.exp_add, ← Real.exp_add]
      exact Real.exp_le_exp.2 (expo_hi u r c a hu ha hc)
    have h4 := mul_le_mul_of_nonneg_left h1 (by linarith : (0 : ℝ) ≤ 1 + ue)
    nlinarith

lemma blk (F : Discovery.Rounding) (D : ℕ) (r c : ℝ) (hc : 0 ≤ c) (A : List ℝ) (w : ℝ)
    (hA : ∀ x ∈ A, x ≤ r + c)
    (h : Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w) :
    0 ≤ w ∧
    (1 - F.u) ^ D * ((1 - F.ue) * Real.exp (-(2 * F.u * c)) *
        (A.map fun x => Real.exp ((1 + F.u) * x)).sum
        - (A.length : ℝ) * F.ηe * Real.exp ((1 + F.u) * r)) ≤ w * Real.exp ((1 + F.u) * r) ∧
    w * Real.exp ((1 - F.u) * r) ≤ (1 + F.u) ^ D * ((1 + F.ue) * Real.exp (2 * F.u * c) *
        (A.map fun x => Real.exp ((1 - F.u) * x)).sum
        + (A.length : ℝ) * F.ηe * Real.exp ((1 - F.u) * r)) := by
  have hb := Discovery.fsum_bounds F D _
    (fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe))
    (fun x => Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe)
    (fun x => le_max_left _ _)
    (by
      rintro x y ⟨q1, q2, h1, h2, rfl⟩
      have he := F.add_err h1
      have hb := F.exp_bounds h2
      have ha := abs_le.1 he
      have l1 : Real.exp ((x - r) - F.u * |x - r|) ≤ Real.exp q1 :=
        Real.exp_le_exp.2 (by linarith [ha.1])
      have l2 : Real.exp q1 ≤ Real.exp ((x - r) + F.u * |x - r|) :=
        Real.exp_le_exp.2 (by linarith [ha.2])
      have p1 : (0 : ℝ) ≤ 1 - F.ue := by linarith [F.hue1]
      have p2 : (0 : ℝ) ≤ 1 + F.ue := by linarith [F.hue]
      constructor
      · apply max_le hb.2.2
        nlinarith [mul_le_mul_of_nonneg_right l1 p1]
      · nlinarith [mul_le_mul_of_nonneg_right l2 p2]) A w h
  have hlo := blk_lo F.u F.ue F.ηe r c F.hu F.hue1.le hc A hA
  have hhi := blk_hi F.u F.ue F.ηe r c F.hu F.hue hc A hA
  have p1 : (0 : ℝ) ≤ (1 - F.u) ^ D := pow_nonneg (by linarith [F.hu1]) _
  have p2 : (0 : ℝ) ≤ (1 + F.u) ^ D := pow_nonneg (by linarith [F.hu]) _
  have hs0 : 0 ≤ (A.map fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe)).sum :=
    List.sum_nonneg (by
      intro y hy; obtain ⟨z, _, rfl⟩ := List.mem_map.1 hy; exact le_max_left _ _)
  refine ⟨le_trans (mul_nonneg p1 hs0) hb.1, ?_, ?_⟩
  · calc _ ≤ (1 - F.u) ^ D * ((A.map fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe)).sum * Real.exp ((1 + F.u) * r)) :=
          mul_le_mul_of_nonneg_left hlo p1
      _ = ((1 - F.u) ^ D * (A.map fun x => max 0 (Real.exp ((x - r) - F.u * |x - r|) * (1 - F.ue) - F.ηe)).sum) * Real.exp ((1 + F.u) * r) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hb.1 (Real.exp_pos _).le
  · calc w * Real.exp ((1 - F.u) * r) ≤ ((1 + F.u) ^ D * (A.map fun x => Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe).sum) * Real.exp ((1 - F.u) * r) :=
          mul_le_mul_of_nonneg_right hb.2 (Real.exp_pos _).le
      _ = (1 + F.u) ^ D * ((A.map fun x => Real.exp ((x - r) + F.u * |x - r|) * (1 + F.ue) + F.ηe).sum * Real.exp ((1 - F.u) * r)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hhi p2

lemma FLow (u ue ηe pd d E SA nA : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1 / 256) (hue : 0 ≤ ue)
    (hue1 : ue ≤ 1 / 64) (hpd : 0 ≤ pd) (hE : 0 ≤ E) (hES : E ≤ SA)
    (hn : nA * ηe ≤ u) (hn0 : 0 ≤ nA * ηe)
    (hw : pd * ((1 - ue) * SA - nA * ηe * E) ≤ d * E) :
    pd * (1 - u) ^ 2 * (1 - ue) * SA ≤ d * E := by
  have h1 : nA * ηe * E ≤ u * SA := by
    calc nA * ηe * E ≤ nA * ηe * SA := mul_le_mul_of_nonneg_left hES hn0
      _ ≤ u * SA := mul_le_mul_of_nonneg_right hn (le_trans hE hES)
  have h2 : (1 - u) ^ 2 * (1 - ue) * SA ≤ (1 - ue) * SA - nA * ηe * E := by
    have hS : 0 ≤ SA := le_trans hE hES
    have : (1 - u) ^ 2 * (1 - ue) ≤ 1 - ue - u := by nlinarith [mul_nonneg hu hue, mul_nonneg hu hu]
    nlinarith [mul_le_mul_of_nonneg_right this hS]
  calc pd * (1 - u) ^ 2 * (1 - ue) * SA = pd * ((1 - u) ^ 2 * (1 - ue) * SA) := by ring
    _ ≤ pd * ((1 - ue) * SA - nA * ηe * E) := mul_le_mul_of_nonneg_left h2 hpd
    _ ≤ _ := hw

lemma FUp (u ue ηe qd d E SA nA : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue)
    (hqd : 0 ≤ qd) (hE : 0 ≤ E) (hES : E ≤ SA)
    (hn : nA * ηe ≤ u) (hn0 : 0 ≤ nA * ηe)
    (hw : d * E ≤ qd * ((1 + ue) * SA + nA * ηe * E)) :
    d * E ≤ qd * (1 + u) * (1 + ue) * SA := by
  have hS : 0 ≤ SA := le_trans hE hES
  have h1 : nA * ηe * E ≤ u * SA := by
    calc nA * ηe * E ≤ nA * ηe * SA := mul_le_mul_of_nonneg_left hES hn0
      _ ≤ u * SA := mul_le_mul_of_nonneg_right hn hS
  have h2 : (1 + ue) * SA + nA * ηe * E ≤ (1 + u) * (1 + ue) * SA := by
    nlinarith [mul_nonneg (mul_nonneg hu hue) hS]
  calc d * E ≤ qd * ((1 + ue) * SA + nA * ηe * E) := hw
    _ ≤ qd * ((1 + u) * (1 + ue) * SA) := mul_le_mul_of_nonneg_left h2 hqd
    _ = _ := by ring

lemma RLow1 (u ue ηe η d q2 d1 ρ E' N kS : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1)
    (hue1 : ue ≤ 1) (hηe : 0 ≤ ηe) (hρ : 0 < ρ) (hE' : 0 < E')
    (hkS : 0 ≤ kS) (hinv : kS ≤ d * (ρ * E')) (hSo : kS ≤ N * (ρ * E'))
    (hq2 : 0 ≤ q2) (hq2l : ρ * (1 - ue) - ηe ≤ q2) (hd1 : d * q2 * (1 - u) - η ≤ d1) :
    (1 - u) * (1 - ue) * kS - (N * ηe + η) * E' ≤ d1 * E' := by
  have hE : 0 < ρ * E' := mul_pos hρ hE'
  have hd0 : 0 ≤ d := nonneg_of_mul_nonneg_left (le_trans hkS hinv) hE
  have ha0 : 0 ≤ kS / (ρ * E') := div_nonneg hkS hE.le
  have had : kS / (ρ * E') ≤ d := (div_le_iff₀ hE).2 hinv
  have haN : kS / (ρ * E') ≤ N := (div_le_iff₀ hE).2 hSo
  have haE : kS / (ρ * E') * (ρ * E') = kS := div_mul_cancel₀ _ hE.ne'
  generalize kS / (ρ * E') = a at ha0 had haN haE
  have hX1 : a * ηe * E' ≤ N * ηe * E' :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right haN hηe) hE'.le
  have hX0 : 0 ≤ a * ηe * E' := mul_nonneg (mul_nonneg ha0 hηe) hE'.le
  have hX2 : (1 - u) * (a * ηe * E') ≤ a * ηe * E' := by nlinarith
  by_cases hp : 0 ≤ ρ * (1 - ue) - ηe
  · have h1 : a * (ρ * (1 - ue) - ηe) ≤ d * q2 :=
      le_trans (mul_le_mul_of_nonneg_right had hp) (mul_le_mul_of_nonneg_left hq2l hd0)
    have h2 : a * (ρ * (1 - ue) - ηe) * (1 - u) - η ≤ d1 := by
      have := mul_le_mul_of_nonneg_right h1 (by linarith : (0 : ℝ) ≤ 1 - u)
      linarith
    have h3 := mul_le_mul_of_nonneg_right h2 hE'.le
    have e : (a * (ρ * (1 - ue) - ηe) * (1 - u) - η) * E' =
        (1 - u) * (1 - ue) * (a * (ρ * E')) - (1 - u) * (a * ηe * E') - η * E' := by ring
    rw [e, haE] at h3
    linarith
  · have hp' : ρ * (1 - ue) ≤ ηe := by linarith
    have h1 : -η ≤ d1 := by
      have : 0 ≤ d * q2 * (1 - u) := mul_nonneg (mul_nonneg hd0 hq2) (by linarith)
      linarith
    have h3 := mul_le_mul_of_nonneg_right h1 hE'.le
    have h4 : a * (ρ * (1 - ue)) * E' ≤ a * ηe * E' :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hp' ha0) hE'.le
    have e : a * (ρ * (1 - ue)) * E' = (1 - ue) * (a * (ρ * E')) := by ring
    rw [e, haE] at h4
    have h5 : 0 ≤ (1 - ue) * kS := mul_nonneg (by linarith) hkS
    have h6 : (1 - u) * ((1 - ue) * kS) ≤ (1 - ue) * kS := by nlinarith
    nlinarith

lemma RUp1 (u ue ηe η d q2 d1 ρ E' N' : ℝ) (hu : 0 ≤ u)
    (hηe : 0 ≤ ηe) (hE' : 0 < E') (hd0 : 0 ≤ d) (hdN : d ≤ N')
    (hq2u : q2 ≤ ρ * (1 + ue) + ηe) (hd1 : d1 ≤ d * q2 * (1 + u) + η) :
    d1 * E' ≤ (1 + u) * (1 + ue) * (d * (ρ * E')) + ((1 + u) * N' * ηe + η) * E' := by
  have h1 : d * q2 ≤ d * (ρ * (1 + ue) + ηe) := mul_le_mul_of_nonneg_left hq2u hd0
  have h2 : d1 ≤ d * (ρ * (1 + ue) + ηe) * (1 + u) + η := by
    have := mul_le_mul_of_nonneg_right h1 (by linarith : (0 : ℝ) ≤ 1 + u)
    linarith
  have h3 := mul_le_mul_of_nonneg_right h2 hE'.le
  have h4 : d * ηe * E' ≤ N' * ηe * E' :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hdN hηe) hE'.le
  have h5 := mul_le_mul_of_nonneg_left h4 (by linarith : (0 : ℝ) ≤ 1 + u)
  have e : (d * (ρ * (1 + ue) + ηe) * (1 + u) + η) * E' =
      (1 + u) * (1 + ue) * (d * (ρ * E')) + (1 + u) * (d * ηe * E') + η * E' := by ring
  rw [e] at h3
  linarith

lemma RLow (u ue ηe η d1 w d' E' N nA kS k'S SA pd kap' : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1 / 256)
    (hue1 : ue ≤ 1) (hE' : 0 < E') (hkS : 0 ≤ kS)
    (h1 : (1 - u) * (1 - ue) * kS - (N * ηe + η) * E' ≤ d1 * E')
    (hw : pd * ((1 - ue) * SA - nA * ηe * E') ≤ w * E')
    (hES : E' ≤ SA) (hj : N * ηe + η + nA * ηe ≤ u) (hn0 : 0 ≤ nA * ηe)
    (hpd1 : pd ≤ 1) (hP : 3 / 4 ≤ pd * (1 - ue))
    (hd' : 0 ≤ d1 + w → (1 - u) * (d1 + w) ≤ d')
    (hk1 : k'S ≤ (1 - u) ^ 2 * (1 - ue) * kS)
    (hk2 : kap' ≤ pd * (1 - ue) * (1 - u) ^ 3) :
    k'S + kap' * SA ≤ d' * E' ∧ 0 ≤ d1 + w := by
  have hS : 0 < SA := lt_of_lt_of_le hE' hES
  have j1 : pd * (nA * ηe) * E' ≤ nA * ηe * E' :=
    mul_le_mul_of_nonneg_right (by nlinarith) hE'.le
  have j2 : (N * ηe + η + nA * ηe) * E' ≤ u * SA := by
    calc _ ≤ u * E' := mul_le_mul_of_nonneg_right hj hE'.le
      _ ≤ u * SA := mul_le_mul_of_nonneg_left hES hu
  have hLB : (1 - u) * (1 - ue) * kS + (pd * (1 - ue) - u) * SA ≤ (d1 + w) * E' := by
    nlinarith
  have hLB0 : 0 ≤ (1 - u) * (1 - ue) * kS + (pd * (1 - ue) - u) * SA := by
    have a1 : 0 ≤ (1 - u) * (1 - ue) * kS :=
      mul_nonneg (mul_nonneg (by linarith) (by linarith)) hkS
    have a2 : 0 ≤ (pd * (1 - ue) - u) * SA := mul_nonneg (by linarith) hS.le
    linarith
  have hpos : 0 ≤ d1 + w := nonneg_of_mul_nonneg_left (le_trans hLB0 hLB) hE'
  refine ⟨?_, hpos⟩
  have h2 := mul_le_mul_of_nonneg_right (hd' hpos) hE'.le
  have h3 := mul_le_mul_of_nonneg_left hLB (by linarith : (0 : ℝ) ≤ 1 - u)
  have h4 : pd * (1 - ue) * (1 - u) ^ 3 ≤ (1 - u) * (pd * (1 - ue) - u) := by
    have : pd * (1 - ue) * (1 - u) ^ 2 ≤ pd * (1 - ue) - u := by
      nlinarith [mul_nonneg hu hu, mul_nonneg (by linarith : (0:ℝ) ≤ pd * (1 - ue) - 3 / 4)
        (by nlinarith : (0:ℝ) ≤ 2 * u - u ^ 2)]
    nlinarith [mul_le_mul_of_nonneg_left this (by linarith : (0 : ℝ) ≤ 1 - u)]
  have h5 : kap' * SA ≤ (1 - u) * (pd * (1 - ue) - u) * SA :=
    mul_le_mul_of_nonneg_right (le_trans hk2 h4) hS.le
  nlinarith

lemma NLow (u ue ηe d w d' E nA So SA pd kl kl' t2 : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1 / 256)
    (hE : 0 < E) (hinv : kl * t2 * So ≤ d * E)
    (hw : pd * ((1 - ue) * t2 * SA - nA * ηe * E) ≤ w * E) (hw0 : 0 ≤ w) (hd0 : 0 ≤ d)
    (hES : E ≤ So) (hn : nA * ηe ≤ u * t2) (hn0 : 0 ≤ nA * ηe)
    (hkl : 3 / 4 ≤ kl) (hpd1 : pd ≤ 1) (ht2 : 0 < t2) (hSA : 0 ≤ SA)
    (hd' : 0 ≤ d + w → (1 - u) * (d + w) ≤ d')
    (hk1 : kl' ≤ (1 - u) ^ 3 * kl) (hk2 : kl' ≤ pd * (1 - ue) * (1 - u)) :
    kl' * t2 * (So + SA) ≤ d' * E := by
  have hSo : 0 < So := lt_of_lt_of_le hE hES
  have j1 : pd * (nA * ηe) * E ≤ nA * ηe * E :=
    mul_le_mul_of_nonneg_right (by nlinarith) hE.le
  have j2 : nA * ηe * E ≤ u * t2 * So := by
    calc _ ≤ u * t2 * E := mul_le_mul_of_nonneg_right hn hE.le
      _ ≤ u * t2 * So := mul_le_mul_of_nonneg_left hES (mul_nonneg hu ht2.le)
  have hLB : (kl - u) * t2 * So + pd * (1 - ue) * t2 * SA ≤ (d + w) * E := by
    nlinarith
  have h2 := mul_le_mul_of_nonneg_right (hd' (by linarith)) hE.le
  have h3 := mul_le_mul_of_nonneg_left hLB (by linarith : (0 : ℝ) ≤ 1 - u)
  have h4 : (1 - u) ^ 3 * kl ≤ (1 - u) * (kl - u) := by
    have : (1 - u) ^ 2 * kl ≤ kl - u := by
      nlinarith [mul_nonneg hu hu, mul_nonneg (by linarith : (0:ℝ) ≤ kl - 3 / 4)
        (by nlinarith : (0:ℝ) ≤ 2 * u - u ^ 2)]
    nlinarith [mul_le_mul_of_nonneg_left this (by linarith : (0 : ℝ) ≤ 1 - u)]
  have h5 : kl' * (t2 * So) ≤ (1 - u) * (kl - u) * (t2 * So) :=
    mul_le_mul_of_nonneg_right (le_trans hk1 h4) (mul_nonneg ht2.le hSo.le)
  have h6 : kl' * (t2 * SA) ≤ pd * (1 - ue) * (1 - u) * (t2 * SA) :=
    mul_le_mul_of_nonneg_right hk2 (mul_nonneg ht2.le hSA)
  nlinarith

lemma RUp (u ue ηe η d1 w d' E' N nA dE So SA qd ku ku' T2 : ℝ) (hu : 0 ≤ u)
    (hue : 0 ≤ ue) (hE' : 0 < E')
    (hdE : dE ≤ ku * T2 * So)
    (h1 : d1 * E' ≤ (1 + u) * (1 + ue) * dE + ((1 + u) * (ku * T2 * N) * ηe + η) * E')
    (hw : w * E' ≤ qd * ((1 + ue) * SA + nA * ηe * E'))
    (hES : E' ≤ SA) (hj : N * ηe + η + nA * ηe ≤ u) (hη : 0 ≤ η)
    (hn0 : 0 ≤ nA * ηe) (hq : qd * (1 + ue) ≤ ku) (hqd : 1 ≤ qd) (hT2 : 1 ≤ T2)
    (hd' : d' ≤ (1 + u) * (d1 + w))
    (hk1 : ku * (1 + u) ^ 3 ≤ ku') (hk2 : ku * (1 + u) ^ 2 * (1 + ue) ≤ ku')
    (hSo : 0 ≤ So) :
    d' * E' ≤ ku' * T2 * (So + SA) := by
  have hS : 0 < SA := lt_of_lt_of_le hE' hES
  have hku : 1 ≤ ku := by nlinarith
  have hqku : qd ≤ ku := by nlinarith
  have hc1 : 1 ≤ (1 + u) * ku * T2 := by
    have : 1 ≤ ku * T2 := by nlinarith
    nlinarith
  have hcq : qd ≤ (1 + u) * ku * T2 := by
    have : ku ≤ ku * T2 := by nlinarith
    nlinarith
  have j0 : (1 + u) * (ku * T2 * N) * ηe + η + qd * (nA * ηe) ≤ (1 + u) * ku * T2 * u := by
    have a1 : η ≤ (1 + u) * ku * T2 * η := by nlinarith
    have a2 : qd * (nA * ηe) ≤ (1 + u) * ku * T2 * (nA * ηe) :=
      mul_le_mul_of_nonneg_right hcq hn0
    have a3 := mul_le_mul_of_nonneg_left hj (by linarith : (0:ℝ) ≤ (1 + u) * ku * T2)
    nlinarith
  have j1 : ((1 + u) * (ku * T2 * N) * ηe + η + qd * (nA * ηe)) * E' ≤
      (1 + u) * ku * T2 * u * SA := by
    calc _ ≤ (1 + u) * ku * T2 * u * E' := mul_le_mul_of_nonneg_right j0 hE'.le
      _ ≤ _ := mul_le_mul_of_nonneg_left hES (by nlinarith [mul_nonneg hu (by linarith : (0:ℝ) ≤ (1 + u) * ku * T2)])
  have j2 : qd * (1 + ue) * SA ≤ ku * T2 * SA := by
    have : ku ≤ ku * T2 := by nlinarith
    exact mul_le_mul_of_nonneg_right (le_trans hq this) hS.le
  have j3 := mul_le_mul_of_nonneg_left hdE (by nlinarith : (0:ℝ) ≤ (1 + u) * (1 + ue))
  have hUB : (d1 + w) * E' ≤ (1 + u) * (1 + ue) * (ku * T2 * So) + ku * T2 * SA
      + (1 + u) * ku * T2 * u * SA := by linarith
  have h2 := mul_le_mul_of_nonneg_right hd' hE'.le
  have h3 := mul_le_mul_of_nonneg_left hUB (by linarith : (0 : ℝ) ≤ 1 + u)
  have hT : 0 ≤ T2 * So := mul_nonneg (by linarith) hSo
  have hT' : 0 ≤ T2 * SA := mul_nonneg (by linarith) hS.le
  have h5 := mul_le_mul_of_nonneg_right hk2 hT
  have h6 := mul_le_mul_of_nonneg_right hk1 hT'
  have h7 : (1 + u) * (1 + (1 + u) * u) ≤ (1 + u) ^ 3 := by
    have e : (1 + u) ^ 3 - (1 + u) * (1 + (1 + u) * u) = u + u ^ 2 := by ring
    linarith [sq_nonneg u]
  have h8 := mul_le_mul_of_nonneg_right h7 (mul_nonneg (by linarith : (0:ℝ) ≤ ku) hT')
  linarith

lemma NUp (u ue ηe d w d' E nA So SA qd ku ku' T2 : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue)
    (hE : 0 < E) (hinv : d * E ≤ ku * T2 * So)
    (hw : w * E ≤ qd * ((1 + ue) * T2 * SA + nA * ηe * E))
    (hES : E ≤ So) (hn : nA * ηe ≤ u) (hn0 : 0 ≤ nA * ηe)
    (hq : qd * (1 + ue) ≤ ku) (hqd : 1 ≤ qd) (hT2 : 1 ≤ T2) (hSA : 0 ≤ SA)
    (hd' : d' ≤ (1 + u) * (d + w))
    (hk1 : ku * (1 + u) ^ 2 ≤ ku') :
    d' * E ≤ ku' * T2 * (So + SA) := by
  have hSo : 0 < So := lt_of_lt_of_le hE hES
  have hku : 1 ≤ ku := by nlinarith
  have hqku : qd ≤ ku := by nlinarith
  have j1 : qd * (nA * ηe * E) ≤ ku * T2 * (u * So) := by
    have a1 : nA * ηe * E ≤ u * So := by
      calc _ ≤ u * E := mul_le_mul_of_nonneg_right hn hE.le
        _ ≤ u * So := mul_le_mul_of_nonneg_left hES hu
    have a2 : qd ≤ ku * T2 := by nlinarith
    exact mul_le_mul a2 a1 (mul_nonneg hn0 hE.le) (by nlinarith)
  have j2 : qd * (1 + ue) * (T2 * SA) ≤ ku * (T2 * SA) :=
    mul_le_mul_of_nonneg_right hq (mul_nonneg (by linarith) hSA)
  have hUB : (d + w) * E ≤ ku * T2 * ((1 + u) * So) + ku * T2 * SA := by linarith
  have h2 := mul_le_mul_of_nonneg_right hd' hE.le
  have h3 := mul_le_mul_of_nonneg_left hUB (by linarith : (0 : ℝ) ≤ 1 + u)
  have hT : 0 ≤ T2 * So := mul_nonneg (by linarith) hSo.le
  have hT' : 0 ≤ T2 * SA := mul_nonneg (by linarith) hSA
  have h5 := mul_le_mul_of_nonneg_right hk1 hT
  have h6 := mul_le_mul_of_nonneg_right hk1 hT'
  have h7 : (1 + u) ≤ (1 + u) ^ 2 := by
    have e : (1 + u) ^ 2 - (1 + u) = u + u ^ 2 := by ring
    linarith [sq_nonneg u]
  have h8 := mul_le_mul_of_nonneg_right h7 (mul_nonneg (by linarith : (0:ℝ) ≤ ku) hT')
  linarith

lemma bern (a b : ℕ) (u ue : ℝ) (hu1 : u ≤ 1) (hue1 : ue ≤ 1)
    (h : (a : ℝ) * u ≤ 3 / 16) (h' : (b : ℝ) * ue ≤ 1 / 16) :
    3 / 4 ≤ (1 - u) ^ a * (1 - ue) ^ b := by
  have h1 : 1 + (a : ℝ) * (-u) ≤ (1 + -u) ^ a := one_add_mul_le_pow (by linarith) a
  have h2 : 1 + (b : ℝ) * (-ue) ≤ (1 + -ue) ^ b := one_add_mul_le_pow (by linarith) b
  have e1 : (1 + -u) = 1 - u := by ring
  have e2 : (1 + -ue) = 1 - ue := by ring
  rw [e1] at h1; rw [e2] at h2
  have h3 : (13 / 16 : ℝ) * (15 / 16) ≤ (1 - u) ^ a * (1 - ue) ^ b :=
    mul_le_mul (by linarith) (by linarith) (by norm_num) (pow_nonneg (by linarith) _)
  linarith

lemma kl_eq (D j : ℕ) (x y : ℝ) :
    x ^ (D + 2) * y * (x ^ 3 * y) ^ j = x ^ (D + 2 + 3 * j) * y ^ (j + 1) := by
  rw [mul_pow, ← pow_mul]; ring

lemma ku_eq (D j : ℕ) (x y : ℝ) :
    x ^ (D + 1) * y * (x ^ 4 * y) ^ j = x ^ (D + 1 + 4 * j) * y ^ (j + 1) := by
  rw [mul_pow, ← pow_mul]; ring

lemma kl_ge (D j : ℕ) (u ue : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hu1 : u ≤ 1) (hue1 : ue ≤ 1)
    (h : ((j : ℝ) + 1 + D) * (u + ue) ≤ 1 / 16) :
    3 / 4 ≤ (1 - u) ^ (D + 2) * (1 - ue) * ((1 - u) ^ 3 * (1 - ue)) ^ j := by
  rw [kl_eq]
  have hj : (0 : ℝ) ≤ j := Nat.cast_nonneg j
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  apply bern _ _ u ue hu1 hue1
  · push_cast; nlinarith [mul_nonneg hj hu, mul_nonneg hD hu, mul_nonneg hj hue, mul_nonneg hD hue]
  · push_cast; nlinarith [mul_nonneg hj hu, mul_nonneg hD hu, mul_nonneg hj hue, mul_nonneg hD hue]

lemma kl_le (D j : ℕ) (u ue : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hu1 : u ≤ 1) (hue1 : ue ≤ 1) :
    (1 - u) ^ (D + 2) * (1 - ue) * ((1 - u) ^ 3 * (1 - ue)) ^ j ≤ (1 - u) ^ D * (1 - ue) ∧
    0 ≤ (1 - u) ^ (D + 2) * (1 - ue) * ((1 - u) ^ 3 * (1 - ue)) ^ j ∧
    (1 - u) ^ D * (1 - ue) ≤ 1 ∧ 0 ≤ (1 - u) ^ D ∧ (1 - u) ^ D ≤ 1 := by
  have a0 : 0 ≤ 1 - u := by linarith
  have b0 : 0 ≤ 1 - ue := by linarith
  have p1 : (1 - u) ^ D ≤ 1 := pow_le_one₀ a0 (by linarith)
  have p0 : 0 ≤ (1 - u) ^ D := pow_nonneg a0 _
  have q0 : 0 ≤ (1 - u) ^ 3 * (1 - ue) := mul_nonneg (pow_nonneg a0 _) b0
  have q1 : (1 - u) ^ 3 * (1 - ue) ≤ 1 :=
    mul_le_one₀ (pow_le_one₀ a0 (by linarith)) b0 (by linarith)
  have r1 : ((1 - u) ^ 3 * (1 - ue)) ^ j ≤ 1 := pow_le_one₀ q0 q1
  have r0 : 0 ≤ ((1 - u) ^ 3 * (1 - ue)) ^ j := pow_nonneg q0 _
  have s1 : (1 - u) ^ 2 ≤ 1 := pow_le_one₀ a0 (by linarith)
  have s0 : 0 ≤ (1 - u) ^ 2 := pow_nonneg a0 _
  have e : (1 - u) ^ (D + 2) * (1 - ue) * ((1 - u) ^ 3 * (1 - ue)) ^ j =
      (1 - u) ^ D * (1 - ue) * ((1 - u) ^ 2 * ((1 - u) ^ 3 * (1 - ue)) ^ j) := by ring
  have t0 : 0 ≤ (1 - u) ^ D * (1 - ue) := mul_nonneg p0 b0
  refine ⟨?_, ?_, mul_le_one₀ p1 b0 (by linarith), p0, p1⟩
  · rw [e]
    exact mul_le_of_le_one_right t0 (mul_le_one₀ s1 r0 r1)
  · rw [e]; exact mul_nonneg t0 (mul_nonneg s0 r0)

lemma ku_ge (D j : ℕ) (u ue : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) :
    (1 + u) ^ D * (1 + ue) ≤ (1 + u) ^ (D + 1) * (1 + ue) * ((1 + u) ^ 4 * (1 + ue)) ^ j ∧
    1 ≤ (1 + u) ^ D := by
  have p1 : 1 ≤ (1 + u) ^ D := one_le_pow₀ (by linarith)
  have q1 : 1 ≤ (1 + u) ^ 4 * (1 + ue) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (by linarith)
  have r1 : 1 ≤ ((1 + u) ^ 4 * (1 + ue)) ^ j := one_le_pow₀ q1
  have e : (1 + u) ^ (D + 1) * (1 + ue) * ((1 + u) ^ 4 * (1 + ue)) ^ j =
      (1 + u) ^ D * (1 + ue) * ((1 + u) * ((1 + u) ^ 4 * (1 + ue)) ^ j) := by ring
  refine ⟨?_, p1⟩
  rw [e]
  exact le_mul_of_one_le_right (by positivity)
    (one_le_mul_of_one_le_of_one_le (by linarith) r1)

lemma low_exp (a : ℕ) (u : ℝ) (hu1 : u < 1) :
    Real.exp (-((a : ℝ) * (u / (1 - u)))) ≤ (1 - u) ^ a := by
  have h1 := Real.add_one_le_exp (u / (1 - u))
  have h2 : u / (1 - u) + 1 = 1 / (1 - u) := by
    field_simp; ring
  have hp : 0 < 1 - u := by linarith
  have h3 : 1 ≤ (1 - u) * Real.exp (u / (1 - u)) := by
    rw [h2] at h1
    have := mul_le_mul_of_nonneg_left h1 hp.le
    rwa [mul_one_div_cancel hp.ne'] at this
  have h4 : Real.exp (-(u / (1 - u))) ≤ 1 - u := by
    have e : Real.exp (-(u / (1 - u))) * Real.exp (u / (1 - u)) = 1 := by
      rw [← Real.exp_add]; simp
    have := mul_le_mul_of_nonneg_left h3 (Real.exp_pos (-(u / (1 - u)))).le
    nlinarith
  have e : -((a : ℝ) * (u / (1 - u))) = (a : ℝ) * (-(u / (1 - u))) := by ring
  rw [e, Real.exp_nat_mul]
  exact pow_le_pow_left₀ (Real.exp_pos _).le h4 a

lemma up_exp (a : ℕ) (u : ℝ) (hu : 0 ≤ u) :
    (1 + u) ^ a ≤ Real.exp ((a : ℝ) * u) := by
  rw [Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp u]) a

lemma So_lo (u m τ : ℝ) (hu : 0 ≤ u) (hτ : 0 ≤ τ) (X : List ℝ) (h : ∀ x ∈ X, x ≤ m + τ) :
    Real.exp (-(2 * u * τ)) * (X.map fun x => Real.exp ((1 + u) * x)).sum ≤
      (X.length : ℝ) * Real.exp τ * Real.exp ((1 + u) * m) := by
  have h1 := sum_le_len (fun x => Real.exp ((1 + u) * x)) (Real.exp ((1 + u) * (m + τ))) X
    (fun x hx => Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (h x hx) (by linarith)))
  have h2 : Real.exp (-(2 * u * τ)) * Real.exp ((1 + u) * (m + τ)) ≤
      Real.exp τ * Real.exp ((1 + u) * m) := by
    rw [← Real.exp_add, ← Real.exp_add]
    exact Real.exp_le_exp.2 (by nlinarith [mul_nonneg hu hτ])
  calc _ ≤ Real.exp (-(2 * u * τ)) * ((X.length : ℝ) * Real.exp ((1 + u) * (m + τ))) :=
        mul_le_mul_of_nonneg_left h1 (Real.exp_pos _).le
    _ = (X.length : ℝ) * (Real.exp (-(2 * u * τ)) * Real.exp ((1 + u) * (m + τ))) := by ring
    _ ≤ (X.length : ℝ) * (Real.exp τ * Real.exp ((1 + u) * m)) :=
        mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg _)
    _ = _ := by ring

lemma So_hi (u m τ : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hτ : 0 ≤ τ) (X : List ℝ)
    (h : ∀ x ∈ X, x ≤ m + τ) :
    (X.map fun x => Real.exp ((1 - u) * x)).sum ≤
      (X.length : ℝ) * Real.exp τ * Real.exp ((1 - u) * m) := by
  have h1 := sum_le_len (fun x => Real.exp ((1 - u) * x)) (Real.exp ((1 - u) * (m + τ))) X
    (fun x hx => Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (h x hx) (by linarith)))
  have h2 : Real.exp ((1 - u) * (m + τ)) ≤ Real.exp τ * Real.exp ((1 - u) * m) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.2 (by nlinarith [mul_nonneg hu hτ])
  calc _ ≤ (X.length : ℝ) * Real.exp ((1 - u) * (m + τ)) := h1
    _ ≤ (X.length : ℝ) * (Real.exp τ * Real.exp ((1 - u) * m)) :=
        mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg _)
    _ = _ := by ring

lemma junk3 (n nA e η ηe u : ℝ) (hn : 0 ≤ n) (hnA : 1 ≤ nA) (he : 1 ≤ e) (hη : 0 ≤ η)
    (hηe : 0 ≤ ηe) (h : (n + nA) * e * (η + ηe) ≤ u) :
    n * e * ηe + η + nA * ηe ≤ u ∧ nA * ηe * e ≤ u ∧ nA * ηe ≤ u ∧ n * e * (η + ηe) ≤ u := by
  have x1 : 1 ≤ nA * e := one_le_mul_of_one_le_of_one_le hnA he
  have a1 : η ≤ nA * e * η := le_mul_of_one_le_left hη x1
  have a2 : nA * ηe ≤ nA * ηe * e := le_mul_of_one_le_right (mul_nonneg (by linarith) hηe) he
  have a3 : 0 ≤ n * e * η := mul_nonneg (mul_nonneg hn (by linarith)) hη
  have a4 : 0 ≤ n * e * ηe := mul_nonneg (mul_nonneg hn (by linarith)) hηe
  have a5 : 0 ≤ nA * e * η := mul_nonneg (mul_nonneg (by linarith) (by linarith)) hη
  have a6 : 0 ≤ nA * ηe := mul_nonneg (by linarith) hηe
  have e1 : (n + nA) * e * (η + ηe) = n * e * η + n * e * ηe + nA * e * η + nA * ηe * e := by
    ring
  have e2 : n * e * (η + ηe) = n * e * η + n * e * ηe := by ring
  rw [e1] at h
  refine ⟨by linarith, by linarith, by linarith, by linarith⟩

lemma mul_lo (F : Discovery.Rounding) (x v : ℝ) (hx : 0 ≤ x) (h : F.mul x v) :
    x * (1 - F.u) - F.η ≤ v ∧ v ≤ x * (1 + F.u) + F.η := by
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := h
  have h1 := abs_le.1 hδ
  have h2 := abs_le.1 he
  have a := mul_nonneg hx (by linarith [h1.1] : (0 : ℝ) ≤ δ + F.u)
  have b := mul_nonneg hx (by linarith [h1.2] : (0 : ℝ) ≤ F.u - δ)
  constructor <;> nlinarith

set_option maxHeartbeats 1600000 in
lemma inv (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (hτ : 0 ≤ tau) (hs : small F)
    (Bs : List (List ℝ)) (st : LoopState) (h : FFold F D tau Bs st) :
    (∀ b ∈ Bs, b ≠ []) →
    (Bs.flatten.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    st.m ∈ Bs.flatten ∧ (∀ x ∈ Bs.flatten, x ≤ st.m + tau) ∧
    ∃ j : ℕ, Bs.length = j + 1 ∧
      (1 - F.u) ^ (D + 2) * (1 - F.ue) * ((1 - F.u) ^ 3 * (1 - F.ue)) ^ j
          * Real.exp (-(2 * F.u * tau)) * (Bs.flatten.map fun x => Real.exp ((1 + F.u) * x)).sum
        ≤ st.d * Real.exp ((1 + F.u) * st.m) ∧
      st.d * Real.exp ((1 - F.u) * st.m) ≤
        (1 + F.u) ^ (D + 1) * (1 + F.ue) * ((1 + F.u) ^ 4 * (1 + F.ue)) ^ j
          * Real.exp (2 * F.u * tau) * (Bs.flatten.map fun x => Real.exp ((1 - F.u) * x)).sum := by
  obtain ⟨hu256, hue64, -, -, -⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hη := F.hη
  have hηe := F.hηe
  have hul := F.hul
  have het : 1 ≤ Real.exp tau := Real.one_le_exp hτ
  have ht2 : Real.exp (-(2 * F.u * tau)) ≤ 1 :=
    Real.exp_le_one_iff.2 (by nlinarith [mul_nonneg hu hτ])
  have ht2p : 0 < Real.exp (-(2 * F.u * tau)) := Real.exp_pos _
  have hT2 : 1 ≤ Real.exp (2 * F.u * tau) := Real.one_le_exp (by nlinarith [mul_nonneg hu hτ])
  have h1u0 : (0 : ℝ) ≤ 1 - F.u := by linarith
  have h1u1 : (1 : ℝ) - F.u ≤ 1 := by linarith
  have h1ue0 : (0 : ℝ) ≤ 1 - F.ue := by linarith
  induction h with
  | @first A st hf =>
    intro hne hlen hK
    obtain ⟨hm, hfs⟩ := hf
    have hA : A ≠ [] := hne A (by simp)
    have hfl : [A].flatten = A := by simp
    rw [hfl] at hlen ⊢
    have hmem : st.m ∈ A := by rw [hm]; exact lmax_mem hA
    have hxle : ∀ x ∈ A, x ≤ st.m + 0 := fun x hx => by rw [hm]; linarith [le_lmax hx]
    obtain ⟨hw0, hlo, hhi⟩ := blk F D st.m 0 le_rfl A st.d hxle hfs
    simp only [mul_zero, neg_zero, Real.exp_zero, mul_one] at hlo hhi
    have hnA1 : (1 : ℝ) ≤ A.length := by exact_mod_cast List.length_pos_iff.2 hA
    obtain ⟨-, -, hn, -⟩ := junk3 0 A.length (Real.exp tau) F.η F.ηe F.u le_rfl hnA1 het hη hηe
      (by rw [zero_add]; exact hlen)
    have hn0 : 0 ≤ (A.length : ℝ) * F.ηe := mul_nonneg (by linarith) hηe
    have hES1 := mem_le_sum (fun x => Real.exp ((1 + F.u) * x)) (fun x => (Real.exp_pos _).le)
      A st.m hmem
    have hES2 := mem_le_sum (fun x => Real.exp ((1 - F.u) * x)) (fun x => (Real.exp_pos _).le)
      A st.m hmem
    have hS1 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * x)).sum :=
      le_trans (Real.exp_pos _).le hES1
    have hS2 : 0 ≤ (A.map fun x => Real.exp ((1 - F.u) * x)).sum :=
      le_trans (Real.exp_pos _).le hES2
    refine ⟨hmem, fun x hx => by rw [hm]; linarith [le_lmax hx], 0, by simp, ?_, ?_⟩
    · have R := FLow F.u F.ue F.ηe ((1 - F.u) ^ D) st.d (Real.exp ((1 + F.u) * st.m))
        ((A.map fun x => Real.exp ((1 + F.u) * x)).sum) A.length hu hu256 hue hue64
        (pow_nonneg h1u0 _) (Real.exp_pos _).le hES1 hn hn0 hlo
      have hc0 : 0 ≤ (1 - F.u) ^ D * (1 - F.u) ^ 2 * (1 - F.ue) *
          (A.map fun x => Real.exp ((1 + F.u) * x)).sum :=
        mul_nonneg (mul_nonneg (mul_nonneg (pow_nonneg h1u0 _) (pow_nonneg h1u0 _)) h1ue0) hS1
      have := mul_le_of_le_one_right hc0 ht2
      refine le_trans (le_of_eq ?_) (le_trans this R)
      ring
    · have R := FUp F.u F.ue F.ηe ((1 + F.u) ^ D) st.d (Real.exp ((1 - F.u) * st.m))
        ((A.map fun x => Real.exp ((1 - F.u) * x)).sum) A.length hu hue
        (pow_nonneg (by linarith) _) (Real.exp_pos _).le hES2 hn hn0 hhi
      have hc0 : 0 ≤ (1 + F.u) ^ D * (1 + F.u) * (1 + F.ue) *
          (A.map fun x => Real.exp ((1 - F.u) * x)).sum :=
        mul_nonneg (mul_nonneg (mul_nonneg (pow_nonneg (by linarith) _) (by linarith))
          (by linarith)) hS2
      have := le_mul_of_one_le_right hc0 hT2
      refine le_trans R (le_trans this (le_of_eq ?_))
      ring
  | @step Bs A s st hfold hstep ih =>
    intro hne hlen hK
    have hA : A ≠ [] := hne A (by simp)
    have hnA1 : (1 : ℝ) ≤ A.length := by exact_mod_cast List.length_pos_iff.2 hA
    have hnn : (0 : ℝ) ≤ Bs.flatten.length := Nat.cast_nonneg _
    have hfl : (Bs ++ [A]).flatten = Bs.flatten ++ A := by simp
    have hLen : (Bs ++ [A]).length = Bs.length + 1 := by simp
    rw [hfl] at hlen ⊢
    rw [hLen] at hK ⊢
    rw [List.length_append, Nat.cast_add] at hlen
    rw [Nat.cast_add, Nat.cast_one] at hK
    obtain ⟨hj1, hj2, hj3, hj4⟩ := junk3 Bs.flatten.length A.length (Real.exp tau) F.η F.ηe F.u
      hnn hnA1 het hη hηe hlen
    have hLn : (0 : ℝ) ≤ Bs.length := Nat.cast_nonneg _
    have hDn : (0 : ℝ) ≤ D := Nat.cast_nonneg _
    have hK' : ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 := by
      have : 0 ≤ F.u + F.ue + F.ul := by linarith
      nlinarith
    obtain ⟨hm, hle, j, hj, hL, hU⟩ := ih (fun b hb => hne b (by simp [hb])) hj4 hK'
    obtain ⟨r, d1, w, hcase, hfs, hadd, hmr⟩ := hstep
    rw [hj] at hK
    have hKj : ((j : ℝ) + 1 + D) * (F.u + F.ue) ≤ 1 / 16 := by
      have hjn : (0 : ℝ) ≤ j := Nat.cast_nonneg _
      push_cast at hK
      nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ (j : ℝ) + 1 + 1 + D) hul,
        mul_nonneg (by linarith : (0 : ℝ) ≤ F.u + F.ue) (by norm_num : (0 : ℝ) ≤ 1)]
    have hkl3 := kl_ge D j F.u F.ue hu hue (by linarith) (by linarith) hKj
    obtain ⟨hklP, hkl0, hP1, hpd0, hpd1⟩ := kl_le D j F.u F.ue hu hue (by linarith) (by linarith)
    obtain ⟨hq, hqd⟩ := ku_ge D j F.u F.ue hu hue
    obtain ⟨kl, hkl⟩ : ∃ kl, kl = (1 - F.u) ^ (D + 2) * (1 - F.ue) * ((1 - F.u) ^ 3 * (1 - F.ue)) ^ j :=
      ⟨_, rfl⟩
    obtain ⟨ku, hku⟩ : ∃ ku, ku = (1 + F.u) ^ (D + 1) * (1 + F.ue) * ((1 + F.u) ^ 4 * (1 + F.ue)) ^ j :=
      ⟨_, rfl⟩
    rw [← hkl] at hL hkl3 hklP hkl0
    rw [← hku] at hU hq
    have hku1 : 1 ≤ ku := by nlinarith
    have hmemE1 := mem_le_sum (fun x => Real.exp ((1 + F.u) * x)) (fun x => (Real.exp_pos _).le)
    have hmemE2 := mem_le_sum (fun x => Real.exp ((1 - F.u) * x)) (fun x => (Real.exp_pos _).le)
    have hSo1 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 + F.u) * x)).sum :=
      le_trans (Real.exp_pos _).le (hmemE1 _ _ hm)
    have hSo2 : 0 ≤ (Bs.flatten.map fun x => Real.exp ((1 - F.u) * x)).sum :=
      le_trans (Real.exp_pos _).le (hmemE2 _ _ hm)
    have hd0 : 0 ≤ s.d := nonneg_of_mul_nonneg_left
      (le_trans (mul_nonneg (mul_nonneg hkl0 ht2p.le) hSo1) hL) (Real.exp_pos _)
    have hc30 : (0 : ℝ) ≤ (1 - F.u) ^ 3 := pow_nonneg h1u0 _
    rw [List.map_append, List.sum_append, List.map_append, List.sum_append, hmr]
    rcases hcase with ⟨hgt, hr, q1, q2, ha, he, hmul⟩ | ⟨hle', hr, hd1⟩
    · subst hr
      have hmemA : lmax A ∈ A := lmax_mem hA
      have hxA : ∀ x ∈ A, x ≤ lmax A + 0 := fun x hx => by linarith [le_lmax hx]
      obtain ⟨hw0, hlo, hhi⟩ := blk F D (lmax A) 0 le_rfl A w hxA hfs
      simp only [mul_zero, neg_zero, Real.exp_zero, mul_one] at hlo hhi
      have hqe := abs_le.1 (F.add_err ha)
      have habs : |s.m - lmax A| = lmax A - s.m := by rw [abs_of_neg (by linarith)]; ring
      rw [habs] at hqe
      obtain ⟨hq2l, hq2u, hq20⟩ := F.exp_bounds he
      have hρl : Real.exp (-((1 + F.u) * (lmax A - s.m))) ≤ Real.exp q1 :=
        Real.exp_le_exp.2 (by linarith [hqe.1])
      have hρu : Real.exp q1 ≤ Real.exp (-((1 - F.u) * (lmax A - s.m))) :=
        Real.exp_le_exp.2 (by linarith [hqe.2])
      have hE1 : Real.exp ((1 + F.u) * s.m) =
          Real.exp (-((1 + F.u) * (lmax A - s.m))) * Real.exp ((1 + F.u) * lmax A) := by
        rw [← Real.exp_add]; ring_nf
      have hE2 : Real.exp ((1 - F.u) * s.m) =
          Real.exp (-((1 - F.u) * (lmax A - s.m))) * Real.exp ((1 - F.u) * lmax A) := by
        rw [← Real.exp_add]; ring_nf
      obtain ⟨hd1l, hd1u⟩ := mul_lo F _ _ (mul_nonneg hd0 hq20) hmul
      have hn0 : 0 ≤ (A.length : ℝ) * F.ηe := mul_nonneg (by linarith) hηe
      have hkl1 : kl ≤ 1 := le_trans hklP hP1
      have hkS0 : 0 ≤ kl * Real.exp (-(2 * F.u * tau)) *
          (Bs.flatten.map fun x => Real.exp ((1 + F.u) * x)).sum :=
        mul_nonneg (mul_nonneg hkl0 ht2p.le) hSo1
      have hq2l' : Real.exp (-((1 + F.u) * (lmax A - s.m))) * (1 - F.ue) - F.ηe ≤ q2 := by
        linarith [mul_le_mul_of_nonneg_right hρl h1ue0]
      have hq2u' : q2 ≤ Real.exp (-((1 - F.u) * (lmax A - s.m))) * (1 + F.ue) + F.ηe := by
        linarith [mul_le_mul_of_nonneg_right hρu (by linarith : (0 : ℝ) ≤ 1 + F.ue)]
      have hNE0 : 0 ≤ (Bs.flatten.length : ℝ) * Real.exp tau * Real.exp ((1 + F.u) * s.m) :=
        mul_nonneg (mul_nonneg hnn (by linarith)) (Real.exp_pos _).le
      have hSoN : kl * Real.exp (-(2 * F.u * tau)) *
          (Bs.flatten.map fun x => Real.exp ((1 + F.u) * x)).sum ≤
          (Bs.flatten.length : ℝ) * Real.exp tau * Real.exp ((1 + F.u) * s.m) := by
        have a := So_lo F.u s.m tau hu hτ Bs.flatten hle
        have b := mul_le_mul_of_nonneg_left a hkl0
        have c := mul_le_of_le_one_left hNE0 hkl1
        linarith
      have hdN : s.d ≤ ku * Real.exp (2 * F.u * tau) * ((Bs.flatten.length : ℝ) * Real.exp tau) := by
        have a := So_hi F.u s.m tau hu (by linarith) hτ Bs.flatten hle
        have b := mul_le_mul_of_nonneg_left a
          (mul_nonneg (by linarith : (0 : ℝ) ≤ ku) (by linarith : (0 : ℝ) ≤ Real.exp (2 * F.u * tau)))
        have c : s.d * Real.exp ((1 - F.u) * s.m) ≤
            ku * Real.exp (2 * F.u * tau) * ((Bs.flatten.length : ℝ) * Real.exp tau) *
              Real.exp ((1 - F.u) * s.m) := by linarith
        exact le_of_mul_le_mul_right c (Real.exp_pos _)
      rw [hE1] at hL hSoN
      rw [hE2] at hU
      have R1 := RLow1 F.u F.ue F.ηe F.η s.d q2 d1 _ _ ((Bs.flatten.length : ℝ) * Real.exp tau) _
        hu (by linarith) (by linarith) hηe (Real.exp_pos _) (Real.exp_pos _) hkS0 hL hSoN hq20
        hq2l' hd1l
      have hk1 : kl * ((1 - F.u) ^ 3 * (1 - F.ue)) * Real.exp (-(2 * F.u * tau)) *
          (Bs.flatten.map fun x => Real.exp ((1 + F.u) * x)).sum ≤
          (1 - F.u) ^ 2 * (1 - F.ue) * (kl * Real.exp (-(2 * F.u * tau)) *
            (Bs.flatten.map fun x => Real.exp ((1 + F.u) * x)).sum) := by
        have c32 : (1 - F.u) ^ 3 ≤ (1 - F.u) ^ 2 :=
          pow_le_pow_of_le_one h1u0 h1u1 (by norm_num)
        have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right c32 h1ue0) hkS0
        linarith
      have hk2 : kl * ((1 - F.u) ^ 3 * (1 - F.ue)) * Real.exp (-(2 * F.u * tau)) ≤
          (1 - F.u) ^ D * (1 - F.ue) * (1 - F.u) ^ 3 := by
        have a : (1 - F.u) ^ 3 * (1 - F.ue) * Real.exp (-(2 * F.u * tau)) ≤ (1 - F.u) ^ 3 :=
          le_trans (mul_le_of_le_one_right (mul_nonneg hc30 h1ue0) ht2)
            (mul_le_of_le_one_right hc30 (by linarith))
        have b := mul_le_mul hklP a (mul_nonneg (mul_nonneg hc30 h1ue0) ht2p.le)
          (mul_nonneg hpd0 h1ue0)
        linarith
      obtain ⟨RL, hpos⟩ := RLow F.u F.ue F.ηe F.η d1 w st.d _ ((Bs.flatten.length : ℝ) * Real.exp tau)
        A.length _ _ _ ((1 - F.u) ^ D) _ hu hu256 (by linarith) (Real.exp_pos _) hkS0 R1 hlo
        (hmemE1 _ _ hmemA) hj1 hn0 hpd1 (le_trans hkl3 hklP)
        (fun h0 => (F.add_bounds h0 hadd).1) hk1 hk2
      have R1' := RUp1 F.u F.ue F.ηe F.η s.d q2 d1 (Real.exp (-((1 - F.u) * (lmax A - s.m))))
        (Real.exp ((1 - F.u) * lmax A)) _ hu hηe (Real.exp_pos _) hd0 hdN hq2u' hd1u
      have hk1' : ku * (1 + F.u) ^ 3 ≤ ku * ((1 + F.u) ^ 4 * (1 + F.ue)) :=
        mul_le_mul_of_nonneg_left (le_trans (pow_le_pow_right₀ (by linarith) (by norm_num))
          (le_mul_of_one_le_right (pow_nonneg (by linarith) _) (by linarith))) (by linarith)
      have hk2' : ku * (1 + F.u) ^ 2 * (1 + F.ue) ≤ ku * ((1 + F.u) ^ 4 * (1 + F.ue)) := by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right
          (pow_le_pow_right₀ (by linarith) (by norm_num)) (by linarith)) (by linarith)
      have RU := RUp F.u F.ue F.ηe F.η d1 w st.d _ ((Bs.flatten.length : ℝ) * Real.exp tau)
        A.length _ _ _ ((1 + F.u) ^ D) ku _ _ hu hue (Real.exp_pos _) hU R1' hhi
        (hmemE2 _ _ hmemA) hj1 hη hn0 hq hqd hT2 (F.add_bounds hpos hadd).2 hk1' hk2' hSo2
      refine ⟨List.mem_append_right _ hmemA, ?_, j + 1, by rw [hj], ?_, ?_⟩
      · intro x hx
        rcases List.mem_append.1 hx with h | h
        · linarith [hle x h]
        · linarith [le_lmax h]
      · refine le_trans (le_of_eq ?_) RL
        rw [hkl]; ring
      · refine le_trans RU (le_of_eq ?_)
        rw [hku]; ring
    · subst hr; subst hd1
      have hxA : ∀ x ∈ A, x ≤ s.m + tau := fun x hx => by linarith [le_lmax hx]
      obtain ⟨hw0, hlo, hhi⟩ := blk F D s.m tau hτ A w hxA hfs
      have hSA1 : 0 ≤ (A.map fun x => Real.exp ((1 + F.u) * x)).sum := List.sum_nonneg (by
        intro y hy; obtain ⟨z, _, rfl⟩ := List.mem_map.1 hy; exact (Real.exp_pos _).le)
      have hSA2 : 0 ≤ (A.map fun x => Real.exp ((1 - F.u) * x)).sum := List.sum_nonneg (by
        intro y hy; obtain ⟨z, _, rfl⟩ := List.mem_map.1 hy; exact (Real.exp_pos _).le)
      have hpos : 0 ≤ s.d + w := by linarith
      have hab := F.add_bounds hpos hadd
      have hn0 : 0 ≤ (A.length : ℝ) * F.ηe := mul_nonneg (by linarith) hηe
      have ht2e : 1 ≤ Real.exp (-(2 * F.u * tau)) * Real.exp tau := by
        rw [← Real.exp_add]
        exact Real.one_le_exp (by nlinarith [mul_nonneg hτ (by linarith : (0 : ℝ) ≤ 1 - 2 * F.u)])
      have hn : (A.length : ℝ) * F.ηe ≤ F.u * Real.exp (-(2 * F.u * tau)) := by
        have a1 := le_mul_of_one_le_right hn0 ht2e
        have a2 := mul_le_mul_of_nonneg_right hj2 ht2p.le
        linarith
      have hk1 : kl * ((1 - F.u) ^ 3 * (1 - F.ue)) ≤ (1 - F.u) ^ 3 * kl := by
        have := mul_nonneg (mul_nonneg hkl0 hc30) hue
        linarith
      have hk2 : kl * ((1 - F.u) ^ 3 * (1 - F.ue)) ≤ (1 - F.u) ^ D * (1 - F.ue) * (1 - F.u) :=
        mul_le_mul hklP (le_trans (mul_le_of_le_one_right hc30 (by linarith))
          (pow_le_of_le_one h1u0 h1u1 (by norm_num))) (mul_nonneg hc30 h1ue0)
          (mul_nonneg hpd0 h1ue0)
      have RL := NLow F.u F.ue F.ηe s.d w st.d _ A.length _ _ ((1 - F.u) ^ D) kl
        (kl * ((1 - F.u) ^ 3 * (1 - F.ue))) _ hu hu256 (Real.exp_pos _) hL hlo hw0 hd0
        (hmemE1 _ _ hm) hn hn0 hkl3 hpd1 ht2p hSA1 (fun _ => hab.1) hk1 hk2
      have hk1' : ku * (1 + F.u) ^ 2 ≤ ku * ((1 + F.u) ^ 4 * (1 + F.ue)) :=
        mul_le_mul_of_nonneg_left (le_trans (pow_le_pow_right₀ (by linarith) (by norm_num))
          (le_mul_of_one_le_right (pow_nonneg (by linarith) _) (by linarith))) (by linarith)
      have RU := NUp F.u F.ue F.ηe s.d w st.d _ A.length _ _ ((1 + F.u) ^ D) ku
        (ku * ((1 + F.u) ^ 4 * (1 + F.ue))) _ hu hue (Real.exp_pos _) hU hhi
        (hmemE2 _ _ hm) hj3 hn0 hq hqd hT2 hSA2 hab.2 hk1'
      refine ⟨List.mem_append_left _ hm, ?_, j + 1, by rw [hj], ?_, ?_⟩
      · intro x hx
        rcases List.mem_append.1 hx with h | h
        · exact hle x h
        · exact hxA x h
      · refine le_trans (le_of_eq ?_) RL
        rw [hkl]; ring
      · refine le_trans RU (le_of_eq ?_)
        rw [hku]; ring

lemma scale_up (u m M : ℝ) (hu : 0 ≤ u) (hm : m ≤ M) (X : List ℝ) :
    (X.map fun x => Real.exp ((1 - u) * x)).sum * Real.exp (u * m) ≤
      (X.map fun x => Real.exp (x + u * (M - x))).sum := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 : Real.exp ((1 - u) * a) * Real.exp (u * m) ≤ Real.exp (a + u * (M - a)) := by
      rw [← Real.exp_add]
      exact Real.exp_le_exp.2 (by nlinarith [mul_le_mul_of_nonneg_left hm hu])
    linarith

lemma scale_lo (u m M : ℝ) (hu : 0 ≤ u) (hm : m ≤ M) (X : List ℝ) :
    (X.map fun x => Real.exp (x - u * (M - x))).sum ≤
      (X.map fun x => Real.exp ((1 + u) * x)).sum * Real.exp (-(u * m)) := by
  induction X with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 : Real.exp (a - u * (M - a)) ≤ Real.exp ((1 + u) * a) * Real.exp (-(u * m)) := by
      rw [← Real.exp_add]
      exact Real.exp_le_exp.2 (by nlinarith [mul_le_mul_of_nonneg_left hm hu])
    linarith

lemma log_abs' (V Z B Bl Bu : ℝ) (hZ : 0 < Z) (h1 : Real.exp (-Bl) * Z ≤ V)
    (h2 : V ≤ Z * Real.exp Bu) (hl : Bl ≤ B) (hu : Bu ≤ B) :
    |Real.log V - Real.log Z| ≤ B := by
  have hV : 0 < V := lt_of_lt_of_le (mul_pos (Real.exp_pos _) hZ) h1
  have a := Real.log_le_log hV h2
  rw [Real.log_mul hZ.ne' (Real.exp_pos _).ne', Real.log_exp] at a
  have b := Real.log_le_log (mul_pos (Real.exp_pos _) hZ) h1
  rw [Real.log_mul (Real.exp_pos _).ne' hZ.ne', Real.log_exp] at b
  rw [abs_le]; constructor <;> linarith

lemma B_low (u ue jr Dr : ℝ) (hu : 0 ≤ u) (hu256 : u ≤ 1 / 256) (hue : 0 ≤ ue)
    (hue64 : ue ≤ 1 / 64) (hj : 0 ≤ jr) (hD : 0 ≤ Dr) (hK : (jr + 1 + Dr) * u ≤ 1 / 16) :
    (Dr + 2 + 3 * jr) * (u / (1 - u)) ≤ (Dr + 4 * jr + 3) * u ∧
    (jr + 1) * (ue / (1 - ue)) ≤ 17 * (1 / 16) * (jr + 1) * ue := by
  constructor
  · rw [← mul_div_assoc, div_le_iff₀ (by linarith)]
    have h1 : 0 ≤ (jr + 1) - (Dr + 4 * jr + 3) * u := by
      nlinarith [mul_nonneg hD hu, mul_nonneg hj hu]
    nlinarith [mul_nonneg hu h1]
  · rw [← mul_div_assoc, div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ jr + 1) hue)
      (by linarith : (0 : ℝ) ≤ 17 / 16 * (1 - ue) - 1)]

-- helper lemmas here

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((2 : ℝ) * F.u * tau) + ((X.length : ℝ) * (F.u ^ 2)) + (((D : ℝ) + ((4 : ℝ) * ((Bs.length : ℝ) - 1)) + (3 : ℝ)) * F.u) + (((17 : ℝ) * ((1 : ℝ) / 16)) * (((Bs.length : ℝ) - 1) + (1 : ℝ)) * F.ue)) := by
  intro F D tau Bs X hτ hBs hne hX hs hlen hK st hfold
  subst hX
  obtain ⟨hm, hle, j, hj, hL, hU⟩ := inv F D tau hτ hs Bs st hfold hne hlen hK
  obtain ⟨hu256, hue64, -, -, -⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hul := F.hul
  have hLc : (Bs.length : ℝ) = (j : ℝ) + 1 := by rw [hj]; push_cast; ring
  rw [hLc] at hK ⊢
  rw [kl_eq] at hL
  rw [ku_eq] at hU
  clear hlen hne hBs hfold hj hLc hle
  generalize Bs.flatten = X at *
  have hXne : X ≠ [] := List.ne_nil_of_mem hm
  have hmM : st.m ≤ lmax X := le_lmax hm
  have hMZ := mem_le_sum Real.exp (fun x => (Real.exp_pos x).le) X _ (lmax_mem hXne)
  have hZ : 0 < (X.map Real.exp).sum := lt_of_lt_of_le (Real.exp_pos _) hMZ
  have hG : gapG X * (X.map Real.exp).sum = (X.map fun x => Real.exp x * (lmax X - x)).sum := by
    unfold gapG; exact div_mul_cancel₀ _ hZ.ne'
  have hJu := J_up F.u (lmax X) hu hu256 X (fun x hx => le_lmax hx)
  have hJl := J_low F.u (lmax X) (F.u * gapG X) X
  have hsu := scale_up F.u st.m (lmax X) hu hmM X
  have hsl := scale_lo F.u st.m (lmax X) hu hmM X
  have hjn : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have hDn : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have hKu : ((j : ℝ) + 1 + D) * F.u ≤ 1 / 16 := by
    nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ (j : ℝ) + 1 + D) hue,
      mul_nonneg (by linarith : (0 : ℝ) ≤ (j : ℝ) + 1 + D) hul]
  obtain ⟨hB1, hB2⟩ := B_low F.u F.ue j D hu hu256 hue hue64 hjn hDn hKu
  have hn2 : 0 ≤ (X.length : ℝ) * F.u ^ 2 := mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _)
  have hkA : Real.exp (-(((D : ℝ) + 2 + 3 * (j : ℝ)) * (F.u / (1 - F.u)))) ≤
      (1 - F.u) ^ (D + 2 + 3 * j) := by
    have := low_exp (D + 2 + 3 * j) F.u F.hu1
    push_cast at this; exact this
  have hkB : Real.exp (-(((j : ℝ) + 1) * (F.ue / (1 - F.ue)))) ≤ (1 - F.ue) ^ (j + 1) := by
    have := low_exp (j + 1) F.ue F.hue1
    push_cast at this; exact this
  have huA : (1 + F.u) ^ (D + 1 + 4 * j) ≤ Real.exp (((D : ℝ) + 1 + 4 * (j : ℝ)) * F.u) := by
    have := up_exp (D + 1 + 4 * j) F.u hu
    push_cast at this; exact this
  have huB : (1 + F.ue) ^ (j + 1) ≤ Real.exp (((j : ℝ) + 1) * F.ue) := by
    have := up_exp (j + 1) F.ue hue
    push_cast at this; exact this
  have hpa0 : 0 ≤ (1 - F.u) ^ (D + 2 + 3 * j) := pow_nonneg (by linarith) _
  have hpb0 : 0 ≤ (1 - F.ue) ^ (j + 1) := pow_nonneg (by linarith) _
  have hqa0 : 0 ≤ (1 + F.u) ^ (D + 1 + 4 * j) := pow_nonneg (by linarith) _
  have hqb0 : 0 ≤ (1 + F.ue) ^ (j + 1) := pow_nonneg (by linarith) _
  rw [← hG] at hJu hJl
  have e1 : st.d * Real.exp st.m =
      st.d * Real.exp ((1 - F.u) * st.m) * Real.exp (F.u * st.m) := by
    rw [mul_assoc, ← Real.exp_add]; ring_nf
  have e2 : st.d * Real.exp st.m =
      st.d * Real.exp ((1 + F.u) * st.m) * Real.exp (-(F.u * st.m)) := by
    rw [mul_assoc, ← Real.exp_add]; ring_nf
  generalize (X.map Real.exp).sum = Z at *
  generalize gapG X = G at *
  generalize (1 - F.u) ^ (D + 2 + 3 * j) = pa at *
  generalize (1 - F.ue) ^ (j + 1) = pb at *
  generalize (1 + F.u) ^ (D + 1 + 4 * j) = qa at *
  generalize (1 + F.ue) ^ (j + 1) = qb at *
  have ht2p : 0 < Real.exp (-(2 * F.u * tau)) := Real.exp_pos _
  have hT2p : 0 < Real.exp (2 * F.u * tau) := Real.exp_pos _
  refine log_abs' _ _ _
    (((D : ℝ) + 2 + 3 * (j : ℝ)) * (F.u / (1 - F.u)) + ((j : ℝ) + 1) * (F.ue / (1 - F.ue))
      + 2 * F.u * tau + F.u * G)
    (((D : ℝ) + 1 + 4 * (j : ℝ)) * F.u + ((j : ℝ) + 1) * F.ue + 2 * F.u * tau
      + (F.u * G + (X.length : ℝ) * F.u ^ 2)) hZ ?_ ?_ ?_ ?_
  · rw [e2]
    have s1 := mul_le_mul_of_nonneg_right hL (Real.exp_pos (-(F.u * st.m))).le
    have hKl0 : 0 ≤ pa * pb * Real.exp (-(2 * F.u * tau)) :=
      mul_nonneg (mul_nonneg hpa0 hpb0) ht2p.le
    have s2 := mul_le_mul_of_nonneg_left hsl hKl0
    have hJl' : Real.exp (-(F.u * G)) * Z ≤
        (X.map fun x => Real.exp (x - F.u * (lmax X - x))).sum := by
      have e : (1 + F.u * G) * Z - F.u * (G * Z) = Z := by ring
      rw [e] at hJl; exact hJl
    have s3 := mul_le_mul_of_nonneg_left hJl' hKl0
    have s4 : Real.exp (-(((D : ℝ) + 2 + 3 * (j : ℝ)) * (F.u / (1 - F.u)))) *
        Real.exp (-(((j : ℝ) + 1) * (F.ue / (1 - F.ue)))) ≤ pa * pb :=
      mul_le_mul hkA hkB (Real.exp_pos _).le hpa0
    have hr0 : 0 ≤ Real.exp (-(2 * F.u * tau)) * (Real.exp (-(F.u * G)) * Z) :=
      mul_nonneg ht2p.le (mul_nonneg (Real.exp_pos _).le hZ.le)
    have s5 := mul_le_mul_of_nonneg_right s4 hr0
    have s6 : Real.exp (-(((D : ℝ) + 2 + 3 * (j : ℝ)) * (F.u / (1 - F.u))
        + ((j : ℝ) + 1) * (F.ue / (1 - F.ue)) + 2 * F.u * tau + F.u * G)) =
        Real.exp (-(((D : ℝ) + 2 + 3 * (j : ℝ)) * (F.u / (1 - F.u)))) *
        Real.exp (-(((j : ℝ) + 1) * (F.ue / (1 - F.ue)))) * Real.exp (-(2 * F.u * tau)) *
        Real.exp (-(F.u * G)) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [s6]
    linarith
  · rw [e1]
    have s1 := mul_le_mul_of_nonneg_right hU (Real.exp_pos (F.u * st.m)).le
    have hKu0 : 0 ≤ qa * qb * Real.exp (2 * F.u * tau) :=
      mul_nonneg (mul_nonneg hqa0 hqb0) hT2p.le
    have s2 := mul_le_mul_of_nonneg_left hsu hKu0
    have hJu' : (X.map fun x => Real.exp (x + F.u * (lmax X - x))).sum ≤
        Z * (1 + (F.u * G + (X.length : ℝ) * F.u ^ 2)) := by
      have := mul_le_mul_of_nonneg_left hMZ hn2
      linarith
    have hx := Real.add_one_le_exp (F.u * G + (X.length : ℝ) * F.u ^ 2)
    have s3 := mul_le_mul_of_nonneg_left hJu' hKu0
    have s3' : Z * (1 + (F.u * G + (X.length : ℝ) * F.u ^ 2)) ≤
        Z * Real.exp (F.u * G + (X.length : ℝ) * F.u ^ 2) :=
      mul_le_mul_of_nonneg_left (by linarith) hZ.le
    have s3'' := mul_le_mul_of_nonneg_left s3' hKu0
    have s4 : qa * qb ≤ Real.exp (((D : ℝ) + 1 + 4 * (j : ℝ)) * F.u) *
        Real.exp (((j : ℝ) + 1) * F.ue) :=
      mul_le_mul huA huB hqb0 (Real.exp_pos _).le
    have hr0 : 0 ≤ Real.exp (2 * F.u * tau) *
        (Z * Real.exp (F.u * G + (X.length : ℝ) * F.u ^ 2)) :=
      mul_nonneg hT2p.le (mul_nonneg hZ.le (Real.exp_pos _).le)
    have s5 := mul_le_mul_of_nonneg_right s4 hr0
    have s6 : Real.exp (((D : ℝ) + 1 + 4 * (j : ℝ)) * F.u + ((j : ℝ) + 1) * F.ue
        + 2 * F.u * tau + (F.u * G + (X.length : ℝ) * F.u ^ 2)) =
        Real.exp (((D : ℝ) + 1 + 4 * (j : ℝ)) * F.u) * Real.exp (((j : ℝ) + 1) * F.ue) *
        Real.exp (2 * F.u * tau) * Real.exp (F.u * G + (X.length : ℝ) * F.u ^ 2) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
    rw [s6]
    linarith
  · linarith
  · nlinarith [mul_nonneg hjn hue, mul_nonneg hjn hu]

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FA4Loop
