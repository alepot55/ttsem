import FPStatements

namespace Discovery.FP.AttShared

open Discovery

theorem sum_abs_le {α : Type*} (l : List α) (f h : α → ℝ) (H : ∀ x ∈ l, |f x| ≤ h x) :
    |(l.map f).sum| ≤ (l.map h).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := H a (by simp)
    have h2 := ih (fun x hx => H x (List.mem_cons_of_mem _ hx))
    exact (abs_add_le _ _).trans (add_le_add h1 h2)

theorem sum_map_nonneg {α : Type*} (l : List α) (f : α → ℝ) (H : ∀ x ∈ l, 0 ≤ f x) :
    0 ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := H a (by simp)
    have h2 := ih (fun x hx => H x (List.mem_cons_of_mem _ hx))
    linarith

theorem sum_affine {α : Type*} (l : List α) (f : α → ℝ) (u η : ℝ) :
    (l.map fun x => u * f x + η).sum = u * (l.map f).sum + (l.length : ℝ) * η := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]
    push_cast
    ring

theorem sum_scale {α : Type*} (l : List α) (f : α → ℝ) (w : ℝ) :
    (l.map fun x => f x * w).sum = w * (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ring

theorem comb (u δ x1 x2 c1 c2 a1 a2 f j1 j2 : ℝ) (hu : 0 ≤ u) (hδ : |δ| ≤ u)
    (h1 : |x1 - c1| ≤ f * a1 + j1) (h2 : |x2 - c2| ≤ f * a2 + j2)
    (hc1 : |c1| ≤ a1) (hc2 : |c2| ≤ a2) :
    |(x1 + x2) * (1 + δ) - (c1 + c2)| ≤ ((1 + u) * (1 + f) - 1) * (a1 + a2) + (1 + u) * (j1 + j2) := by
  obtain ⟨h1a, h1b⟩ := abs_le.mp h1
  obtain ⟨h2a, h2b⟩ := abs_le.mp h2
  obtain ⟨c1a, c1b⟩ := abs_le.mp hc1
  obtain ⟨c2a, c2b⟩ := abs_le.mp hc2
  have hs : |x1 + x2| ≤ (f * a1 + j1) + (f * a2 + j2) + a1 + a2 := by
    rw [abs_le]; constructor <;> linarith
  have hp : |δ * (x1 + x2)| ≤ u * ((f * a1 + j1) + (f * a2 + j2) + a1 + a2) := by
    rw [abs_mul]; exact mul_le_mul hδ hs (abs_nonneg _) hu
  obtain ⟨hpa, hpb⟩ := abs_le.mp hp
  have e : (x1 + x2) * (1 + δ) - (c1 + c2) = (x1 - c1) + (x2 - c2) + δ * (x1 + x2) := by ring
  rw [e, abs_le]; constructor <;> linarith

theorem half (u η δ e wl X C Aa f J : ℝ) (hu : 0 ≤ u) (hwl : 0 ≤ wl) (hδ : |δ| ≤ u)
    (he : |e| ≤ η) (h : |X - C| ≤ f * Aa + J) (hC : |C| ≤ Aa) :
    |X * wl * (1 + δ) + e - wl * C| ≤ ((1 + u) * (1 + f) - 1) * (wl * Aa) + (1 + u) * (wl * J) + η := by
  obtain ⟨h1a, h1b⟩ := abs_le.mp h
  obtain ⟨c1a, c1b⟩ := abs_le.mp hC
  have hs : |X| ≤ f * Aa + J + Aa := by
    rw [abs_le]; constructor <;> linarith
  have hp : |δ * X| ≤ u * (f * Aa + J + Aa) := by
    rw [abs_mul]; exact mul_le_mul hδ hs (abs_nonneg _) hu
  obtain ⟨hpa, hpb⟩ := abs_le.mp hp
  have hq : |(X - C) + δ * X| ≤ (1 + u) * (f * Aa + J) + u * Aa := by
    rw [abs_le]; constructor <;> linarith
  have hw : |wl * ((X - C) + δ * X)| ≤ wl * ((1 + u) * (f * Aa + J) + u * Aa) := by
    rw [abs_mul, abs_of_nonneg hwl]; exact mul_le_mul_of_nonneg_left hq hwl
  have e2 : X * wl * (1 + δ) + e - wl * C = wl * ((X - C) + δ * X) + e := by ring
  rw [e2]
  calc |wl * ((X - C) + δ * X) + e| ≤ wl * ((1 + u) * (f * Aa + J) + u * Aa) + η :=
        (abs_add_le _ _).trans (add_le_add hw he)
    _ = _ := by ring

theorem prod_lower (p q γ e g w : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    (hγ : 0 ≤ γ) (he : 0 ≤ e) (hg : 0 ≤ g) (hw : 0 ≤ w) (h1 : p - γ ≤ g) (h2 : q - e ≤ w) :
    p * q - γ - e ≤ g * w := by
  by_cases c1 : p ≤ γ
  · nlinarith [mul_nonneg hg hw, mul_nonneg hp0 (sub_nonneg.2 hq1)]
  · by_cases c2 : q ≤ e
    · nlinarith [mul_nonneg hg hw, mul_nonneg hq0 (sub_nonneg.2 hp1)]
    · rw [not_le] at c1 c2
      nlinarith [mul_le_mul h1 h2 (by linarith) hg, mul_nonneg hγ (sub_nonneg.2 hq1),
        mul_nonneg he (sub_nonneg.2 hp1), mul_nonneg hγ he]

theorem prod_upper (P Q κ e g w Wk W : ℝ) (hP0 : 0 ≤ P) (hκ : 0 ≤ κ) (he : 0 ≤ e)
    (hw : 0 ≤ w) (hWk : 0 ≤ Wk) (hW : 1 ≤ W) (hPW : P ≤ Wk) (hQW : Q + e ≤ W)
    (h1 : g ≤ P + κ * e * Wk) (h2 : w ≤ Q + e) :
    g * w ≤ P * Q + (κ + 1) * e * (Wk * W) := by
  have h := mul_le_mul h1 h2 hw (by positivity : 0 ≤ P + κ * e * Wk)
  have a0 : Wk ≤ Wk * W := le_mul_of_one_le_right hWk hW
  have a1 : P * e ≤ Wk * W * e := mul_le_mul_of_nonneg_right (hPW.trans a0) he
  have a2 : κ * e * Wk * (Q + e) ≤ κ * e * Wk * W :=
    mul_le_mul_of_nonneg_left hQW (by positivity)
  nlinarith [h, a1, a2]

theorem wl_bounds (F : Rounding) (m m' a wl : ℝ) (hmm : m ≤ m') (ha : F.add (m - m') a)
    (hw : F.exp a wl) : 0 ≤ wl ∧ wl ≤ 1 + F.ue + F.ηe := by
  obtain ⟨δ, hδ, rfl⟩ := ha
  obtain ⟨_, hwu, hw0⟩ := F.exp_bounds hw
  have hδ' := abs_le.mp hδ
  have hu1 := F.hu1
  have hx := mul_nonneg (sub_nonneg.2 hmm) (by linarith : (0:ℝ) ≤ 1 + δ)
  have he : Real.exp ((m - m') * (1 + δ)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have hue := F.hue
  refine ⟨hw0, ?_⟩
  nlinarith [mul_le_mul_of_nonneg_right he (by linarith : (0:ℝ) ≤ 1 + F.ue)]

theorem key_step (F : Rounding) (k : ℕ) (s m m' a wl g : ℝ) (hsm : s ≤ m) (hmm : m ≤ m')
    (hg : 0 ≤ g)
    (hlo : Real.exp ((s - m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) - ((k : ℝ) + 1) * F.ηe ≤ g)
    (hhi : g ≤ Real.exp ((s - m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
      + ((k : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1))
    (ha : F.add (m - m') a) (hw : F.exp a wl) :
    Real.exp ((s - m') * (1 + F.u)) * (1 - F.ue) ^ (k + 1 + 1) - (((k + 1 : ℕ) : ℝ) + 1) * F.ηe
        ≤ g * wl ∧
    g * wl ≤ Real.exp ((s - m') * (1 - F.u)) * (1 + F.ue) ^ (k + 1 + 1)
      + (((k + 1 : ℕ) : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1 + 1) := by
  obtain ⟨δ, hδ, rfl⟩ := ha
  obtain ⟨hwl, hwu, hw0⟩ := F.exp_bounds hw
  have hδ' := abs_le.mp hδ
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hk : (0:ℝ) ≤ (k:ℝ) := Nat.cast_nonneg k
  push_cast
  have hx := mul_nonneg (sub_nonneg.2 hmm) (by linarith : (0:ℝ) ≤ 1 + δ)
  have hx1 := mul_nonneg (sub_nonneg.2 hmm) (by linarith : (0:ℝ) ≤ F.u - δ)
  have hx2 := mul_nonneg (sub_nonneg.2 hmm) (by linarith : (0:ℝ) ≤ F.u + δ)
  have hy1 := mul_nonneg (sub_nonneg.2 hsm) (by linarith : (0:ℝ) ≤ 1 + F.u)
  have hy2 := mul_nonneg (sub_nonneg.2 hsm) (by linarith : (0:ℝ) ≤ 1 - F.u)
  have ea0 : 0 < Real.exp ((m - m') * (1 + δ)) := Real.exp_pos _
  have ea1 : Real.exp ((m - m') * (1 + δ)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  constructor
  · have hE1 : Real.exp ((s - m) * (1 + F.u)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
    have hpw0 : 0 ≤ (1 - F.ue) ^ (k + 1) := pow_nonneg (by linarith) _
    have hpw1 : (1 - F.ue) ^ (k + 1) ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have hp0 : 0 ≤ Real.exp ((s - m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) :=
      mul_nonneg (Real.exp_pos _).le hpw0
    have hp1 : Real.exp ((s - m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) ≤ 1 :=
      le_of_le_of_eq (mul_le_mul hE1 hpw1 hpw0 zero_le_one) (one_mul 1)
    have hq0 : 0 ≤ Real.exp ((m - m') * (1 + δ)) * (1 - F.ue) :=
      mul_nonneg ea0.le (by linarith)
    have hq1 : Real.exp ((m - m') * (1 + δ)) * (1 - F.ue) ≤ 1 :=
      le_of_le_of_eq (mul_le_mul ea1 (by linarith : 1 - F.ue ≤ 1) (by linarith) zero_le_one)
        (one_mul 1)
    have key := prod_lower _ _ (((k:ℝ) + 1) * F.ηe) F.ηe g wl hp0 hp1 hq0 hq1 (by positivity)
      hηe hg hw0 hlo hwl
    have htgt : Real.exp ((s - m') * (1 + F.u)) * (1 - F.ue) ^ (k + 1 + 1)
        ≤ (Real.exp ((s - m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1))
          * (Real.exp ((m - m') * (1 + δ)) * (1 - F.ue)) := by
      calc Real.exp ((s - m') * (1 + F.u)) * (1 - F.ue) ^ (k + 1 + 1)
          ≤ Real.exp ((s - m) * (1 + F.u) + (m - m') * (1 + δ)) * (1 - F.ue) ^ (k + 1 + 1) :=
            mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (by linarith))
              (pow_nonneg (by linarith) _)
        _ = _ := by rw [Real.exp_add]; ring
    linarith
  · have hE1 : Real.exp ((s - m) * (1 - F.u)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
    have hW1 : 1 ≤ 1 + F.ue + F.ηe := by linarith
    have hpw0 : 0 ≤ (1 + F.ue) ^ (k + 1) := pow_nonneg (by linarith) _
    have hpw1 : (1 + F.ue) ^ (k + 1) ≤ (1 + F.ue + F.ηe) ^ (k + 1) :=
      pow_le_pow_left₀ (by linarith) (by linarith) _
    have hP0 : 0 ≤ Real.exp ((s - m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1) :=
      mul_nonneg (Real.exp_pos _).le hpw0
    have hPW : Real.exp ((s - m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
        ≤ (1 + F.ue + F.ηe) ^ (k + 1) := (mul_le_of_le_one_left hpw0 hE1).trans hpw1
    have hQW : Real.exp ((m - m') * (1 + δ)) * (1 + F.ue) + F.ηe ≤ 1 + F.ue + F.ηe := by
      nlinarith [mul_le_mul_of_nonneg_right ea1 (by linarith : (0:ℝ) ≤ 1 + F.ue)]
    have key := prod_upper _ _ ((k:ℝ) + 1) F.ηe g wl _ _ hP0 (by positivity) hηe hw0
      (pow_nonneg (by linarith) _) hW1 hPW hQW hhi hwu
    have htgt : (Real.exp ((s - m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1))
          * (Real.exp ((m - m') * (1 + δ)) * (1 + F.ue))
        ≤ Real.exp ((s - m') * (1 - F.u)) * (1 + F.ue) ^ (k + 1 + 1) := by
      calc (Real.exp ((s - m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1))
          * (Real.exp ((m - m') * (1 + δ)) * (1 + F.ue))
          = Real.exp ((s - m) * (1 - F.u) + (m - m') * (1 + δ)) * (1 + F.ue) ^ (k + 1 + 1) := by
            rw [Real.exp_add]; ring
        _ ≤ _ := mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (by linarith))
              (pow_nonneg (by linarith) _)
    rw [pow_succ (1 + F.ue + F.ηe) (k + 1)]
    linarith

theorem feval_sum_err {E : Type*} (F : Rounding) (term : E → ℝ → Prop) (cf bf : E → ℝ)
    (hb : ∀ x, 0 ≤ bf x) :
    ∀ (t : Tree E) (w : ℝ), (∀ l ∈ t.leaves, ∃ x, l = [x]) →
    (∀ x ∈ t.flat, ∀ y, term x y → |y - cf x| ≤ bf x) →
    Tree.FEval (fun l y => ∃ x, l = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
    |w - (t.flat.map cf).sum| ≤ ((1 + F.u) ^ t.depth - 1) * (t.flat.map (fun x => |cf x|)).sum
        + (1 + F.u) ^ t.depth * (t.flat.map bf).sum ∧ t.depth + 1 ≤ t.flat.length := by
  intro t
  induction t with
  | leaf l =>
    intro w _ hterm h
    cases h with
    | leaf h =>
      obtain ⟨x, rfl, hx⟩ := h
      have := hterm x (by simp [Tree.flat]) w hx
      simp only [Tree.flat, Tree.depth, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
        pow_zero, sub_self, zero_mul, one_mul, add_zero, zero_add, List.length_cons,
        List.length_nil, le_refl, and_true]
      exact this
  | node l r ihl ihr =>
    intro w hl hterm h
    cases h with
    | @node _ _ a c' _ ha hc hadd =>
      obtain ⟨h1, d1⟩ := ihl a (fun b hb' => hl b (by simp [Tree.leaves, hb']))
        (fun x hx => hterm x (by simp [Tree.flat, hx])) ha
      obtain ⟨h2, d2⟩ := ihr c' (fun b hb' => hl b (by simp [Tree.leaves, hb']))
        (fun x hx => hterm x (by simp [Tree.flat, hx])) hc
      obtain ⟨δ, hδ, rfl⟩ := hadd
      have hu := F.hu
      have h1u : (1:ℝ) ≤ 1 + F.u := by linarith
      have hAl : 0 ≤ (l.flat.map (fun x => |cf x|)).sum :=
        sum_map_nonneg _ _ (fun x _ => abs_nonneg _)
      have hAr : 0 ≤ (r.flat.map (fun x => |cf x|)).sum :=
        sum_map_nonneg _ _ (fun x _ => abs_nonneg _)
      have hBl : 0 ≤ (l.flat.map bf).sum := sum_map_nonneg _ _ (fun x _ => hb x)
      have hBr : 0 ≤ (r.flat.map bf).sum := sum_map_nonneg _ _ (fun x _ => hb x)
      have hCl : |(l.flat.map cf).sum| ≤ (l.flat.map (fun x => |cf x|)).sum :=
        sum_abs_le _ _ _ (fun x _ => le_refl _)
      have hCr : |(r.flat.map cf).sum| ≤ (r.flat.map (fun x => |cf x|)).sum :=
        sum_abs_le _ _ _ (fun x _ => le_refl _)
      have pl : (1 + F.u) ^ l.depth ≤ (1 + F.u) ^ (max l.depth r.depth) :=
        pow_le_pow_right₀ h1u (le_max_left _ _)
      have pr : (1 + F.u) ^ r.depth ≤ (1 + F.u) ^ (max l.depth r.depth) :=
        pow_le_pow_right₀ h1u (le_max_right _ _)
      have h1' : |a - (l.flat.map cf).sum| ≤ ((1 + F.u) ^ (max l.depth r.depth) - 1)
          * (l.flat.map (fun x => |cf x|)).sum
          + (1 + F.u) ^ (max l.depth r.depth) * (l.flat.map bf).sum := by
        have := mul_le_mul_of_nonneg_right pl hAl
        have := mul_le_mul_of_nonneg_right pl hBl
        linarith
      have h2' : |c' - (r.flat.map cf).sum| ≤ ((1 + F.u) ^ (max l.depth r.depth) - 1)
          * (r.flat.map (fun x => |cf x|)).sum
          + (1 + F.u) ^ (max l.depth r.depth) * (r.flat.map bf).sum := by
        have := mul_le_mul_of_nonneg_right pr hAr
        have := mul_le_mul_of_nonneg_right pr hBr
        linarith
      have key := comb F.u δ a c' _ _ _ _ _ _ _ hu hδ h1' h2' hCl hCr
      refine ⟨?_, ?_⟩
      · simp only [Tree.flat, Tree.depth, List.map_append, List.sum_append, pow_succ]
        linarith
      · simp only [Tree.flat, Tree.depth, List.length_append]
        have := le_max_left l.depth r.depth
        have := le_max_right l.depth r.depth
        omega

theorem fsum_err {E : Type*} (F : Rounding) (D D₀ : ℕ) (term : E → ℝ → Prop) (cf bf : E → ℝ)
    (hb : ∀ x, 0 ≤ bf x) (A : List E) (w : ℝ) (hD : min D A.length ≤ D₀)
    (hterm : ∀ x ∈ A, ∀ y, term x y → |y - cf x| ≤ bf x) (h : fsum F D term A w) :
    |w - (A.map cf).sum| ≤ ((1 + F.u) ^ D₀ - 1) * (A.map (fun x => |cf x|)).sum
        + (1 + F.u) ^ D₀ * (A.map bf).sum := by
  obtain ⟨t, rfl, hl, hD', hE⟩ := h
  obtain ⟨h1, h2⟩ := feval_sum_err F term cf bf hb t w hl hterm hE
  have hd : t.depth ≤ D₀ := le_trans (le_min hD' (by omega)) hD
  have hu := F.hu
  have hp : (1 + F.u) ^ t.depth ≤ (1 + F.u) ^ D₀ := pow_le_pow_right₀ (by linarith) hd
  have hA : 0 ≤ (t.flat.map (fun x => |cf x|)).sum :=
    sum_map_nonneg _ _ (fun x _ => abs_nonneg _)
  have hB : 0 ≤ (t.flat.map bf).sum := sum_map_nonneg _ _ (fun x _ => hb x)
  have := mul_le_mul_of_nonneg_right hp hA
  have := mul_le_mul_of_nonneg_right hp hB
  linarith

theorem zip_lemma {R : (ℝ × ℝ) → ℝ → Prop} {A : List (ℝ × ℝ)} {E : List ℝ}
    (h : List.Forall₂ R A E) :
    ∃ B : List ((ℝ × ℝ) × ℝ), B.map Prod.fst = A ∧ B.map Prod.snd = E ∧
      E.zip (A.map Prod.snd) = B.map (fun b => (b.2, b.1.2)) ∧ ∀ b ∈ B, R b.1 b.2 := by
  induction h with
  | nil => exact ⟨[], by simp⟩
  | @cons a b l1 l2 hab _ ih =>
    obtain ⟨B, h1, h2, h3, h4⟩ := ih
    refine ⟨(a, b) :: B, by simp [h1], by simp [h2], ?_, ?_⟩
    · simp only [List.map_cons, List.zip_cons_cons, h3]
    · intro x hx
      rcases List.mem_cons.1 hx with rfl | hx
      · exact hab
      · exact h4 x hx

theorem leaf_inv (F : Rounding) (D D₀ : ℕ) (A : List (ℝ × ℝ)) (st : AState) (hA : A ≠ [])
    (hD : min D A.length ≤ D₀) (h : sblock F D A st) :
    ∃ B : List ((ℝ × ℝ) × ℝ), B ≠ [] ∧ B.map Prod.fst = A ∧
      st.m = lmax (B.map fun b => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (0 + 1) - (((0 : ℕ) : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (0 + 1)
          + (((0 : ℕ) : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (0 + 1)) ∧
      |st.d - (B.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * 0) - 1) * (B.map Prod.snd).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ 0 * (1 + F.u) ^ (D₀ + 2 * 0) ∧
      |st.o - (B.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * 0 + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ 0 * (1 + F.u) ^ (D₀ + 2 * 0) := by
  obtain ⟨hm, E, hF, hd, ho⟩ := h
  obtain ⟨B, rfl, rfl, hz, hR⟩ := zip_lemma hF
  have hB : B ≠ [] := by rintro rfl; simp at hA
  have hn : (1:ℝ) ≤ (B.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hη := F.hη
  have hK : ∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) - F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue)
          + F.ηe * (1 + F.ue + F.ηe) := by
    intro b hb
    obtain ⟨t, ht, he⟩ := hR b hb
    have hsm : b.1.1 ≤ st.m := by
      rw [hm]
      exact le_lmax (List.mem_map.2 ⟨b.1, List.mem_map.2 ⟨b, hb, rfl⟩, rfl⟩)
    obtain ⟨δ, hδ, rfl⟩ := ht
    obtain ⟨h1, h2, h3⟩ := F.exp_bounds he
    have hδ' := abs_le.mp hδ
    have hy1 := mul_nonneg (sub_nonneg.2 hsm) (by linarith : (0:ℝ) ≤ F.u - δ)
    have hy2 := mul_nonneg (sub_nonneg.2 hsm) (by linarith : (0:ℝ) ≤ F.u + δ)
    have e1 : Real.exp ((b.1.1 - st.m) * (1 + F.u)) ≤ Real.exp ((b.1.1 - st.m) * (1 + δ)) :=
      Real.exp_le_exp.2 (by linarith)
    have e2 : Real.exp ((b.1.1 - st.m) * (1 + δ)) ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) :=
      Real.exp_le_exp.2 (by linarith)
    have := mul_le_mul_of_nonneg_right e1 (by linarith : (0:ℝ) ≤ 1 - F.ue)
    have := mul_le_mul_of_nonneg_right e2 (by linarith : (0:ℝ) ≤ 1 + F.ue)
    have := mul_nonneg hηe (by linarith : (0:ℝ) ≤ F.ue + F.ηe)
    refine ⟨hsm, h3, by linarith, by linarith⟩
  have hSg : ∀ b ∈ B, 0 ≤ b.2 := fun b hb => (hK b hb).2.1
  refine ⟨B, hB, rfl, ?_, ?_, ?_, ?_⟩
  · rw [hm, List.map_map]; rfl
  · simpa using hK
  · have h := fsum_err F D D₀ (fun e y => y = e) (fun e => e) (fun _ => 0) (fun _ => le_refl _)
      (B.map Prod.snd) st.d (by simpa using hD) (by intro x _ y hy; simp [hy]) hd
    have e1 : ((B.map Prod.snd).map fun x => |x|) = B.map Prod.snd := by
      rw [List.map_map]
      apply List.map_congr_left
      intro b hb
      simp [abs_of_nonneg (hSg b hb)]
    have e0 : ((B.map Prod.snd).map fun _ => (0:ℝ)).sum = 0 := by
      apply List.sum_eq_zero
      intro x hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
      rfl
    have e2 : ((B.map Prod.snd).map fun e => e) = B.map Prod.snd := List.map_id' _
    rw [e1, e0, e2] at h
    simp only [mul_zero, add_zero, pow_zero, mul_one]
    have : 0 ≤ (3 * (B.length : ℝ) - 2) * F.η * (1 + F.u) ^ D₀ :=
      mul_nonneg (mul_nonneg (by linarith) hη) (pow_nonneg (by linarith) _)
    linarith
  · rw [hz] at ho
    have h := fsum_err F D D₀ (fun ev y => F.mul (ev.1 * ev.2) y) (fun ev => ev.1 * ev.2)
      (fun ev => F.u * |ev.1 * ev.2| + F.η)
      (fun _ => add_nonneg (mul_nonneg hu (abs_nonneg _)) hη)
      (B.map (fun b => (b.2, b.1.2))) st.o (by simpa using hD)
      (by intro x _ y hy; exact F.mul_err hy) ho
    have e1 : ((B.map (fun b : (ℝ × ℝ) × ℝ => (b.2, b.1.2))).map fun ev => |ev.1 * ev.2|)
        = B.map (fun b => b.2 * |b.1.2|) := by
      rw [List.map_map]
      apply List.map_congr_left
      intro b hb
      simp [abs_mul, abs_of_nonneg (hSg b hb)]
    have e2 : ((B.map (fun b : (ℝ × ℝ) × ℝ => (b.2, b.1.2))).map fun ev => ev.1 * ev.2)
        = B.map (fun b => b.2 * b.1.2) := by
      rw [List.map_map]; rfl
    have e3 := sum_affine (B.map (fun b : (ℝ × ℝ) × ℝ => (b.2, b.1.2)))
      (fun ev => |ev.1 * ev.2|) F.u F.η
    rw [e3, e1, e2] at h
    simp only [List.length_map] at h
    simp only [mul_zero, add_zero, pow_zero, mul_one, pow_succ]
    have hp : 0 ≤ (1 + F.u) ^ D₀ := pow_nonneg (by linarith) _
    have : 0 ≤ (2 * (B.length : ℝ) - 2) * F.η * (1 + F.u) ^ D₀ :=
      mul_nonneg (mul_nonneg (by linarith) hη) hp
    linarith

theorem half_inv (F : Rounding) (D₀ k : ℕ) (B : List ((ℝ × ℝ) × ℝ)) (L : AState)
    (m' a wl d1 o1 : ℝ) (hB : B ≠ [])
    (hK : ∀ b ∈ B, b.1.1 ≤ L.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - L.m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) - ((k : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - L.m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
          + ((k : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1))
    (hD : |L.d - (B.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * k) - 1) * (B.map Prod.snd).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (hO : |L.o - (B.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * k + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (hmm : L.m ≤ m') (ha : F.add (L.m - m') a) (hw : F.exp a wl)
    (hd1 : F.mul (L.d * wl) d1) (ho1 : F.mul (L.o * wl) o1) :
    (∀ b ∈ B, b.1.1 ≤ m' ∧ 0 ≤ b.2 * wl ∧
        Real.exp ((b.1.1 - m') * (1 + F.u)) * (1 - F.ue) ^ (k + 1 + 1)
          - (((k + 1 : ℕ) : ℝ) + 1) * F.ηe ≤ b.2 * wl ∧
        b.2 * wl ≤ Real.exp ((b.1.1 - m') * (1 - F.u)) * (1 + F.ue) ^ (k + 1 + 1)
          + (((k + 1 : ℕ) : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1 + 1)) ∧
    |d1 - wl * (B.map Prod.snd).sum| ≤
      ((1 + F.u) ^ (D₀ + 2 * k + 1) - 1) * (wl * (B.map Prod.snd).sum)
      + ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * k + 1) + F.η) ∧
    |o1 - wl * (B.map fun b => b.2 * b.1.2).sum| ≤
      ((1 + F.u) ^ (D₀ + 2 * k + 2) - 1) * (wl * (B.map fun b => b.2 * |b.1.2|).sum)
      + ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * k + 1) + F.η) := by
  obtain ⟨hwl0, hwlW⟩ := wl_bounds F L.m m' a wl hmm ha hw
  have hn : (1:ℝ) ≤ (B.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have hSg : 0 ≤ (B.map Prod.snd).sum := sum_map_nonneg _ _ (fun b hb => (hK b hb).2.1)
  have hCo : |(B.map fun b => b.2 * b.1.2).sum| ≤ (B.map fun b => b.2 * |b.1.2|).sum :=
    sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (hK b hb).2.1])
  have hW0 : 0 ≤ (1 + F.ue + F.ηe) ^ k := pow_nonneg (by linarith) _
  have hP0 : 0 ≤ (1 + F.u) ^ (D₀ + 2 * k) := pow_nonneg (by linarith) _
  have hJ0 : 0 ≤ (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k
      * (1 + F.u) ^ (D₀ + 2 * k) :=
    mul_nonneg (mul_nonneg (mul_nonneg (by linarith) hη) hW0) hP0
  have hJ : (1 + F.u) * (wl * ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k
      * (1 + F.u) ^ (D₀ + 2 * k))) ≤ (1 + F.u) * ((1 + F.ue + F.ηe)
      * ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hwlW hJ0) (by linarith)
  have e1 : (1 + F.u) ^ (D₀ + 2 * k + 1) = (1 + F.u) ^ (D₀ + 2 * k) * (1 + F.u) := by ring
  have e2 : (1 + F.u) ^ (D₀ + 2 * k + 2) = (1 + F.u) ^ (D₀ + 2 * k) * (1 + F.u) * (1 + F.u) := by
    ring
  have e3 : (1 + F.ue + F.ηe) ^ (k + 1) = (1 + F.ue + F.ηe) ^ k * (1 + F.ue + F.ηe) := by ring
  refine ⟨?_, ?_, ?_⟩
  · intro b hb
    obtain ⟨h1, h2, h3, h4⟩ := hK b hb
    obtain ⟨k1, k2⟩ := key_step F k b.1.1 L.m m' a wl b.2 h1 hmm h2 h3 h4 ha hw
    exact ⟨h1.trans hmm, mul_nonneg h2 hwl0, k1, k2⟩
  · obtain ⟨δ, e, hδ, he, rfl, -⟩ := hd1
    have h := half F.u F.η δ e wl L.d _ _ _ _ hu hwl0 hδ he hD (abs_of_nonneg hSg).le
    rw [e1, e3]
    linarith
  · obtain ⟨δ, e, hδ, he, rfl, -⟩ := ho1
    have h := half F.u F.η δ e wl L.o _ _ _ _ hu hwl0 hδ he hO hCo
    rw [e1] at h
    rw [e2, e1, e3]
    linarith

theorem merge_inv (F : Rounding) (D₀ k : ℕ) (B1 B2 : List ((ℝ × ℝ) × ℝ)) (L R st : AState)
    (hB1 : B1 ≠ []) (hB2 : B2 ≠ [])
    (h1 : L.m = lmax (B1.map fun b => b.1.1) ∧
      (∀ b ∈ B1, b.1.1 ≤ L.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - L.m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) - ((k : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - L.m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
          + ((k : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1)) ∧
      |L.d - (B1.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * k) - 1) * (B1.map Prod.snd).sum
        + (3 * (B1.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |L.o - (B1.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * k + 1) - 1) * (B1.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B1.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (h2 : R.m = lmax (B2.map fun b => b.1.1) ∧
      (∀ b ∈ B2, b.1.1 ≤ R.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - R.m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) - ((k : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - R.m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
          + ((k : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1)) ∧
      |R.d - (B2.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * k) - 1) * (B2.map Prod.snd).sum
        + (3 * (B2.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |R.o - (B2.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * k + 1) - 1) * (B2.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B2.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (hm : smerge F L R st) :
    ∃ B : List ((ℝ × ℝ) × ℝ), B ≠ [] ∧ B.map Prod.fst = B1.map Prod.fst ++ B2.map Prod.fst ∧
      st.m = lmax (B.map fun b => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1 + 1)
          - (((k + 1 : ℕ) : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1 + 1)
          + (((k + 1 : ℕ) : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1 + 1)) ∧
      |st.d - (B.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * (k + 1)) - 1) * (B.map Prod.snd).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * (k + 1)) ∧
      |st.o - (B.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * (k + 1) + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * (k + 1)) := by
  obtain ⟨a1, wl, a2, wr, d1, d2, o1, o2, hm', ha1, hwl, ha2, hwr, hd1, hd2, hd, ho1, ho2, ho⟩ := hm
  obtain ⟨m1, K1, D1, O1⟩ := h1
  obtain ⟨m2, K2, D2, O2⟩ := h2
  have hL : L.m ≤ st.m := by rw [hm']; exact le_max_left _ _
  have hR : R.m ≤ st.m := by rw [hm']; exact le_max_right _ _
  obtain ⟨wl0, -⟩ := wl_bounds F L.m st.m a1 wl hL ha1 hwl
  obtain ⟨wr0, -⟩ := wl_bounds F R.m st.m a2 wr hR ha2 hwr
  obtain ⟨KL, DL, OL⟩ := half_inv F D₀ k B1 L st.m a1 wl d1 o1 hB1 K1 D1 O1 hL ha1 hwl hd1 ho1
  obtain ⟨KR, DR, OR⟩ := half_inv F D₀ k B2 R st.m a2 wr d2 o2 hB2 K2 D2 O2 hR ha2 hwr hd2 ho2
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have hS1 : 0 ≤ (B1.map Prod.snd).sum := sum_map_nonneg _ _ (fun b hb => (K1 b hb).2.1)
  have hS2 : 0 ≤ (B2.map Prod.snd).sum := sum_map_nonneg _ _ (fun b hb => (K2 b hb).2.1)
  have hC1 : |(B1.map fun b => b.2 * b.1.2).sum| ≤ (B1.map fun b => b.2 * |b.1.2|).sum :=
    sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (K1 b hb).2.1])
  have hC2 : |(B2.map fun b => b.2 * b.1.2).sum| ≤ (B2.map fun b => b.2 * |b.1.2|).sum :=
    sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (K2 b hb).2.1])
  have s1 : ∀ (B : List ((ℝ × ℝ) × ℝ)) (w : ℝ),
      ((B.map fun b => (b.1, b.2 * w)).map Prod.snd).sum = w * (B.map Prod.snd).sum := by
    intro B w
    rw [List.map_map]
    exact sum_scale B Prod.snd w
  have s2 : ∀ (B : List ((ℝ × ℝ) × ℝ)) (w : ℝ),
      ((B.map fun b => (b.1, b.2 * w)).map fun b => b.2 * b.1.2).sum
        = w * (B.map fun b => b.2 * b.1.2).sum := by
    intro B w
    rw [List.map_map, ← sum_scale B (fun b => b.2 * b.1.2) w]
    congr 1
    apply List.map_congr_left
    intro b _
    simp only [Function.comp]
    ring
  have s3 : ∀ (B : List ((ℝ × ℝ) × ℝ)) (w : ℝ),
      ((B.map fun b => (b.1, b.2 * w)).map fun b => b.2 * |b.1.2|).sum
        = w * (B.map fun b => b.2 * |b.1.2|).sum := by
    intro B w
    rw [List.map_map, ← sum_scale B (fun b => b.2 * |b.1.2|) w]
    congr 1
    apply List.map_congr_left
    intro b _
    simp only [Function.comp]
    ring
  have s4 : ∀ (B : List ((ℝ × ℝ) × ℝ)) (w : ℝ),
      ((B.map fun b => (b.1, b.2 * w)).map fun b => b.1.1) = B.map fun b => b.1.1 := by
    intro B w
    rw [List.map_map]; rfl
  have hn1 : (1:ℝ) ≤ (B1.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB1
  have hn2 : (1:ℝ) ≤ (B2.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB2
  have hWP : 1 ≤ (1 + F.ue + F.ηe) ^ (k + 1) * (1 + F.u) ^ (D₀ + 2 * k + 1) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  have hjunk : F.η * (1 + F.u) * 1 ≤ F.η * (1 + F.u)
      * ((1 + F.ue + F.ηe) ^ (k + 1) * (1 + F.u) ^ (D₀ + 2 * k + 1)) :=
    mul_le_mul_of_nonneg_left hWP (mul_nonneg hη (by linarith))
  have e1 : (1 + F.u) ^ (D₀ + 2 * (k + 1)) = (1 + F.u) ^ (D₀ + 2 * k + 1) * (1 + F.u) := by ring
  have e2 : (1 + F.u) ^ (D₀ + 2 * (k + 1) + 1) = (1 + F.u) ^ (D₀ + 2 * k + 2) * (1 + F.u) := by
    ring
  refine ⟨B1.map (fun b => (b.1, b.2 * wl)) ++ B2.map (fun b => (b.1, b.2 * wr)), ?_, ?_, ?_, ?_,
    ?_, ?_⟩
  · simp [hB1]
  · simp only [List.map_append, List.map_map]
    rfl
  · rw [lmax_map_append (fun b : (ℝ × ℝ) × ℝ => b.1.1) (by simpa using hB1) (by simpa using hB2),
      s4, s4, ← m1, ← m2]
    exact hm'
  · intro b hb
    rcases List.mem_append.1 hb with h | h
    · obtain ⟨b', hb', rfl⟩ := List.mem_map.1 h
      exact KL b' hb'
    · obtain ⟨b', hb', rfl⟩ := List.mem_map.1 h
      exact KR b' hb'
  · obtain ⟨δ, hδ, hd'⟩ := hd
    have key := comb F.u δ d1 d2 _ _ _ _ _ _ _ hu hδ DL DR
      (abs_of_nonneg (mul_nonneg wl0 hS1)).le (abs_of_nonneg (mul_nonneg wr0 hS2)).le
    rw [hd', List.map_append, List.sum_append, s1, s1, List.length_append, List.length_map,
      List.length_map, e1]
    push_cast
    linarith
  · obtain ⟨δ, hδ, ho'⟩ := ho
    have key := comb F.u δ o1 o2 _ _ _ _ _ _ _ hu hδ OL OR
      (by rw [abs_mul, abs_of_nonneg wl0]; exact mul_le_mul_of_nonneg_left hC1 wl0)
      (by rw [abs_mul, abs_of_nonneg wr0]; exact mul_le_mul_of_nonneg_left hC2 wr0)
    rw [ho', List.map_append, List.sum_append, List.map_append, List.sum_append, s2, s2, s3, s3,
      List.length_append, List.length_map, List.length_map, e2, e1]
    push_cast
    linarith

theorem mono_inv (F : Rounding) (D₀ k k' : ℕ) (B : List ((ℝ × ℝ) × ℝ)) (st : AState)
    (hk : k ≤ k') (hB : B ≠ [])
    (h : st.m = lmax (B.map fun b => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) - ((k : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
          + ((k : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1)) ∧
      |st.d - (B.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * k) - 1) * (B.map Prod.snd).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |st.o - (B.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * k + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k)) :
    st.m = lmax (B.map fun b => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (k' + 1) - ((k' : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (k' + 1)
          + ((k' : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k' + 1)) ∧
      |st.d - (B.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * k') - 1) * (B.map Prod.snd).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k' * (1 + F.u) ^ (D₀ + 2 * k') ∧
      |st.o - (B.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * k' + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k' * (1 + F.u) ^ (D₀ + 2 * k') := by
  obtain ⟨hm, hK, hD, hO⟩ := h
  have hn : (1:ℝ) ≤ (B.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB
  have hu := F.hu
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hη := F.hη
  have hkr : (k:ℝ) ≤ (k':ℝ) := Nat.cast_le.2 hk
  have hk0 : (0:ℝ) ≤ (k:ℝ) := Nat.cast_nonneg k
  have hW1 : 1 ≤ 1 + F.ue + F.ηe := by linarith
  have hSg : 0 ≤ (B.map Prod.snd).sum := sum_map_nonneg _ _ (fun b hb => (hK b hb).2.1)
  have hA : 0 ≤ (B.map fun b => b.2 * |b.1.2|).sum :=
    sum_map_nonneg _ _ (fun b hb => mul_nonneg (hK b hb).2.1 (abs_nonneg _))
  have hc : 0 ≤ (3 * (B.length : ℝ) - 2) * F.η := mul_nonneg (by linarith) hη
  have q : (1 + F.ue + F.ηe) ^ k ≤ (1 + F.ue + F.ηe) ^ k' := pow_le_pow_right₀ hW1 hk
  have p : (1 + F.u) ^ (D₀ + 2 * k) ≤ (1 + F.u) ^ (D₀ + 2 * k') :=
    pow_le_pow_right₀ (by linarith) (by omega)
  have p1 : (1 + F.u) ^ (D₀ + 2 * k + 1) ≤ (1 + F.u) ^ (D₀ + 2 * k' + 1) :=
    pow_le_pow_right₀ (by linarith) (by omega)
  have hJ : (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k)
      ≤ (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k' * (1 + F.u) ^ (D₀ + 2 * k') :=
    mul_le_mul (mul_le_mul_of_nonneg_left q hc) p (pow_nonneg (by linarith) _)
      (mul_nonneg hc (pow_nonneg (by linarith) _))
  refine ⟨hm, ?_, ?_, ?_⟩
  · intro b hb
    obtain ⟨h1, h2, h3, h4⟩ := hK b hb
    refine ⟨h1, h2, ?_, ?_⟩
    · have pp : (1 - F.ue) ^ (k' + 1) ≤ (1 - F.ue) ^ (k + 1) :=
        pow_le_pow_of_le_one (by linarith) (by linarith) (by omega)
      have := mul_le_mul_of_nonneg_left pp (Real.exp_pos ((b.1.1 - st.m) * (1 + F.u))).le
      have := mul_le_mul_of_nonneg_right hkr hηe
      linarith
    · have pp : (1 + F.ue) ^ (k + 1) ≤ (1 + F.ue) ^ (k' + 1) :=
        pow_le_pow_right₀ (by linarith) (by omega)
      have := mul_le_mul_of_nonneg_left pp (Real.exp_pos ((b.1.1 - st.m) * (1 - F.u))).le
      have qq : (1 + F.ue + F.ηe) ^ (k + 1) ≤ (1 + F.ue + F.ηe) ^ (k' + 1) :=
        pow_le_pow_right₀ hW1 (by omega)
      have : ((k:ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1)
          ≤ ((k':ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k' + 1) :=
        mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) hηe) qq
          (pow_nonneg (by linarith) _) (mul_nonneg (by linarith) hηe)
      linarith
  · have := mul_le_mul_of_nonneg_right p hSg
    linarith
  · have := mul_le_mul_of_nonneg_right p1 hA
    linarith

theorem tree_inv (F : Rounding) (D D₀ : ℕ) :
    ∀ (t : Tree (ℝ × ℝ)) (st : AState), (∀ b ∈ t.leaves, b ≠ [] ∧ min D b.length ≤ D₀) →
    Tree.FEval (sblock F D) (smerge F) t st → ∀ k : ℕ, t.depth ≤ k →
    ∃ B : List ((ℝ × ℝ) × ℝ), B ≠ [] ∧ B.map Prod.fst = t.flat ∧
      st.m = lmax (B.map fun b => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (k + 1) - ((k : ℝ) + 1) * F.ηe ≤ b.2 ∧
        b.2 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (k + 1)
          + ((k : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (k + 1)) ∧
      |st.d - (B.map Prod.snd).sum| ≤ ((1 + F.u) ^ (D₀ + 2 * k) - 1) * (B.map Prod.snd).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |st.o - (B.map fun b => b.2 * b.1.2).sum| ≤
        ((1 + F.u) ^ (D₀ + 2 * k + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) := by
  intro t
  induction t with
  | leaf A =>
    intro st hl h k _
    cases h with
    | leaf h =>
      have hA := hl A (by simp [Tree.leaves])
      obtain ⟨B, hB, hBA, hP⟩ := leaf_inv F D D₀ A st hA.1 hA.2 h
      exact ⟨B, hB, hBA, mono_inv F D₀ 0 k B st (Nat.zero_le _) hB hP⟩
  | node l r ihl ihr =>
    intro st hl h k hk
    cases h with
    | @node _ _ sa sc _ hL hR hm =>
      simp only [Tree.depth] at hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have := le_max_left l.depth r.depth
      have := le_max_right l.depth r.depth
      obtain ⟨B1, hB1, e1, P1⟩ := ihl sa (fun b hb => hl b (by simp [Tree.leaves, hb])) hL k'
        (by omega)
      obtain ⟨B2, hB2, e2, P2⟩ := ihr sc (fun b hb => hl b (by simp [Tree.leaves, hb])) hR k'
        (by omega)
      obtain ⟨B, hB, hBA, hP⟩ := merge_inv F D₀ k' B1 B2 sa sc st hB1 hB2 P1 P2 hm
      exact ⟨B, hB, by rw [hBA, e1, e2]; rfl, hP⟩

theorem pow_bound (x : ℝ) (m : ℕ) (hx : 0 ≤ x) (hm : (m:ℝ) * x ≤ 1) :
    (1 + x) ^ m ≤ 1 + (m:ℝ) * x + ((m:ℝ) * x) ^ 2 := by
  have h1 : (1 + x) ^ m ≤ Real.exp x ^ m :=
    pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp x]) m
  rw [← Real.exp_nat_mul] at h1
  have h0 : 0 ≤ (m:ℝ) * x := by positivity
  have := Real.abs_exp_sub_one_sub_id_le (x := (m:ℝ) * x) (by rw [abs_of_nonneg h0]; exact hm)
  linarith [(abs_le.mp this).2]

theorem key_final (u ue ηe s M g : ℝ) (k : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hue1 : ue < 1)
    (hηe : 0 ≤ ηe) (hsM : s ≤ M) (huz : u * (M - s) ≤ 1 / 16)
    (hy : ((k:ℝ) + 1) * ue ≤ 1 / 16) (hW : (1 + ue + ηe) ^ (k + 1) ≤ 5 / 4)
    (hlo : Real.exp ((s - M) * (1 + u)) * (1 - ue) ^ (k + 1) - ((k : ℝ) + 1) * ηe ≤ g)
    (hhi : g ≤ Real.exp ((s - M) * (1 - u)) * (1 + ue) ^ (k + 1)
      + ((k : ℝ) + 1) * ηe * (1 + ue + ηe) ^ (k + 1)) :
    |g - Real.exp (s - M)| ≤ Real.exp (s - M) * ((23 / 20) * (u * (M - s))
        + (17 / 16) * (((k:ℝ) + 1) * ue)) + (5 / 4) * (((k:ℝ) + 1) * ηe) ∧
    Real.exp (s - M) * (15 / 16 - ((k:ℝ) + 1) * ue) - ((k:ℝ) + 1) * ηe ≤ g := by
  have hz : 0 ≤ u * (M - s) := mul_nonneg hu (by linarith)
  have hk : (0:ℝ) ≤ (k:ℝ) := Nat.cast_nonneg k
  have hP : 0 < Real.exp (s - M) := Real.exp_pos _
  have e1 : Real.exp ((s - M) * (1 - u)) = Real.exp (s - M) * Real.exp (u * (M - s)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : Real.exp ((s - M) * (1 + u)) = Real.exp (s - M) * Real.exp (-(u * (M - s))) := by
    rw [← Real.exp_add]; congr 1; ring
  have hEX : Real.exp (u * (M - s)) ≤ 1 + u * (M - s) + (u * (M - s)) ^ 2 := by
    have := Real.abs_exp_sub_one_sub_id_le (x := u * (M - s))
      (by rw [abs_of_nonneg hz]; linarith)
    linarith [(abs_le.mp this).2]
  have hEN : 1 - u * (M - s) ≤ Real.exp (-(u * (M - s))) := by
    linarith [Real.add_one_le_exp (-(u * (M - s)))]
  have hY := pow_bound ue (k + 1) hue (by push_cast; linarith)
  have hYl := one_add_mul_le_pow (show (-2:ℝ) ≤ -ue by linarith) (k + 1)
  push_cast at hY hYl
  have hYl' : 1 - ((k:ℝ) + 1) * ue ≤ (1 - ue) ^ (k + 1) := by
    have e : (1:ℝ) + -ue = 1 - ue := by ring
    rw [e] at hYl
    linarith
  clear hYl
  rw [e1] at hhi
  rw [e2] at hlo
  have hy0 : 0 ≤ ((k:ℝ) + 1) * ue := by positivity
  have hκ : 0 ≤ ((k:ℝ) + 1) * ηe := by positivity
  have hpw0 : 0 ≤ (1 + ue) ^ (k + 1) := pow_nonneg (by linarith) _
  have hpw1 : 0 ≤ (1 - ue) ^ (k + 1) := pow_nonneg (by linarith) _
  generalize Real.exp (u * (M - s)) = EX at *
  generalize Real.exp (-(u * (M - s))) = EN at *
  generalize (1 + ue) ^ (k + 1) = Y at *
  generalize (1 - ue) ^ (k + 1) = Yl at *
  generalize (1 + ue + ηe) ^ (k + 1) = Wp at *
  generalize Real.exp (s - M) = P at *
  generalize u * (M - s) = a at *
  generalize ((k:ℝ) + 1) * ue = y at *
  generalize ((k:ℝ) + 1) * ηe = κ at *
  have hEX' : EX ≤ 1 + (17 / 16) * a := by nlinarith
  have hY' : Y ≤ 1 + (17 / 16) * y := by nlinarith
  have hXY : EX * Y ≤ 1 + (23 / 20) * a + (17 / 16) * y := by
    have h1 := mul_le_mul hEX' hY' hpw0 (by linarith)
    have h2 := mul_le_mul_of_nonneg_left hy hz
    nlinarith
  have hNY : 1 - a - y ≤ EN * Yl := by
    have h1 := mul_le_mul hEN hYl' (by linarith) (by linarith : (0:ℝ) ≤ EN)
    linarith [mul_nonneg hz hy0]
  have hup := mul_le_mul_of_nonneg_left hXY hP.le
  have hlow := mul_le_mul_of_nonneg_left hNY hP.le
  have hWκ := mul_le_mul_of_nonneg_left hW hκ
  have hPa := mul_nonneg hP.le hz
  have hPy := mul_nonneg hP.le hy0
  have hPa' := mul_le_mul_of_nonneg_left huz hP.le
  constructor
  · rw [abs_le]
    constructor
    · nlinarith
    · nlinarith
  · nlinarith

theorem sum_lin2 {α : Type*} (l : List α) (f g : α → ℝ) (a b c : ℝ) :
    (l.map fun x => a * f x + b * g x + c).sum
      = a * (l.map f).sum + b * (l.map g).sum + (l.length : ℝ) * c := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih]
    push_cast
    ring

theorem sum_sub_abs_le {α : Type*} (l : List α) (f c h : α → ℝ)
    (H : ∀ x ∈ l, |f x - c x| ≤ h x) :
    |(l.map f).sum - (l.map c).sum| ≤ (l.map h).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := H a (by simp)
    have h2 := ih (fun x hx => H x (List.mem_cons_of_mem _ hx))
    have e : f a + (l.map f).sum - (c a + (l.map c).sum)
        = (f a - c a) + ((l.map f).sum - (l.map c).sum) := by ring
    rw [e]
    exact (abs_add_le _ _).trans (add_le_add h1 h2)

set_option maxHeartbeats 2000000 in
theorem final_scalar (u η n p y e2 f0 f1 J S Sg G1 N2 d o r A T xm Vm w : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hn : 1 ≤ n) (hnη : n * η ≤ u)
    (hp0 : 0 ≤ p) (hp : p ≤ 1 / 8) (hpp : p ^ 2 ≤ 3 * n * u * p) (hy : 0 ≤ y) (he2 : 0 ≤ e2)
    (hf0 : 0 ≤ f0) (hf01 : f0 ≤ f1 - u) (hf1 : f1 ≤ p + p ^ 2)
    (hJ0 : 0 ≤ J) (hJ : J ≤ (15 / 4) * (n * η))
    (hS : 1 ≤ S) (hSg1 : (7 / 8) * S ≤ Sg) (hSg2 : Sg ≤ (5 / 4) * S)
    (hA0 : 0 ≤ A) (hA : A ≤ Vm) (hr : |r| ≤ A) (hT0 : 0 ≤ T) (hxm : 0 ≤ xm)
    (A1 : |d - Sg| ≤ f0 * Sg + J)
    (A2 : |o - G1| ≤ f1 * N2 + J)
    (A3 : |G1 - r * Sg| ≤ S * ((23 / 20) * (u * xm) + (17 / 16) * (y * T)) + (5 / 2) * (e2 * Vm))
    (A4 : N2 ≤ A * Sg + S * ((23 / 20) * (n * u * Vm) + (17 / 8) * (y * T)) + (5 / 4) * (e2 * Vm))
    (hw : |w - o / d| ≤ u * |o / d| + η) :
    |w - r| ≤ p * (A + |r|) + 2 * (u * xm) + 2 * (y * T) + 64 * (n * u * p * Vm)
      + 8 * (n * η) * (1 + Vm) + 8 * (e2 * Vm) := by
  have hVm : 0 ≤ Vm := hA0.trans hA
  have hr0 := abs_nonneg r
  have hf1_0 : 0 ≤ f1 := by linarith
  have hp2 : p ^ 2 ≤ p / 8 := by nlinarith [mul_nonneg hp0 (sub_nonneg.2 hp)]
  have hf1a : f1 ≤ (9 / 8) * p := by linarith
  have hf1b : f1 ≤ 9 / 64 := by linarith
  have hf0a : f0 ≤ (9 / 8) * p := by linarith
  have hf0b : f0 ≤ 9 / 64 := by linarith
  have hJb : J ≤ 15 / 1024 := by linarith
  have hS0 : 0 ≤ S := by linarith
  have hSg0 : 0 ≤ Sg := by linarith
  have hn0 : 0 ≤ n := by linarith
  obtain ⟨A1a, A1b⟩ := abs_le.mp A1
  have hd : (11 / 15) * S ≤ d := by
    linarith [mul_nonneg hSg0 (sub_nonneg.2 hf0b)]
  have hd0 : 0 < d := by linarith
  have hd1 : 1 ≤ (15 / 11) * d := by linarith
  have hSd : S ≤ (15 / 11) * d := by linarith
  have hSgd : Sg ≤ d * (1 + (75 / 44) * f0 + (15 / 11) * J) := by
    linarith [mul_le_mul_of_nonneg_left hSg2 hf0, mul_le_mul_of_nonneg_left hSd hf0,
      mul_le_mul_of_nonneg_left hd1 hJ0]
  have ha1 : 0 ≤ u * xm := mul_nonneg hu0 hxm
  have ha2 : 0 ≤ y * T := mul_nonneg hy hT0
  have ha3 : 0 ≤ n * u * p * Vm := by positivity
  have ha4 : 0 ≤ n * η := by positivity
  have ha5 : 0 ≤ n * η * Vm := by positivity
  have ha6 : 0 ≤ e2 * Vm := by positivity
  have hppV : p ^ 2 * Vm ≤ 3 * (n * u * p * Vm) := by
    have := mul_le_mul_of_nonneg_right hpp hVm
    linarith
  have hM0 : 0 ≤ f1 * A + f0 * |r| := by positivity
  have hM1 : f1 * A + f0 * |r| ≤ p * (A + |r|) - u * |r| + 2 * (p ^ 2 * Vm) := by
    have h1 := mul_le_mul_of_nonneg_right hf1 hA0
    have h2 := mul_le_mul_of_nonneg_right (by linarith : f0 ≤ p + p ^ 2 - u) hr0
    have h3 := mul_le_mul_of_nonneg_left (by linarith : A + |r| ≤ 2 * Vm) (sq_nonneg p)
    linarith
  have hM2 : f1 * A + f0 * |r| ≤ (9 / 4) * (p * Vm) := by
    have h1 := mul_le_mul hf1a hA hA0 (by positivity : (0:ℝ) ≤ 9 / 8 * p)
    have h2 := mul_le_mul hf0a (hr.trans hA) hr0 (by positivity : (0:ℝ) ≤ 9 / 8 * p)
    linarith
  have hM3 : f1 * A + f0 * |r| ≤ (9 / 32) * Vm := by
    have := mul_le_mul_of_nonneg_right hp hVm
    linarith
  have P1 : (f1 * A + f0 * |r|) * Sg ≤ d * (p * (A + |r|) - u * |r| + 19 * (n * u * p * Vm)
      + (3 / 2) * (n * η * Vm)) := by
    have h1 := mul_le_mul_of_nonneg_left hSgd hM0
    have h2 : (f1 * A + f0 * |r|) * f0 ≤ (81 / 32) * (p ^ 2 * Vm) := by
      have := mul_le_mul hM2 hf0a hf0 (by positivity : (0:ℝ) ≤ 9 / 4 * (p * Vm))
      linarith
    have h3 : (f1 * A + f0 * |r|) * J ≤ (135 / 128) * (n * η * Vm) := by
      have := mul_le_mul hM3 hJ hJ0 (by positivity : (0:ℝ) ≤ 9 / 32 * Vm)
      linarith
    have h4 : (f1 * A + f0 * |r|) * (1 + (75 / 44) * f0 + (15 / 11) * J)
        ≤ p * (A + |r|) - u * |r| + 19 * (n * u * p * Vm) + (3 / 2) * (n * η * Vm) := by
      linarith
    have h5 := mul_le_mul_of_nonneg_left h4 hd0.le
    linarith
  have P2 : f1 * (S * ((23 / 20) * (n * u * Vm) + (17 / 8) * (y * T)) + (5 / 4) * (e2 * Vm))
      ≤ d * ((9 / 5) * (n * u * p * Vm) + (21 / 50) * (y * T) + (1 / 4) * (e2 * Vm)) := by
    have hnuV : 0 ≤ n * u * Vm := by positivity
    have h1 : f1 * ((23 / 20) * (n * u * Vm)) ≤ (207 / 160) * (n * u * p * Vm) := by
      have := mul_le_mul_of_nonneg_right hf1a hnuV
      linarith
    have h2 : f1 * ((17 / 8) * (y * T)) ≤ (153 / 512) * (y * T) := by
      have := mul_le_mul_of_nonneg_right hf1b ha2
      linarith
    have h3 : f1 * ((5 / 4) * (e2 * Vm)) ≤ (45 / 256) * (e2 * Vm) := by
      have := mul_le_mul_of_nonneg_right hf1b ha6
      linarith
    have h4 : f1 * ((23 / 20) * (n * u * Vm) + (17 / 8) * (y * T)) * S
        ≤ f1 * ((23 / 20) * (n * u * Vm) + (17 / 8) * (y * T)) * ((15 / 11) * d) :=
      mul_le_mul_of_nonneg_left hSd (by positivity)
    have h5 : (45 / 256) * (e2 * Vm) * 1 ≤ (45 / 256) * (e2 * Vm) * ((15 / 11) * d) :=
      mul_le_mul_of_nonneg_left hd1 (by positivity)
    have h6 := mul_le_mul_of_nonneg_left (add_le_add h1 h2) hd0.le
    have := mul_nonneg hd0.le ha2
    have := mul_nonneg hd0.le ha3
    have := mul_nonneg hd0.le ha6
    linarith
  have P3 : S * ((23 / 20) * (u * xm) + (17 / 16) * (y * T))
      ≤ d * ((157 / 100) * (u * xm) + (29 / 20) * (y * T)) := by
    have := mul_le_mul_of_nonneg_right hSd
      (by positivity : 0 ≤ (23 / 20) * (u * xm) + (17 / 16) * (y * T))
    have := mul_nonneg hd0.le ha1
    have := mul_nonneg hd0.le ha2
    linarith
  have P4 : (5 / 2) * (e2 * Vm) ≤ d * ((7 / 2) * (e2 * Vm)) := by
    have := mul_le_mul_of_nonneg_right hd1 ha6
    linarith
  have P5 : J * (1 + |r|) ≤ d * ((26 / 5) * (n * η) + (26 / 5) * (n * η * Vm)) := by
    have h1 : J * (1 + |r|) ≤ (15 / 4) * (n * η) * (1 + Vm) :=
      mul_le_mul hJ (by linarith) (by linarith) (by positivity)
    have h2 := mul_le_mul_of_nonneg_right hd1
      (by positivity : 0 ≤ (15 / 4) * (n * η) * (1 + Vm))
    have := mul_nonneg hd0.le ha4
    have := mul_nonneg hd0.le ha5
    linarith
  have B0 : |o - r * d| ≤ (f1 * A + f0 * |r|) * Sg
      + f1 * (S * ((23 / 20) * (n * u * Vm) + (17 / 8) * (y * T)) + (5 / 4) * (e2 * Vm))
      + S * ((23 / 20) * (u * xm) + (17 / 16) * (y * T)) + (5 / 2) * (e2 * Vm)
      + J * (1 + |r|) := by
    have h1 : |r * (Sg - d)| ≤ |r| * (f0 * Sg + J) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (by rw [abs_sub_comm]; exact A1) hr0
    have h2 := mul_le_mul_of_nonneg_left A4 hf1_0
    have e : o - r * d = (o - G1) + (G1 - r * Sg) + r * (Sg - d) := by ring
    rw [e]
    have := abs_add_le ((o - G1) + (G1 - r * Sg)) (r * (Sg - d))
    have := abs_add_le (o - G1) (G1 - r * Sg)
    linarith
  have hR : |o / d - r| ≤ p * (A + |r|) - u * |r| + (157 / 100) * (u * xm)
      + (187 / 100) * (y * T) + (104 / 5) * (n * u * p * Vm) + (26 / 5) * (n * η)
      + (67 / 10) * (n * η * Vm) + (15 / 4) * (e2 * Vm) := by
    have e : o / d - r = (o - r * d) / d := by field_simp
    rw [e, abs_div, abs_of_pos hd0, div_le_iff₀ hd0]
    linarith
  have hod : |o / d| ≤ |r| + |o / d - r| := by
    have := abs_add_le (o / d - r) r
    simp only [sub_add_cancel] at this
    linarith
  have hfin : |w - r| ≤ |w - o / d| + |o / d - r| := by
    have := abs_add_le (w - o / d) (o / d - r)
    simp only [sub_add_sub_cancel] at this
    exact this
  have hmain : 0 ≤ p * (A + |r|) := by positivity
  have h2a : u * (p * (A + |r|)) ≤ 2 * (n * u * p * Vm) := by
    have h1 := mul_le_mul_of_nonneg_left (by linarith : A + |r| ≤ 2 * Vm) (mul_nonneg hu0 hp0)
    have h2 := mul_le_mul_of_nonneg_right hn (by positivity : 0 ≤ u * p * Vm)
    linarith
  have h3 : u * |o / d - r| ≤ u * (p * (A + |r|) - u * |r| + (157 / 100) * (u * xm)
      + (187 / 100) * (y * T) + (104 / 5) * (n * u * p * Vm) + (26 / 5) * (n * η)
      + (67 / 10) * (n * η * Vm) + (15 / 4) * (e2 * Vm)) := mul_le_mul_of_nonneg_left hR hu0
  have h4 : u * ((157 / 100) * (u * xm)
      + (187 / 100) * (y * T) + (104 / 5) * (n * u * p * Vm) + (26 / 5) * (n * η)
      + (67 / 10) * (n * η * Vm) + (15 / 4) * (e2 * Vm)) ≤ (1 / 256) * ((157 / 100) * (u * xm)
      + (187 / 100) * (y * T) + (104 / 5) * (n * u * p * Vm) + (26 / 5) * (n * η)
      + (67 / 10) * (n * η * Vm) + (15 / 4) * (e2 * Vm)) :=
    mul_le_mul_of_nonneg_right hu (by linarith)
  have h5 : 0 ≤ u * (u * |r|) := mul_nonneg hu0 (mul_nonneg hu0 hr0)
  have h6 : η * 1 ≤ η * n := mul_le_mul_of_nonneg_left hn hη
  have h7 := mul_le_mul_of_nonneg_left hod hu0
  linarith

set_option maxHeartbeats 1000000 in
theorem final_list (B : List ((ℝ × ℝ) × ℝ)) (qf : (ℝ × ℝ) × ℝ → ℝ)
    (S M r A T xm Vm u y γ γL : ℝ)
    (hu : 0 ≤ u) (hy0 : 0 ≤ y) (hγ : 0 ≤ γ) (hS : 1 ≤ S)
    (hq0 : ∀ b ∈ B, 0 ≤ qf b) (hq1 : (B.map qf).sum = 1)
    (hr : r = (B.map fun b => qf b * b.1.2).sum)
    (hA : A = (B.map fun b => qf b * |b.1.2|).sum)
    (hT : T = (B.map fun b => qf b * |b.1.2 - r|).sum)
    (hxm : xm = (B.map fun b => qf b * |b.1.1 - M| * |b.1.2 - r|).sum)
    (hV : ∀ b ∈ B, |b.1.2| ≤ Vm)
    (hK : ∀ b ∈ B, b.1.1 ≤ M ∧ S * qf b * (M - b.1.1) ≤ 1 ∧ u * (M - b.1.1) ≤ 1 / 16 ∧
      |b.2 - S * qf b| ≤ S * qf b * ((23 / 20) * (u * (M - b.1.1)) + (17 / 16) * y) + γ ∧
      S * qf b * (15 / 16 - y) - γL ≤ b.2) :
    (0 ≤ A ∧ A ≤ Vm ∧ |r| ≤ A ∧ 0 ≤ T ∧ 0 ≤ xm) ∧
    S * (15 / 16 - y) - (B.length : ℝ) * γL ≤ (B.map Prod.snd).sum ∧
    (B.map Prod.snd).sum ≤ S * (1 + 23 / 320 + (17 / 16) * y) + (B.length : ℝ) * γ ∧
    |(B.map fun b => b.2 * b.1.2).sum - r * (B.map Prod.snd).sum|
      ≤ S * ((23 / 20) * (u * xm) + (17 / 16) * (y * T)) + (B.length : ℝ) * (γ * (2 * Vm)) ∧
    (B.map fun b => b.2 * |b.1.2|).sum ≤ A * (B.map Prod.snd).sum
      + ((17 / 8) * (S * (y * T)) + (B.length : ℝ) * ((23 / 20) * (u * Vm) + γ * Vm)) := by
  have hS0 : 0 ≤ S := by linarith
  have hA0 : 0 ≤ A := by
    rw [hA]; exact sum_map_nonneg _ _ (fun b hb => mul_nonneg (hq0 b hb) (abs_nonneg _))
  have hAV : A ≤ Vm := by
    have l : (B.map fun b => qf b * |b.1.2|).sum ≤ (B.map fun b => qf b * Vm).sum :=
      List.sum_le_sum (fun b hb => mul_le_mul_of_nonneg_left (hV b hb) (hq0 b hb))
    rw [sum_scale B qf Vm, hq1] at l
    rw [hA]; linarith
  have hrA : |r| ≤ A := by
    rw [hr, hA]
    exact sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (hq0 b hb)])
  have hT0 : 0 ≤ T := by
    rw [hT]; exact sum_map_nonneg _ _ (fun b hb => mul_nonneg (hq0 b hb) (abs_nonneg _))
  have hxm0 : 0 ≤ xm := by
    rw [hxm]
    exact sum_map_nonneg _ _ (fun b hb =>
      mul_nonneg (mul_nonneg (hq0 b hb) (abs_nonneg _)) (abs_nonneg _))
  have hVm0 : 0 ≤ Vm := hA0.trans hAV
  have hTA : A ≤ T + |r| := by
    have e := sum_lin2 B (fun b => qf b * |b.1.2 - r|) qf 1 |r| 0
    have l : (B.map fun b => qf b * |b.1.2|).sum
        ≤ (B.map fun b => 1 * (qf b * |b.1.2 - r|) + |r| * qf b + 0).sum :=
      List.sum_le_sum (fun b hb => by
        have h : |b.1.2| ≤ |b.1.2 - r| + |r| := by
          have := abs_add_le (b.1.2 - r) r
          simp only [sub_add_cancel] at this
          exact this
        have := mul_le_mul_of_nonneg_left h (hq0 b hb)
        linarith)
    rw [e, hq1, ← hT, ← hA] at l
    linarith
  have hw : ∀ b ∈ B, |(|b.1.2| - A)| ≤ Vm ∧ |(|b.1.2| - A)| ≤ |b.1.2 - r| + T := by
    intro b hb
    have h1 := hV b hb
    have h2 := abs_nonneg b.1.2
    have h3 := abs_sub_abs_le_abs_sub b.1.2 r
    have h4 := abs_sub_abs_le_abs_sub r b.1.2
    rw [abs_sub_comm r b.1.2] at h4
    constructor
    · rw [abs_le]; constructor <;> linarith
    · rw [abs_le]; constructor <;> linarith
  refine ⟨⟨hA0, hAV, hrA, hT0, hxm0⟩, ?_, ?_, ?_, ?_⟩
  · have e := sum_lin2 B qf qf (S * (15 / 16 - y)) 0 (-γL)
    have l : (B.map fun b => S * (15 / 16 - y) * qf b + 0 * qf b + -γL).sum
        ≤ (B.map Prod.snd).sum :=
      List.sum_le_sum (fun b hb => by
        have := (hK b hb).2.2.2.2
        linarith)
    rw [e, hq1] at l
    linarith
  · have e := sum_lin2 B qf qf (S * (1 + 23 / 320 + (17 / 16) * y)) 0 γ
    have l : (B.map Prod.snd).sum
        ≤ (B.map fun b => S * (1 + 23 / 320 + (17 / 16) * y) * qf b + 0 * qf b + γ).sum :=
      List.sum_le_sum (fun b hb => by
        obtain ⟨h1, h2, h3, h4, h5⟩ := hK b hb
        have := mul_le_mul_of_nonneg_left h3 (mul_nonneg hS0 (hq0 b hb))
        have := (abs_le.mp h4).2
        linarith)
    rw [e, hq1] at l
    linarith
  · have key := sum_sub_abs_le B (fun b => b.2 * (b.1.2 - r)) (fun b => S * qf b * (b.1.2 - r))
      (fun b => (S * (23 / 20) * u) * (qf b * |b.1.1 - M| * |b.1.2 - r|)
        + (S * (17 / 16) * y) * (qf b * |b.1.2 - r|) + γ * (2 * Vm))
      (fun b hb => by
        obtain ⟨h1, h2, h3, h4, h5⟩ := hK b hb
        have e : b.2 * (b.1.2 - r) - S * qf b * (b.1.2 - r)
            = (b.2 - S * qf b) * (b.1.2 - r) := by ring
        rw [e, abs_mul]
        have hsM : |b.1.1 - M| = M - b.1.1 := by
          rw [abs_sub_comm]; exact abs_of_nonneg (by linarith)
        rw [hsM]
        have hvr : |b.1.2 - r| ≤ 2 * Vm := by
          have := abs_sub b.1.2 r
          have := hV b hb
          linarith
        have := mul_le_mul_of_nonneg_right h4 (abs_nonneg (b.1.2 - r))
        have := mul_le_mul_of_nonneg_left hvr hγ
        linarith)
    have ef : (B.map fun b => b.2 * (b.1.2 - r)).sum
        = (B.map fun b => b.2 * b.1.2).sum - r * (B.map Prod.snd).sum := by
      have := sum_lin2 B (fun b => b.2 * b.1.2) Prod.snd 1 (-r) 0
      have e2 : (B.map fun b => b.2 * (b.1.2 - r))
          = B.map (fun b => 1 * (b.2 * b.1.2) + (-r) * b.2 + 0) :=
        List.map_congr_left (fun b _ => by ring)
      rw [e2, this]; ring
    have ec : (B.map fun b => S * qf b * (b.1.2 - r)).sum = 0 := by
      have := sum_lin2 B (fun b => qf b * b.1.2) qf S (-(S * r)) 0
      have e2 : (B.map fun b => S * qf b * (b.1.2 - r))
          = B.map (fun b => S * (qf b * b.1.2) + (-(S * r)) * qf b + 0) :=
        List.map_congr_left (fun b _ => by ring)
      rw [e2, this, ← hr, hq1]; ring
    have eh := sum_lin2 B (fun b => qf b * |b.1.1 - M| * |b.1.2 - r|)
      (fun b => qf b * |b.1.2 - r|) (S * (23 / 20) * u) (S * (17 / 16) * y) (γ * (2 * Vm))
    rw [ef, ec, eh, ← hxm, ← hT, sub_zero] at key
    linarith
  · have key := sum_sub_abs_le B (fun b => b.2 * (|b.1.2| - A))
      (fun b => S * qf b * (|b.1.2| - A))
      (fun b => (S * (17 / 16) * y) * (qf b * |b.1.2 - r|) + (S * (17 / 16) * y * T) * qf b
        + ((23 / 20) * (u * Vm) + γ * Vm))
      (fun b hb => by
        obtain ⟨h1, h2, h3, h4, h5⟩ := hK b hb
        obtain ⟨w1, w2⟩ := hw b hb
        have e : b.2 * (|b.1.2| - A) - S * qf b * (|b.1.2| - A)
            = (b.2 - S * qf b) * (|b.1.2| - A) := by ring
        rw [e, abs_mul]
        have hSq : 0 ≤ S * qf b := mul_nonneg hS0 (hq0 b hb)
        have t0 := mul_le_mul_of_nonneg_right h4 (abs_nonneg (|b.1.2| - A))
        have t1 := mul_le_mul_of_nonneg_left
          (mul_le_mul h2 w1 (abs_nonneg _) zero_le_one) hu
        have t2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left w2 hSq) hy0
        have t3 := mul_le_mul_of_nonneg_left w1 hγ
        linarith)
    have ef : (B.map fun b => b.2 * (|b.1.2| - A)).sum
        = (B.map fun b => b.2 * |b.1.2|).sum - A * (B.map Prod.snd).sum := by
      have := sum_lin2 B (fun b => b.2 * |b.1.2|) Prod.snd 1 (-A) 0
      have e2 : (B.map fun b => b.2 * (|b.1.2| - A))
          = B.map (fun b => 1 * (b.2 * |b.1.2|) + (-A) * b.2 + 0) :=
        List.map_congr_left (fun b _ => by ring)
      rw [e2, this]; ring
    have ec : (B.map fun b => S * qf b * (|b.1.2| - A)).sum = 0 := by
      have := sum_lin2 B (fun b => qf b * |b.1.2|) qf S (-(S * A)) 0
      have e2 : (B.map fun b => S * qf b * (|b.1.2| - A))
          = B.map (fun b => S * (qf b * |b.1.2|) + (-(S * A)) * qf b + 0) :=
        List.map_congr_left (fun b _ => by ring)
      rw [e2, this, ← hA, hq1]; ring
    have eh := sum_lin2 B (fun b => qf b * |b.1.2 - r|) qf (S * (17 / 16) * y)
      (S * (17 / 16) * y * T) ((23 / 20) * (u * Vm) + γ * Vm)
    rw [ef, ec, eh, ← hT, hq1, sub_zero] at key
    have := (abs_le.mp key).2
    linarith

theorem depth_lt : ∀ t : Tree (ℝ × ℝ), (∀ b ∈ t.leaves, b ≠ []) →
    t.depth + 1 ≤ t.flat.length ∧ ∀ b ∈ t.leaves, b.length ≤ t.flat.length := by
  intro t
  induction t with
  | leaf A =>
    intro h
    have hA := h A (by simp [Tree.leaves])
    have := List.length_pos_iff.mpr hA
    refine ⟨by simp only [Tree.depth, Tree.flat]; omega, ?_⟩
    intro b hb
    simp only [Tree.leaves, List.mem_singleton] at hb
    simp [Tree.flat, hb]
  | node l r ihl ihr =>
    intro h
    obtain ⟨h1, h2⟩ := ihl (fun b hb => h b (by simp [Tree.leaves, hb]))
    obtain ⟨h3, h4⟩ := ihr (fun b hb => h b (by simp [Tree.leaves, hb]))
    refine ⟨?_, ?_⟩
    · simp only [Tree.depth, Tree.flat, List.length_append]
      have := max_le (a := l.depth) (b := r.depth) (c := l.depth + r.depth) (by omega) (by omega)
      omega
    · intro b hb
      simp only [Tree.leaves, List.mem_append] at hb
      simp only [Tree.flat, List.length_append]
      rcases hb with hb | hb
      · have := h2 b hb; omega
      · have := h4 b hb; omega


-- T2.2 by hand (night of 29-30 Nov): the invariant of the loop's proved attention bound, with one
-- count of merges per element (its block's depth so far) in place of one count for the subtree,
-- and the relative errors of the two sums as sums over the elements with their own exponents.

theorem sum_step {α : Type*} (B : List α) (f : α → ℝ) (e : α → ℕ) (u : ℝ) :
    (1 + u) * (B.map fun b => f b * ((1 + u) ^ e b - 1)).sum + u * (B.map f).sum =
      (B.map fun b => f b * ((1 + u) ^ (e b + 1) - 1)).sum := by
  induction B with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [← ih]
    ring

theorem half2 (u η δ e wl X C Aa R J : ℝ) (hu : 0 ≤ u) (hwl : 0 ≤ wl) (hδ : |δ| ≤ u)
    (he : |e| ≤ η) (h : |X - C| ≤ R + J) (hC : |C| ≤ Aa) :
    |X * wl * (1 + δ) + e - wl * C| ≤
      (1 + u) * (wl * R) + u * (wl * Aa) + (1 + u) * (wl * J) + η := by
  obtain ⟨h1a, h1b⟩ := abs_le.mp h
  obtain ⟨c1a, c1b⟩ := abs_le.mp hC
  have hs : |X| ≤ R + J + Aa := by
    rw [abs_le]; constructor <;> linarith
  have hp : |δ * X| ≤ u * (R + J + Aa) := by
    rw [abs_mul]; exact mul_le_mul hδ hs (abs_nonneg _) hu
  obtain ⟨hpa, hpb⟩ := abs_le.mp hp
  have hq : |(X - C) + δ * X| ≤ (1 + u) * (R + J) + u * Aa := by
    rw [abs_le]; constructor <;> linarith
  have hw : |wl * ((X - C) + δ * X)| ≤ wl * ((1 + u) * (R + J) + u * Aa) := by
    rw [abs_mul, abs_of_nonneg hwl]; exact mul_le_mul_of_nonneg_left hq hwl
  have e2 : X * wl * (1 + δ) + e - wl * C = wl * ((X - C) + δ * X) + e := by ring
  rw [e2]
  calc |wl * ((X - C) + δ * X) + e| ≤ wl * ((1 + u) * (R + J) + u * Aa) + η :=
        (abs_add_le _ _).trans (add_le_add hw he)
    _ = _ := by ring

theorem comb2 (u δ x1 x2 c1 c2 a1 a2 R1 R2 j1 j2 : ℝ) (hu : 0 ≤ u) (hδ : |δ| ≤ u)
    (h1 : |x1 - c1| ≤ R1 + j1) (h2 : |x2 - c2| ≤ R2 + j2)
    (hc1 : |c1| ≤ a1) (hc2 : |c2| ≤ a2) :
    |(x1 + x2) * (1 + δ) - (c1 + c2)| ≤
      (1 + u) * (R1 + R2) + u * (a1 + a2) + (1 + u) * (j1 + j2) := by
  obtain ⟨h1a, h1b⟩ := abs_le.mp h1
  obtain ⟨h2a, h2b⟩ := abs_le.mp h2
  obtain ⟨c1a, c1b⟩ := abs_le.mp hc1
  obtain ⟨c2a, c2b⟩ := abs_le.mp hc2
  have hs : |x1 + x2| ≤ (R1 + j1) + (R2 + j2) + a1 + a2 := by
    rw [abs_le]; constructor <;> linarith
  have hp : |δ * (x1 + x2)| ≤ u * ((R1 + j1) + (R2 + j2) + a1 + a2) := by
    rw [abs_mul]; exact mul_le_mul hδ hs (abs_nonneg _) hu
  obtain ⟨hpa, hpb⟩ := abs_le.mp hp
  have e : (x1 + x2) * (1 + δ) - (c1 + c2) = (x1 - c1) + (x2 - c2) + δ * (x1 + x2) := by ring
  rw [e, abs_le]; constructor <;> nlinarith

theorem admass_shift (g : ℝ × ℝ → ℝ) :
    ∀ (t : Tree (ℝ × ℝ)) (k : ℕ),
      admass g t (k + 1) = admass g t k + (t.flat.map fun e => Real.exp e.1 * g e).sum
  | Tree.leaf b, k => by
    simp only [admass, Tree.flat]
    push_cast
    ring
  | Tree.node l r, k => by
    simp only [admass, Tree.flat, List.map_append, List.sum_append]
    rw [admass_shift g l (k + 1), admass_shift g r (k + 1)]
    ring

theorem half_inv2 (F : Rounding) (D₀ k : ℕ) (B : List ((ℝ × ℝ) × ℝ × ℕ)) (L : AState)
    (m' a wl d1 o1 : ℝ) (hB : B ≠ [])
    (hK : ∀ b ∈ B, b.1.1 ≤ L.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - L.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - L.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1))
    (hD : |L.d - (B.map fun b => b.2.1).sum| ≤
        (B.map fun b => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (hO : |L.o - (B.map fun b => b.2.1 * b.1.2).sum| ≤
        (B.map fun b => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (hmm : L.m ≤ m') (ha : F.add (L.m - m') a) (hw : F.exp a wl)
    (hd1 : F.mul (L.d * wl) d1) (ho1 : F.mul (L.o * wl) o1) :
    (∀ b ∈ B, b.1.1 ≤ m' ∧ 0 ≤ b.2.1 * wl ∧
        Real.exp ((b.1.1 - m') * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1 + 1)
          - (((b.2.2 + 1 : ℕ) : ℝ) + 1) * F.ηe ≤ b.2.1 * wl ∧
        b.2.1 * wl ≤ Real.exp ((b.1.1 - m') * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1 + 1)
          + (((b.2.2 + 1 : ℕ) : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1 + 1)) ∧
    |d1 - wl * (B.map fun b => b.2.1).sum| ≤
      wl * (B.map fun b => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
      + ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * k + 1) + F.η) ∧
    |o1 - wl * (B.map fun b => b.2.1 * b.1.2).sum| ≤
      wl * (B.map fun b => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1 + 1) - 1)).sum
      + ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * k + 1) + F.η) := by
  obtain ⟨hwl0, hwlW⟩ := wl_bounds F L.m m' a wl hmm ha hw
  have hn : (1:ℝ) ≤ (B.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have hSg : 0 ≤ (B.map fun b => b.2.1).sum := sum_map_nonneg _ _ (fun b hb => (hK b hb).2.1)
  have hCo : |(B.map fun b => b.2.1 * b.1.2).sum| ≤ (B.map fun b => b.2.1 * |b.1.2|).sum :=
    sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (hK b hb).2.1])
  have hW0 : 0 ≤ (1 + F.ue + F.ηe) ^ k := pow_nonneg (by linarith) _
  have hP0 : 0 ≤ (1 + F.u) ^ (D₀ + 2 * k) := pow_nonneg (by linarith) _
  have hJ0 : 0 ≤ (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k
      * (1 + F.u) ^ (D₀ + 2 * k) :=
    mul_nonneg (mul_nonneg (mul_nonneg (by linarith) hη) hW0) hP0
  have hJ : (1 + F.u) * (wl * ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k
      * (1 + F.u) ^ (D₀ + 2 * k))) ≤ (1 + F.u) * ((1 + F.ue + F.ηe)
      * ((3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hwlW hJ0) (by linarith)
  have e1 : (1 + F.u) ^ (D₀ + 2 * k + 1) = (1 + F.u) ^ (D₀ + 2 * k) * (1 + F.u) := by ring
  have e3 : (1 + F.ue + F.ηe) ^ (k + 1) = (1 + F.ue + F.ηe) ^ k * (1 + F.ue + F.ηe) := by ring
  have sd : (1 + F.u) * (B.map fun b => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
      + F.u * (B.map fun b => b.2.1).sum
      = (B.map fun b => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum :=
    sum_step B (fun b => b.2.1) (fun b => D₀ + 2 * b.2.2) F.u
  have so : (1 + F.u) * (B.map fun b => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
      + F.u * (B.map fun b => b.2.1 * |b.1.2|).sum
      = (B.map fun b => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1 + 1) - 1)).sum :=
    sum_step B (fun b => b.2.1 * |b.1.2|) (fun b => D₀ + 2 * b.2.2 + 1) F.u
  refine ⟨?_, ?_, ?_⟩
  · intro b hb
    obtain ⟨h1, h2, h3, h4⟩ := hK b hb
    obtain ⟨k1, k2⟩ := key_step F b.2.2 b.1.1 L.m m' a wl b.2.1 h1 hmm h2 h3 h4 ha hw
    exact ⟨h1.trans hmm, mul_nonneg h2 hwl0, k1, k2⟩
  · obtain ⟨δ, e, hδ, he, rfl, -⟩ := hd1
    have h := half2 F.u F.η δ e wl L.d _ _ _ _ hu hwl0 hδ he hD (abs_of_nonneg hSg).le
    have sd' := congrArg (fun z => wl * z) sd
    rw [e1, e3]
    nlinarith [h, hJ, sd']
  · obtain ⟨δ, e, hδ, he, rfl, -⟩ := ho1
    have h := half2 F.u F.η δ e wl L.o _ _ _ _ hu hwl0 hδ he hO hCo
    have so' := congrArg (fun z => wl * z) so
    rw [e1, e3]
    nlinarith [h, hJ, so']

theorem merge_inv2 (F : Rounding) (D₀ k : ℕ) (B1 B2 : List ((ℝ × ℝ) × ℝ × ℕ)) (L R st : AState)
    (hB1 : B1 ≠ []) (hB2 : B2 ≠ [])
    (h1 : L.m = lmax (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) ∧
      (∀ b ∈ B1, b.1.1 ≤ L.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - L.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - L.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1)) ∧
      |L.d - (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        + (3 * (B1.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |L.o - (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B1.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (h2 : R.m = lmax (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) ∧
      (∀ b ∈ B2, b.1.1 ≤ R.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - R.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - R.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1)) ∧
      |R.d - (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        + (3 * (B2.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |R.o - (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B2.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k))
    (hm : smerge F L R st) :
    ∃ wl wr : ℝ,
      st.m = lmax (((B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
        (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1))).map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) ∧
      (∀ b ∈ (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1)),
        b.1.1 ≤ st.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1)) ∧
      |st.d - (((B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1))).map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (((B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1))).map
            fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        + (3 * ((B1.length : ℝ) + (B2.length : ℝ)) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * (k + 1)) ∧
      |st.o - (((B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1))).map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (((B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1))).map
            fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        + (3 * ((B1.length : ℝ) + (B2.length : ℝ)) - 2) * F.η * (1 + F.ue + F.ηe) ^ (k + 1)
          * (1 + F.u) ^ (D₀ + 2 * (k + 1)) := by
  obtain ⟨a1, wl, a2, wr, d1, d2, o1, o2, hm', ha1, hwl, ha2, hwr, hd1, hd2, hd, ho1, ho2, ho⟩ := hm
  obtain ⟨m1, K1, D1, O1⟩ := h1
  obtain ⟨m2, K2, D2, O2⟩ := h2
  have hL : L.m ≤ st.m := by rw [hm']; exact le_max_left _ _
  have hR : R.m ≤ st.m := by rw [hm']; exact le_max_right _ _
  obtain ⟨wl0, -⟩ := wl_bounds F L.m st.m a1 wl hL ha1 hwl
  obtain ⟨wr0, -⟩ := wl_bounds F R.m st.m a2 wr hR ha2 hwr
  obtain ⟨KL, DL, OL⟩ := half_inv2 F D₀ k B1 L st.m a1 wl d1 o1 hB1 K1 D1 O1 hL ha1 hwl hd1 ho1
  obtain ⟨KR, DR, OR⟩ := half_inv2 F D₀ k B2 R st.m a2 wr d2 o2 hB2 K2 D2 O2 hR ha2 hwr hd2 ho2
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have hS1 : 0 ≤ (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum := sum_map_nonneg _ _ (fun b hb => (K1 b hb).2.1)
  have hS2 : 0 ≤ (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum := sum_map_nonneg _ _ (fun b hb => (K2 b hb).2.1)
  have hC1 : |(B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤ (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2|).sum :=
    sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (K1 b hb).2.1])
  have hC2 : |(B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤ (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2|).sum :=
    sum_abs_le _ _ _ (fun b hb => by rw [abs_mul, abs_of_nonneg (K2 b hb).2.1])
  have hn1 : (1:ℝ) ≤ (B1.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB1
  have hn2 : (1:ℝ) ≤ (B2.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB2
  have hWP : 1 ≤ (1 + F.ue + F.ηe) ^ (k + 1) * (1 + F.u) ^ (D₀ + 2 * k + 1) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  have hjunk : F.η * (1 + F.u) * 1 ≤ F.η * (1 + F.u)
      * ((1 + F.ue + F.ηe) ^ (k + 1) * (1 + F.u) ^ (D₀ + 2 * k + 1)) :=
    mul_le_mul_of_nonneg_left hWP (mul_nonneg hη (by linarith))
  have e1 : (1 + F.u) ^ (D₀ + 2 * (k + 1)) = (1 + F.u) ^ (D₀ + 2 * k + 1) * (1 + F.u) := by ring
  -- the sums over the merged list, side by side
  have t1 : ∀ (B : List ((ℝ × ℝ) × ℝ × ℕ)) (w : ℝ),
      ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * w, b.2.2 + 1)).map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum
        = w * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum := by
    intro B w
    rw [List.map_map, ← sum_scale]
    rfl
  have t2 : ∀ (B : List ((ℝ × ℝ) × ℝ × ℕ)) (w : ℝ),
      ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * w, b.2.2 + 1)).map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum
        = w * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum := by
    intro B w
    rw [List.map_map, ← sum_scale]
    congr 1
    apply List.map_congr_left
    intro b _
    simp only [Function.comp]
    ring
  have t3 : ∀ (B : List ((ℝ × ℝ) × ℝ × ℕ)) (w : ℝ),
      ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * w, b.2.2 + 1)).map
        fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        = (1 + F.u) * (w * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum)
          + F.u * (w * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum) := by
    intro B w
    induction B with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]
      ring
  have t4 : ∀ (B : List ((ℝ × ℝ) × ℝ × ℕ)) (w : ℝ),
      ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * w, b.2.2 + 1)).map
        fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        = (1 + F.u) * (w * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1 + 1) - 1)).sum)
          + F.u * (w * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2|).sum) := by
    intro B w
    induction B with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]
      ring
  refine ⟨wl, wr, ?_, ?_, ?_, ?_⟩
  · have s4 : ∀ (B : List ((ℝ × ℝ) × ℝ × ℕ)) (w : ℝ),
        ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * w, b.2.2 + 1)).map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1)
          = B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1 := by
      intro B w
      rw [List.map_map]; rfl
    rw [lmax_map_append (fun b : (ℝ × ℝ) × ℝ × ℕ => b.1.1) (by simpa using hB1) (by simpa using hB2),
      s4, s4, ← m1, ← m2]
    exact hm'
  · intro b hb
    rcases List.mem_append.1 hb with h | h
    · obtain ⟨b', hb', rfl⟩ := List.mem_map.1 h
      obtain ⟨q1, q2, q3, q4⟩ := KL b' hb'
      exact ⟨q1, q2, by push_cast at q3 ⊢; exact q3, by push_cast at q4 ⊢; exact q4⟩
    · obtain ⟨b', hb', rfl⟩ := List.mem_map.1 h
      obtain ⟨q1, q2, q3, q4⟩ := KR b' hb'
      exact ⟨q1, q2, by push_cast at q3 ⊢; exact q3, by push_cast at q4 ⊢; exact q4⟩
  · obtain ⟨δ, hδ, hd'⟩ := hd
    have key := comb2 F.u δ d1 d2 _ _ _ _ _ _ _ _ hu hδ DL DR
      (abs_of_nonneg (mul_nonneg wl0 hS1)).le (abs_of_nonneg (mul_nonneg wr0 hS2)).le
    rw [hd', List.map_append, List.sum_append, t1, t1, List.map_append, List.sum_append, t3, t3, e1]
    linarith [key, hjunk]
  · obtain ⟨δ, hδ, ho'⟩ := ho
    have key := comb2 F.u δ o1 o2 _ _ (wl * (B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2|).sum)
      (wr * (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2|).sum) _ _ _ _ hu hδ OL OR
      (by rw [abs_mul, abs_of_nonneg wl0]; exact mul_le_mul_of_nonneg_left hC1 wl0)
      (by rw [abs_mul, abs_of_nonneg wr0]; exact mul_le_mul_of_nonneg_left hC2 wr0)
    rw [ho', List.map_append, List.sum_append, t2, t2, List.map_append, List.sum_append, t4, t4, e1]
    linarith [key, hjunk]

theorem sum_succ_count (B : List ((ℝ × ℝ) × ℝ × ℕ)) (w : ℝ) (h : ℝ × ℝ → ℝ) :
    ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * w, b.2.2 + 1)).map
        fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * h b.1 * (b.2.2 : ℝ)).sum
      = (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * h b.1 * (b.2.2 : ℝ)).sum
        + ((B.map Prod.fst).map fun (e : ℝ × ℝ) => Real.exp e.1 * h e).sum := by
  induction B with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    push_cast
    ring

theorem leaf_inv2 (F : Rounding) (D D₀ : ℕ) (A : List (ℝ × ℝ)) (st : AState) (hA : A ≠ [])
    (hD : min D A.length ≤ D₀) (h : sblock F D A st) (k : ℕ) :
    ∃ B : List ((ℝ × ℝ) × ℝ × ℕ), B ≠ [] ∧ B.map Prod.fst = A ∧
      (∀ g : ℝ × ℝ → ℝ,
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum = 0) ∧
      (∀ b ∈ B, b.2.2 = 0) ∧
      st.m = lmax (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1)) ∧
      |st.d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |st.o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) =>
          b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) := by
  obtain ⟨B, hB, hBA, hm, hK, hd, ho⟩ := leaf_inv F D D₀ A st hA hD h
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have hn : (1:ℝ) ≤ (B.length : ℝ) := by
    exact_mod_cast List.length_pos_iff.mpr hB
  have hc : 0 ≤ (3 * (B.length : ℝ) - 2) * F.η := mul_nonneg (by linarith) hη
  have q : (1 + F.ue + F.ηe) ^ 0 ≤ (1 + F.ue + F.ηe) ^ k := pow_le_pow_right₀ (by linarith) (by omega)
  have p : (1 + F.u) ^ (D₀ + 2 * 0) ≤ (1 + F.u) ^ (D₀ + 2 * k) :=
    pow_le_pow_right₀ (by linarith) (by omega)
  have hJ : (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ 0 * (1 + F.u) ^ (D₀ + 2 * 0)
      ≤ (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) :=
    mul_le_mul (mul_le_mul_of_nonneg_left q hc) p (pow_nonneg (by linarith) _)
      (mul_nonneg hc (pow_nonneg (by linarith) _))
  have z1 : ((B.map fun b => (b.1, b.2, (0 : ℕ))).map
      fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
      = ((1 + F.u) ^ (D₀ + 2 * 0) - 1) * (B.map Prod.snd).sum := by
    rw [List.map_map, ← sum_scale]; rfl
  have z2 : ((B.map fun b => (b.1, b.2, (0 : ℕ))).map
      fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
      = ((1 + F.u) ^ (D₀ + 2 * 0 + 1) - 1) * (B.map fun b => b.2 * |b.1.2|).sum := by
    rw [List.map_map, ← sum_scale]; rfl
  have z3 : ((B.map fun b => (b.1, b.2, (0 : ℕ))).map
      fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum = (B.map Prod.snd).sum := by
    rw [List.map_map]; rfl
  have z4 : ((B.map fun b => (b.1, b.2, (0 : ℕ))).map
      fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum = (B.map fun b => b.2 * b.1.2).sum := by
    rw [List.map_map]; rfl
  refine ⟨B.map fun b => (b.1, b.2, (0 : ℕ)), by simpa using hB, by rw [List.map_map]; exact hBA,
    ?_, ?_, by rw [List.map_map]; exact hm, ?_, ?_, ?_⟩
  · intro g
    have z0 : ∀ (L : List ((ℝ × ℝ) × ℝ)), ((L.map fun b => (b.1, b.2, (0 : ℕ))).map
        fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum = 0 := by
      intro L
      induction L with
      | nil => rfl
      | cons a l ih =>
        rw [List.map_cons, List.map_cons, List.sum_cons, ih]
        simp
    exact z0 B
  · intro b hb
    obtain ⟨b', -, rfl⟩ := List.mem_map.1 hb
    rfl
  · intro b hb
    obtain ⟨b', hb', rfl⟩ := List.mem_map.1 hb
    exact hK b' hb'
  · rw [z3, z1, List.length_map]
    linarith
  · rw [z4, z2, List.length_map]
    linarith

theorem tree_inv2 (F : Rounding) (D D₀ : ℕ) :
    ∀ (t : Tree (ℝ × ℝ)) (st : AState), (∀ b ∈ t.leaves, b ≠ [] ∧ min D b.length ≤ D₀) →
    Tree.FEval (sblock F D) (smerge F) t st → ∀ k : ℕ, t.depth ≤ k →
    ∃ B : List ((ℝ × ℝ) × ℝ × ℕ), B ≠ [] ∧ B.map Prod.fst = t.flat ∧
      (∀ g : ℝ × ℝ → ℝ,
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum
          = admass g t 0) ∧
      (∀ b ∈ B, b.2.2 ≤ k) ∧
      st.m = lmax (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) ∧
      (∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1)) ∧
      |st.d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D₀ + 2 * b.2.2) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) ∧
      |st.o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) =>
          b.2.1 * |b.1.2| * ((1 + F.u) ^ (D₀ + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ k * (1 + F.u) ^ (D₀ + 2 * k) := by
  intro t
  induction t with
  | leaf A =>
    intro st hl h k _
    cases h with
    | leaf h =>
      have hA := hl A (by simp [Tree.leaves])
      obtain ⟨B, hB, hBA, hc, h0, hm, hK, hd, ho⟩ := leaf_inv2 F D D₀ A st hA.1 hA.2 h k
      refine ⟨B, hB, hBA, fun g => ?_, fun b hb => by rw [h0 b hb]; exact Nat.zero_le _, hm, hK,
        hd, ho⟩
      rw [hc g]
      simp [admass]
  | node l r ihl ihr =>
    intro st hl h k hk
    cases h with
    | @node _ _ sa sc _ hL hR hm =>
      simp only [Tree.depth] at hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have := le_max_left l.depth r.depth
      have := le_max_right l.depth r.depth
      obtain ⟨B1, hB1, e1, c1, n1, m1, K1, D1, O1⟩ :=
        ihl sa (fun b hb => hl b (by simp [Tree.leaves, hb])) hL k' (by omega)
      obtain ⟨B2, hB2, e2, c2, n2, m2, K2, D2, O2⟩ :=
        ihr sc (fun b hb => hl b (by simp [Tree.leaves, hb])) hR k' (by omega)
      obtain ⟨wl, wr, hm', K, Dd, Oo⟩ :=
        merge_inv2 F D₀ k' B1 B2 sa sc st hB1 hB2 ⟨m1, K1, D1, O1⟩ ⟨m2, K2, D2, O2⟩ hm
      have hlen : (((B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1))).length : ℝ)
          = (B1.length : ℝ) + (B2.length : ℝ) := by
        rw [List.length_append, List.length_map, List.length_map]
        push_cast
        ring
      refine ⟨(B1.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wl, b.2.2 + 1)) ++
          (B2.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.1, b.2.1 * wr, b.2.2 + 1)),
        by simp [hB1], ?_, ?_, ?_, hm', K, ?_, ?_⟩
      · rw [List.map_append, List.map_map, List.map_map, Tree.flat, ← e1, ← e2]
        rfl
      · intro g
        have hadm : admass g (Tree.node l r) 0 = admass g l 1 + admass g r 1 := by
          simp [admass]
        have sl : admass g l 1 = admass g l 0 + (l.flat.map fun e => Real.exp e.1 * g e).sum :=
          admass_shift g l 0
        have sr : admass g r 1 = admass g r 0 + (r.flat.map fun e => Real.exp e.1 * g e).sum :=
          admass_shift g r 0
        rw [List.map_append, List.sum_append, sum_succ_count, sum_succ_count, c1 g, c2 g, e1, e2,
          hadm, sl, sr]
      · intro b hb
        rcases List.mem_append.1 hb with h | h
        · obtain ⟨b', hb', rfl⟩ := List.mem_map.1 h
          have := n1 b' hb'
          show b'.2.2 + 1 ≤ k' + 1
          omega
        · obtain ⟨b', hb', rfl⟩ := List.mem_map.1 h
          have := n2 b' hb'
          show b'.2.2 + 1 ≤ k' + 1
          omega
      · rw [hlen]
        exact Dd
      · rw [hlen]
        exact Oo

-- the weight of one key against its exact value, first order with coefficient 1 and the second
-- order apart: |g - e^(s-M)| <= e^(s-M) (a + y + 2 (a + y)^2) + (5/4) kappa, a = u (M - s),
-- y = (k + 1) ue, kappa = (k + 1) etae
theorem key_final1 (u ue ηe s M g : ℝ) (k : ℕ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hue1 : ue < 1)
    (hηe : 0 ≤ ηe) (hsM : s ≤ M) (huz : u * (M - s) ≤ 1 / 16)
    (hy : ((k:ℝ) + 1) * ue ≤ 1 / 16) (hW : (1 + ue + ηe) ^ (k + 1) ≤ 5 / 4)
    (hlo : Real.exp ((s - M) * (1 + u)) * (1 - ue) ^ (k + 1) - ((k : ℝ) + 1) * ηe ≤ g)
    (hhi : g ≤ Real.exp ((s - M) * (1 - u)) * (1 + ue) ^ (k + 1)
      + ((k : ℝ) + 1) * ηe * (1 + ue + ηe) ^ (k + 1)) :
    |g - Real.exp (s - M)| ≤ Real.exp (s - M) * ((u * (M - s) + ((k:ℝ) + 1) * ue)
        + 2 * (u * (M - s) + ((k:ℝ) + 1) * ue) ^ 2) + (5 / 4) * (((k:ℝ) + 1) * ηe) := by
  have hz : 0 ≤ u * (M - s) := mul_nonneg hu (by linarith)
  have hk : (0:ℝ) ≤ (k:ℝ) := Nat.cast_nonneg k
  have hP : 0 < Real.exp (s - M) := Real.exp_pos _
  have e1 : Real.exp ((s - M) * (1 - u)) = Real.exp (s - M) * Real.exp (u * (M - s)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : Real.exp ((s - M) * (1 + u)) = Real.exp (s - M) * Real.exp (-(u * (M - s))) := by
    rw [← Real.exp_add]; congr 1; ring
  have hEX : Real.exp (u * (M - s)) ≤ 1 + u * (M - s) + (u * (M - s)) ^ 2 := by
    have := Real.abs_exp_sub_one_sub_id_le (x := u * (M - s))
      (by rw [abs_of_nonneg hz]; linarith)
    linarith [(abs_le.mp this).2]
  have hEN : 1 - u * (M - s) ≤ Real.exp (-(u * (M - s))) := by
    linarith [Real.add_one_le_exp (-(u * (M - s)))]
  have hY := pow_bound ue (k + 1) hue (by push_cast; linarith)
  have hYl := one_add_mul_le_pow (show (-2:ℝ) ≤ -ue by linarith) (k + 1)
  push_cast at hY hYl
  have hYl' : 1 - ((k:ℝ) + 1) * ue ≤ (1 - ue) ^ (k + 1) := by
    have e : (1:ℝ) + -ue = 1 - ue := by ring
    rw [e] at hYl
    linarith
  clear hYl
  rw [e1] at hhi
  rw [e2] at hlo
  have hy0 : 0 ≤ ((k:ℝ) + 1) * ue := by positivity
  have hκ : 0 ≤ ((k:ℝ) + 1) * ηe := by positivity
  have hpw0 : 0 ≤ (1 + ue) ^ (k + 1) := pow_nonneg (by linarith) _
  have hpw1 : 0 ≤ (1 - ue) ^ (k + 1) := pow_nonneg (by linarith) _
  have hEXpos : 0 < Real.exp (u * (M - s)) := Real.exp_pos _
  generalize Real.exp (u * (M - s)) = EX at *
  generalize Real.exp (-(u * (M - s))) = EN at *
  generalize (1 + ue) ^ (k + 1) = Y at *
  generalize (1 - ue) ^ (k + 1) = Yl at *
  generalize (1 + ue + ηe) ^ (k + 1) = Wp at *
  generalize Real.exp (s - M) = P at *
  generalize u * (M - s) = a at *
  generalize ((k:ℝ) + 1) * ue = y at *
  generalize ((k:ℝ) + 1) * ηe = κ at *
  have hEX0 : 0 ≤ EX := hEXpos.le
  have hXY : EX * Y ≤ 1 + (a + y) + 2 * (a + y) ^ 2 := by
    have h1 := mul_le_mul hEX hY hpw0 (by nlinarith)
    nlinarith [mul_nonneg hz hy0, mul_nonneg (mul_nonneg hz hz) hy0,
      mul_nonneg (mul_nonneg hy0 hy0) hz, mul_nonneg (mul_nonneg hz hz) (mul_nonneg hy0 hy0)]
  have hNY : 1 - (a + y) ≤ EN * Yl := by
    have h1 := mul_le_mul hEN hYl' (by linarith) (by linarith : (0:ℝ) ≤ EN)
    linarith [mul_nonneg hz hy0]
  have hup := mul_le_mul_of_nonneg_left hXY hP.le
  have hlow := mul_le_mul_of_nonneg_left hNY hP.le
  have hWκ := mul_le_mul_of_nonneg_left hW hκ
  have hq : 0 ≤ P * (2 * (a + y) ^ 2) := by positivity
  rw [abs_le]
  constructor <;> nlinarith

-- bookkeeping for final2: sums over B are sums over X, the exact output is aout, the counts give
-- apathw, and the centred sum is bounded element by element
theorem sumB (B : List ((ℝ × ℝ) × ℝ × ℕ)) (X : List (ℝ × ℝ)) (hBX : B.map Prod.fst = X)
    (f : ℝ × ℝ → ℝ) : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => f b.1).sum = (X.map f).sum := by
  subst hBX
  rw [List.map_map]
  rfl

theorem attn_eq_aout (X : List (ℝ × ℝ)) : attnExact X = aout X := by
  unfold attnExact aout pw
  rw [List.map_map]
  have e : ∀ (L : List (ℝ × ℝ)) (Z : ℝ),
      (L.map fun q => Real.exp q.1 / Z * q.2).sum = (L.map fun e => Real.exp e.1 * e.2).sum / Z := by
    intro L Z
    induction L with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      ring
  rw [e]
  rfl

theorem apathw_link (g : ℝ × ℝ → ℝ) (t : Tree (ℝ × ℝ)) (X : List (ℝ × ℝ))
    (B : List ((ℝ × ℝ) × ℝ × ℕ))
    (hlink : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum
      = admass g t 0) :
    apathw g t X = (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum
      / (X.map fun e => Real.exp e.1).sum := by
  unfold apathw
  rw [hlink]

-- the centred sum: with r the exact output, sum g (v - r) = sum (g - e^(s-M)) (v - r)
theorem centred_sum (B : List ((ℝ × ℝ) × ℝ × ℕ)) (M r : ℝ)
    (hr : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - r)).sum = 0) :
    (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * (b.1.2 - r)).sum
      = (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.2.1 - Real.exp (b.1.1 - M)) * (b.1.2 - r)).sum := by
  have e : ∀ (L : List ((ℝ × ℝ) × ℝ × ℕ)),
      (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * (b.1.2 - r)).sum
        = (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.2.1 - Real.exp (b.1.1 - M)) * (b.1.2 - r)).sum
          + (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - r)).sum := by
    intro L
    induction L with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      ring
  rw [e B, hr, add_zero]

-- the exact output makes the centred exact weights sum to zero
theorem centred_zero (B : List ((ℝ × ℝ) × ℝ × ℕ)) (X : List (ℝ × ℝ)) (hBX : B.map Prod.fst = X)
    (hX : X ≠ []) (M : ℝ) :
    (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - attnExact X)).sum = 0 := by
  have h1 := sumB B X hBX (fun e => Real.exp (e.1 - M) * (e.2 - attnExact X))
  rw [h1]
  have hZ : 0 < (X.map fun e => Real.exp e.1).sum := by
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil X hX
    have h0 : ∀ y ∈ X.map (fun e => Real.exp e.1), 0 ≤ y := by
      intro y hy
      obtain ⟨e, -, rfl⟩ := List.mem_map.mp hy
      exact (Real.exp_pos _).le
    have := List.single_le_sum h0 (Real.exp x.1) (List.mem_map.mpr ⟨x, hx, rfl⟩)
    linarith [Real.exp_pos x.1]
  have e : ∀ (L : List (ℝ × ℝ)),
      (L.map fun e => Real.exp (e.1 - M) * (e.2 - attnExact X)).sum
        = Real.exp (-M) * ((L.map fun e => Real.exp e.1 * e.2).sum
            - attnExact X * (L.map fun e => Real.exp e.1).sum) := by
    intro L
    induction L with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      rw [show a.1 - M = a.1 + -M by ring, Real.exp_add]
      ring
  rw [e X]
  unfold attnExact
  field_simp
  ring

-- the statement's functionals as sums over B, relative to M (the row's max)
theorem sum_exp_shift (L : List (ℝ × ℝ)) (M : ℝ) :
    (L.map fun e => Real.exp e.1).sum = Real.exp M * (L.map fun e => Real.exp (e.1 - M)).sum := by
  induction L with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    have h : Real.exp a.1 = Real.exp M * Real.exp (a.1 - M) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h]; ring

theorem sum_div_shift (L : List (ℝ × ℝ)) (M S : ℝ) (f : ℝ × ℝ → ℝ) :
    (L.map fun q => Real.exp q.1 / (Real.exp M * S) * f q).sum
      = (L.map fun q => Real.exp (q.1 - M) * f q).sum / S := by
  induction L with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    have h : Real.exp a.1 = Real.exp M * Real.exp (a.1 - M) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h, mul_div_mul_left _ _ (Real.exp_pos M).ne', add_div]
    ring

theorem sum_pw (X : List (ℝ × ℝ)) (M : ℝ) (f : ℝ × ℝ → ℝ) :
    (X.map fun q => pw (X.map Prod.fst) q.1 * f q).sum
      = (X.map fun q => Real.exp (q.1 - M) * f q).sum / (X.map fun e => Real.exp (e.1 - M)).sum := by
  have hZ : ((X.map Prod.fst).map Real.exp).sum
      = Real.exp M * (X.map fun e => Real.exp (e.1 - M)).sum := by
    rw [List.map_map]; exact sum_exp_shift X M
  unfold pw
  rw [hZ]
  exact sum_div_shift X M _ f

theorem xmom_eq (X : List (ℝ × ℝ)) (M cv : ℝ) :
    xmom M cv X = (X.map fun q => Real.exp (q.1 - M) * (|q.1 - M| * |q.2 - cv|)).sum
      / (X.map fun e => Real.exp (e.1 - M)).sum := by
  unfold xmom
  simp only [mul_assoc]
  exact sum_pw X M _

theorem vmom11_eq (X : List (ℝ × ℝ)) (M cv : ℝ) :
    vmom 1 1 cv X = (X.map fun q => Real.exp (q.1 - M) * |q.2 - cv|).sum
      / (X.map fun e => Real.exp (e.1 - M)).sum := by
  unfold vmom
  simp only [pow_one]
  exact sum_pw X M _

theorem apathw_eq (g : ℝ × ℝ → ℝ) (t : Discovery.Tree (ℝ × ℝ)) (X : List (ℝ × ℝ))
    (B : List ((ℝ × ℝ) × ℝ × ℕ)) (M : ℝ)
    (hlink : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum
      = admass g t 0) :
    apathw g t X = (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * g b.1 * (b.2.2 : ℝ)).sum
      / (X.map fun e => Real.exp (e.1 - M)).sum := by
  rw [apathw_link g t X B hlink, sum_exp_shift X M]
  have h : ∀ L : List ((ℝ × ℝ) × ℝ × ℕ),
      (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum
        = Real.exp M * (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) =>
            Real.exp (b.1.1 - M) * g b.1 * (b.2.2 : ℝ)).sum := by
    intro L
    induction L with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      have e : Real.exp a.1.1 = Real.exp M * Real.exp (a.1.1 - M) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [e]; ring
  rw [h B, mul_div_mul_left _ _ (Real.exp_pos M).ne']

-- the exact output lies within the values' range
theorem r_le_vm (B : List ((ℝ × ℝ) × ℝ × ℕ)) (M r Vm : ℝ) (hB : B ≠ [])
    (hr0 : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - r)).sum = 0)
    (hVm : ∀ b ∈ B, |b.1.2| ≤ Vm) : |r| ≤ Vm := by
  have e : ∀ L : List ((ℝ × ℝ) × ℝ × ℕ),
      (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - r)).sum
        = (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * b.1.2).sum
          - r * (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum := by
    intro L
    induction L with
    | nil => simp
    | cons a l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [e B] at hr0
  have hS : 0 < (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum := by
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil B hB
    have h0 : ∀ y ∈ B.map (fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)), 0 ≤ y := by
      intro y hy
      obtain ⟨e, -, rfl⟩ := List.mem_map.mp hy
      exact (Real.exp_pos _).le
    have := List.single_le_sum h0 (Real.exp (x.1.1 - M)) (List.mem_map.mpr ⟨x, hx, rfl⟩)
    linarith [Real.exp_pos (x.1.1 - M)]
  have h1 : |(B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * b.1.2).sum|
      ≤ (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * Vm).sum :=
    sum_abs_le B _ _ (fun b hb => by
      rw [abs_mul, abs_of_pos (Real.exp_pos _)]
      exact mul_le_mul_of_nonneg_left (hVm b hb) (Real.exp_pos _).le)
  have h3 : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * Vm).sum
      = Vm * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum :=
    sum_scale B (fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)) Vm
  have h2 : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * b.1.2).sum
      = r * (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum := by linarith
  rw [h2, abs_mul, abs_of_pos hS, h3] at h1
  exact le_of_mul_le_mul_right h1 hS

-- final2B's first piece: each key's weight error under final2B's hypotheses (key_final1 with its
-- side conditions discharged from small, the depth hypothesis and ηe ≤ u)
theorem elem_bound (F : Discovery.Rounding) (D d c : ℕ) (M s g : ℝ)
    (hηu : F.ηe ≤ F.u) (hR : F.u * (M - s) ≤ 1 / 16)
    (hdep : ((d : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16) (hc : c ≤ d)
    (hK : s ≤ M ∧ 0 ≤ g ∧
        Real.exp ((s - M) * (1 + F.u)) * (1 - F.ue) ^ (c + 1) - ((c : ℝ) + 1) * F.ηe ≤ g ∧
        g ≤ Real.exp ((s - M) * (1 - F.u)) * (1 + F.ue) ^ (c + 1)
          + ((c : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (c + 1)) :
    |g - Real.exp (s - M)| ≤ Real.exp (s - M) * ((F.u * (M - s) + ((c : ℝ) + 1) * F.ue)
        + 2 * (F.u * (M - s) + ((c : ℝ) + 1) * F.ue) ^ 2) + (5 / 4) * (((c : ℝ) + 1) * F.ηe) := by
  obtain ⟨hsM, -, hlo, hhi⟩ := hK
  have hu := F.hu
  have hue := F.hue
  have hul := F.hul
  have hηe := F.hηe
  have hcd : (c : ℝ) + 1 ≤ (d : ℝ) + D + 1 := by
    have : (c : ℝ) ≤ d := by exact_mod_cast hc
    have : (0 : ℝ) ≤ D := Nat.cast_nonneg D
    linarith
  have hc0 : (0 : ℝ) ≤ (c : ℝ) + 1 := by positivity
  have hsum : ((c : ℝ) + 1) * (F.ue + F.ηe) ≤ 1 / 16 := by
    have h1 : ((c : ℝ) + 1) * (F.ue + F.ηe) ≤ ((d : ℝ) + D + 1) * (F.u + F.ue + F.ul) := by
      apply mul_le_mul hcd (by linarith) (by linarith) (by positivity)
    linarith
  have hy : ((c : ℝ) + 1) * F.ue ≤ 1 / 16 := by nlinarith
  have hW : (1 + F.ue + F.ηe) ^ (c + 1) ≤ 5 / 4 := by
    have hb := pow_bound (F.ue + F.ηe) (c + 1) (by linarith) (by push_cast; linarith)
    push_cast at hb
    have e : (1 : ℝ) + F.ue + F.ηe = 1 + (F.ue + F.ηe) := by ring
    rw [e]
    have h0 : 0 ≤ ((c : ℝ) + 1) * (F.ue + F.ηe) := by positivity
    nlinarith
  exact key_final1 F.u F.ue F.ηe s M g c hu hue F.hue1 hηe hsM hR hy hW hlo hhi

-- Cauchy-Schwarz on a list with nonnegative weights: (Σ w·x)² ≤ (Σ w)·(Σ w·x²); final2B needs it
-- to keep one factor of n in the cross terms ((Σ p·a)² ≤ Σ p·a²)
theorem sum_cs {α : Type*} (l : List α) (w x : α → ℝ) (hw : ∀ a ∈ l, 0 ≤ w a) :
    ((l.map fun a => w a * x a).sum) ^ 2
      ≤ (l.map w).sum * (l.map fun a => w a * x a ^ 2).sum := by
  have e : ∀ t : ℝ, (l.map fun a => w a * (x a - t) ^ 2).sum
      = (l.map w).sum * (t * t) + (-2 * (l.map fun a => w a * x a).sum) * t
        + (l.map fun a => w a * x a ^ 2).sum := by
    intro t
    clear hw
    induction l with
    | nil => simp
    | cons b l ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      ring
  have key : ∀ t : ℝ, 0 ≤ (l.map w).sum * (t * t) + (-2 * (l.map fun a => w a * x a).sum) * t
      + (l.map fun a => w a * x a ^ 2).sum := by
    intro t
    rw [← e t]
    exact sum_map_nonneg l _ (fun a ha => mul_nonneg (hw a ha) (sq_nonneg _))
  have hd := discrim_le_zero key
  unfold discrim at hd
  nlinarith [hd]

-- the weights against the distance to the max: e^(−z)·z ≤ 1 and e^(−z)·z² ≤ 2 for z ≥ 0
theorem expz_bounds (z : ℝ) (hz : 0 ≤ z) :
    Real.exp (-z) * z ≤ 1 ∧ Real.exp (-z) * z ^ 2 ≤ 2 := by
  have h := Real.quadratic_le_exp_of_nonneg hz
  have hE : Real.exp (-z) * Real.exp z = 1 := by rw [← Real.exp_add]; simp
  have hp : 0 ≤ Real.exp (-z) := (Real.exp_pos _).le
  constructor
  · have h1 : z ≤ Real.exp z := by nlinarith [sq_nonneg z]
    calc Real.exp (-z) * z ≤ Real.exp (-z) * Real.exp z := mul_le_mul_of_nonneg_left h1 hp
      _ = 1 := hE
  · have h1 : z ^ 2 ≤ 2 * Real.exp z := by nlinarith
    calc Real.exp (-z) * z ^ 2 ≤ Real.exp (-z) * (2 * Real.exp z) := mul_le_mul_of_nonneg_left h1 hp
      _ = 2 := by rw [mul_left_comm, hE, mul_one]

-- final2B's numerator: o − r·d is the two sums' errors plus the weights' errors against v − r
theorem num_bound (B : List ((ℝ × ℝ) × ℝ × ℕ)) (M r o d Eo Ed : ℝ)
    (hr0 : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - r)).sum = 0)
    (hd : |d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤ Ed)
    (ho : |o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤ Eo) :
    |o - r * d| ≤ Eo + |r| * Ed + (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) =>
      |b.2.1 - Real.exp (b.1.1 - M)| * |b.1.2 - r|).sum := by
  have e1 : ∀ L : List ((ℝ × ℝ) × ℝ × ℕ),
      (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum
        - r * (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum
        = (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * (b.1.2 - r)).sum := by
    intro L
    induction L with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons]
      linear_combination ih
  have e2 := centred_sum B M r hr0
  have hc : |(B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.2.1 - Real.exp (b.1.1 - M)) * (b.1.2 - r)).sum|
      ≤ (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => |b.2.1 - Real.exp (b.1.1 - M)| * |b.1.2 - r|).sum :=
    sum_abs_le B _ _ (fun b _ => by rw [abs_mul])
  have e : o - r * d = (o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum)
      - r * (d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum)
      + (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.2.1 - Real.exp (b.1.1 - M)) * (b.1.2 - r)).sum := by
    rw [← e2, ← e1 B]; ring
  rw [e]
  have h1 := abs_add_le ((o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum)
      - r * (d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum))
    ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => (b.2.1 - Real.exp (b.1.1 - M)) * (b.1.2 - r)).sum)
  have h2 := abs_sub (o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum)
    (r * (d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum))
  have h3 : |r * (d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum)| ≤ |r| * Ed := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hd (abs_nonneg r)
  linarith

-- final2B's denominator: d is at least Σ e^(s−M) less the weights' errors and the sum's
theorem den_bound (B : List ((ℝ × ℝ) × ℝ × ℕ)) (M d Ed : ℝ)
    (hd : |d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤ Ed) :
    (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum
      - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => |b.2.1 - Real.exp (b.1.1 - M)|).sum - Ed ≤ d ∧
    d ≤ (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum
      + (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => |b.2.1 - Real.exp (b.1.1 - M)|).sum + Ed := by
  have e : ∀ L : List ((ℝ × ℝ) × ℝ × ℕ),
      |(L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum
        - (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M)).sum|
        ≤ (L.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => |b.2.1 - Real.exp (b.1.1 - M)|).sum :=
    fun L => sum_sub_abs_le L _ _ _ (fun b _ => le_rfl)
  have h := e B
  obtain ⟨h1, h2⟩ := abs_le.mp h
  obtain ⟨h3, h4⟩ := abs_le.mp hd
  constructor <;> linarith

-- What remains of T2.2 (night of 29-30 Nov): final2B, the assembly of the statement's bound from
-- the per-element invariant at the root, first order and second order together. It is stated over
-- F, st, w (hw : F.mul), B and X (hBX), with xmom and vmom as sums over X and apathw as a sum over
-- B, all relative to the row's max M. The pieces are proved above: num_bound
-- (|o − r·d| ≤ Eo + |r|·Ed + Σ |g − e^(s−M)|·|v − r|), den_bound (d ≥ Σ e^(s−M) − Σ |g − e^(s−M)| − Ed),
-- elem_bound (each weight's error, coefficient 1 at first order), pow_bound for the path errors,
-- sum_cs and expz_bounds to keep one factor of n in the cross terms ((Σ p·a)² ≤ Σ p·a²,
-- e^(−z)·z² ≤ 2), r_le_vm. Left: sum elem_bound against |v − r| and the path errors (pow_bound),
-- divide by d ≥ Σ e^(s−M)·(1 − ε), add the output's rounding, and fit every second-order product
-- into 64n(D+2d+2)²(u+ue)²·max|v|.
theorem final2B (F : Discovery.Rounding) (D d : ℕ) (X : List (ℝ × ℝ))
    (B : List ((ℝ × ℝ) × ℝ × ℕ)) (st : AState) (w M r Vm : ℝ) (hB : B ≠ [])
    (hBX : B.map Prod.fst = X) (hs : small F)
    (hn : (X.length : ℝ) * (F.η + F.ηe) ≤ F.u)
    (hR : ∀ b ∈ B, F.u * (M - b.1.1) ≤ 1 / 16)
    (hdep : ((d : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16)
    (hcnt : ∀ b ∈ B, b.2.2 ≤ d)
    (hMmem : ∃ b ∈ B, b.1.1 = M) (hm : st.m = M)
    (hK : ∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1))
    (hd : |st.d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D + 2 * b.2.2) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ d
          * (1 + F.u) ^ (D + 2 * d))
    (ho : |st.o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ d
          * (1 + F.u) ^ (D + 2 * d))
    (hw : F.mul (st.o / st.d) w)
    (hr0 : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * (b.1.2 - r)).sum = 0)
    (hrV : |r| ≤ Vm) (hVm : ∀ b ∈ B, |b.1.2| ≤ Vm) :
    |w - r| ≤ (F.u * ((X.map fun q => Real.exp (q.1 - M) * (|q.1 - M| * |q.2 - r|)).sum
          / (X.map fun e => Real.exp (e.1 - M)).sum)
      + F.u * (1 + (D : ℝ)) * ((X.map fun q => Real.exp (q.1 - M) * |q.2 - 0|).sum
          / (X.map fun e => Real.exp (e.1 - M)).sum)
      + 2 * F.u * ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * |b.1.2| * (b.2.2 : ℝ)).sum
          / (X.map fun e => Real.exp (e.1 - M)).sum)
      + F.u * |r| * (1 + (D : ℝ) + 2 * ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) =>
            Real.exp (b.1.1 - M) * 1 * (b.2.2 : ℝ)).sum / (X.map fun e => Real.exp (e.1 - M)).sum))
      + F.ue * ((X.map fun q => Real.exp (q.1 - M) * |q.2 - r|).sum
          / (X.map fun e => Real.exp (e.1 - M)).sum)
      + F.ue * ((B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp (b.1.1 - M) * |b.1.2 - r| * (b.2.2 : ℝ)).sum
          / (X.map fun e => Real.exp (e.1 - M)).sum)
      + 64 * (X.length : ℝ) * ((D : ℝ) + 2 * (d : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2 * Vm
      + 8 * (X.length : ℝ) * F.η * (1 + Vm) + 8 * (X.length : ℝ) * ((d : ℝ) + 1) * F.ηe * Vm) := by
  sorry

theorem final2 (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ × ℝ))
    (t : Discovery.Tree (ℝ × ℝ)) (hX : X ≠ []) (hlh : ∀ e ∈ X, lo ≤ e.1 ∧ e.1 ≤ hi)
    (hs : small F) (hn : (X.length : ℝ) * (F.η + F.ηe) ≤ F.u) (hR : (hi - lo) * F.u ≤ 1 / 16)
    (hdep : ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16)
    (B : List ((ℝ × ℝ) × ℝ × ℕ)) (st : AState) (w : ℝ) (hB : B ≠ [])
    (hBX : B.map Prod.fst = X)
    (hlink : ∀ g : ℝ × ℝ → ℝ,
      (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => Real.exp b.1.1 * g b.1 * (b.2.2 : ℝ)).sum = admass g t 0)
    (hcnt : ∀ b ∈ B, b.2.2 ≤ t.depth)
    (hm : st.m = lmax (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1))
    (hK : ∀ b ∈ B, b.1.1 ≤ st.m ∧ 0 ≤ b.2.1 ∧
        Real.exp ((b.1.1 - st.m) * (1 + F.u)) * (1 - F.ue) ^ (b.2.2 + 1)
          - ((b.2.2 : ℝ) + 1) * F.ηe ≤ b.2.1 ∧
        b.2.1 ≤ Real.exp ((b.1.1 - st.m) * (1 - F.u)) * (1 + F.ue) ^ (b.2.2 + 1)
          + ((b.2.2 : ℝ) + 1) * F.ηe * (1 + F.ue + F.ηe) ^ (b.2.2 + 1))
    (hd : |st.d - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * ((1 + F.u) ^ (D + 2 * b.2.2) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ t.depth
          * (1 + F.u) ^ (D + 2 * t.depth))
    (ho : |st.o - (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * b.1.2).sum| ≤
        (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.2.1 * |b.1.2| * ((1 + F.u) ^ (D + 2 * b.2.2 + 1) - 1)).sum
        + (3 * (B.length : ℝ) - 2) * F.η * (1 + F.ue + F.ηe) ^ t.depth
          * (1 + F.u) ^ (D + 2 * t.depth))
    (hw : F.mul (st.o / st.d) w) :
    |w - attnExact X| ≤ (F.u * xmom (lmax (X.map Prod.fst)) (aout X) X + F.u * (1 + (D : ℝ)) * vmom 1 1 0 X + 2 * F.u * apathw (fun e => |e.2|) t X + F.u * |aout X| * (1 + (D : ℝ) + 2 * apathw (fun _ => 1) t X) + F.ue * vmom 1 1 (aout X) X + F.ue * apathw (fun e => |e.2 - aout X|) t X + 64 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2 * lmax ((X.map Prod.snd).map abs) + 8 * (X.length : ℝ) * F.η * (1 + lmax ((X.map Prod.snd).map abs)) + 8 * (X.length : ℝ) * ((t.depth : ℝ) + 1) * F.ηe * lmax ((X.map Prod.snd).map abs)) := by
  have hmX : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) = X.map Prod.fst := by
    rw [← hBX, List.map_map]; rfl
  have hstm : st.m = lmax (X.map Prod.fst) := by rw [hm, hmX]
  have hXne : X.map Prod.fst ≠ [] := by simpa using hX
  have hMX := lmax_mem hXne
  obtain ⟨eM, heM, heMv⟩ := List.mem_map.mp hMX
  have hmemX : ∀ b ∈ B, b.1 ∈ X := fun b hb => by
    rw [← hBX]; exact List.mem_map_of_mem hb
  have hR' : ∀ b ∈ B, F.u * (lmax (X.map Prod.fst) - b.1.1) ≤ 1 / 16 := by
    intro b hb
    have h1 := (hlh b.1 (hmemX b hb)).1
    have h2 := (hlh eM heM).2
    have hu := F.hu
    have : lmax (X.map Prod.fst) - b.1.1 ≤ hi - lo := by rw [← heMv]; linarith
    nlinarith
  have hMmem : ∃ b ∈ B, b.1.1 = lmax (X.map Prod.fst) := by
    have hBne : (B.map fun (b : (ℝ × ℝ) × ℝ × ℕ) => b.1.1) ≠ [] := by simpa using hB
    obtain ⟨b, hb, hbv⟩ := List.mem_map.mp (lmax_mem hBne)
    exact ⟨b, hb, by rw [hbv, hmX]⟩
  have hVm : ∀ b ∈ B, |b.1.2| ≤ lmax ((X.map Prod.snd).map abs) := fun b hb =>
    le_lmax (List.mem_map.2 ⟨b.1.2, List.mem_map.2 ⟨b.1, hmemX b hb, rfl⟩, rfl⟩)
  have hr0 := centred_zero B X hBX hX (lmax (X.map Prod.fst))
  have hrV := r_le_vm B (lmax (X.map Prod.fst)) (attnExact X) _ hB hr0 hVm
  rw [← attn_eq_aout X, xmom_eq X (lmax (X.map Prod.fst)), vmom11_eq X (lmax (X.map Prod.fst)),
    vmom11_eq X (lmax (X.map Prod.fst)), apathw_eq _ t X B (lmax (X.map Prod.fst)) (hlink _),
    apathw_eq _ t X B (lmax (X.map Prod.fst)) (hlink _),
    apathw_eq _ t X B (lmax (X.map Prod.fst)) (hlink _)]
  exact final2B F D t.depth X B st w (lmax (X.map Prod.fst)) (attnExact X) _ hB hBX hs hn hR'
    hdep hcnt hMmem hstm hK hd ho hw hr0 hrV hVm

theorem fp_bound_core2 : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ × ℝ)), X ≠ [] →
    (∀ e ∈ X, lo ≤ e.1 ∧ e.1 ≤ hi) →
    small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (hi - lo) * F.u ≤ 1 / 16 →
    ∀ (t : Discovery.Tree (ℝ × ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : AState), Discovery.Tree.FEval (sblock F D) (smerge F) t st →
    ∀ (w : ℝ), F.mul (st.o / st.d) w →
      |w - attnExact X| ≤ (F.u * xmom (lmax (X.map Prod.fst)) (aout X) X + F.u * (1 + (D : ℝ)) * vmom 1 1 0 X + 2 * F.u * apathw (fun e => |e.2|) t X + F.u * |aout X| * (1 + (D : ℝ) + 2 * apathw (fun _ => 1) t X) + F.ue * vmom 1 1 (aout X) X + F.ue * apathw (fun e => |e.2 - aout X|) t X + 64 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2 * lmax ((X.map Prod.snd).map abs) + 8 * (X.length : ℝ) * F.η * (1 + lmax ((X.map Prod.snd).map abs)) + 8 * (X.length : ℝ) * ((t.depth : ℝ) + 1) * F.ηe * lmax ((X.map Prod.snd).map abs)) := by
  intro F D lo hi X hX hlh hs hn hR t ht hne hdep st hst w hw
  obtain ⟨B, hB, hBX, hlink, hcnt, hm, hK, hd, ho⟩ :=
    tree_inv2 F D D t st (fun b hb => ⟨hne b hb, min_le_left _ _⟩) hst t.depth le_rfl
  exact final2 F D lo hi X t hX hlh hs hn hR hdep B st w hB (by rw [hBX, ht]) hlink hcnt hm hK
    hd ho hw

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ × ℝ)), X ≠ [] →
    (∀ e ∈ X, lo ≤ e.1 ∧ e.1 ≤ hi) →
    small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (hi - lo) * F.u ≤ 1 / 16 →
    ∀ (t : Discovery.Tree (ℝ × ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : AState), Discovery.Tree.FEval (sblock F D) (smerge F) t st →
    ∀ (w : ℝ), F.mul (st.o / st.d) w →
      |w - attnExact X| ≤ (F.u * xmom (lmax (X.map Prod.fst)) (aout X) X + F.u * (1 + (D : ℝ)) * vmom 1 1 0 X + 2 * F.u * apathw (fun e => |e.2|) t X + F.u * |aout X| * (1 + (D : ℝ) + 2 * apathw (fun _ => 1) t X) + F.ue * vmom 1 1 (aout X) X + F.ue * apathw (fun e => |e.2 - aout X|) t X + 64 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2 * lmax ((X.map Prod.snd).map abs) + 8 * (X.length : ℝ) * F.η * (1 + lmax ((X.map Prod.snd).map abs)) + 8 * (X.length : ℝ) * ((t.depth : ℝ) + 1) * F.ηe * lmax ((X.map Prod.snd).map abs)) := by
  exact fp_bound_core2

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.AttShared
