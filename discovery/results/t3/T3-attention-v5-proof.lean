import FPStatements

namespace Discovery.FP.AttentionOnline

open Discovery Discovery.Library.AttentionOnline

theorem sum_shift (c M M' : ℝ) (f : ℝ × ℝ → ℝ) (A : List (ℝ × ℝ)) :
    (A.map fun e => Real.exp (c * (e.1 - M')) * f e).sum
      = Real.exp (c * (M - M')) * (A.map fun e => Real.exp (c * (e.1 - M)) * f e).sum := by
  induction A with
  | nil => simp
  | cons x A ih =>
    have hx : Real.exp (c * (x.1 - M')) = Real.exp (c * (M - M')) * Real.exp (c * (x.1 - M)) := by
      rw [← Real.exp_add]; congr 1; ring
    simp only [List.map_cons, List.sum_cons, ih, hx]; ring

theorem abs_sum_le {E : Type*} (c p : E → ℝ) (A : List E) (h : ∀ x ∈ A, |c x| ≤ p x) :
    |(A.map c).sum| ≤ (A.map p).sum := by
  induction A with
  | nil => simp
  | cons x A ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h x (by simp)
    have h2 := ih (fun y hy => h y (by simp [hy]))
    exact (abs_add_le _ _).trans (add_le_add h1 h2)

theorem sum_nonneg' {E : Type*} (f : E → ℝ) (A : List E) (h : ∀ e ∈ A, 0 ≤ f e) :
    0 ≤ (A.map f).sum := by
  apply List.sum_nonneg
  intro x hx
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
  exact h y hy

theorem sum_ge_one (c : ℝ) (A : List (ℝ × ℝ)) (hA : A ≠ []) :
    1 ≤ (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * (1:ℝ)).sum := by
  have hne : (A.map fun e : ℝ × ℝ => e.1) ≠ [] := fun h => hA (List.map_eq_nil_iff.1 h)
  have hm := lmax_mem hne
  generalize lmax (A.map fun e => e.1) = m at hm
  obtain ⟨e, he, hem⟩ := List.mem_map.1 hm
  have hem' : e.1 = m := hem
  have key : ∀ (B : List (ℝ × ℝ)), e ∈ B →
      1 ≤ (B.map fun e => Real.exp (c * (e.1 - m)) * (1:ℝ)).sum := by
    intro B
    induction B with
    | nil => intro h; simp at h
    | cons x B ih =>
      intro h
      simp only [List.map_cons, List.sum_cons]
      have hnn : 0 ≤ (B.map fun e : ℝ × ℝ => Real.exp (c * (e.1 - m)) * (1:ℝ)).sum :=
        sum_nonneg' _ _ (fun y _ => by positivity)
      rcases List.mem_cons.1 h with h1 | h1
      · have : Real.exp (c * (x.1 - m)) = 1 := by rw [← h1, hem']; simp
        linarith
      · have := ih h1
        have := Real.exp_pos (c * (x.1 - m))
        linarith
  exact key A he

theorem sum_le_len (c m Bd : ℝ) (a : ℝ × ℝ → ℝ) (hc : 0 ≤ c) (A : List (ℝ × ℝ))
    (hm : ∀ e ∈ A, e.1 ≤ m) (ha : ∀ e ∈ A, 0 ≤ a e ∧ a e ≤ Bd) :
    (A.map fun e => Real.exp (c * (e.1 - m)) * a e).sum ≤ (A.length : ℝ) * Bd := by
  induction A with
  | nil => simp
  | cons x A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    have h2 := ih (fun y hy => hm y (by simp [hy])) (fun y hy => ha y (by simp [hy]))
    have hx := hm x (by simp)
    have hax := ha x (by simp)
    have hE : Real.exp (c * (x.1 - m)) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith)
    have h3 : Real.exp (c * (x.1 - m)) * a x ≤ 1 * Bd :=
      mul_le_mul hE hax.2 hax.1 zero_le_one
    linarith

/-- one exp step at a nonpositive argument -/
theorem exp_step (F : Rounding) (x r8 r9 : ℝ) (hx : x ≤ 0) (h8 : F.add x r8) (h9 : F.exp r8 r9) :
    0 ≤ r9 ∧ r9 ≤ Real.exp ((1 - F.u) * x) * (1 + F.ue) + F.ηe ∧
    Real.exp ((1 + F.u) * x) * (1 - F.ue) - F.ηe ≤ r9 ∧
    |r9 - Real.exp x| ≤ Real.exp ((1 - F.u) * x) * (1 + F.ue) + F.ηe - Real.exp x := by
  obtain ⟨δ, hδ, rfl⟩ := h8
  obtain ⟨δe, e, hδe, he, rfl, hpos⟩ := h9
  have hδ' := abs_le.1 hδ
  have hδe' := abs_le.1 hδe
  have he' := abs_le.1 he
  have hu := F.hu
  have hue := F.hue
  have hue1 := F.hue1
  have hup : Real.exp (x * (1 + δ)) ≤ Real.exp ((1 - F.u) * x) :=
    Real.exp_le_exp.2 (by nlinarith)
  have hlo : Real.exp ((1 + F.u) * x) ≤ Real.exp (x * (1 + δ)) :=
    Real.exp_le_exp.2 (by nlinarith)
  have hp1 := Real.exp_pos (x * (1 + δ))
  have hpa := Real.exp_pos ((1 - F.u) * x)
  have hpb := Real.exp_pos ((1 + F.u) * x)
  have hpw := Real.exp_pos x
  have hab : Real.exp ((1 - F.u) * x) * Real.exp ((1 + F.u) * x) = Real.exp x * Real.exp x := by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have hba : Real.exp ((1 + F.u) * x) ≤ Real.exp ((1 - F.u) * x) :=
    Real.exp_le_exp.2 (by nlinarith)
  have h2w : 2 * Real.exp x ≤ Real.exp ((1 - F.u) * x) + Real.exp ((1 + F.u) * x) := by
    nlinarith [sq_nonneg (Real.exp ((1 - F.u) * x) - Real.exp ((1 + F.u) * x))]
  have hU : Real.exp (x * (1 + δ)) * (1 + δe) + e ≤
      Real.exp ((1 - F.u) * x) * (1 + F.ue) + F.ηe := by nlinarith
  have hL : Real.exp ((1 + F.u) * x) * (1 - F.ue) - F.ηe ≤
      Real.exp (x * (1 + δ)) * (1 + δe) + e := by nlinarith
  refine ⟨hpos, hU, hL, ?_⟩
  rw [abs_le]
  constructor <;> nlinarith

/-- one rounded addition -/
theorem add_step (F : Rounding) (a c A C ba bc p w : ℝ) (h : F.add (a + c) w)
    (ha : |a - A| ≤ ba) (hc : |c - C| ≤ bc) (hp : |A + C| ≤ p) :
    |w - (A + C)| ≤ (1 + F.u) * (ba + bc) + F.u * p := by
  obtain ⟨δ, hδ, rfl⟩ := h
  have hu := F.hu
  have e1 : (a + c) * (1 + δ) - (A + C) = ((a - A) + (c - C)) * (1 + δ) + δ * (A + C) := by ring
  rw [e1]
  have h1 : |((a - A) + (c - C)) * (1 + δ)| ≤ (ba + bc) * (1 + F.u) := by
    rw [abs_mul]
    apply mul_le_mul ((abs_add_le _ _).trans (add_le_add ha hc)) _ (abs_nonneg _)
      (by linarith [abs_nonneg (a - A), abs_nonneg (c - C)])
    have := abs_le.1 hδ
    rw [abs_le]; constructor <;> linarith
  have h2 : |δ * (A + C)| ≤ F.u * p := by
    rw [abs_mul]
    exact mul_le_mul hδ hp (abs_nonneg _) hu
  linarith [abs_add_le (((a - A) + (c - C)) * (1 + δ)) (δ * (A + C))]

theorem fsum_tree {E : Type*} (F : Rounding) (term : E → ℝ → Prop) (c b p : E → ℝ) :
    ∀ (t : Tree E) (D : ℕ) (w : ℝ), t.depth ≤ D →
      (∀ x ∈ t.flat, ∀ y, term x y → |y - c x| ≤ b x) → (∀ x ∈ t.flat, |c x| ≤ p x) →
      Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
      |w - (t.flat.map c).sum| ≤
        (1 + F.u) ^ D * (t.flat.map fun x => b x + p x).sum - (t.flat.map p).sum := by
  intro t
  induction t with
  | leaf l =>
    intro D w _ hb hp h
    cases h with
    | leaf h =>
      obtain ⟨x, rfl, hx⟩ := h
      simp only [Tree.flat, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      have h1 := hb x (by simp [Tree.flat]) w hx
      have h2 := hp x (by simp [Tree.flat])
      have h3 : (1:ℝ) ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith [F.hu])
      have h4 : 0 ≤ b x + p x := by linarith [abs_nonneg (w - c x), abs_nonneg (c x)]
      nlinarith
  | node l r ihl ihr =>
    intro D w hD hb hp h
    cases h with
    | node hl hr hadd =>
      rename_i a c'
      simp only [Tree.depth] at hD
      obtain ⟨D', rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
      have h1 := ihl D' a (by omega) (fun x hx => hb x (by simp [Tree.flat, hx]))
        (fun x hx => hp x (by simp [Tree.flat, hx])) hl
      have h2 := ihr D' c' (by omega) (fun x hx => hb x (by simp [Tree.flat, hx]))
        (fun x hx => hp x (by simp [Tree.flat, hx])) hr
      have hP := abs_sum_le c p (l.flat ++ r.flat) (fun x hx => hp x (by simpa [Tree.flat] using hx))
      simp only [List.map_append, List.sum_append] at hP
      simp only [Tree.flat, List.map_append, List.sum_append]
      have h3 := add_step F a c' _ _ _ _ _ w hadd h1 h2 hP
      refine h3.trans (le_of_eq ?_)
      ring

theorem fsum_tree_lo {E : Type*} (F : Rounding) (term : E → ℝ → Prop) (lo : E → ℝ) :
    ∀ (t : Tree E) (D : ℕ) (w : ℝ), t.depth ≤ D →
      (∀ x ∈ t.flat, ∀ y, term x y → lo x ≤ y) → (∀ x ∈ t.flat, 0 ≤ lo x) →
      Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
      (1 - F.u) ^ D * (t.flat.map lo).sum ≤ w := by
  intro t
  have hu := F.hu
  have hu1 := F.hu1
  induction t with
  | leaf l =>
    intro D w _ hb hp h
    cases h with
    | leaf h =>
      obtain ⟨x, rfl, hx⟩ := h
      simp only [Tree.flat, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      have h1 := hb x (by simp [Tree.flat]) w hx
      have h2 := hp x (by simp [Tree.flat])
      have h3 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
      have h4 : (1 - F.u) ^ D * lo x ≤ 1 * lo x := mul_le_mul_of_nonneg_right h3 h2
      linarith
  | node l r ihl ihr =>
    intro D w hD hb hp h
    cases h with
    | node hl hr hadd =>
      rename_i a c'
      simp only [Tree.depth] at hD
      obtain ⟨D', rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
      have h1 := ihl D' a (by omega) (fun x hx => hb x (by simp [Tree.flat, hx]))
        (fun x hx => hp x (by simp [Tree.flat, hx])) hl
      have h2 := ihr D' c' (by omega) (fun x hx => hb x (by simp [Tree.flat, hx]))
        (fun x hx => hp x (by simp [Tree.flat, hx])) hr
      have hl0 := sum_nonneg' lo l.flat (fun x hx => hp x (by simp [Tree.flat, hx]))
      have hr0 := sum_nonneg' lo r.flat (fun x hx => hp x (by simp [Tree.flat, hx]))
      simp only [Tree.flat, List.map_append, List.sum_append]
      obtain ⟨δ, hδ, rfl⟩ := hadd
      have hδ' := abs_le.1 hδ
      have hpw : 0 ≤ (1 - F.u) ^ D' := pow_nonneg (by linarith) _
      have e1 : 0 ≤ (1 - F.u) ^ D' * (l.flat.map lo).sum := mul_nonneg hpw hl0
      have e2 : 0 ≤ (1 - F.u) ^ D' * (r.flat.map lo).sum := mul_nonneg hpw hr0
      rw [pow_succ]
      nlinarith

/-- depth below length -/
theorem depth_lt_length {E : Type*} : ∀ (t : Tree E), (∀ b ∈ t.leaves, b ≠ []) →
    t.depth + 1 ≤ t.flat.length := by
  intro t
  induction t with
  | leaf l =>
    intro h
    have := h l (by simp [Tree.leaves])
    simp only [Tree.depth, Tree.flat]
    have := List.length_pos_iff.2 this
    omega
  | node l r ihl ihr =>
    intro h
    have h1 := ihl (fun b hb => h b (by simp [Tree.leaves, hb]))
    have h2 := ihr (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp only [Tree.depth, Tree.flat, List.length_append]
    omega

theorem U_child (F : Rounding) (t xc Oc Rc Pc αc K r8 r9 r10 : ℝ) (ht : t ≤ 0)
    (h8 : F.add t r8) (h9 : F.exp r8 r9) (h10 : F.mul (xc * r9) r10)
    (hx : |xc - Oc| ≤ K * Rc - Pc + αc) (hO : |Oc| ≤ Pc) :
    |r10 - Real.exp t * Oc| ≤
      (K * Rc + αc) * ((1 + F.u) * (Real.exp ((1 - F.u) * t) * (1 + F.ue) + F.ηe))
        - Real.exp t * Pc + F.η := by
  obtain ⟨h90, h9u, _, h9a⟩ := exp_step F t r8 r9 ht h8 h9
  obtain ⟨δ, e, hδ, he, rfl, _⟩ := h10
  generalize Real.exp ((1 - F.u) * t) * (1 + F.ue) + F.ηe = hi at *
  generalize Real.exp t = θ at *
  have hu := F.hu
  have hu1 := F.hu1
  have hδ' := abs_le.1 hδ
  have h9a' := abs_le.1 h9a
  have e1 : xc * r9 * (1 + δ) + e - θ * Oc
      = (xc - Oc) * (r9 * (1 + δ)) + Oc * (r9 * (1 + δ) - θ) + e := by ring
  rw [e1]
  have hρ0 : 0 ≤ r9 * (1 + δ) := mul_nonneg h90 (by linarith)
  have hp1 : 0 ≤ (δ + F.u) * r9 := mul_nonneg (by linarith) h90
  have hp2 : 0 ≤ (F.u - δ) * r9 := mul_nonneg (by linarith) h90
  have hp3 : 0 ≤ F.u * (hi - r9) := mul_nonneg hu (by linarith)
  have hρ1 : r9 * (1 + δ) ≤ (1 + F.u) * hi := by nlinarith
  have hρ2 : |r9 * (1 + δ) - θ| ≤ (1 + F.u) * hi - θ := by
    rw [abs_le]; constructor <;> nlinarith
  have hB : 0 ≤ K * Rc - Pc + αc := le_trans (abs_nonneg _) hx
  have t1 : |(xc - Oc) * (r9 * (1 + δ))| ≤ (K * Rc - Pc + αc) * ((1 + F.u) * hi) := by
    rw [abs_mul, abs_of_nonneg hρ0]
    exact mul_le_mul hx hρ1 hρ0 hB
  have t2 : |Oc * (r9 * (1 + δ) - θ)| ≤ Pc * ((1 + F.u) * hi - θ) := by
    rw [abs_mul]
    exact mul_le_mul hO hρ2 (abs_nonneg _) (le_trans (abs_nonneg _) hO)
  have t3 := abs_add_three ((xc - Oc) * (r9 * (1 + δ))) (Oc * (r9 * (1 + δ) - θ)) e
  have e2 : (K * Rc - Pc + αc) * ((1 + F.u) * hi) + Pc * ((1 + F.u) * hi - θ)
      = (K * Rc + αc) * ((1 + F.u) * hi) - θ * Pc := by ring
  linarith

theorem U_account (ue ηe η N K G j B nL nR RL RR R1L R1R aL aR : ℝ)
    (hue : 0 ≤ ue) (hηe : 0 ≤ ηe) (hη : 0 ≤ η) (hK1 : 1 ≤ K) (hKG : K ≤ G)
    (hj : 0 ≤ j) (hB : 0 ≤ B)
    (haL0 : 0 ≤ aL) (haL1 : aL ≤ 1) (haR0 : 0 ≤ aR) (haR1 : aR ≤ 1) (hmax : aL = 1 ∨ aR = 1)
    (hRL0 : 0 ≤ RL) (hRL : RL ≤ nL * B) (hRR0 : 0 ≤ RR) (hRR : RR ≤ nR * B)
    (h1L : 1 ≤ R1L) (h1L' : R1L ≤ nL) (h1R : 1 ≤ R1R) (h1R' : R1R ≤ nR) (hN : nL + nR ≤ N) :
    (K * RL + G * ((2 * nL - 1) * η * R1L + j * nL * B * ηe)) * (aL * (1 + ue) + ηe)
      + (K * RR + G * ((2 * nR - 1) * η * R1R + j * nR * B * ηe)) * (aR * (1 + ue) + ηe) + 2 * η
    ≤ K * (1 + ue) * (aL * RL + aR * RR)
      + G * (1 + ue + N * ηe) * ((2 * (nL + nR) - 1) * η * (aL * R1L + aR * R1R)
          + (j + 1) * (nL + nR) * B * ηe) := by
  have hnL : 1 ≤ nL := le_trans h1L h1L'
  have hnR : 1 ≤ nR := le_trans h1R h1R'
  have hG1 : 1 ≤ G := le_trans hK1 hKG
  have hν : ηe ≤ N * ηe := by nlinarith
  have hν0 : 0 ≤ N * ηe := le_trans hηe hν
  have hQ1 : (2 * nL - 1) * (R1L * (aL * (1 + ue) + ηe))
      ≤ (2 * nL - 1) * ((1 + ue) * (aL * R1L) + N * ηe) :=
    mul_le_mul_of_nonneg_left
      (by nlinarith [mul_le_mul_of_nonneg_right (show R1L ≤ N by linarith) hηe]) (by linarith)
  have hQ2 : (2 * nR - 1) * (R1R * (aR * (1 + ue) + ηe))
      ≤ (2 * nR - 1) * ((1 + ue) * (aR * R1R) + N * ηe) :=
    mul_le_mul_of_nonneg_left
      (by nlinarith [mul_le_mul_of_nonneg_right (show R1R ≤ N by linarith) hηe]) (by linarith)
  have hρL0 : 0 ≤ aL * R1L := mul_nonneg haL0 (by linarith)
  have hρR0 : 0 ≤ aR * R1R := mul_nonneg haR0 (by linarith)
  have hs3 : (2 * nL - 1) * (aL * R1L) + (2 * nR - 1) * (aR * R1R) + 2
      ≤ (2 * (nL + nR) - 1) * (aL * R1L + aR * R1R) := by
    rcases hmax with h | h
    · subst h
      nlinarith [mul_nonneg (show 0 ≤ nR - 1 by linarith) (show 0 ≤ R1L - 1 by linarith),
        mul_nonneg (show 0 ≤ nL by linarith) hρR0]
    · subst h
      nlinarith [mul_nonneg (show 0 ≤ nL - 1 by linarith) (show 0 ≤ R1R - 1 by linarith),
        mul_nonneg (show 0 ≤ nR by linarith) hρL0]
  have hρ : 1 ≤ aL * R1L + aR * R1R := by
    rcases hmax with h | h
    · subst h; linarith
    · subst h; linarith
  have hT : 1 ≤ (2 * (nL + nR) - 1) * (aL * R1L + aR * R1R) := by nlinarith
  have hQ : (2 * nL - 1) * (R1L * (aL * (1 + ue) + ηe))
      + (2 * nR - 1) * (R1R * (aR * (1 + ue) + ηe))
      ≤ (1 + ue + N * ηe) * ((2 * (nL + nR) - 1) * (aL * R1L + aR * R1R)) - 2 * (1 + ue) := by
    have h5 : (2 * (nL + nR) - 2) * (N * ηe)
        ≤ ((2 * (nL + nR) - 1) * (aL * R1L + aR * R1R)) * (N * ηe) :=
      mul_le_mul_of_nonneg_right (by
        linarith [mul_nonneg (show 0 ≤ 2 * (nL + nR) - 1 by linarith)
          (show 0 ≤ aL * R1L + aR * R1R - 1 by linarith)]) hν0
    linarith [mul_le_mul_of_nonneg_left hs3 (show 0 ≤ 1 + ue by linarith)]
  have hGη : 0 ≤ G * η := mul_nonneg (by linarith) hη
  have E1 : G * η * ((2 * nL - 1) * (R1L * (aL * (1 + ue) + ηe))
      + (2 * nR - 1) * (R1R * (aR * (1 + ue) + ηe))) + 2 * η
      ≤ G * η * ((1 + ue + N * ηe) * ((2 * (nL + nR) - 1) * (aL * R1L + aR * R1R))) := by
    have h6 := mul_le_mul_of_nonneg_left hQ hGη
    have h7 : 0 ≤ η * (G * (1 + ue) - 1) := mul_nonneg hη
      (by linarith [mul_nonneg (show 0 ≤ G - 1 by linarith) (show 0 ≤ 1 + ue by linarith)])
    linarith
  have hhiL : aL * (1 + ue) + ηe ≤ 1 + ue + N * ηe := by
    linarith [mul_le_mul_of_nonneg_right haL1 (show 0 ≤ 1 + ue by linarith)]
  have hhiR : aR * (1 + ue) + ηe ≤ 1 + ue + N * ηe := by
    linarith [mul_le_mul_of_nonneg_right haR1 (show 0 ≤ 1 + ue by linarith)]
  have hG0 : 0 ≤ G := by linarith
  have hnB_L : 0 ≤ nL * B := mul_nonneg (by linarith) hB
  have hnB_R : 0 ≤ nR * B := mul_nonneg (by linarith) hB
  have k1 : K * RL ≤ G * (nL * B) := mul_le_mul hKG hRL hRL0 hG0
  have k2 : K * RR ≤ G * (nR * B) := mul_le_mul hKG hRR hRR0 hG0
  have k3 : G * j * (nL * B) * ηe * (aL * (1 + ue) + ηe)
      ≤ G * j * (nL * B) * ηe * (1 + ue + N * ηe) :=
    mul_le_mul_of_nonneg_left hhiL
      (mul_nonneg (mul_nonneg (mul_nonneg hG0 hj) hnB_L) hηe)
  have k4 : G * j * (nR * B) * ηe * (aR * (1 + ue) + ηe)
      ≤ G * j * (nR * B) * ηe * (1 + ue + N * ηe) :=
    mul_le_mul_of_nonneg_left hhiR
      (mul_nonneg (mul_nonneg (mul_nonneg hG0 hj) hnB_R) hηe)
  have k5 := mul_le_mul_of_nonneg_right k1 hηe
  have k6 := mul_le_mul_of_nonneg_right k2 hηe
  have k7 : 0 ≤ G * ((nL + nR) * B) * ηe * (ue + N * ηe) :=
    mul_nonneg (mul_nonneg (mul_nonneg hG0 (by linarith)) hηe) (by linarith)
  linarith

theorem U_merge_real (F : Rounding)
    (N K G j B nL nR xL xR OL OR RL RR PL PR R1L R1R tL tR r8 r9 r10 r11 r12 r13 r14 : ℝ)
    (hK1 : 1 ≤ K) (hKG : K ≤ G) (hj : 0 ≤ j) (hB : 0 ≤ B)
    (htL : tL ≤ 0) (htR : tR ≤ 0) (hmax : tL = 0 ∨ tR = 0)
    (hRL0 : 0 ≤ RL) (hRL : RL ≤ nL * B) (hRR0 : 0 ≤ RR) (hRR : RR ≤ nR * B)
    (h1L : 1 ≤ R1L) (h1L' : R1L ≤ nL) (h1R : 1 ≤ R1R) (h1R' : R1R ≤ nR) (hN : nL + nR ≤ N)
    (h8 : F.add tL r8) (h9 : F.exp r8 r9) (h10 : F.mul (xL * r9) r10)
    (h11 : F.add tR r11) (h12 : F.exp r11 r12) (h13 : F.mul (xR * r12) r13)
    (h14 : F.add (r10 + r13) r14)
    (hL : |xL - OL| ≤ K * RL - PL + G * ((2 * nL - 1) * F.η * R1L + j * nL * B * F.ηe))
    (hOL : |OL| ≤ PL)
    (hR : |xR - OR| ≤ K * RR - PR + G * ((2 * nR - 1) * F.η * R1R + j * nR * B * F.ηe))
    (hOR : |OR| ≤ PR) :
    |r14 - (Real.exp tL * OL + Real.exp tR * OR)| ≤
      K * ((1 + F.u) ^ 2 * (1 + F.ue))
          * (Real.exp ((1 - F.u) * tL) * RL + Real.exp ((1 - F.u) * tR) * RR)
        - (Real.exp tL * PL + Real.exp tR * PR)
        + G * ((1 + F.u) ^ 2 * (1 + F.ue + N * F.ηe))
          * ((2 * (nL + nR) - 1) * F.η
              * (Real.exp ((1 - F.u) * tL) * R1L + Real.exp ((1 - F.u) * tR) * R1R)
            + (j + 1) * (nL + nR) * B * F.ηe) := by
  have hu := F.hu
  have hu1 := F.hu1
  have cL := U_child F tL xL OL RL PL _ K r8 r9 r10 htL h8 h9 h10 hL hOL
  have cR := U_child F tR xR OR RR PR _ K r11 r12 r13 htR h11 h12 h13 hR hOR
  have hP : |Real.exp tL * OL + Real.exp tR * OR| ≤ Real.exp tL * PL + Real.exp tR * PR := by
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul, abs_of_pos (Real.exp_pos _)]
      exact mul_le_mul_of_nonneg_left hOL (Real.exp_pos _).le
    · rw [abs_mul, abs_of_pos (Real.exp_pos _)]
      exact mul_le_mul_of_nonneg_left hOR (Real.exp_pos _).le
  have h := add_step F r10 r13 _ _ _ _ _ r14 h14 cL cR hP
  have haL1 : Real.exp ((1 - F.u) * tL) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith)
  have haR1 : Real.exp ((1 - F.u) * tR) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith)
  have hmax' : Real.exp ((1 - F.u) * tL) = 1 ∨ Real.exp ((1 - F.u) * tR) = 1 := by
    rcases hmax with h0 | h0
    · left; rw [h0]; simp
    · right; rw [h0]; simp
  have acc := U_account F.ue F.ηe F.η N K G j B nL nR RL RR R1L R1R
    (Real.exp ((1 - F.u) * tL)) (Real.exp ((1 - F.u) * tR)) F.hue F.hηe F.hη hK1 hKG hj hB
    (Real.exp_pos _).le haL1 (Real.exp_pos _).le haR1 hmax' hRL0 hRL hRR0 hRR h1L h1L' h1R h1R' hN
  generalize Real.exp ((1 - F.u) * tL) = aL at *
  generalize Real.exp ((1 - F.u) * tR) = aR at *
  generalize Real.exp tL = θL at *
  generalize Real.exp tR = θR at *
  have m1 := mul_le_mul_of_nonneg_left acc (sq_nonneg (1 + F.u))
  have m2 : 0 ≤ F.η * F.u * (1 + F.u) := mul_nonneg (mul_nonneg F.hη hu) (by linarith)
  refine h.trans ?_
  linarith

theorem L_child (F : Rounding) (t dc Λ Xc nc bc r1 r2 r3 : ℝ) (ht : t ≤ 0)
    (h1 : F.add t r1) (h2 : F.exp r1 r2) (h3 : F.mul (dc * r2) r3)
    (hd0 : 0 ≤ dc) (hd : Λ * Xc - nc * F.ηe - bc * F.η ≤ dc)
    (hΛ0 : 0 ≤ Λ) (hΛ1 : Λ ≤ 1) (hX0 : 0 ≤ Xc) (hXn : Xc ≤ nc) (hb : 0 ≤ bc) :
    (Λ * (1 - F.ue) * (1 - F.u) - F.ηe) * (Real.exp ((1 + F.u) * t) * Xc)
      - nc * F.ηe - (bc + 1) * F.η ≤ r3 := by
  obtain ⟨h20, _, h2l, _⟩ := exp_step F t r1 r2 ht h1 h2
  obtain ⟨δ, e, hδ, he, rfl, _⟩ := h3
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hη := F.hη
  have hδ' := abs_le.1 hδ
  have he' := abs_le.1 he
  have hθ0 : 0 < Real.exp ((1 + F.u) * t) := Real.exp_pos _
  have hθ1 : Real.exp ((1 + F.u) * t) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith)
  generalize Real.exp ((1 + F.u) * t) = θ at *
  have hdr : 0 ≤ dc * r2 := mul_nonneg hd0 h20
  have hstep : dc * r2 * (1 - F.u) - F.η ≤ dc * r2 * (1 + δ) + e := by
    linarith [mul_nonneg hdr (show 0 ≤ δ + F.u by linarith)]
  refine le_trans ?_ hstep
  have hnc : 0 ≤ nc := le_trans hX0 hXn
  have hΛ' : 0 ≤ Λ * (1 - F.ue) * (1 - F.u) :=
    mul_nonneg (mul_nonneg hΛ0 (by linarith)) (by linarith)
  have hΛ'' : Λ * (1 - F.ue) * (1 - F.u) ≤ Λ := by
    linarith [mul_nonneg hΛ0 hue, mul_nonneg (mul_nonneg hΛ0 (show 0 ≤ 1 - F.ue by linarith)) hu]
  have hθX : 0 ≤ θ * Xc := mul_nonneg hθ0.le hX0
  have hθX1 : θ * Xc ≤ Xc := by
    linarith [mul_le_mul_of_nonneg_right hθ1 hX0]
  by_cases hlow : Λ * Xc - nc * F.ηe - bc * F.η ≤ 0
  · have a1 : Λ * (1 - F.ue) * (1 - F.u) * (θ * Xc) ≤ Λ * Xc := by
      linarith [mul_le_mul_of_nonneg_right hΛ'' hθX, mul_le_mul_of_nonneg_left hθX1 hΛ0]
    have a2 : 0 ≤ F.ηe * (θ * Xc) := mul_nonneg hηe hθX
    have a3 : 0 ≤ dc * r2 * (1 - F.u) := mul_nonneg hdr (by linarith)
    linarith
  · have hlow' := not_le.1 hlow
    have hprod : (Λ * Xc - nc * F.ηe - bc * F.η) * (θ * (1 - F.ue) - F.ηe) ≤ dc * r2 := by
      by_cases hč : 0 ≤ θ * (1 - F.ue) - F.ηe
      · exact mul_le_mul hd h2l hč hd0
      · have hč' := not_le.1 hč
        linarith [mul_pos hlow' (show 0 < -(θ * (1 - F.ue) - F.ηe) by linarith)]
    have hprod' := mul_le_mul_of_nonneg_right hprod (show 0 ≤ 1 - F.u by linarith)
    refine le_trans ?_ (sub_le_sub_right hprod' _)
    have b1 : Λ * Xc * F.ηe * (1 - F.u) ≤ Xc * F.ηe := by
      have : Λ * (Xc * F.ηe) ≤ 1 * (Xc * F.ηe) :=
        mul_le_mul_of_nonneg_right hΛ1 (mul_nonneg hX0 hηe)
      linarith [mul_nonneg (mul_nonneg (mul_nonneg hΛ0 hX0) hηe) hu]
    have ha0 : 0 ≤ nc * F.ηe + bc * F.η :=
      add_nonneg (mul_nonneg hnc hηe) (mul_nonneg hb hη)
    have b2 : (nc * F.ηe + bc * F.η) * θ * ((1 - F.ue) * (1 - F.u))
        ≤ (nc * F.ηe + bc * F.η) * θ * 1 :=
      mul_le_mul_of_nonneg_left
        (by linarith [mul_nonneg hue (show 0 ≤ 1 - F.u by linarith)])
        (mul_nonneg ha0 hθ0.le)
    have b3 : 0 ≤ (nc * F.ηe + bc * F.η) * F.ηe * (1 - F.u) :=
      mul_nonneg (mul_nonneg ha0 hηe) (by linarith)
    have b4 : 0 ≤ F.ηe * ((nc - Xc) * (1 - θ)) :=
      mul_nonneg hηe (mul_nonneg (by linarith) (by linarith))
    have b5 : 0 ≤ bc * F.η * (1 - θ) := mul_nonneg (mul_nonneg hb hη) (by linarith)
    linarith

theorem L_merge_real (F : Rounding) (Λ nL nR bL bR dL dR XL XR tL tR r1 r2 r3 r4 r5 r6 r7 : ℝ)
    (htL : tL ≤ 0) (htR : tR ≤ 0)
    (h1 : F.add tL r1) (h2 : F.exp r1 r2) (h3 : F.mul (dL * r2) r3)
    (h4 : F.add tR r4) (h5 : F.exp r4 r5) (h6 : F.mul (dR * r5) r6)
    (h7 : F.add (r3 + r6) r7)
    (hdL0 : 0 ≤ dL) (hdL : Λ * XL - nL * F.ηe - bL * F.η ≤ dL)
    (hdR0 : 0 ≤ dR) (hdR : Λ * XR - nR * F.ηe - bR * F.η ≤ dR)
    (hΛ0 : 0 ≤ Λ) (hΛ1 : Λ ≤ 1) (hXL0 : 0 ≤ XL) (hXLn : XL ≤ nL) (hXR0 : 0 ≤ XR) (hXRn : XR ≤ nR)
    (hbL : 0 ≤ bL) (hbR : 0 ≤ bR)
    (hpos : 0 ≤ (Λ * (1 - F.ue) * (1 - F.u) - F.ηe)
        * (Real.exp ((1 + F.u) * tL) * XL + Real.exp ((1 + F.u) * tR) * XR)
        - (nL + nR) * F.ηe - (bL + bR + 2) * F.η) :
    0 ≤ r7 ∧ (Λ * (1 - F.ue) * (1 - F.u) - F.ηe) * (1 - F.u)
        * (Real.exp ((1 + F.u) * tL) * XL + Real.exp ((1 + F.u) * tR) * XR)
        - (nL + nR) * F.ηe - (bL + bR + 2) * F.η ≤ r7 := by
  have cL := L_child F tL dL Λ XL nL bL r1 r2 r3 htL h1 h2 h3 hdL0 hdL hΛ0 hΛ1 hXL0 hXLn hbL
  have cR := L_child F tR dR Λ XR nR bR r4 r5 r6 htR h4 h5 h6 hdR0 hdR hΛ0 hΛ1 hXR0 hXRn hbR
  obtain ⟨δ, hδ, rfl⟩ := h7
  have hδ' := abs_le.1 hδ
  have hu := F.hu
  have hu1 := F.hu1
  generalize Real.exp ((1 + F.u) * tL) = θL at *
  generalize Real.exp ((1 + F.u) * tR) = θR at *
  have hs : (Λ * (1 - F.ue) * (1 - F.u) - F.ηe) * (θL * XL + θR * XR)
        - (nL + nR) * F.ηe - (bL + bR + 2) * F.η ≤ r3 + r6 := by linarith
  have hs0 : 0 ≤ r3 + r6 := le_trans hpos hs
  have hneg : 0 ≤ (nL + nR) * F.ηe + (bL + bR + 2) * F.η := by
    have h0 : 0 ≤ nL + nR := by linarith
    exact add_nonneg (mul_nonneg h0 F.hηe) (mul_nonneg (by linarith) F.hη)
  have k1 : (r3 + r6) * (1 - F.u) ≤ (r3 + r6) * (1 + δ) :=
    mul_le_mul_of_nonneg_left (by linarith) hs0
  have k2 := mul_le_mul_of_nonneg_right hs (show 0 ≤ 1 - F.u by linarith)
  have k3 : 0 ≤ ((nL + nR) * F.ηe + (bL + bR + 2) * F.η) * F.u := mul_nonneg hneg hu
  constructor
  · exact mul_nonneg hs0 (by linarith)
  · linarith

theorem S_append (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (c : ℝ) (f : ℝ × ℝ → ℝ) (A B : List (ℝ × ℝ)) (hA : A ≠ []) (hB : B ≠ []) :
    S c f (A ++ B) =
      Real.exp (c * (lmax (A.map fun e => e.1)
          - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)))) * S c f A
      + Real.exp (c * (lmax (B.map fun e => e.1)
          - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)))) * S c f B := by
  rw [hS, hS, hS, lmax_map_append _ hA hB, List.map_append, List.sum_append,
    sum_shift c (lmax (A.map fun e => e.1)) _ f A, sum_shift c (lmax (B.map fun e => e.1)) _ f B]

theorem S_le_lmax (A : List (ℝ × ℝ)) : ∀ e ∈ A, e.1 ≤ lmax (A.map fun e => e.1) :=
  fun e he => le_lmax (List.mem_map.2 ⟨e, he, rfl⟩)

theorem sum_lin1 {E : Type*} (α γ : ℝ) (f : E → ℝ) (A : List E) :
    (A.map fun e => α * f e + γ).sum = α * (A.map f).sum + (A.length : ℝ) * γ := by
  induction A with
  | nil => simp
  | cons x A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, ih]
    ring

theorem U_term (F : Rounding) (s m hx ax y q1 q2 : ℝ) (hsm : s ≤ m)
    (h1 : F.add (s - m) q1) (h2 : F.exp q1 q2)
    (hy : |y - q2 * hx| ≤ F.u * |q2 * hx| + F.η) (hha : |hx| ≤ ax) :
    |y - Real.exp (s - m) * hx| ≤
      ax * ((1 + F.u) * (Real.exp ((1 - F.u) * (s - m)) * (1 + F.ue) + F.ηe))
        - Real.exp (s - m) * ax + F.η := by
  obtain ⟨h20, h2u, _, h2a⟩ := exp_step F (s - m) q1 q2 (by linarith) h1 h2
  generalize Real.exp ((1 - F.u) * (s - m)) * (1 + F.ue) + F.ηe = hi at *
  generalize Real.exp (s - m) = θ at *
  have hu := F.hu
  have hax : 0 ≤ ax := le_trans (abs_nonneg _) hha
  have e1 : y - θ * hx = (y - q2 * hx) + hx * (q2 - θ) := by ring
  rw [e1]
  have t1 : |q2 * hx| ≤ hi * ax := by
    rw [abs_mul, abs_of_nonneg h20]
    exact mul_le_mul h2u hha (abs_nonneg _) (le_trans h20 h2u)
  have t2 : |hx * (q2 - θ)| ≤ ax * (hi - θ) := by
    rw [abs_mul]
    exact mul_le_mul hha h2a (abs_nonneg _) hax
  have t3 := abs_add_le (y - q2 * hx) (hx * (q2 - θ))
  have t4 := mul_le_mul_of_nonneg_left t1 hu
  linarith

theorem U_leaf (F : Rounding) (D : ℕ) (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (h a : ℝ × ℝ → ℝ) (Bd N : ℝ) (term : ℝ × ℝ → ℝ → Prop)
    (A : List (ℝ × ℝ)) (hA : A ≠ []) (w : ℝ) (hBd : 0 ≤ Bd) (hN : 0 ≤ N)
    (hha : ∀ e ∈ A, |h e| ≤ a e ∧ a e ≤ Bd)
    (hterm : ∀ x y, term x y → ∃ q1 q2, F.add (x.1 - lmax (A.map fun e => e.1)) q1 ∧
      F.exp q1 q2 ∧ |y - q2 * h x| ≤ F.u * |q2 * h x| + F.η)
    (hs : fsum F D term A w) :
    |w - S 1 h A| ≤ (1 + F.u) ^ (D + 1) * (1 + F.ue) * S (1 - F.u) a A - S 1 a A
      + (1 + F.u) ^ (D + 1) * (1 + F.ue + N * F.ηe)
        * ((2 * (A.length : ℝ) - 1) * F.η * S (1 - F.u) (fun _ => 1) A
            + 1 * (A.length : ℝ) * Bd * F.ηe) := by
  have hR1 := sum_ge_one (1 - F.u) A hA
  have hn1 : (1:ℝ) ≤ (A.length : ℝ) := by
    have := List.length_pos_iff.2 hA
    exact_mod_cast this
  rw [hS 1 h, hS (1 - F.u) a, hS 1 a, hS (1 - F.u) (fun _ => 1)]
  obtain ⟨t, hflat, _, hdepth, hev⟩ := hs
  subst hflat
  have hle := S_le_lmax t.flat
  generalize lmax (t.flat.map fun e => e.1) = m at *
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have hη := F.hη
  have key := fsum_tree F term (fun e => Real.exp (1 * (e.1 - m)) * h e)
    (fun e => (1 + F.u) * (1 + F.ue) * (Real.exp ((1 - F.u) * (e.1 - m)) * a e)
      + ((1 + F.u) * F.ηe * Bd + F.η) - Real.exp (1 * (e.1 - m)) * a e)
    (fun e => Real.exp (1 * (e.1 - m)) * a e) t D w hdepth ?_ ?_ hev
  · have hfun : (fun x : ℝ × ℝ => (1 + F.u) * (1 + F.ue) * (Real.exp ((1 - F.u) * (x.1 - m)) * a x)
        + ((1 + F.u) * F.ηe * Bd + F.η) - Real.exp (1 * (x.1 - m)) * a x
        + Real.exp (1 * (x.1 - m)) * a x)
        = fun x => (1 + F.u) * (1 + F.ue) * (Real.exp ((1 - F.u) * (x.1 - m)) * a x)
          + ((1 + F.u) * F.ηe * Bd + F.η) := by
      funext x; ring
    rw [hfun, sum_lin1] at key
    refine key.trans ?_
    generalize (t.flat.map fun e => Real.exp ((1 - F.u) * (e.1 - m)) * a e).sum = R at *
    generalize (t.flat.map fun e => Real.exp (1 * (e.1 - m)) * a e).sum = P at *
    generalize (t.flat.map fun e => Real.exp ((1 - F.u) * (e.1 - m)) * (1:ℝ)).sum = R1 at *
    generalize (t.flat.length : ℝ) = n at *
    have hp : (1:ℝ) ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith)
    have hX : 0 ≤ (2 * n - 1) * F.η * R1 :=
      mul_nonneg (mul_nonneg (by linarith) hη) (by linarith)
    have h1 : n * F.η ≤ (2 * n - 1) * F.η * R1 := by
      nlinarith [mul_nonneg (mul_nonneg (show 0 ≤ 2 * n - 1 by linarith) hη)
        (show 0 ≤ R1 - 1 by linarith), mul_nonneg (show 0 ≤ n - 1 by linarith) hη]
    have hY : 0 ≤ 1 * n * Bd * F.ηe :=
      mul_nonneg (mul_nonneg (by linarith) hBd) hηe
    have hT : n * ((1 + F.u) * F.ηe * Bd + F.η)
        ≤ (1 + F.u) * ((2 * n - 1) * F.η * R1 + 1 * n * Bd * F.ηe) := by
      linarith [mul_nonneg hu hX]
    have hT2 : (1 + F.u) * ((2 * n - 1) * F.η * R1 + 1 * n * Bd * F.ηe)
        ≤ (1 + F.u) * ((1 + F.ue + N * F.ηe) * ((2 * n - 1) * F.η * R1 + 1 * n * Bd * F.ηe)) := by
      apply mul_le_mul_of_nonneg_left _ (by linarith)
      have : 0 ≤ (F.ue + N * F.ηe) * ((2 * n - 1) * F.η * R1 + 1 * n * Bd * F.ηe) :=
        mul_nonneg (add_nonneg hue (mul_nonneg hN hηe)) (add_nonneg hX hY)
      linarith
    have hT3 := mul_le_mul_of_nonneg_left (hT.trans hT2) (show 0 ≤ (1 + F.u) ^ D by linarith)
    rw [pow_succ]
    linarith
  · intro x hx y hxy
    obtain ⟨q1, q2, h1, h2, h3⟩ := hterm x y hxy
    have hU := U_term F x.1 m (h x) (a x) y q1 q2 (hle x hx) h1 h2 h3 (hha x hx).1
    simp only [one_mul]
    have hab := (hha x hx).2
    have hm1 := mul_le_mul_of_nonneg_left hab (mul_nonneg (show 0 ≤ 1 + F.u by linarith) hηe)
    linarith
  · intro x hx
    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    exact mul_le_mul_of_nonneg_left (hha x hx).1 (Real.exp_pos _).le

theorem L_leaf (F : Rounding) (D : ℕ) (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (A : List (ℝ × ℝ)) (w : ℝ)
    (hs : fsum F D (fun x y => ∃ q1 q2, F.add (x.1 - lmax (A.map fun e => e.1)) q1 ∧
      F.exp q1 q2 ∧ y = q2) A w) :
    0 ≤ w ∧ (1 - F.u) ^ D * (1 - F.ue) * S (1 + F.u) (fun _ => 1) A
      - (A.length : ℝ) * F.ηe ≤ w := by
  rw [hS (1 + F.u) (fun _ => 1)]
  obtain ⟨t, hflat, _, hdepth, hev⟩ := hs
  subst hflat
  have hle := S_le_lmax t.flat
  generalize lmax (t.flat.map fun e => e.1) = m at *
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hηe := F.hηe
  have key := fsum_tree_lo F _
    (fun e => max 0 (Real.exp ((1 + F.u) * (e.1 - m)) * (1 - F.ue) - F.ηe)) t D w hdepth ?_ ?_ hev
  · have hsum : (t.flat.map fun e : ℝ × ℝ =>
          (1 - F.ue) * (Real.exp ((1 + F.u) * (e.1 - m)) * (1:ℝ)) + (-F.ηe)).sum
        ≤ (t.flat.map fun e : ℝ × ℝ =>
          max 0 (Real.exp ((1 + F.u) * (e.1 - m)) * (1 - F.ue) - F.ηe)).sum := by
      apply List.sum_le_sum
      intro e _
      exact le_trans (le_of_eq (by ring)) (le_max_right _ _)
    rw [sum_lin1] at hsum
    have hnn : 0 ≤ (t.flat.map fun e : ℝ × ℝ =>
          max 0 (Real.exp ((1 + F.u) * (e.1 - m)) * (1 - F.ue) - F.ηe)).sum :=
      sum_nonneg' _ _ (fun e _ => le_max_left _ _)
    generalize (t.flat.map fun e : ℝ × ℝ =>
          max 0 (Real.exp ((1 + F.u) * (e.1 - m)) * (1 - F.ue) - F.ηe)).sum = L at *
    generalize (t.flat.map fun e => Real.exp ((1 + F.u) * (e.1 - m)) * (1:ℝ)).sum = R at *
    have hn0 : (0:ℝ) ≤ (t.flat.length : ℝ) := Nat.cast_nonneg _
    generalize (t.flat.length : ℝ) = n at *
    have hp0 : 0 ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) _
    have hp1 : (1 - F.u) ^ D ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have k1 := mul_le_mul_of_nonneg_left hsum hp0
    have k2 : (1 - F.u) ^ D * (n * F.ηe) ≤ 1 * (n * F.ηe) :=
      mul_le_mul_of_nonneg_right hp1 (mul_nonneg hn0 hηe)
    constructor
    · exact le_trans (mul_nonneg hp0 hnn) key
    · linarith
  · intro x hx y hxy
    obtain ⟨q1, q2, h1, h2, rfl⟩ := hxy
    obtain ⟨h20, _, h2l, _⟩ := exp_step F (x.1 - m) q1 y (by linarith [hle x hx]) h1 h2
    exact max_le h20 h2l
  · intro x _
    exact le_max_left _ _

theorem S_facts (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (c : ℝ) (hc : 0 ≤ c) (h a : ℝ × ℝ → ℝ) (Bd : ℝ) (A : List (ℝ × ℝ)) (hA : A ≠ [])
    (hha : ∀ e ∈ A, |h e| ≤ a e ∧ a e ≤ Bd) :
    0 ≤ S c a A ∧ S c a A ≤ (A.length : ℝ) * Bd ∧ 1 ≤ S c (fun _ => 1) A ∧
      S c (fun _ => 1) A ≤ (A.length : ℝ) ∧ |S c h A| ≤ S c a A := by
  have ha0 : ∀ e ∈ A, 0 ≤ a e := fun e he => le_trans (abs_nonneg _) (hha e he).1
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [hS]
    exact sum_nonneg' _ _ (fun e he => mul_nonneg (Real.exp_pos _).le (ha0 e he))
  · rw [hS]
    exact sum_le_len c _ Bd a hc A (S_le_lmax A) (fun e he => ⟨ha0 e he, (hha e he).2⟩)
  · rw [hS]
    exact sum_ge_one c A hA
  · rw [hS]
    have := sum_le_len c (lmax (A.map fun e => e.1)) 1 (fun _ => 1) hc A (S_le_lmax A)
      (fun _ _ => ⟨zero_le_one, le_refl 1⟩)
    linarith
  · rw [hS, hS]
    apply abs_sum_le
    intro e he
    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    exact mul_le_mul_of_nonneg_left (hha e he).1 (Real.exp_pos _).le

theorem U_merge_list (F : Rounding) (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (h a : ℝ × ℝ → ℝ) (Bd N K G j : ℝ)
    (A B : List (ℝ × ℝ)) (hA : A ≠ []) (hB : B ≠ [])
    (xL xR r8 r9 r10 r11 r12 r13 r14 : ℝ)
    (hK1 : 1 ≤ K) (hKG : K ≤ G) (hj : 0 ≤ j) (hBd : 0 ≤ Bd)
    (hha : ∀ e ∈ A ++ B, |h e| ≤ a e ∧ a e ≤ Bd)
    (hN : ((A ++ B).length : ℝ) ≤ N)
    (h8 : F.add (lmax (A.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))) r8)
    (h9 : F.exp r8 r9) (h10 : F.mul (xL * r9) r10)
    (h11 : F.add (lmax (B.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))) r11)
    (h12 : F.exp r11 r12) (h13 : F.mul (xR * r12) r13) (h14 : F.add (r10 + r13) r14)
    (hL : |xL - S 1 h A| ≤ K * S (1 - F.u) a A - S 1 a A
      + G * ((2 * (A.length : ℝ) - 1) * F.η * S (1 - F.u) (fun _ => 1) A
          + j * (A.length : ℝ) * Bd * F.ηe))
    (hR : |xR - S 1 h B| ≤ K * S (1 - F.u) a B - S 1 a B
      + G * ((2 * (B.length : ℝ) - 1) * F.η * S (1 - F.u) (fun _ => 1) B
          + j * (B.length : ℝ) * Bd * F.ηe)) :
    |r14 - S 1 h (A ++ B)| ≤
      K * ((1 + F.u) ^ 2 * (1 + F.ue)) * S (1 - F.u) a (A ++ B) - S 1 a (A ++ B)
      + G * ((1 + F.u) ^ 2 * (1 + F.ue + N * F.ηe))
        * ((2 * ((A ++ B).length : ℝ) - 1) * F.η * S (1 - F.u) (fun _ => 1) (A ++ B)
            + (j + 1) * ((A ++ B).length : ℝ) * Bd * F.ηe) := by
  have hu1 := F.hu1
  have hhaA : ∀ e ∈ A, |h e| ≤ a e ∧ a e ≤ Bd := fun e he => hha e (List.mem_append_left _ he)
  have hhaB : ∀ e ∈ B, |h e| ≤ a e ∧ a e ≤ Bd := fun e he => hha e (List.mem_append_right _ he)
  obtain ⟨a1, a2, a3, a4, _⟩ := S_facts S hS (1 - F.u) (by linarith) h a Bd A hA hhaA
  obtain ⟨b1, b2, b3, b4, _⟩ := S_facts S hS (1 - F.u) (by linarith) h a Bd B hB hhaB
  obtain ⟨_, _, _, _, a5⟩ := S_facts S hS 1 zero_le_one h a Bd A hA hhaA
  obtain ⟨_, _, _, _, b5⟩ := S_facts S hS 1 zero_le_one h a Bd B hB hhaB
  rw [List.length_append, Nat.cast_add] at hN
  rw [S_append S hS 1 h A B hA hB, S_append S hS (1 - F.u) a A B hA hB,
    S_append S hS 1 a A B hA hB, S_append S hS (1 - F.u) (fun _ => 1) A B hA hB]
  simp only [one_mul, List.length_append, Nat.cast_add]
  have hmax : lmax (A.map fun e => e.1)
        - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) = 0 ∨
      lmax (B.map fun e => e.1)
        - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) = 0 := by
    rcases le_total (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) with h0 | h0
    · right; rw [max_eq_right h0]; ring
    · left; rw [max_eq_left h0]; ring
  exact U_merge_real F N K G j Bd _ _ xL xR _ _ _ _ _ _ _ _ _ _ r8 r9 r10 r11 r12 r13 r14
    hK1 hKG hj hBd (by linarith [le_max_left (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))])
    (by linarith [le_max_right (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))])
    hmax a1 a2 b1 b2 a3 a4 b3 b4 hN h8 h9 h10 h11 h12 h13 h14 hL a5 hR b5

theorem L_merge_list (F : Rounding) (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (N Λ : ℝ) (A B : List (ℝ × ℝ)) (hA : A ≠ []) (hB : B ≠ [])
    (dL dR r1 r2 r3 r4 r5 r6 r7 : ℝ)
    (hΛ0 : 0 ≤ Λ) (hΛ1 : Λ ≤ 1) (hN : ((A ++ B).length : ℝ) ≤ N)
    (hg : N * F.ηe + 2 * N * F.η ≤ Λ * (1 - F.ue) * (1 - F.u) - F.ηe)
    (h1 : F.add (lmax (A.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))) r1)
    (h2 : F.exp r1 r2) (h3 : F.mul (dL * r2) r3)
    (h4 : F.add (lmax (B.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))) r4)
    (h5 : F.exp r4 r5) (h6 : F.mul (dR * r5) r6) (h7 : F.add (r3 + r6) r7)
    (hdL0 : 0 ≤ dL)
    (hdL : Λ * S (1 + F.u) (fun _ => 1) A - (A.length : ℝ) * F.ηe
      - 2 * ((A.length : ℝ) - 1) * F.η ≤ dL)
    (hdR0 : 0 ≤ dR)
    (hdR : Λ * S (1 + F.u) (fun _ => 1) B - (B.length : ℝ) * F.ηe
      - 2 * ((B.length : ℝ) - 1) * F.η ≤ dR) :
    0 ≤ r7 ∧ (Λ * (1 - F.ue) * (1 - F.u) - F.ηe) * (1 - F.u) * S (1 + F.u) (fun _ => 1) (A ++ B)
      - ((A ++ B).length : ℝ) * F.ηe - 2 * (((A ++ B).length : ℝ) - 1) * F.η ≤ r7 := by
  have hu := F.hu
  have hηe := F.hηe
  have hη := F.hη
  have h11 : ∀ e ∈ A ++ B, |(fun _ : ℝ × ℝ => (1:ℝ)) e| ≤ (fun _ : ℝ × ℝ => (1:ℝ)) e ∧
      (fun _ : ℝ × ℝ => (1:ℝ)) e ≤ 1 := fun _ _ => ⟨by simp, le_refl _⟩
  obtain ⟨a1, _, a3, a4, _⟩ := S_facts S hS (1 + F.u) (by linarith) (fun _ => 1) (fun _ => 1) 1 A hA
    (fun e he => h11 e (List.mem_append_left _ he))
  obtain ⟨b1, _, b3, b4, _⟩ := S_facts S hS (1 + F.u) (by linarith) (fun _ => 1) (fun _ => 1) 1 B hB
    (fun e he => h11 e (List.mem_append_right _ he))
  rw [List.length_append, Nat.cast_add] at hN
  rw [S_append S hS (1 + F.u) (fun _ => 1) A B hA hB]
  simp only [List.length_append, Nat.cast_add]
  have htL : lmax (A.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) ≤ 0 := by
    linarith [le_max_left (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))]
  have htR : lmax (B.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) ≤ 0 := by
    linarith [le_max_right (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1))]
  have hmax : lmax (A.map fun e => e.1)
        - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) = 0 ∨
      lmax (B.map fun e => e.1)
        - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) = 0 := by
    rcases le_total (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) with h0 | h0
    · right; rw [max_eq_right h0]; ring
    · left; rw [max_eq_left h0]; ring
  generalize lmax (A.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) = tL at *
  generalize lmax (B.map fun e => e.1)
      - max (lmax (A.map fun e => e.1)) (lmax (B.map fun e => e.1)) = tR at *
  have hθL0 := Real.exp_pos ((1 + F.u) * tL)
  have hθR0 := Real.exp_pos ((1 + F.u) * tR)
  have hsum : 1 ≤ Real.exp ((1 + F.u) * tL) * S (1 + F.u) (fun _ => 1) A
      + Real.exp ((1 + F.u) * tR) * S (1 + F.u) (fun _ => 1) B := by
    rcases hmax with h0 | h0
    · rw [h0, mul_zero, Real.exp_zero, one_mul]
      nlinarith [mul_nonneg hθR0.le a1, mul_nonneg hθR0.le b1]
    · rw [h0, mul_zero, Real.exp_zero, one_mul]
      nlinarith [mul_nonneg hθL0.le a1, mul_nonneg hθL0.le b1]
  have hΛ2 : 0 ≤ Λ * (1 - F.ue) * (1 - F.u) - F.ηe := by
    have : 0 ≤ N * F.ηe + 2 * N * F.η := by
      have hN0 : 0 ≤ N := by linarith
      positivity
    linarith
  have hpos : 0 ≤ (Λ * (1 - F.ue) * (1 - F.u) - F.ηe)
        * (Real.exp ((1 + F.u) * tL) * S (1 + F.u) (fun _ => 1) A
          + Real.exp ((1 + F.u) * tR) * S (1 + F.u) (fun _ => 1) B)
        - ((A.length : ℝ) + (B.length : ℝ)) * F.ηe
        - (2 * ((A.length : ℝ) - 1) + 2 * ((B.length : ℝ) - 1) + 2) * F.η := by
    have k1 := mul_le_mul_of_nonneg_left hsum hΛ2
    have k2 := mul_le_mul_of_nonneg_right hN hηe
    have k3 := mul_le_mul_of_nonneg_right hN hη
    linarith
  obtain ⟨c0, c1⟩ := L_merge_real F Λ _ _ (2 * ((A.length : ℝ) - 1)) (2 * ((B.length : ℝ) - 1))
    dL dR _ _ tL tR r1 r2 r3 r4 r5 r6 r7 htL htR h1 h2 h3 h4 h5 h6 h7 hdL0 hdL hdR0 hdR hΛ0 hΛ1
    a1 a4 b1 b4 (by linarith) (by linarith) hpos
  exact ⟨c0, by linarith⟩

theorem U_mono (u ue ν : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (hν : 0 ≤ ν) (D k k' : ℕ) (hk : k ≤ k')
    (x O R P n η R1 Bd ηe : ℝ) (hR : 0 ≤ R) (hn : 1 ≤ n) (hη : 0 ≤ η) (hR1 : 0 ≤ R1)
    (hBd : 0 ≤ Bd) (hηe : 0 ≤ ηe)
    (h : |x - O| ≤ (1 + u) ^ (2 * k + D + 1) * (1 + ue) ^ (k + 1) * R - P
      + (1 + u) ^ (2 * k + D + 1) * (1 + ue + ν) ^ (k + 1)
        * ((2 * n - 1) * η * R1 + ((k : ℝ) + 1) * n * Bd * ηe)) :
    |x - O| ≤ (1 + u) ^ (2 * k' + D + 1) * (1 + ue) ^ (k' + 1) * R - P
      + (1 + u) ^ (2 * k' + D + 1) * (1 + ue + ν) ^ (k' + 1)
        * ((2 * n - 1) * η * R1 + ((k' : ℝ) + 1) * n * Bd * ηe) := by
  have hK : (1 + u) ^ (2 * k + D + 1) * (1 + ue) ^ (k + 1)
      ≤ (1 + u) ^ (2 * k' + D + 1) * (1 + ue) ^ (k' + 1) :=
    mul_le_mul (pow_le_pow_right₀ (by linarith) (by omega))
      (pow_le_pow_right₀ (by linarith) (by omega)) (pow_nonneg (by linarith) _)
      (pow_nonneg (by linarith) _)
  have hG : (1 + u) ^ (2 * k + D + 1) * (1 + ue + ν) ^ (k + 1)
      ≤ (1 + u) ^ (2 * k' + D + 1) * (1 + ue + ν) ^ (k' + 1) :=
    mul_le_mul (pow_le_pow_right₀ (by linarith) (by omega))
      (pow_le_pow_right₀ (by linarith) (by omega)) (pow_nonneg (by linarith) _)
      (pow_nonneg (by linarith) _)
  have hkk : (k : ℝ) ≤ (k' : ℝ) := Nat.cast_le.2 hk
  have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg _
  have hc1 : 0 ≤ (2 * n - 1) * η * R1 := mul_nonneg (mul_nonneg (by linarith) hη) hR1
  have hc2 : 0 ≤ n * Bd * ηe := mul_nonneg (mul_nonneg (by linarith) hBd) hηe
  have hin : (2 * n - 1) * η * R1 + ((k : ℝ) + 1) * n * Bd * ηe
      ≤ (2 * n - 1) * η * R1 + ((k' : ℝ) + 1) * n * Bd * ηe := by
    nlinarith [mul_le_mul_of_nonneg_right hkk hc2]
  have hin0 : 0 ≤ (2 * n - 1) * η * R1 + ((k : ℝ) + 1) * n * Bd * ηe := by
    nlinarith [mul_nonneg hk0 hc2]
  have hG0 : 0 ≤ (1 + u) ^ (2 * k' + D + 1) * (1 + ue + ν) ^ (k' + 1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  have e1 := mul_le_mul_of_nonneg_right hK hR
  have e2 := mul_le_mul hG hin hin0 hG0
  linarith

theorem L_mono (u ue ηe : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hue : 0 ≤ ue) (hue1 : ue ≤ 1)
    (hηe : 0 ≤ ηe) (D k k' : ℕ) (hk : k ≤ k') (X c d : ℝ) (hX : 0 ≤ X)
    (h : ((1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) - (k : ℝ) * ηe) * X - c ≤ d) :
    ((1 - u) ^ (2 * k' + D) * (1 - ue) ^ (k' + 1) - (k' : ℝ) * ηe) * X - c ≤ d := by
  have hP : (1 - u) ^ (2 * k' + D) * (1 - ue) ^ (k' + 1)
      ≤ (1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) :=
    mul_le_mul (pow_le_pow_of_le_one (by linarith) (by linarith) (by omega))
      (pow_le_pow_of_le_one (by linarith) (by linarith) (by omega)) (pow_nonneg (by linarith) _)
      (pow_nonneg (by linarith) _)
  have hkk : (k : ℝ) ≤ (k' : ℝ) := Nat.cast_le.2 hk
  have h1 := mul_le_mul_of_nonneg_right hkk hηe
  have h2 : ((1 - u) ^ (2 * k' + D) * (1 - ue) ^ (k' + 1) - (k' : ℝ) * ηe)
      ≤ ((1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) - (k : ℝ) * ηe) := by linarith
  have h3 := mul_le_mul_of_nonneg_right h2 hX
  linarith

theorem L_succ (u ue ηe : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hue : 0 ≤ ue) (hue1 : ue ≤ 1)
    (hηe : 0 ≤ ηe) (D k : ℕ) :
    (1 - u) ^ (2 * (k + 1) + D) * (1 - ue) ^ (k + 1 + 1) - ((k + 1 : ℕ) : ℝ) * ηe
      ≤ (((1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) - (k : ℝ) * ηe) * (1 - ue) * (1 - u) - ηe)
        * (1 - u) ∧
    (1 - u) ^ (2 * (k + 1) + D) * (1 - ue) ^ (k + 1 + 1) - ((k + 1 : ℕ) : ℝ) * ηe
      ≤ ((1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) - (k : ℝ) * ηe) * (1 - ue) * (1 - u) - ηe := by
  have hP0 : 0 ≤ (1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  have e : (1 - u) ^ (2 * (k + 1) + D) * (1 - ue) ^ (k + 1 + 1)
      = (1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) * (1 - ue) * (1 - u) * (1 - u) := by ring
  rw [e]
  push_cast
  generalize (1 - u) ^ (2 * k + D) * (1 - ue) ^ (k + 1) = P at *
  have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg _
  have hkη : 0 ≤ (k : ℝ) * ηe := mul_nonneg hk0 hηe
  have q1 : (k : ℝ) * ηe * ((1 - ue) * (1 - u)) ≤ (k : ℝ) * ηe * 1 :=
    mul_le_mul_of_nonneg_left (by nlinarith) hkη
  have q2 : (k : ℝ) * ηe * ((1 - ue) * (1 - u) * (1 - u)) ≤ (k : ℝ) * ηe * 1 :=
    mul_le_mul_of_nonneg_left (by
      have : (1 - ue) * (1 - u) ≤ 1 := by nlinarith
      have h0 : 0 ≤ (1 - ue) * (1 - u) := mul_nonneg (by linarith) (by linarith)
      nlinarith) hkη
  have q3 : 0 ≤ P * (1 - ue) * (1 - u) * u :=
    mul_nonneg (mul_nonneg (mul_nonneg hP0 (by linarith)) (by linarith)) hu
  have q4 : 0 ≤ ηe * u := mul_nonneg hηe hu
  constructor <;> linarith

theorem inv_main (F : Rounding) (D : ℕ) (N V : ℝ) (kmax : ℕ)
    (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (hN : 0 ≤ N) (hV : 0 ≤ V)
    (Hg : ∀ k : ℕ, k ≤ kmax → N * F.ηe + 2 * N * F.η
      ≤ (1 - F.u) ^ (2 * k + D) * (1 - F.ue) ^ (k + 1) - (k : ℝ) * F.ηe) :
    ∀ (t : Tree (ℝ × ℝ)) (st : State_a ℝ), Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      (∀ b ∈ t.leaves, b ≠ []) → (∀ e ∈ t.flat, |e.2| ≤ V) → (t.flat.length : ℝ) ≤ N →
      t.depth ≤ kmax →
      t.flat ≠ [] ∧ st.m = lmax (t.flat.map fun e => e.1) ∧
      |st.o - S 1 (fun e => e.2) t.flat| ≤
        (1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1)
            * S (1 - F.u) (fun e => |e.2|) t.flat - S 1 (fun e => |e.2|) t.flat
          + (1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue + N * F.ηe) ^ (t.depth + 1)
            * ((2 * (t.flat.length : ℝ) - 1) * F.η * S (1 - F.u) (fun _ => 1) t.flat
              + ((t.depth : ℝ) + 1) * (t.flat.length : ℝ) * V * F.ηe) ∧
      |st.d - S 1 (fun _ => 1) t.flat| ≤
        (1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1)
            * S (1 - F.u) (fun _ => 1) t.flat - S 1 (fun _ => 1) t.flat
          + (1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue + N * F.ηe) ^ (t.depth + 1)
            * ((2 * (t.flat.length : ℝ) - 1) * F.η * S (1 - F.u) (fun _ => 1) t.flat
              + ((t.depth : ℝ) + 1) * (t.flat.length : ℝ) * 1 * F.ηe) ∧
      0 ≤ st.d ∧
      ((1 - F.u) ^ (2 * t.depth + D) * (1 - F.ue) ^ (t.depth + 1) - (t.depth : ℝ) * F.ηe)
          * S (1 + F.u) (fun _ => 1) t.flat - (t.flat.length : ℝ) * F.ηe
          - 2 * ((t.flat.length : ℝ) - 1) * F.η ≤ st.d := by
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hη := F.hη
  have hνN : 0 ≤ N * F.ηe := mul_nonneg hN hηe
  intro t
  induction t with
  | leaf b =>
    intro st h hl hVb hNN hk
    cases h with
    | leaf hb =>
      have hb0 : b ≠ [] := hl b (by simp [Tree.leaves])
      obtain ⟨v_m, v_d, v_o, r1, r2, r3, hr1, hvm, hs2, hvd, hs3, hvo, rfl⟩ := hb
      subst hvd hvo hvm hr1
      simp only [Tree.flat] at hVb ⊢
      have hn1 : (1:ℝ) ≤ (b.length : ℝ) := by exact_mod_cast List.length_pos_iff.2 hb0
      have ho := U_leaf F D S hS (fun e => e.2) (fun e => |e.2|) V N _ b hb0 v_o hV hN
        (fun e he => ⟨le_refl _, hVb e he⟩)
        (fun x y hxy => by
          obtain ⟨q1, q2, q3, h1, h2, h3, rfl⟩ := hxy
          exact ⟨q1, q2, h1, h2, F.mul_err h3⟩) hs3
      have hd := U_leaf F D S hS (fun _ => 1) (fun _ => 1) 1 N _ b hb0 v_d zero_le_one hN
        (fun e he => ⟨by simp, le_refl _⟩)
        (fun x y hxy => by
          obtain ⟨q1, q2, h1, h2, h3⟩ := hxy
          refine ⟨q1, q2, h1, h2, ?_⟩
          rw [h3, mul_one, sub_self, abs_zero]
          exact add_nonneg (mul_nonneg F.hu (abs_nonneg _)) F.hη) hs2
      obtain ⟨l0, l1⟩ := L_leaf F D S hS b v_d hs2
      refine ⟨hb0, trivial, ?_, ?_, l0, ?_⟩
      · simpa [Tree.depth] using ho
      · simpa [Tree.depth] using hd
      · simp only [Tree.depth, Nat.mul_zero, zero_add, pow_one, Nat.cast_zero, zero_mul, sub_zero]
        linarith [mul_nonneg (show 0 ≤ (b.length:ℝ) - 1 by linarith) hη]
  | node l r ihl ihr =>
    intro st h hl hVb hNN hk
    cases h with
    | node hfl hfr hm =>
      rename_i a c
      simp only [Tree.flat, List.length_append, Nat.cast_add] at hNN
      simp only [Tree.depth] at hk
      have hnl0 : (0:ℝ) ≤ (l.flat.length:ℝ) := Nat.cast_nonneg _
      have hnr0 : (0:ℝ) ≤ (r.flat.length:ℝ) := Nat.cast_nonneg _
      obtain ⟨hAne, hma, hoa, hda, hd0a, hlowa⟩ := ihl a hfl
        (fun b hb => hl b (by simp [Tree.leaves, hb]))
        (fun e he => hVb e (by simp [Tree.flat, he])) (by linarith) (by omega)
      obtain ⟨hBne, hmb, hob, hdb, hd0b, hlowb⟩ := ihr c hfr
        (fun b hb => hl b (by simp [Tree.leaves, hb]))
        (fun e he => hVb e (by simp [Tree.flat, he])) (by linarith) (by omega)
      obtain ⟨v_m, v_d, v_o, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14,
        hvm, h1, h2, h3, h4, h5, h6, h7, hvd, h8, h9, h10, h11, h12, h13, h14, hvo, rfl⟩ := hm
      subst hvd hvo hvm
      rw [hma, hmb] at h1 h4 h8 h11
      simp only [Tree.flat, Tree.depth]
      have hkl : l.depth ≤ max l.depth r.depth := le_max_left _ _
      have hkr : r.depth ≤ max l.depth r.depth := le_max_right _ _
      generalize max l.depth r.depth = k at *
      have hnl1 : (1:ℝ) ≤ (l.flat.length : ℝ) := by
        exact_mod_cast List.length_pos_iff.2 hAne
      have hnr1 : (1:ℝ) ≤ (r.flat.length : ℝ) := by
        exact_mod_cast List.length_pos_iff.2 hBne
      have hVl : ∀ e ∈ l.flat, |(fun e : ℝ × ℝ => e.2) e| ≤ (fun e : ℝ × ℝ => |e.2|) e ∧
          (fun e : ℝ × ℝ => |e.2|) e ≤ V :=
        fun e he => ⟨le_refl _, hVb e (by simp [Tree.flat, he])⟩
      have hVr : ∀ e ∈ r.flat, |(fun e : ℝ × ℝ => e.2) e| ≤ (fun e : ℝ × ℝ => |e.2|) e ∧
          (fun e : ℝ × ℝ => |e.2|) e ≤ V :=
        fun e he => ⟨le_refl _, hVb e (by simp [Tree.flat, he])⟩
      have h1l : ∀ e ∈ l.flat, |(fun _ : ℝ × ℝ => (1:ℝ)) e| ≤ (fun _ : ℝ × ℝ => (1:ℝ)) e ∧
          (fun _ : ℝ × ℝ => (1:ℝ)) e ≤ 1 := fun _ _ => ⟨by simp, le_refl _⟩
      have h1r : ∀ e ∈ r.flat, |(fun _ : ℝ × ℝ => (1:ℝ)) e| ≤ (fun _ : ℝ × ℝ => (1:ℝ)) e ∧
          (fun _ : ℝ × ℝ => (1:ℝ)) e ≤ 1 := fun _ _ => ⟨by simp, le_refl _⟩
      obtain ⟨al1, _, _, _, _⟩ := S_facts S hS (1 - F.u) (by linarith) _ _ V l.flat hAne hVl
      obtain ⟨ar1, _, _, _, _⟩ := S_facts S hS (1 - F.u) (by linarith) _ _ V r.flat hBne hVr
      obtain ⟨bl1, _, _, _, _⟩ := S_facts S hS (1 - F.u) (by linarith) _ _ 1 l.flat hAne h1l
      obtain ⟨br1, _, _, _, _⟩ := S_facts S hS (1 - F.u) (by linarith) _ _ 1 r.flat hBne h1r
      obtain ⟨cl1, _, _, _, _⟩ := S_facts S hS (1 + F.u) (by linarith) _ _ 1 l.flat hAne h1l
      obtain ⟨cr1, _, _, _, _⟩ := S_facts S hS (1 + F.u) (by linarith) _ _ 1 r.flat hBne h1r
      have hoa' := U_mono F.u F.ue (N * F.ηe) hu hue hνN D l.depth k hkl _ _ _ _ _ _ _ _ _
        al1 hnl1 hη bl1 hV hηe hoa
      have hob' := U_mono F.u F.ue (N * F.ηe) hu hue hνN D r.depth k hkr _ _ _ _ _ _ _ _ _
        ar1 hnr1 hη br1 hV hηe hob
      have hda' := U_mono F.u F.ue (N * F.ηe) hu hue hνN D l.depth k hkl _ _ _ _ _ _ _ _ _
        bl1 hnl1 hη bl1 zero_le_one hηe hda
      have hdb' := U_mono F.u F.ue (N * F.ηe) hu hue hνN D r.depth k hkr _ _ _ _ _ _ _ _ _
        br1 hnr1 hη br1 zero_le_one hηe hdb
      have hlowa' := L_mono F.u F.ue F.ηe hu hu1.le hue hue1.le hηe D l.depth k hkl _
        ((l.flat.length : ℝ) * F.ηe + 2 * ((l.flat.length : ℝ) - 1) * F.η) a.d cl1
        (by linarith)
      have hlowb' := L_mono F.u F.ue F.ηe hu hu1.le hue hue1.le hηe D r.depth k hkr _
        ((r.flat.length : ℝ) * F.ηe + 2 * ((r.flat.length : ℝ) - 1) * F.η) c.d cr1
        (by linarith)
      have hK1 : 1 ≤ (1 + F.u) ^ (2 * k + D + 1) * (1 + F.ue) ^ (k + 1) :=
        one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
      have hKG : (1 + F.u) ^ (2 * k + D + 1) * (1 + F.ue) ^ (k + 1)
          ≤ (1 + F.u) ^ (2 * k + D + 1) * (1 + F.ue + N * F.ηe) ^ (k + 1) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) _)
          (pow_nonneg (by linarith) _)
      have hj : (0:ℝ) ≤ (k:ℝ) + 1 := by positivity
      have hNN' : ((l.flat ++ r.flat).length : ℝ) ≤ N := by
        rw [List.length_append, Nat.cast_add]; exact hNN
      have hABne : l.flat ++ r.flat ≠ [] := by simp [hAne]
      have ho := U_merge_list F S hS (fun e => e.2) (fun e => |e.2|) V N _ _ ((k:ℝ) + 1)
        l.flat r.flat hAne hBne a.o c.o r8 r9 r10 r11 r12 r13 v_o hK1 hKG hj hV
        (fun e he => ⟨le_refl _, hVb e (by simpa [Tree.flat] using he)⟩) hNN'
        h8 h9 h10 h11 h12 h13 h14 hoa' hob'
      have hd := U_merge_list F S hS (fun _ => 1) (fun _ => 1) 1 N _ _ ((k:ℝ) + 1)
        l.flat r.flat hAne hBne a.d c.d r1 r2 r3 r4 r5 r6 v_d hK1 hKG hj zero_le_one
        (fun e he => ⟨by simp, le_refl _⟩) hNN'
        h1 h2 h3 h4 h5 h6 h7 hda' hdb'
      have hΛk := Hg k (by omega)
      have hΛk1 := Hg (k + 1) hk
      obtain ⟨s1, s2⟩ := L_succ F.u F.ue F.ηe hu hu1.le hue hue1.le hηe D k
      have hNη : 0 ≤ N * F.ηe + 2 * N * F.η :=
        add_nonneg hνN (mul_nonneg (mul_nonneg zero_le_two hN) hη)
      have hΛ1 : (1 - F.u) ^ (2 * k + D) * (1 - F.ue) ^ (k + 1) - (k : ℝ) * F.ηe ≤ 1 := by
        have : (1 - F.u) ^ (2 * k + D) * (1 - F.ue) ^ (k + 1) ≤ 1 :=
          le_trans (mul_le_mul (pow_le_one₀ (by linarith) (by linarith))
            (pow_le_one₀ (by linarith) (by linarith)) (pow_nonneg (by linarith) _)
            zero_le_one) (by norm_num)
        linarith [mul_nonneg (Nat.cast_nonneg k : (0:ℝ) ≤ (k:ℝ)) hηe]
      obtain ⟨c0, c1⟩ := L_merge_list F S hS N _ l.flat r.flat hAne hBne a.d c.d
        r1 r2 r3 r4 r5 r6 v_d (by linarith) hΛ1 hNN' (by linarith) h1 h2 h3 h4 h5 h6 h7
        hd0a (by linarith) hd0b (by linarith)
      obtain ⟨cX0, _, _, _, _⟩ := S_facts S hS (1 + F.u) (by linarith)
        (fun _ => 1) (fun _ => 1) 1 (l.flat ++ r.flat)
        hABne (fun _ _ => ⟨by simp, le_refl _⟩)
      refine ⟨hABne, ?_, ?_, ?_, c0, ?_⟩
      · rw [lmax_map_append _ hAne hBne, ← hma, ← hmb]
      · refine ho.trans (le_of_eq ?_)
        push_cast
        ring
      · refine hd.trans (le_of_eq ?_)
        push_cast
        ring
      · have := mul_le_mul_of_nonneg_right s1 cX0
        linarith

theorem bern2 (x y : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) (a b : ℕ)
    (h : (a:ℝ) * x + (b:ℝ) * y ≤ 1) :
    1 - (a:ℝ) * x - (b:ℝ) * y ≤ (1 - x) ^ a * (1 - y) ^ b := by
  have h1 : 1 + (a:ℝ) * (-x) ≤ (1 + (-x)) ^ a := one_add_mul_le_pow (by linarith) a
  have h2 : 1 + (b:ℝ) * (-y) ≤ (1 + (-y)) ^ b := one_add_mul_le_pow (by linarith) b
  have ha : 0 ≤ (a:ℝ) * x := mul_nonneg (Nat.cast_nonneg _) hx0
  have hb : 0 ≤ (b:ℝ) * y := mul_nonneg (Nat.cast_nonneg _) hy0
  have e1 : (1 + (-x)) = 1 - x := by ring
  have e2 : (1 + (-y)) = 1 - y := by ring
  rw [e1] at h1
  rw [e2] at h2
  have h3 : (1 - (a:ℝ) * x) * (1 - (b:ℝ) * y) ≤ (1 - x) ^ a * (1 - y) ^ b :=
    mul_le_mul (by linarith) (by linarith) (by linarith) (pow_nonneg (by linarith) _)
  nlinarith [mul_nonneg ha hb]

theorem pow_exp_le (u ue : ℝ) (hu : 0 ≤ u) (hue : 0 ≤ ue) (a b : ℕ) :
    (1 + u) ^ a * (1 + ue) ^ b ≤ Real.exp ((a:ℝ) * u + (b:ℝ) * ue) := by
  rw [Real.exp_add, Real.exp_nat_mul, Real.exp_nat_mul]
  exact mul_le_mul
    (pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp u]) _)
    (pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp ue]) _)
    (pow_nonneg (by linarith) _) (pow_nonneg (Real.exp_pos _).le _)

theorem E_sq (E ε : ℝ) (hE0 : 0 ≤ E) (hE : E ≤ Real.exp ε) (hε0 : 0 ≤ ε) (hε : ε ≤ 1 / 2) :
    E ^ 2 ≤ 1 + (86 / 25) * ε := by
  have h1 : E ^ 2 ≤ Real.exp (2 * ε) := by
    have : Real.exp (2 * ε) = Real.exp ε ^ 2 := by
      rw [← Real.exp_nat_mul]; norm_num
    rw [this]
    exact pow_le_pow_left₀ hE0 hE 2
  have hx0 : 0 ≤ 2 * ε := by linarith
  have hx1 : 2 * ε ≤ 1 := by linarith
  have hb := Real.exp_bound' hx0 hx1 (n := 5) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hb
  have p2 : (2 * ε) ^ 2 ≤ 2 * ε := pow_le_of_le_one hx0 hx1 (by norm_num)
  have p3 : (2 * ε) ^ 3 ≤ 2 * ε := pow_le_of_le_one hx0 hx1 (by norm_num)
  have p4 : (2 * ε) ^ 4 ≤ 2 * ε := pow_le_of_le_one hx0 hx1 (by norm_num)
  have p5 : (2 * ε) ^ 5 ≤ 2 * ε := pow_le_of_le_one hx0 hx1 (by norm_num)
  norm_num at hb
  linarith

theorem pow_four_thirds (ue ν : ℝ) (hue : 0 ≤ ue) (hν : 0 ≤ ν) (m : ℕ)
    (h : (m:ℝ) * ν ≤ 1 / 4) :
    (1 + ue + ν) ^ m ≤ (4 / 3) * (1 + ue) ^ m := by
  rcases Nat.eq_zero_or_pos m with h0 | h0
  · subst h0; norm_num
  have hm1 : (1:ℝ) ≤ (m:ℝ) := by exact_mod_cast h0
  have hν1 : ν ≤ 1 / 4 := by nlinarith
  have h1 : (1 + ue + ν) ^ m ≤ ((1 + ue) * (1 + ν)) ^ m :=
    pow_le_pow_left₀ (by linarith) (by nlinarith [mul_nonneg hue hν]) m
  rw [mul_pow] at h1
  have hb : 1 + (m:ℝ) * (-ν) ≤ (1 + -ν) ^ m := one_add_mul_le_pow (by linarith) m
  have hp : (1 + ν) ^ m * (1 + -ν) ^ m ≤ 1 := by
    rw [← mul_pow]
    exact pow_le_one₀ (by nlinarith) (by nlinarith)
  have hq : 0 ≤ (1 + ν) ^ m := pow_nonneg (by linarith) _
  have hq2 : (1 + ν) ^ m ≤ 4 / 3 := by nlinarith
  have hr : 0 ≤ (1 + ue) ^ m := pow_nonneg (by linarith) _
  nlinarith [mul_le_mul_of_nonneg_left hq2 hr]

theorem PE_bound (u ue : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1 / 16) (hue : 0 ≤ ue) (hue1 : ue ≤ 1 / 16)
    (a b : ℕ) (h : (a:ℝ) * u + (b:ℝ) * ue ≤ 1) :
    (1 - ((a:ℝ) * u + (b:ℝ) * ue) / 16) * (1 + u) ^ 2
      ≤ ((1 - u) ^ a * (1 - ue) ^ b) * ((1 + u) ^ (a + 2) * (1 + ue) ^ b) := by
  have ha0 : (0:ℝ) ≤ (a:ℝ) := Nat.cast_nonneg _
  have hb0 : (0:ℝ) ≤ (b:ℝ) := Nat.cast_nonneg _
  have k1 : 0 ≤ (a:ℝ) * u * (1 / 16 - u) := mul_nonneg (mul_nonneg ha0 hu) (by linarith)
  have k2 : 0 ≤ (b:ℝ) * ue * (1 / 16 - ue) := mul_nonneg (mul_nonneg hb0 hue) (by linarith)
  have hb := bern2 (u ^ 2) (ue ^ 2) (sq_nonneg u) (by nlinarith) (sq_nonneg ue) (by nlinarith) a b
    (by nlinarith)
  have e : ((1 - u) ^ a * (1 - ue) ^ b) * ((1 + u) ^ (a + 2) * (1 + ue) ^ b)
      = ((1 - u ^ 2) ^ a * (1 - ue ^ 2) ^ b) * (1 + u) ^ 2 := by
    rw [show (1:ℝ) - u ^ 2 = (1 - u) * (1 + u) by ring,
      show (1:ℝ) - ue ^ 2 = (1 - ue) * (1 + ue) by ring, mul_pow, mul_pow]
    ring
  rw [e]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  nlinarith

theorem ratio_core (u η Dx Ox o d w Sg eo lam κ T : ℝ)
    (hu : 0 ≤ u) (hDx : 0 < Dx) (ho : |o - Ox| ≤ eo * Dx)
    (hdl : lam * Dx ≤ d) (hdu : d ≤ κ * Dx)
    (hlam : 0 < lam) (hOx : |Ox| ≤ Sg * Dx) (hw : |w - o / d| ≤ u * |o / d| + η)
    (heo : 0 ≤ eo) (hSg : 0 ≤ Sg)
    (h2 : (1 + u) * (eo + Sg) ≤ lam * (T + Sg - η))
    (h1 : (1 + u) * (eo + Sg * (κ - 1)) + u * Sg + η ≤ T) :
    |w - Ox / Dx| ≤ T := by
  have hd0 : 0 < d := lt_of_lt_of_le (mul_pos hlam hDx) hdl
  have hA : |Ox / Dx| ≤ Sg := by
    rw [abs_div, abs_of_pos hDx, div_le_iff₀ hDx]; exact hOx
  have hq0 := abs_nonneg (o / d - Ox / Dx)
  have hqd : |o / d - Ox / Dx| * d ≤ eo * Dx + Sg * |d - Dx| := by
    have e : (o / d - Ox / Dx) * d = (o - Ox) - (Ox / Dx) * (d - Dx) := by
      field_simp
      ring
    have e2 : |o / d - Ox / Dx| * d = |(o - Ox) - (Ox / Dx) * (d - Dx)| := by
      rw [← e, abs_mul, abs_of_pos hd0]
    rw [e2]
    have t1 := abs_sub (o - Ox) ((Ox / Dx) * (d - Dx))
    have t2 : |(Ox / Dx) * (d - Dx)| ≤ Sg * |d - Dx| := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_right hA (abs_nonneg _)
    linarith
  have hwA : |w - Ox / Dx| ≤ (1 + u) * |o / d - Ox / Dx| + u * Sg + η := by
    have t1 : |w - Ox / Dx| ≤ |w - o / d| + |o / d - Ox / Dx| := by
      have e : w - Ox / Dx = (w - o / d) + (o / d - Ox / Dx) := by ring
      rw [e]; exact abs_add_le _ _
    have t2 : |o / d| ≤ Sg + |o / d - Ox / Dx| := by
      have := abs_add_le (o / d - Ox / Dx) (Ox / Dx)
      rw [sub_add_cancel] at this
      linarith
    have t3 := mul_le_mul_of_nonneg_left t2 hu
    linarith
  refine hwA.trans ?_
  generalize |o / d - Ox / Dx| = q at *
  rcases le_total d Dx with hc | hc
  · rw [abs_of_nonpos (by linarith)] at hqd
    have k1 : (q + Sg) * (lam * Dx) ≤ (q + Sg) * d :=
      mul_le_mul_of_nonneg_left hdl (by linarith)
    have k2 : (q + Sg) * lam ≤ eo + Sg := by
      have : (q + Sg) * lam * Dx ≤ (eo + Sg) * Dx := by linarith
      exact le_of_mul_le_mul_right this hDx
    have k3 : (1 + u) * (q + Sg) * lam ≤ (T + Sg - η) * lam := by
      have := mul_le_mul_of_nonneg_left k2 (show 0 ≤ 1 + u by linarith)
      linarith
    have k4 := le_of_mul_le_mul_right k3 hlam
    linarith
  · rw [abs_of_nonneg (by linarith)] at hqd
    have hκ1 : 1 ≤ κ := le_of_mul_le_mul_right (show 1 * Dx ≤ κ * Dx by linarith) hDx
    have k1 : d - Dx ≤ (κ - 1) * d := by
      have := mul_le_mul_of_nonneg_left hc (show 0 ≤ κ - 1 by linarith)
      linarith
    have k2 : q * d ≤ (eo + Sg * (κ - 1)) * d := by
      have a1 := mul_le_mul_of_nonneg_left hc heo
      have a2 := mul_le_mul_of_nonneg_left k1 hSg
      linarith
    have k3 := le_of_mul_le_mul_right k2 hd0
    have k4 := mul_le_mul_of_nonneg_left k3 (show 0 ≤ 1 + u by linarith)
    linarith

set_option maxHeartbeats 1000000 in
theorem final_h (u η ηe n kk V Sg y ε K G P : ℝ)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1 / 16) (hη : 0 ≤ η) (hηe : 0 ≤ ηe) (hn : 1 ≤ n)
    (hkk : 0 ≤ kk) (hV : 0 ≤ V) (hSg : 0 ≤ Sg) (hy0 : 0 ≤ y) (hy1 : y ≤ 1 / 16)
    (hε : ε ≤ 1 / 2) (hεu : 2 * u ≤ ε) (hηs : n * (η + ηe) ≤ u)
    (hK1 : 1 ≤ K) (hE2 : ((1 + u) * K) ^ 2 ≤ 1 + (86 / 25) * ε)
    (hG0 : 0 ≤ G) (hM : (1 + u) * G ≤ (4 / 3) * ((1 + u) * K))
    (hP : (1 - ε / 16) * (1 + u) ^ 2 ≤ P * ((1 + u) * K)) :
    0 < P * (1 - y) - 2 * (n * (η + ηe)) ∧
    (1 + u) * ((K * (17 / 16) * y * V + (K - 1) * Sg
        + G * ((2 * n - 1) * η * (1 + (17 / 16) * y) + (kk + 1) * n * V * ηe)) + Sg)
      ≤ (P * (1 - y) - 2 * (n * (η + ηe)))
        * ((5 * (V * y + Sg * y + V * n * u ^ 2 + Sg * ε) + 10 * n * η
            + 6 * (kk + 1) * n * ηe * V + 6 * Sg * n * (η + (kk + 1) * ηe)) + Sg - η) ∧
    (1 + u) * ((K * (17 / 16) * y * V + (K - 1) * Sg
        + G * ((2 * n - 1) * η * (1 + (17 / 16) * y) + (kk + 1) * n * V * ηe))
        + Sg * ((K * (1 + (17 / 16) * y)
          + G * ((2 * n - 1) * η * (1 + (17 / 16) * y) + (kk + 1) * n * ηe)) - 1))
        + u * Sg + η
      ≤ 5 * (V * y + Sg * y + V * n * u ^ 2 + Sg * ε) + 10 * n * η
            + 6 * (kk + 1) * n * ηe * V + 6 * Sg * n * (η + (kk + 1) * ηe) := by
  obtain ⟨E, hE⟩ : ∃ E, E = (1 + u) * K := ⟨_, rfl⟩
  obtain ⟨M, hMd⟩ : ∃ M, M = (1 + u) * G := ⟨_, rfl⟩
  rw [← hE] at hE2 hM hP
  rw [← hMd] at hM
  have hε0 : 0 ≤ ε := by linarith
  have hE1 : 1 ≤ E := by
    rw [hE]; exact one_le_mul_of_one_le_of_one_le (by linarith) hK1
  have hE0 : 0 < E := by linarith
  have hE2' : E ^ 2 ≤ 68 / 25 := by linarith
  have hEu : E ≤ 33 / 20 := by
    by_contra h
    have h' := not_le.1 h
    have := mul_lt_mul'' h' h' (by norm_num) (by norm_num)
    have e : E * E = E ^ 2 := by ring
    linarith
  have hM0 : 0 ≤ M := by rw [hMd]; exact mul_nonneg (by linarith) hG0
  have hMu : M ≤ 11 / 5 := by linarith
  obtain ⟨u', hu'⟩ : ∃ u', u' = n * (η + ηe) := ⟨_, rfl⟩
  rw [← hu'] at hηs ⊢
  have hu'0 : 0 ≤ u' := by rw [hu']; exact mul_nonneg (by linarith) (by linarith)
  have hn0 : 0 ≤ n := by linarith
  have hc_lo : 1 - ε / 16 - y ≤ (1 - ε / 16) * (1 - y) := by
    nlinarith [mul_nonneg hε0 hy0]
  have hc_hi : (1 - ε / 16) * (1 - y) ≤ 1 := by nlinarith [mul_nonneg hε0 hy0]
  have hc0 : 0 ≤ (1 - ε / 16) * (1 - y) := by linarith
  have s1 := mul_le_mul_of_nonneg_right hP (show 0 ≤ 1 - y by linarith)
  have s2 : 1 + 2 * u' ≤ (1 + u) ^ 2 := by linarith [sq_nonneg u]
  have s3 := mul_le_mul_of_nonneg_left s2 hc0
  have s4 : 2 * u' * (E - (1 - ε / 16) * (1 - y)) ≤ 2 * u' * (3 / 4) :=
    mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have hlamE : 1 - ε / 16 - y - (3 / 2) * u' ≤ (P * (1 - y) - 2 * u') * E := by
    have e1 : (P * (1 - y) - 2 * u') * E = P * E * (1 - y) - 2 * u' * E := by ring
    have e2 : (1 - ε / 16) * (1 + u) ^ 2 * (1 - y)
        = (1 - ε / 16) * (1 - y) * (1 + u) ^ 2 := by ring
    rw [e1]
    linarith
  have hden : 13 / 16 ≤ 1 - ε / 16 - y - (3 / 2) * u' := by linarith
  generalize hlam : P * (1 - y) - 2 * u' = lam at *
  have hlam0 : 0 < lam := by
    by_contra hneg
    have hneg' := not_lt.1 hneg
    have := mul_nonneg (show 0 ≤ -lam by linarith) hE0.le
    linarith
  have hlamE' : 13 / 16 ≤ lam * E := by linarith
  have hi : E * (17 / 16) ≤ 5 * lam := by
    have : E * (17 / 16) * E ≤ 5 * lam * E := by linarith
    exact le_of_mul_le_mul_right this hE0
  have hW0 : 0 ≤ n * (kk * ηe) := mul_nonneg hn0 (mul_nonneg hkk hηe)
  have hii : E ≤ lam * (1 + 5 * y + 5 * ε + 6 * (n * (η + (kk + 1) * ηe))) := by
    have hW' : 1 + 5 * y + 5 * ε + 6 * u' ≤ 67 / 16 := by linarith
    have ha0 : 0 ≤ ε / 16 + y + (3 / 2) * u' := by linarith
    have q1 := mul_le_mul_of_nonneg_left hW' ha0
    have q2 : 1 + (86 / 25) * ε
        ≤ (1 - ε / 16 - y - (3 / 2) * u') * (1 + 5 * y + 5 * ε + 6 * u') := by
      have e : (1 - ε / 16 - y - (3 / 2) * u') * (1 + 5 * y + 5 * ε + 6 * u')
          = (1 + 5 * y + 5 * ε + 6 * u')
            - (ε / 16 + y + (3 / 2) * u') * (1 + 5 * y + 5 * ε + 6 * u') := by ring
      rw [e]
      linarith
    have hWW : 1 + 5 * y + 5 * ε + 6 * u'
        ≤ 1 + 5 * y + 5 * ε + 6 * (n * (η + (kk + 1) * ηe)) := by
      rw [hu']; linarith
    have hW0' : 0 ≤ 1 + 5 * y + 5 * ε + 6 * u' := by linarith
    have q3 := mul_le_mul_of_nonneg_right hlamE hW0'
    have q4 := mul_le_mul_of_nonneg_left hWW (show 0 ≤ lam * E by linarith)
    have : E * E ≤ lam * (1 + 5 * y + 5 * ε + 6 * (n * (η + (kk + 1) * ηe))) * E := by
      linarith
    exact le_of_mul_le_mul_right this hE0
  have hy17 : 1 + (17 / 16) * y ≤ 273 / 256 := by linarith
  have h2n : 0 ≤ 2 * n - 1 := by linarith
  have hiii : M * ((2 * n - 1) * (1 + (17 / 16) * y)) ≤ lam * (10 * n - 1) := by
    have a1 : (2 * n - 1) * (1 + (17 / 16) * y) ≤ (2 * n - 1) * (273 / 256) :=
      mul_le_mul_of_nonneg_left hy17 h2n
    have a2 : M * ((2 * n - 1) * (1 + (17 / 16) * y)) ≤ (4 / 3 * E) * ((2 * n - 1) * (273 / 256)) :=
      mul_le_mul hM a1 (mul_nonneg h2n (by linarith)) (by linarith)
    have a3 := mul_le_mul_of_nonneg_right hE2'
      (show 0 ≤ (2 * n - 1) * (273 / 256) from mul_nonneg h2n (by norm_num))
    have a4 := mul_le_mul_of_nonneg_right hlamE' (show 0 ≤ 10 * n - 1 by linarith)
    have : M * ((2 * n - 1) * (1 + (17 / 16) * y)) * E ≤ lam * (10 * n - 1) * E := by
      have a5 := mul_le_mul_of_nonneg_right a2 hE0.le
      linarith
    exact le_of_mul_le_mul_right this hE0
  have hiv : M ≤ 6 * lam := by
    have : M * E ≤ 6 * lam * E := by
      have a5 := mul_le_mul_of_nonneg_right hM hE0.le
      linarith
    exact le_of_mul_le_mul_right this hE0
  have hyV : 0 ≤ y * V := mul_nonneg hy0 hV
  have hX3 : 0 ≤ (kk + 1) * n * V * ηe :=
    mul_nonneg (mul_nonneg (mul_nonneg (by linarith) hn0) hV) hηe
  have hX4 : 0 ≤ (kk + 1) * n * ηe := mul_nonneg (mul_nonneg (by linarith) hn0) hηe
  refine ⟨hlam0, ?_, ?_⟩
  · have id2 : (1 + u) * ((K * (17 / 16) * y * V + (K - 1) * Sg
        + G * ((2 * n - 1) * η * (1 + (17 / 16) * y) + (kk + 1) * n * V * ηe)) + Sg)
        = E * (17 / 16) * (y * V) + E * Sg
          + M * ((2 * n - 1) * (1 + (17 / 16) * y)) * η + M * ((kk + 1) * n * V * ηe) := by
      rw [hE, hMd]; ring
    rw [id2]
    have b1 := mul_le_mul_of_nonneg_right hi hyV
    have b2 := mul_le_mul_of_nonneg_right hii hSg
    have b3 := mul_le_mul_of_nonneg_right hiii hη
    have b4 := mul_le_mul_of_nonneg_right hiv hX3
    have b5 : 0 ≤ lam * (5 * (V * n * u ^ 2)) :=
      mul_nonneg hlam0.le (mul_nonneg (by norm_num) (mul_nonneg (mul_nonneg hV hn0) (sq_nonneg u)))
    linarith only [b1, b2, b3, b4, b5]
  · have id1 : (1 + u) * ((K * (17 / 16) * y * V + (K - 1) * Sg
        + G * ((2 * n - 1) * η * (1 + (17 / 16) * y) + (kk + 1) * n * V * ηe))
        + Sg * ((K * (1 + (17 / 16) * y)
          + G * ((2 * n - 1) * η * (1 + (17 / 16) * y) + (kk + 1) * n * ηe)) - 1))
        + u * Sg + η
        = E * (17 / 16) * (y * V) + Sg * (2 * E - 2 - u + E * (17 / 16) * y)
          + M * ((2 * n - 1) * (1 + (17 / 16) * y)) * η + M * ((kk + 1) * n * V * ηe)
          + Sg * (M * ((2 * n - 1) * (1 + (17 / 16) * y)) * η) + Sg * (M * ((kk + 1) * n * ηe))
          + η := by
      rw [hE, hMd]; ring
    rw [id1]
    have c1 : E * (17 / 16) ≤ 5 := by linarith
    have c2 : 2 * E - 2 ≤ 5 * ε := by linarith [sq_nonneg (E - 1)]
    have Mz : M * ((2 * n - 1) * (1 + (17 / 16) * y)) ≤ (11 / 5) * ((2 * n - 1) * (273 / 256)) :=
      mul_le_mul hMu (mul_le_mul_of_nonneg_left hy17 h2n)
        (mul_nonneg h2n (by linarith)) (by norm_num)
    have Mz1 : M * ((2 * n - 1) * (1 + (17 / 16) * y)) ≤ 10 * n - 1 := by linarith
    have Mz2 : M * ((2 * n - 1) * (1 + (17 / 16) * y)) ≤ 6 * n := by linarith
    have d1 := mul_le_mul_of_nonneg_right c1 hyV
    have d2 : Sg * (2 * E - 2 - u + E * (17 / 16) * y) ≤ Sg * (5 * ε + 5 * y) := by
      apply mul_le_mul_of_nonneg_left _ hSg
      have := mul_le_mul_of_nonneg_right c1 hy0
      linarith
    have d3 := mul_le_mul_of_nonneg_right Mz1 hη
    have d4 := mul_le_mul_of_nonneg_right (show M ≤ 6 by linarith) hX3
    have d5 : Sg * (M * ((2 * n - 1) * (1 + (17 / 16) * y)) * η) ≤ Sg * (6 * n * η) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right Mz2 hη) hSg
    have d6 : Sg * (M * ((kk + 1) * n * ηe)) ≤ Sg * (6 * ((kk + 1) * n * ηe)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (show M ≤ 6 by linarith) hX4) hSg
    have d7 : 0 ≤ 5 * (V * n * u ^ 2) :=
      mul_nonneg (by norm_num) (mul_nonneg (mul_nonneg hV hn0) (sq_nonneg u))
    linarith only [d1, d2, d3, d4, d5, d6, d7]

theorem sum_unshift (m : ℝ) (f : ℝ × ℝ → ℝ) (A : List (ℝ × ℝ)) :
    (A.map fun e => Real.exp (1 * (e.1 - m)) * f e).sum
      = Real.exp (-m) * (A.map fun e => Real.exp e.1 * f e).sum := by
  induction A with
  | nil => simp
  | cons x A ih =>
    have hx : Real.exp (1 * (x.1 - m)) = Real.exp (-m) * Real.exp x.1 := by
      rw [← Real.exp_add]; congr 1; ring
    simp only [List.map_cons, List.sum_cons, ih, hx]; ring

theorem S_ratio (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (f g : ℝ × ℝ → ℝ) (A : List (ℝ × ℝ)) :
    S 1 f A / S 1 g A
      = (A.map fun e => Real.exp e.1 * f e).sum / (A.map fun e => Real.exp e.1 * g e).sum := by
  rw [hS, hS, sum_unshift, sum_unshift, mul_div_mul_left _ _ (Real.exp_pos _).ne']

theorem attn_S (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (X : List (ℝ × ℝ)) :
    attn X = S 1 (fun e => e.2) X / S 1 (fun _ => 1) X ∧
    attnScale X = S 1 (fun e => |e.2|) X / S 1 (fun _ => 1) X ∧
    gapG (X.map Prod.fst)
      = S 1 (fun e => lmax (X.map fun e => e.1) - e.1) X / S 1 (fun _ => 1) X := by
  refine ⟨?_, ?_, ?_⟩
  · rw [S_ratio S hS]; simp only [mul_one]; rfl
  · rw [S_ratio S hS]; simp only [mul_one]; rfl
  · rw [S_ratio S hS]; simp only [mul_one, gapG, List.map_map]; rfl

theorem exp_gap (u s m : ℝ) (hu : 0 ≤ u) (hsm : s ≤ m) (hg : u * (m - s) ≤ 1 / 16) :
    Real.exp ((1 - u) * (s - m)) ≤ Real.exp (1 * (s - m)) * (1 + (17 / 16) * (u * (m - s))) ∧
    Real.exp (1 * (s - m)) * (1 - u * (m - s)) ≤ Real.exp ((1 + u) * (s - m)) := by
  have hz0 : 0 ≤ u * (m - s) := mul_nonneg hu (by linarith)
  have e1 : Real.exp ((1 - u) * (s - m))
      = Real.exp (1 * (s - m)) * Real.exp (u * (m - s)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : Real.exp ((1 + u) * (s - m))
      = Real.exp (1 * (s - m)) * Real.exp (-(u * (m - s))) := by
    rw [← Real.exp_add]; congr 1; ring
  have hb := Real.abs_exp_sub_one_sub_id_le (x := u * (m - s))
    (by rw [abs_of_nonneg hz0]; linarith)
  have hb' := (abs_le.1 hb).2
  have h3 := Real.add_one_le_exp (-(u * (m - s)))
  have hp := Real.exp_pos (1 * (s - m))
  rw [e1, e2]
  constructor
  · apply mul_le_mul_of_nonneg_left _ hp.le
    nlinarith [mul_nonneg hz0 (show 0 ≤ 1 / 16 - u * (m - s) by linarith)]
  · apply mul_le_mul_of_nonneg_left _ hp.le
    linarith

theorem gap_sums (u m Bd : ℝ) (a : ℝ × ℝ → ℝ) (hu : 0 ≤ u) (A : List (ℝ × ℝ))
    (hm : ∀ e ∈ A, e.1 ≤ m) (hg : ∀ e ∈ A, u * (m - e.1) ≤ 1 / 16)
    (ha : ∀ e ∈ A, 0 ≤ a e ∧ a e ≤ Bd) :
    (A.map fun e => Real.exp ((1 - u) * (e.1 - m)) * a e).sum
        ≤ (A.map fun e => Real.exp (1 * (e.1 - m)) * a e).sum
          + (17 / 16) * u * Bd * (A.map fun e => Real.exp (1 * (e.1 - m)) * (m - e.1)).sum ∧
    (A.map fun e => Real.exp (1 * (e.1 - m)) * (1:ℝ)).sum
        - u * (A.map fun e => Real.exp (1 * (e.1 - m)) * (m - e.1)).sum
        ≤ (A.map fun e => Real.exp ((1 + u) * (e.1 - m)) * (1:ℝ)).sum ∧
    0 ≤ (A.map fun e => Real.exp (1 * (e.1 - m)) * (m - e.1)).sum ∧
    u * (A.map fun e => Real.exp (1 * (e.1 - m)) * (m - e.1)).sum
        ≤ (1 / 16) * (A.map fun e => Real.exp (1 * (e.1 - m)) * (1:ℝ)).sum ∧
    (A.map fun e => Real.exp (1 * (e.1 - m)) * a e).sum
        ≤ Bd * (A.map fun e => Real.exp (1 * (e.1 - m)) * (1:ℝ)).sum := by
  induction A with
  | nil => simp
  | cons x A ih =>
    obtain ⟨i1, i2, i3, i4, i5⟩ := ih (fun e he => hm e (by simp [he]))
      (fun e he => hg e (by simp [he])) (fun e he => ha e (by simp [he]))
    have hxm := hm x (by simp)
    have hxg := hg x (by simp)
    obtain ⟨ha0, haB⟩ := ha x (by simp)
    obtain ⟨g1, g2⟩ := exp_gap u x.1 m hu hxm hxg
    simp only [List.map_cons, List.sum_cons]
    have hθ := Real.exp_pos (1 * (x.1 - m))
    generalize Real.exp (1 * (x.1 - m)) = θ at *
    have hgap0 : 0 ≤ m - x.1 := by linarith
    have p1 := mul_le_mul_of_nonneg_right g1 ha0
    have p2 : θ * ((17 / 16) * (u * (m - x.1))) * a x
        ≤ θ * ((17 / 16) * (u * (m - x.1))) * Bd :=
      mul_le_mul_of_nonneg_left haB
        (mul_nonneg hθ.le (mul_nonneg (by norm_num) (mul_nonneg hu hgap0)))
    have p3 : 0 ≤ θ * (m - x.1) := mul_nonneg hθ.le hgap0
    have p4 := mul_le_mul_of_nonneg_left hxg hθ.le
    have p5 := mul_le_mul_of_nonneg_left haB hθ.le
    refine ⟨by linarith, by linarith, by linarith, by linarith, by linarith⟩

theorem gap_sums_S (S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ)
    (hS : ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum)
    (u Bd lo hi : ℝ) (a : ℝ × ℝ → ℝ) (hu : 0 ≤ u) (A : List (ℝ × ℝ)) (hA : A ≠ [])
    (hr : ∀ e ∈ A, lo ≤ e.1 ∧ e.1 ≤ hi) (hgap : (hi - lo) * u ≤ 1 / 16)
    (ha : ∀ e ∈ A, 0 ≤ a e ∧ a e ≤ Bd) :
    S (1 - u) a A ≤ S 1 a A
        + (17 / 16) * u * Bd * S 1 (fun e => lmax (A.map fun e => e.1) - e.1) A ∧
    S 1 (fun _ => 1) A - u * S 1 (fun e => lmax (A.map fun e => e.1) - e.1) A
        ≤ S (1 + u) (fun _ => 1) A ∧
    0 ≤ S 1 (fun e => lmax (A.map fun e => e.1) - e.1) A ∧
    u * S 1 (fun e => lmax (A.map fun e => e.1) - e.1) A ≤ (1 / 16) * S 1 (fun _ => 1) A ∧
    S 1 a A ≤ Bd * S 1 (fun _ => 1) A := by
  rw [hS (1 - u) a, hS 1 a, hS 1 (fun e => lmax (A.map fun e => e.1) - e.1),
    hS 1 (fun _ => 1), hS (1 + u) (fun _ => 1)]
  refine gap_sums u _ Bd a hu A (S_le_lmax A) ?_ ha
  intro e he
  have hne : (A.map fun e : ℝ × ℝ => e.1) ≠ [] := fun h => hA (List.map_eq_nil_iff.1 h)
  obtain ⟨e0, he0, h0⟩ := List.mem_map.1 (lmax_mem hne)
  have h0' : e0.1 = lmax (A.map fun e => e.1) := h0
  have q1 := (hr e0 he0).2
  have q2 := (hr e he).1
  rw [← h0']
  have := mul_le_mul_of_nonneg_left (show e0.1 - e.1 ≤ hi - lo by linarith) hu
  linarith

-- PART10

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ × ℝ)), X ≠ [] →
    (∀ e ∈ X, lo ≤ e.1 ∧ e.1 ≤ hi) → ∀ (Vmax : ℝ), (∀ e ∈ X, |e.2| ≤ Vmax) →
    small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (hi - lo) * F.u ≤ 1 / 16 →
    ∀ (t : Discovery.Tree (ℝ × ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 4 →
    ∀ (st : (State_a ℝ)), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_o F st w →
      |w - attn X| ≤ (((5 : ℝ) * ((Vmax * F.u * (gapG (X.map Prod.fst))) + ((attnScale X) * F.u * (gapG (X.map Prod.fst))) + (Vmax * (X.length : ℝ) * (F.u ^ 2)) + ((attnScale X) * ((((t.depth : ℝ) + (1 : ℝ)) * F.ue) + ((((2 : ℝ) * (t.depth : ℝ)) + (D : ℝ) + (2 : ℝ)) * F.u))))) + ((10 : ℝ) * (X.length : ℝ) * F.η) + ((6 : ℝ) * ((t.depth : ℝ) + (1 : ℝ)) * (X.length : ℝ) * F.ηe * Vmax) + ((6 : ℝ) * (attnScale X) * (X.length : ℝ) * (F.η + (((t.depth : ℝ) + (1 : ℝ)) * F.ηe)))) := by
  intro F D lo hi X hX hrange V hVb hsmall hηs hgap t htflat hleaves hdepth st hev w hw
  obtain ⟨hsu, hsue, hsul⟩ := hsmall
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hη := F.hη
  have hul := F.hul
  subst htflat
  have hn1 : ((t.depth:ℝ) + 1) ≤ (t.flat.length:ℝ) := by
    exact_mod_cast depth_lt_length t hleaves
  have hk0 : (0:ℝ) ≤ (t.depth:ℝ) := Nat.cast_nonneg _
  have hD0 : (0:ℝ) ≤ (D:ℝ) := Nat.cast_nonneg _
  have hV0 : 0 ≤ V := by
    obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ hX
    exact le_trans (abs_nonneg _) (hVb e he)
  have hdep : ((t.depth:ℝ) + D + 1) * (F.u + F.ue) ≤ 1 / 4 := by
    have := mul_nonneg (show 0 ≤ (t.depth:ℝ) + D + 1 by linarith) hul
    linarith
  have hkue := mul_nonneg hk0 hue
  have hku := mul_nonneg hk0 hu
  have hDu := mul_nonneg hD0 hu
  have hDue := mul_nonneg hD0 hue
  obtain ⟨ε, hεd⟩ : ∃ ε, ε = ((t.depth:ℝ) + 1) * F.ue + (2 * (t.depth:ℝ) + D + 2) * F.u :=
    ⟨_, rfl⟩
  have hε : ε ≤ 1 / 2 := by rw [hεd]; linarith
  have hεu : 2 * F.u ≤ ε := by rw [hεd]; linarith
  have hε0 : 0 ≤ ε := by linarith
  have hnpos : (1:ℝ) ≤ (t.flat.length:ℝ) := by linarith
  have hnη0 : 0 ≤ (t.flat.length:ℝ) * F.η := mul_nonneg (by linarith) hη
  have hnηe : (t.flat.length:ℝ) * F.ηe ≤ F.u := by linarith
  have Hg : ∀ j : ℕ, j ≤ t.depth → (t.flat.length:ℝ) * F.ηe + 2 * (t.flat.length:ℝ) * F.η
      ≤ (1 - F.u) ^ (2 * j + D) * (1 - F.ue) ^ (j + 1) - (j:ℝ) * F.ηe := by
    intro j hj
    have hjk : (j:ℝ) ≤ (t.depth:ℝ) := Nat.cast_le.2 hj
    have q1 := mul_le_mul_of_nonneg_right hjk hu
    have q2 := mul_le_mul_of_nonneg_right hjk hue
    have q3 := mul_le_mul_of_nonneg_right hjk hηe
    have q4 : (t.depth:ℝ) * F.ηe ≤ (t.flat.length:ℝ) * F.ηe :=
      mul_le_mul_of_nonneg_right (by linarith) hηe
    have b := bern2 F.u F.ue hu hu1.le hue hue1.le (2 * j + D) (j + 1)
      (by push_cast; rw [hεd] at hε; linarith)
    push_cast at b
    rw [hεd] at hε
    linarith
  obtain ⟨S, hS⟩ : ∃ S : ℝ → (ℝ × ℝ → ℝ) → List (ℝ × ℝ) → ℝ, ∀ c f A, S c f A =
      (A.map fun e => Real.exp (c * (e.1 - lmax (A.map fun e => e.1))) * f e).sum :=
    ⟨_, fun _ _ _ => rfl⟩
  obtain ⟨_, _, ho, hd, hd0, hlow⟩ := inv_main F D (t.flat.length:ℝ) V t.depth S hS
    (by linarith) hV0 Hg t st hev hleaves hVb (le_refl _) (le_refl _)
  obtain ⟨hattn, hscale, hgapG⟩ := attn_S S hS t.flat
  rw [hattn, hscale, hgapG]
  obtain ⟨gRo, _, hΓ0, hΓu, hPoV⟩ := gap_sums_S S hS F.u V lo hi (fun e => |e.2|) hu t.flat hX
    hrange hgap (fun e he => ⟨abs_nonneg _, hVb e he⟩)
  obtain ⟨gR1, gX1, _, _, _⟩ := gap_sums_S S hS F.u 1 lo hi (fun _ => 1) hu t.flat hX
    hrange hgap (fun _ _ => ⟨zero_le_one, le_refl _⟩)
  obtain ⟨hPo0, _, hDx1, _, hOxPo⟩ := S_facts S hS 1 zero_le_one (fun e => e.2) (fun e => |e.2|)
    V t.flat hX (fun e he => ⟨le_refl _, hVb e he⟩)
  obtain ⟨r1, hmul, rfl⟩ := hw
  have hwerr := F.mul_err hmul
  have hΛ := Hg t.depth le_rfl
  have hK1 : 1 ≤ (1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1) :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
  have hνn : 0 ≤ (t.flat.length:ℝ) * F.ηe := mul_nonneg (by linarith) hηe
  have hG0 : 0 ≤ (1 + F.u) ^ (2 * t.depth + D + 1)
      * (1 + F.ue + (t.flat.length:ℝ) * F.ηe) ^ (t.depth + 1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  have e1 : (1 + F.u) * ((1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1))
      = (1 + F.u) ^ (2 * t.depth + D + 2) * (1 + F.ue) ^ (t.depth + 1) := by ring
  have hEexp : (1 + F.u) * ((1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1))
      ≤ Real.exp ε := by
    have := pow_exp_le F.u F.ue hu hue (2 * t.depth + D + 2) (t.depth + 1)
    have e2 : ((2 * t.depth + D + 2 : ℕ):ℝ) * F.u + ((t.depth + 1 : ℕ):ℝ) * F.ue = ε := by
      rw [hεd]; push_cast; ring
    rw [e1, ← e2]; exact this
  have hE2 := E_sq _ ε (mul_nonneg (by linarith) (by linarith)) hEexp hε0 hε
  have hM : (1 + F.u) * ((1 + F.u) ^ (2 * t.depth + D + 1)
        * (1 + F.ue + (t.flat.length:ℝ) * F.ηe) ^ (t.depth + 1))
      ≤ (4 / 3) * ((1 + F.u) * ((1 + F.u) ^ (2 * t.depth + D + 1)
        * (1 + F.ue) ^ (t.depth + 1))) := by
    have h43 := pow_four_thirds F.ue ((t.flat.length:ℝ) * F.ηe) hue hνn (t.depth + 1) (by
      push_cast
      have := mul_le_mul_of_nonneg_left hnηe (show 0 ≤ (t.depth:ℝ) + 1 by linarith)
      linarith)
    have hp : 0 ≤ (1 + F.u) * (1 + F.u) ^ (2 * t.depth + D + 1) :=
      mul_nonneg (by linarith) (pow_nonneg (by linarith) _)
    have := mul_le_mul_of_nonneg_left h43 hp
    linarith
  have hP : (1 - ε / 16) * (1 + F.u) ^ 2
      ≤ ((1 - F.u) ^ (2 * t.depth + D) * (1 - F.ue) ^ (t.depth + 1))
        * ((1 + F.u) * ((1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1))) := by
    have hab : ((2 * t.depth + D : ℕ):ℝ) * F.u + ((t.depth + 1 : ℕ):ℝ) * F.ue ≤ ε := by
      rw [hεd]; push_cast; linarith
    have := PE_bound F.u F.ue hu hsu hue hsue (2 * t.depth + D) (t.depth + 1) (by linarith)
    rw [e1]
    refine le_trans ?_ this
    apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
    linarith
  clear e1 hEexp Hg hS hattn hscale hgapG
  generalize (1 + F.u) ^ (2 * t.depth + D + 1) * (1 + F.ue) ^ (t.depth + 1) = K at *
  generalize (1 + F.u) ^ (2 * t.depth + D + 1)
      * (1 + F.ue + (t.flat.length:ℝ) * F.ηe) ^ (t.depth + 1) = G at *
  generalize (1 - F.u) ^ (2 * t.depth + D) * (1 - F.ue) ^ (t.depth + 1) = P at *
  generalize S 1 (fun e : ℝ × ℝ => e.2) t.flat = Ox at *
  generalize S 1 (fun e : ℝ × ℝ => |e.2|) t.flat = Po at *
  generalize S (1 - F.u) (fun e : ℝ × ℝ => |e.2|) t.flat = Ro at *
  generalize S 1 (fun _ : ℝ × ℝ => (1:ℝ)) t.flat = Dx at *
  generalize S (1 - F.u) (fun _ : ℝ × ℝ => (1:ℝ)) t.flat = R1 at *
  generalize S (1 + F.u) (fun _ : ℝ × ℝ => (1:ℝ)) t.flat = X1 at *
  generalize S 1 (fun e : ℝ × ℝ => lmax (t.flat.map fun e => e.1) - e.1) t.flat = Γ at *
  generalize (t.flat.length : ℝ) = n at *
  generalize (t.depth : ℝ) = kk at *
  have hDx0 : 0 < Dx := by linarith
  have hK0 : 0 ≤ K := by linarith
  obtain ⟨y, hy⟩ : ∃ y, y = F.u * Γ / Dx := ⟨_, rfl⟩
  obtain ⟨Sg, hSgd⟩ : ∃ Sg, Sg = Po / Dx := ⟨_, rfl⟩
  have hyDx : y * Dx = F.u * Γ := by rw [hy]; field_simp
  have hSgDx : Sg * Dx = Po := by rw [hSgd]; field_simp
  have hy0 : 0 ≤ y := by rw [hy]; exact div_nonneg (mul_nonneg hu hΓ0) hDx0.le
  have hy1 : y ≤ 1 / 16 := by rw [hy, div_le_iff₀ hDx0]; linarith
  have hSg0 : 0 ≤ Sg := by rw [hSgd]; exact div_nonneg hPo0 hDx0.le
  obtain ⟨hlam0, h2, h1⟩ := final_h F.u F.η F.ηe n kk V Sg y ε K G P hu hsu hη hηe hnpos hk0
    hV0 hSg0 hy0 hy1 hε hεu hηs hK1 hE2 hG0 hM hP
  have h2n : 0 ≤ 2 * n - 1 := by linarith
  have hGn : 0 ≤ G * ((2 * n - 1) * F.η) := mul_nonneg hG0 (mul_nonneg h2n hη)
  have a2 := mul_le_mul_of_nonneg_left gR1 hGn
  refine (ratio_core F.u F.η Dx Ox st.o st.d w Sg _ _ _ _ hu hDx0 ?_ ?_ ?_ hlam0 ?_ hwerr ?_
    hSg0 h2 h1).trans (le_of_eq ?_)
  · refine ho.trans ?_
    have ex : (K * (17 / 16) * y * V + (K - 1) * Sg
          + G * ((2 * n - 1) * F.η * (1 + (17 / 16) * y) + (kk + 1) * n * V * F.ηe)) * Dx
        = K * (17 / 16) * V * (y * Dx) + (K - 1) * (Sg * Dx)
          + G * ((2 * n - 1) * F.η * (Dx + (17 / 16) * (y * Dx))
            + (kk + 1) * n * V * F.ηe * Dx) := by ring
    rw [ex, hyDx, hSgDx]
    have a1 := mul_le_mul_of_nonneg_left gRo hK0
    have a3 : G * ((kk + 1) * n * V * F.ηe) ≤ G * ((kk + 1) * n * V * F.ηe) * Dx :=
      le_mul_of_one_le_right (mul_nonneg hG0 (mul_nonneg (mul_nonneg (mul_nonneg
        (by linarith) (by linarith)) hV0) hηe)) hDx1
    linarith
  · have ex : (P * (1 - y) - 2 * (n * (F.η + F.ηe))) * Dx
        = P * Dx - P * (y * Dx) - 2 * (n * (F.η + F.ηe)) * Dx := by ring
    rw [ex, hyDx]
    have b1 := mul_le_mul_of_nonneg_left gX1 (show 0 ≤ P - kk * F.ηe by linarith)
    have b2 : 0 ≤ kk * F.ηe * (F.u * Γ) := mul_nonneg (mul_nonneg hk0 hηe) (mul_nonneg hu hΓ0)
    have b3 : 0 ≤ (n * F.ηe + 2 * n * F.η) * (Dx - 1) :=
      mul_nonneg (by linarith) (by linarith)
    have b4 : 0 ≤ (n - kk) * F.ηe * Dx :=
      mul_nonneg (mul_nonneg (by linarith) hηe) hDx0.le
    linarith
  · have ex : (K * (1 + (17 / 16) * y)
          + G * ((2 * n - 1) * F.η * (1 + (17 / 16) * y) + (kk + 1) * n * F.ηe)) * Dx
        = K * (Dx + (17 / 16) * (y * Dx))
          + G * ((2 * n - 1) * F.η * (Dx + (17 / 16) * (y * Dx))
            + (kk + 1) * n * F.ηe * Dx) := by ring
    rw [ex, hyDx]
    have c1 := mul_le_mul_of_nonneg_left gR1 hK0
    have c3 : G * ((kk + 1) * n * F.ηe) ≤ G * ((kk + 1) * n * F.ηe) * Dx :=
      le_mul_of_one_le_right (mul_nonneg hG0 (mul_nonneg (mul_nonneg
        (by linarith) (by linarith)) hηe)) hDx1
    have := (abs_le.1 hd).2
    linarith
  · rw [hSgDx]; exact hOxPo
  · have t1 : 0 ≤ K * (17 / 16) * y * V :=
      mul_nonneg (mul_nonneg (mul_nonneg hK0 (by norm_num)) hy0) hV0
    have t2 : 0 ≤ (K - 1) * Sg := mul_nonneg (by linarith) hSg0
    have t3 : 0 ≤ G * ((2 * n - 1) * F.η * (1 + (17 / 16) * y) + (kk + 1) * n * V * F.ηe) :=
      mul_nonneg hG0 (add_nonneg (mul_nonneg (mul_nonneg h2n hη) (by linarith))
        (mul_nonneg (mul_nonneg (mul_nonneg (by linarith) (by linarith)) hV0) hηe))
    linarith
  · rw [hy, hSgd, hεd]; ring

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.AttentionOnline
