import FPStatements

namespace Discovery.FP.VarianceWelford

open Discovery Discovery.Library.VarianceWelford

/-- The merge is exact for every centre `c`: with `n = nL + nR`, the merged mean and the merged
centred sum of squares satisfy `q + n·(μ − c)² = (qL + nL·(μL − c)²) + (qR + nR·(μR − c)²)`.
So `S(c) = q + n·(μ − c)²` adds along the tree, and equals `Σ (x − c)²` in exact arithmetic. -/
theorem merge_centre (nL nR mL mR qL qR c : ℝ) (hL : 0 < nL) (hR : 0 < nR) :
    (qL + qR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR))) +
        (nL + nR) * (mL + (mR - mL) * (nR / (nL + nR)) - c) ^ 2 =
      (qL + nL * (mL - c) ^ 2) + (qR + nR * (mR - c) ^ 2) := by
  have h : nL + nR ≠ 0 := by positivity
  field_simp
  ring

/-- `Σ (x − a)²` expanded. -/
theorem sum_sq_shift (X : List ℝ) (a : ℝ) :
    (X.map fun x => (x - a) ^ 2).sum =
      (X.map fun x => x ^ 2).sum - 2 * a * X.sum + (X.length : ℝ) * a ^ 2 := by
  induction X with
  | nil => simp
  | cons y ys ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ, ih]
    ring

/-- A block is exact for every centre `c` too: `Σ (x − c)² = Σ (x − m)² + n·(m − c)²`, `m` the
block's mean. -/
theorem block_centre (X : List ℝ) (c : ℝ) (hX : X ≠ []) :
    (X.map fun x => (x - c) ^ 2).sum =
      (X.map fun x => (x - amean X) ^ 2).sum + (X.length : ℝ) * (amean X - c) ^ 2 := by
  have hn : (X.length : ℝ) ≠ 0 := by
    have := List.length_pos_of_ne_nil hX
    positivity
  rw [sum_sq_shift X c, sum_sq_shift X (amean X)]
  unfold amean
  field_simp
  ring

/-- The merge step of the invariant for every centre `c`: if each child's
`q + n·(μ − c)² − Σ (x − c)²` is within `EL`, `ER`, and the merge's computed sum of squares and
mean are within `Lq`, `Lμ` of the exact merge of the computed children, the parent's is within
`EL + ER + Lq + 2n·|μ* − c|·Lμ + n·Lμ²`, `μ*` the exact merged mean. -/
theorem wcentre_step (nL nR μL μR qL qR SL SR EL ER μv qv Lq Lμ c : ℝ) (hL0 : 0 < nL)
    (hR0 : 0 < nR)
    (hL : |qL + nL * (μL - c) ^ 2 - SL| ≤ EL) (hR : |qR + nR * (μR - c) ^ 2 - SR| ≤ ER)
    (hq : |qv - (qL + qR + (μR - μL) * (μR - μL) * (nL * nR / (nL + nR)))| ≤ Lq)
    (hμ : |μv - (μL + (μR - μL) * (nR / (nL + nR)))| ≤ Lμ) :
    |qv + (nL + nR) * (μv - c) ^ 2 - (SL + SR)| ≤
      EL + ER + Lq + 2 * (nL + nR) * |μL + (μR - μL) * (nR / (nL + nR)) - c| * Lμ
        + (nL + nR) * Lμ ^ 2 := by
  have hn : 0 < nL + nR := by linarith
  have key := merge_centre nL nR μL μR qL qR c hL0 hR0
  obtain ⟨m, hm⟩ : ∃ m, m = μL + (μR - μL) * (nR / (nL + nR)) := ⟨_, rfl⟩
  obtain ⟨X, hX⟩ : ∃ X, X = (μR - μL) * (μR - μL) * (nL * nR / (nL + nR)) := ⟨_, rfl⟩
  rw [← hm, ← hX] at key
  rw [← hm] at hμ ⊢
  rw [← hX] at hq
  have hLμ : 0 ≤ Lμ := le_trans (abs_nonneg _) hμ
  have e : qv + (nL + nR) * (μv - c) ^ 2 - (SL + SR) =
      (qv - (qL + qR + X)) + (nL + nR) * ((μv - m) * ((μv - m) + 2 * (m - c)))
        + (qL + nL * (μL - c) ^ 2 - SL) + (qR + nR * (μR - c) ^ 2 - SR) := by
    linear_combination key
  rw [e]
  have h1 : |(nL + nR) * ((μv - m) * ((μv - m) + 2 * (m - c)))| ≤
      (nL + nR) * (Lμ * (Lμ + 2 * |m - c|)) := by
    rw [abs_mul, abs_of_pos hn, abs_mul]
    apply mul_le_mul_of_nonneg_left _ hn.le
    apply mul_le_mul hμ _ (abs_nonneg _) hLμ
    calc |(μv - m) + 2 * (m - c)| ≤ |μv - m| + |2 * (m - c)| := abs_add_le _ _
      _ ≤ Lμ + 2 * |m - c| := by rw [abs_mul, abs_two]; linarith
  have h2 := abs_add_le ((qv - (qL + qR + X)) + (nL + nR) * ((μv - m) * ((μv - m) + 2 * (m - c)))
    + (qL + nL * (μL - c) ^ 2 - SL)) (qR + nR * (μR - c) ^ 2 - SR)
  have h3 := abs_add_le ((qv - (qL + qR + X)) + (nL + nR) * ((μv - m) * ((μv - m) + 2 * (m - c))))
    (qL + nL * (μL - c) ^ 2 - SL)
  have h4 := abs_add_le (qv - (qL + qR + X)) ((nL + nR) * ((μv - m) * ((μv - m) + 2 * (m - c))))
  nlinarith [h1, h2, h3, h4, hq, hL, hR]

/-- The block step of the invariant for every centre `c`: with the computed mean `μ` within `Lμ`
of the block's mean and the computed sum of squares (centred at `μ`) within `Lq` of its exact
value, `q + n·(μ − c)² − Σ (x − c)²` is within `Lq + 2n·Lμ·(|mean − c| + Lμ)`. -/
theorem wblock_step (X : List ℝ) (hX : X ≠ []) (μ q c Lq Lμ : ℝ)
    (hq : |q - (X.map fun x => (x - μ) ^ 2).sum| ≤ Lq) (hμ : |μ - amean X| ≤ Lμ) :
    |q + (X.length : ℝ) * (μ - c) ^ 2 - (X.map fun x => (x - c) ^ 2).sum| ≤
      Lq + 2 * (X.length : ℝ) * Lμ * (|amean X - c| + Lμ) := by
  have e1 := block_centre X c hX
  have e2 := block_centre X μ hX
  have hn : (0:ℝ) ≤ X.length := Nat.cast_nonneg _
  have hLμ : 0 ≤ Lμ := le_trans (abs_nonneg _) hμ
  have e : q + (X.length : ℝ) * (μ - c) ^ 2 - (X.map fun x => (x - c) ^ 2).sum =
      (q - (X.map fun x => (x - μ) ^ 2).sum) + 2 * (X.length : ℝ) * ((μ - amean X) * (μ - c)) := by
    rw [e1, e2]; ring
  rw [e]
  have h1 : |2 * (X.length : ℝ) * ((μ - amean X) * (μ - c))| ≤
      2 * (X.length : ℝ) * (Lμ * (|amean X - c| + Lμ)) := by
    rw [abs_mul, abs_of_nonneg (by positivity : (0:ℝ) ≤ 2 * (X.length : ℝ)), abs_mul]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    apply mul_le_mul hμ _ (abs_nonneg _) hLμ
    calc |μ - c| = |(μ - amean X) + (amean X - c)| := by ring_nf
      _ ≤ |μ - amean X| + |amean X - c| := abs_add_le _ _
      _ ≤ |amean X - c| + Lμ := by linarith
  have h2 := abs_add_le (q - (X.map fun x => (x - μ) ^ 2).sum)
    (2 * (X.length : ℝ) * ((μ - amean X) * (μ - c)))
  nlinarith [h1, h2, hq]

/-- The merge's mean against the exact merge of the computed children, `Δ = μR − μL`,
`p = nR / n`: the four roundings of `fl(μL + fl(fl(Δ)·fl(p)))`. -/
theorem wmu_local (u η μL Δ p δ1 δ2 δ3 δ4 e2 e3 : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ 1 / 2)
    (hη0 : 0 ≤ η) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (h1 : |δ1| ≤ u) (h2 : |δ2| ≤ u) (h3 : |δ3| ≤ u) (h4 : |δ4| ≤ u)
    (he2 : |e2| ≤ η) (he3 : |e3| ≤ η) :
    |(μL + (Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3)) * (1 + δ4) - (μL + Δ * p)| ≤
      u * |μL + Δ * p| + (1 + u) * (|Δ| * ((1 + u) ^ 3 - 1) + |Δ| * (1 + u) ^ 2 * η + η) := by
  obtain ⟨a1, b1⟩ := abs_le.mp h1
  obtain ⟨a2, b2⟩ := abs_le.mp h2
  obtain ⟨a3, b3⟩ := abs_le.mp h3
  obtain ⟨a4, b4⟩ := abs_le.mp h4
  have q1 : 0 ≤ 1 + δ1 := by linarith
  have q2 : 0 ≤ 1 + δ2 := by linarith
  have q3 : 0 ≤ 1 + δ3 := by linarith
  have r3 : |(1 + δ1) * (1 + δ2) * (1 + δ3) - 1| ≤ (1 + u) ^ 3 - 1 := by
    have up : (1 + δ1) * (1 + δ2) * (1 + δ3) ≤ (1 + u) ^ 3 := by
      have := mul_le_mul (mul_le_mul (by linarith : 1 + δ1 ≤ 1 + u) (by linarith : 1 + δ2 ≤ 1 + u)
        q2 (by linarith)) (by linarith : 1 + δ3 ≤ 1 + u) q3 (by positivity)
      nlinarith
    have lo : (1 - u) ^ 3 ≤ (1 + δ1) * (1 + δ2) * (1 + δ3) := by
      have := mul_le_mul (mul_le_mul (by linarith : 1 - u ≤ 1 + δ1) (by linarith : 1 - u ≤ 1 + δ2)
        (by linarith) q1) (by linarith : 1 - u ≤ 1 + δ3) (by linarith) (mul_nonneg q1 q2)
      nlinarith
    have sym : 1 - (1 - u) ^ 3 ≤ (1 + u) ^ 3 - 1 := by nlinarith [mul_nonneg hu0 hu0, mul_nonneg (mul_nonneg hu0 hu0) hu0]
    rw [abs_le]
    constructor <;> linarith
  have r2 : |(1 + δ1) * (1 + δ3)| ≤ (1 + u) ^ 2 := by
    rw [abs_of_nonneg (mul_nonneg q1 q3), sq]
    exact mul_le_mul (by linarith) (by linarith) q3 (by linarith)
  have h0 : 0 ≤ (1 + u) ^ 3 - 1 := by nlinarith [mul_nonneg hu0 hu0, mul_nonneg (mul_nonneg hu0 hu0) hu0]
  have hT : |Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - Δ * p| ≤
      |Δ| * ((1 + u) ^ 3 - 1) + |Δ| * (1 + u) ^ 2 * η + η := by
    have e : Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - Δ * p =
        Δ * p * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1) + Δ * ((1 + δ1) * (1 + δ3)) * e2 + e3 := by
      ring
    rw [e]
    have t1 : |Δ * p * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1)| ≤ |Δ| * ((1 + u) ^ 3 - 1) := by
      rw [abs_mul, abs_mul, abs_of_nonneg hp0]
      have hDp : |Δ| * p ≤ |Δ| := mul_le_of_le_one_right (abs_nonneg _) hp1
      calc |Δ| * p * |(1 + δ1) * (1 + δ2) * (1 + δ3) - 1| ≤ |Δ| * p * ((1 + u) ^ 3 - 1) :=
            mul_le_mul_of_nonneg_left r3 (mul_nonneg (abs_nonneg _) hp0)
        _ ≤ |Δ| * ((1 + u) ^ 3 - 1) := mul_le_mul_of_nonneg_right hDp h0
    have t2 : |Δ * ((1 + δ1) * (1 + δ3)) * e2| ≤ |Δ| * (1 + u) ^ 2 * η := by
      rw [abs_mul, abs_mul]
      exact mul_le_mul (mul_le_mul_of_nonneg_left r2 (abs_nonneg _)) he2 (abs_nonneg _)
        (mul_nonneg (abs_nonneg _) (by positivity))
    have s1 := abs_add_le (Δ * p * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1) +
      Δ * ((1 + δ1) * (1 + δ3)) * e2) e3
    have s2 := abs_add_le (Δ * p * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1))
      (Δ * ((1 + δ1) * (1 + δ3)) * e2)
    linarith
  have e : (μL + (Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3)) * (1 + δ4)
      - (μL + Δ * p) = (μL + Δ * p) * δ4
        + (Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - Δ * p) * (1 + δ4) := by ring
  rw [e]
  have k1 : |(μL + Δ * p) * δ4| ≤ u * |μL + Δ * p| := by
    rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right h4 (abs_nonneg _)
  have k2 : |(Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - Δ * p) * (1 + δ4)| ≤
      (1 + u) * (|Δ| * ((1 + u) ^ 3 - 1) + |Δ| * (1 + u) ^ 2 * η + η) := by
    rw [abs_mul, mul_comm]
    exact mul_le_mul (by rw [abs_le]; constructor <;> linarith) hT (abs_nonneg _) (by linarith)
  have := abs_add_le ((μL + Δ * p) * δ4)
    ((Δ * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - Δ * p) * (1 + δ4))
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (F.u * ((max (D : ℝ) 2 + 2 * (t.depth : ℝ) + 4) * vr X + (2 * ((D : ℝ) + 1) * lmax (X.map abs) * bdev (amean X) t + (2 * lmax (X.map abs) + 6 * (lmax X - lmin X)) * idev (amean X) t) / (X.length : ℝ)) + 144 * ((t.depth : ℝ) + 1) ^ 3 * ((D : ℝ) + (t.depth : ℝ) + 2) ^ 2 * F.u ^ 2 * lmax (X.map abs) * lmax (X.map abs) + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η * lmax (X.map abs) * lmax (X.map abs)) := by
  sorry

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.VarianceWelford
