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

theorem w_amul {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) : |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) (le_trans (abs_nonneg _) ha)

theorem w_aadd {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) : |a + b| ≤ A + B :=
  le_trans (abs_add_le a b) (add_le_add ha hb)

theorem w_rel0 {δ u : ℝ} (hδ : |δ| ≤ u) : |(1 + δ) - 1| ≤ (1 + u) ^ 1 - 1 := by
  simpa using hδ

theorem w_rel_mul {x y a b : ℝ} (hx : |x - 1| ≤ a) (hy : |y - 1| ≤ b) :
    |x * y - 1| ≤ (1 + a) * (1 + b) - 1 := by
  have hy' : |y| ≤ 1 + b := by
    have := w_aadd (a := 1) (b := y - 1) (A := 1) (B := b) (by simp) hy
    simpa using this
  have h : x * y - 1 = (x - 1) * y + (y - 1) := by ring
  rw [h]
  have := w_aadd (w_amul hx hy') hy
  linarith

theorem w_rel_pow {x y u : ℝ} {i j : ℕ} (hx : |x - 1| ≤ (1 + u) ^ i - 1)
    (hy : |y - 1| ≤ (1 + u) ^ j - 1) : |x * y - 1| ≤ (1 + u) ^ (i + j) - 1 :=
  (w_rel_mul hx hy).trans (le_of_eq (by ring))

theorem w_abs_of_rel {x b : ℝ} (hx : |x - 1| ≤ b - 1) : |x| ≤ b := by
  have := w_aadd (a := 1) (b := x - 1) (A := 1) (B := b - 1) (by simp) hx
  simpa using this

-- The merge's sum of squares against the exact merge of the computed children, Δ = μR − μL,
-- K = nL·nR/n: the eight roundings of fl(fl(qL + qR) + fl(fl(fl(Δ)·fl(Δ))·fl(fl(nL·nR)/n))),
-- the products with absolute errors.
set_option maxHeartbeats 2000000 in
theorem wq_local (u η qL qR Δ nLR n K δ5 δ6 δ7 δ8 δ9 δ10 δ11 δ12 e7 e8 e9 e10 : ℝ)
    (hu0 : 0 ≤ u) (hη0 : 0 ≤ η) (hq : 0 ≤ qL + qR) (hn : 1 ≤ n) (hK : K = nLR / n) (hK0 : 0 ≤ K)
    (h5 : |δ5| ≤ u) (h6 : |δ6| ≤ u) (h7 : |δ7| ≤ u) (h8 : |δ8| ≤ u) (h9 : |δ9| ≤ u)
    (h10 : |δ10| ≤ u) (h11 : |δ11| ≤ u) (h12 : |δ12| ≤ u)
    (he7 : |e7| ≤ η) (he8 : |e8| ≤ η) (he9 : |e9| ≤ η) (he10 : |e10| ≤ η) :
    |((qL + qR) * (1 + δ11) + ((Δ * (1 + δ5) * (Δ * (1 + δ6)) * (1 + δ9) + e9)
        * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8) * (1 + δ10) + e10)) * (1 + δ12)
        - (qL + qR + Δ * Δ * K)| ≤
      (qL + qR) * ((1 + u) ^ 2 - 1) + Δ * Δ * K * ((1 + u) ^ 7 - 1)
        + (1 + u) ^ 6 * η * (2 * (Δ * Δ) + K + 2 * η) + (1 + u) * η := by
  have hn0 : 0 < n := by linarith
  have r2 : |(1 + δ11) * (1 + δ12) - 1| ≤ (1 + u) ^ 2 - 1 := w_rel_pow (w_rel0 h11) (w_rel0 h12)
  -- the product of the seven factors of X
  have P7 : |(1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10) * (1 + δ12) - 1|
      ≤ (1 + u) ^ 7 - 1 :=
    w_rel_pow (w_rel_pow (w_rel_pow (w_rel_pow (w_rel_pow (w_rel0 h5) (w_rel0 h6)) (w_rel0 h9))
      (w_rel_pow (w_rel0 h7) (w_rel0 h8))) (w_rel0 h10)) (w_rel0 h12)
  have A3 : |(1 + δ5) * (1 + δ6) * (1 + δ9)| ≤ (1 + u) ^ 3 :=
    w_abs_of_rel (w_rel_pow (w_rel_pow (w_rel0 h5) (w_rel0 h6)) (w_rel0 h9))
  have B2 : |(1 + δ10) * (1 + δ12)| ≤ (1 + u) ^ 2 :=
    w_abs_of_rel (w_rel_pow (w_rel0 h10) (w_rel0 h12))
  have c8 : |1 + δ8| ≤ 1 + u := by
    have := w_aadd (a := 1) (b := δ8) (A := 1) (B := u) (by simp) h8
    simpa using this
  have c12 : |1 + δ12| ≤ 1 + u := by
    have := w_aadd (a := 1) (b := δ12) (A := 1) (B := u) (by simp) h12
    simpa using this
  have K7 : |(1 + δ7) * (1 + δ8)| ≤ (1 + u) ^ 2 := w_abs_of_rel (w_rel_pow (w_rel0 h7) (w_rel0 h8))
  have hD0 : 0 ≤ Δ * Δ := mul_self_nonneg Δ
  -- the exact pieces
  have eX : ((Δ * (1 + δ5) * (Δ * (1 + δ6)) * (1 + δ9) + e9)
      * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8) * (1 + δ10) + e10) * (1 + δ12)
      = Δ * Δ * K * ((1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10) * (1 + δ12))
        + ((1 + δ10) * (1 + δ12)) * (Δ * Δ * ((1 + δ5) * (1 + δ6) * (1 + δ9)) * (e7 / n * (1 + δ8) + e8))
        + ((1 + δ10) * (1 + δ12)) * (e9 * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8))
        + e10 * (1 + δ12) := by
    rw [hK]; field_simp; ring
  have eT : ((qL + qR) * (1 + δ11) + ((Δ * (1 + δ5) * (Δ * (1 + δ6)) * (1 + δ9) + e9)
        * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8) * (1 + δ10) + e10)) * (1 + δ12)
        - (qL + qR + Δ * Δ * K)
      = (qL + qR) * ((1 + δ11) * (1 + δ12) - 1)
        + Δ * Δ * K * ((1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10) * (1 + δ12) - 1)
        + ((1 + δ10) * (1 + δ12)) * (Δ * Δ * ((1 + δ5) * (1 + δ6) * (1 + δ9)) * (e7 / n * (1 + δ8) + e8))
        + ((1 + δ10) * (1 + δ12)) * (e9 * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8))
        + e10 * (1 + δ12) := by
    have := eX
    linear_combination (1 + δ12) * 0 + this
  rw [eT]
  -- each piece
  have t1 : |(qL + qR) * ((1 + δ11) * (1 + δ12) - 1)| ≤ (qL + qR) * ((1 + u) ^ 2 - 1) := by
    rw [abs_mul, abs_of_nonneg hq]; exact mul_le_mul_of_nonneg_left r2 hq
  have t2 : |Δ * Δ * K * ((1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10)
      * (1 + δ12) - 1)| ≤ Δ * Δ * K * ((1 + u) ^ 7 - 1) := by
    rw [abs_mul, abs_of_nonneg (mul_nonneg hD0 hK0)]
    exact mul_le_mul_of_nonneg_left P7 (mul_nonneg hD0 hK0)
  have en : |e7 / n * (1 + δ8) + e8| ≤ 2 * η * (1 + u) := by
    have a : |e7 / n| ≤ η := by
      calc |e7 / n| = |e7| / n := by rw [abs_div, abs_of_pos hn0]
        _ ≤ |e7| := div_le_self (abs_nonneg _) hn
        _ ≤ η := he7
    have h1 := w_aadd (w_amul a c8) he8
    have h2 : η ≤ η * (1 + u) := le_mul_of_one_le_right hη0 (by linarith)
    linarith
  have t3 : |((1 + δ10) * (1 + δ12)) * (Δ * Δ * ((1 + δ5) * (1 + δ6) * (1 + δ9))
      * (e7 / n * (1 + δ8) + e8))| ≤ (1 + u) ^ 2 * (Δ * Δ * (1 + u) ^ 3 * (2 * η * (1 + u))) := by
    apply w_amul B2
    apply w_amul _ en
    rw [abs_mul, abs_of_nonneg hD0]
    exact mul_le_mul_of_nonneg_left A3 hD0
  have r8b : |(nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8| ≤ K * (1 + u) ^ 2 + 2 * η * (1 + u) := by
    have e : (nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8 = K * ((1 + δ7) * (1 + δ8)) + (e7 / n * (1 + δ8) + e8) := by
      rw [hK]; field_simp; ring
    rw [e]
    refine w_aadd ?_ en
    rw [abs_mul, abs_of_nonneg hK0]
    exact mul_le_mul_of_nonneg_left K7 hK0
  have t4 : |((1 + δ10) * (1 + δ12)) * (e9 * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8))|
      ≤ (1 + u) ^ 2 * (η * (K * (1 + u) ^ 2 + 2 * η * (1 + u))) :=
    w_amul B2 (w_amul he9 r8b)
  have t5 : |e10 * (1 + δ12)| ≤ η * (1 + u) := w_amul he10 c12
  have s := w_aadd (w_aadd (w_aadd (w_aadd t1 t2) t3) t4) t5
  have g1 : (1 + u) ^ 2 * (Δ * Δ * (1 + u) ^ 3 * (2 * η * (1 + u))) = (1 + u) ^ 6 * η * (2 * (Δ * Δ)) := by ring
  have g2 : (1 + u) ^ 2 * (η * (K * (1 + u) ^ 2 + 2 * η * (1 + u)))
      ≤ (1 + u) ^ 6 * η * (K + 2 * η) := by
    have p1 : (1 + u) ^ 4 ≤ (1 + u) ^ 6 := pow_le_pow_right₀ (by linarith) (by norm_num)
    have p2 : (1 + u) ^ 3 ≤ (1 + u) ^ 6 := pow_le_pow_right₀ (by linarith) (by norm_num)
    have e : (1 + u) ^ 2 * (η * (K * (1 + u) ^ 2 + 2 * η * (1 + u)))
        = η * K * (1 + u) ^ 4 + 2 * η * η * (1 + u) ^ 3 := by ring
    rw [e]
    have := mul_le_mul_of_nonneg_left p1 (mul_nonneg hη0 hK0)
    have := mul_le_mul_of_nonneg_left p2 (mul_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hη0) hη0)
    nlinarith
  have g3 : η * (1 + u) = (1 + u) * η := by ring
  linarith
theorem w_aone {δ u : ℝ} (hδ : |δ| ≤ u) : |1 + δ| ≤ 1 + u :=
  w_aadd (by simp) hδ

theorem abs_sum_le (f : ℝ → ℝ) : ∀ A : List ℝ, |(A.map f).sum| ≤ (A.map fun x => |f x|).sum
  | [] => by simp
  | a :: A => by
    have ih := abs_sum_le f A
    simp only [List.map_cons, List.sum_cons]
    exact w_aadd le_rfl ih

theorem map_sum_nonneg (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) : ∀ A : List ℝ, 0 ≤ (A.map f).sum
  | [] => by simp
  | a :: A => by
    have ih := map_sum_nonneg f hf A
    have := hf a
    simp only [List.map_cons, List.sum_cons]
    linarith

theorem node_arith {a c Sl Sr Cl Cr El Er δ u : ℝ} (ha : |a - Sl| ≤ El) (hc : |c - Sr| ≤ Er)
    (hSl : |Sl| ≤ Cl) (hSr : |Sr| ≤ Cr) (hδ : |δ| ≤ u) :
    |(a + c) * (1 + δ) - (Sl + Sr)| ≤ (El + Er) * (1 + u) + u * (Cl + Cr) := by
  have e : (a + c) * (1 + δ) - (Sl + Sr)
      = ((a - Sl) + (c - Sr)) * (1 + δ) + δ * (Sl + Sr) := by ring
  rw [e]
  exact w_aadd (w_amul (w_aadd ha hc) (w_aone hδ)) (w_amul hδ (w_aadd hSl hSr))

theorem feval_err (F : Rounding) (term : ℝ → ℝ → Prop) (c : ℝ → ℝ) (θ η' : ℝ) (hθ : 0 ≤ θ)
    (hη' : 0 ≤ η') (hterm : ∀ x y, term x y → |y - c x| ≤ θ * |c x| + η') :
    ∀ (t : Tree ℝ) (w : ℝ),
      Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w →
      |w - (t.flat.map c).sum| ≤
        ((1 + F.u) ^ t.depth * (1 + θ) - 1) * (t.flat.map fun x => |c x|).sum
        + (1 + F.u) ^ t.depth * (t.flat.length * η')
  | .leaf b, w, h => by
    cases h with
    | leaf hb =>
      obtain ⟨x, rfl, hx⟩ := hb
      have h0 := hterm x w hx
      simp only [Tree.flat, Tree.depth, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
        pow_zero, List.length_cons, List.length_nil]
      norm_num
      linarith
  | .node l r, w, h => by
    cases h with
    | node ha hc hw =>
      obtain ⟨δ, hδ, rfl⟩ := hw
      have h1 := feval_err F term c θ η' hθ hη' hterm l _ ha
      have h2 := feval_err F term c θ η' hθ hη' hterm r _ hc
      have hu := F.hu
      have hCl := map_sum_nonneg (fun x => |c x|) (fun x => abs_nonneg _) l.flat
      have hCr := map_sum_nonneg (fun x => |c x|) (fun x => abs_nonneg _) r.flat
      have hSl := abs_sum_le c l.flat
      have hSr := abs_sum_le c r.flat
      have hgl : (1 + F.u) ^ l.depth ≤ (1 + F.u) ^ max l.depth r.depth :=
        pow_le_pow_right₀ (by linarith) (le_max_left _ _)
      have hgr : (1 + F.u) ^ r.depth ≤ (1 + F.u) ^ max l.depth r.depth :=
        pow_le_pow_right₀ (by linarith) (le_max_right _ _)
      have hnl : (0:ℝ) ≤ (l.flat.length : ℝ) * η' := by positivity
      have hnr : (0:ℝ) ≤ (r.flat.length : ℝ) * η' := by positivity
      simp only [Tree.flat, Tree.depth, List.map_append, List.sum_append, List.length_append,
        Nat.cast_add, pow_succ]
      refine le_trans (node_arith h1 h2 hSl hSr hδ) ?_
      rw [show ((l.flat.length : ℝ) + r.flat.length) * η'
        = l.flat.length * η' + r.flat.length * η' from add_mul _ _ _]
      generalize (1 + F.u) ^ max l.depth r.depth = g at *
      generalize (1 + F.u) ^ l.depth = gl at *
      generalize (1 + F.u) ^ r.depth = gr at *
      generalize (List.map (fun x => |c x|) l.flat).sum = Cl at *
      generalize (List.map (fun x => |c x|) r.flat).sum = Cr at *
      generalize ((l.flat.length : ℝ) * η') = Nl at *
      generalize ((r.flat.length : ℝ) * η') = Nr at *
      have e1 : (gl * (1 + θ) - 1) * Cl ≤ (g * (1 + θ) - 1) * Cl :=
        mul_le_mul_of_nonneg_right (by nlinarith) hCl
      have e2 : (gr * (1 + θ) - 1) * Cr ≤ (g * (1 + θ) - 1) * Cr :=
        mul_le_mul_of_nonneg_right (by nlinarith) hCr
      have e3 : gl * Nl ≤ g * Nl := mul_le_mul_of_nonneg_right hgl hnl
      have e4 : gr * Nr ≤ g * Nr := mul_le_mul_of_nonneg_right hgr hnr
      have e5 := mul_le_mul_of_nonneg_right (add_le_add (add_le_add e1 e3) (add_le_add e2 e4))
        (by linarith : (0:ℝ) ≤ 1 + F.u)
      nlinarith

theorem fsum_err (F : Rounding) (D : ℕ) (term : ℝ → ℝ → Prop) (c : ℝ → ℝ) (θ η' : ℝ)
    (hθ : 0 ≤ θ) (hη' : 0 ≤ η') (hterm : ∀ x y, term x y → |y - c x| ≤ θ * |c x| + η')
    (A : List ℝ) (w : ℝ) (h : fsum F D term A w) :
    |w - (A.map c).sum| ≤
      ((1 + F.u) ^ D * (1 + θ) - 1) * (A.map fun x => |c x|).sum
      + (1 + F.u) ^ D * (A.length * η') := by
  obtain ⟨t, rfl, -, hd, hev⟩ := h
  have h1 := feval_err F term c θ η' hθ hη' hterm t w hev
  have hu := F.hu
  have hC := map_sum_nonneg (fun x => |c x|) (fun x => abs_nonneg _) t.flat
  have hg : (1 + F.u) ^ t.depth ≤ (1 + F.u) ^ D := pow_le_pow_right₀ (by linarith) hd
  have hn : (0:ℝ) ≤ (t.flat.length : ℝ) * η' := by positivity
  refine h1.trans ?_
  have e1 : ((1 + F.u) ^ t.depth * (1 + θ) - 1) * (t.flat.map fun x => |c x|).sum
      ≤ ((1 + F.u) ^ D * (1 + θ) - 1) * (t.flat.map fun x => |c x|).sum :=
    mul_le_mul_of_nonneg_right (by nlinarith) hC
  have e3 := mul_le_mul_of_nonneg_right hg hn
  linarith


-- The block's own rounding bounds: its mean within the sum's D levels and the division, its sum of
-- squares (centred at the computed mean) within the three roundings of each square and D levels.
set_option maxHeartbeats 1000000 in
theorem wblock_local (F : Rounding) (D : ℕ) (A : List ℝ) (st : State_a) (hA : A ≠ [])
    (h : fblock_a F D A st) :
    st.n = A.length ∧
    |st.mu - amean A| ≤ ((1 + F.u) ^ D - 1) * ((A.map fun x => |x|).sum / A.length) * (1 + F.u)
        + F.u * |amean A| + F.η ∧
    |st.q - (A.map fun x => (x - st.mu) ^ 2).sum| ≤
      ((1 + F.u) ^ D * (1 + ((1 + F.u) ^ 3 - 1)) - 1) * (A.map fun x => (x - st.mu) ^ 2).sum
        + (1 + F.u) ^ D * (A.length * F.η) := by
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, hr1, hvn, hs2, hm3, hvmu, hs4, hvq, rfl⟩ := h
  have hu := F.hu
  have hη := F.hη
  have hn : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  subst hr1 hvn hvmu hvq
  refine ⟨rfl, ?_, ?_⟩
  · -- the mean
    have hs := fsum_err F D (fun x y => y = x) (fun x => x) 0 0 le_rfl le_rfl
      (fun x y hy => by rw [hy]; simp) A r2 hs2
    simp only [mul_zero, add_zero, mul_one, List.map_id'] at hs
    obtain ⟨δ, e, hδ, he, rfl, -⟩ := hm3
    have hD1 : 0 ≤ (1 + F.u) ^ D - 1 := by
      have := one_le_pow₀ (by linarith : (1:ℝ) ≤ 1 + F.u) (n := D); linarith
    have hSabs : 0 ≤ (A.map fun x => |x|).sum := map_sum_nonneg (fun x => |x|) (fun x => abs_nonneg _) A
    have k1 : |r2 / A.length - A.sum / A.length| ≤ ((1 + F.u) ^ D - 1) * ((A.map fun x => |x|).sum / A.length) := by
      rw [← sub_div, abs_div, abs_of_pos hn, div_le_iff₀ hn]
      have e : ((1 + F.u) ^ D - 1) * ((A.map fun x => |x|).sum / A.length) * A.length
          = ((1 + F.u) ^ D - 1) * (A.map fun x => |x|).sum := by field_simp
      rw [e]; exact hs
    unfold amean
    have e2 : r2 / A.length * (1 + δ) + e - A.sum / A.length
        = (r2 / A.length - A.sum / A.length) * (1 + δ) + (A.sum / A.length) * δ + e := by ring
    rw [e2]
    have t1 : |(r2 / A.length - A.sum / A.length) * (1 + δ)| ≤
        ((1 + F.u) ^ D - 1) * ((A.map fun x => |x|).sum / A.length) * (1 + F.u) :=
      w_amul k1 (by have := w_aadd (a := 1) (b := δ) (A := 1) (B := F.u) (by simp) hδ; simpa using this)
    have t2 : |(A.sum / A.length) * δ| ≤ F.u * |A.sum / A.length| := by
      rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hδ (abs_nonneg _)
    have := w_aadd (w_aadd t1 t2) he
    linarith
  · -- the sum of squares
    have hterm : ∀ x y, (∃ q1 q2 q3, F.add (x - v_mu) q1 ∧ F.add (x - v_mu) q2 ∧ F.mul (q1 * q2) q3 ∧ y = q3) →
        |y - (x - v_mu) ^ 2| ≤ ((1 + F.u) ^ 3 - 1) * |(x - v_mu) ^ 2| + F.η := by
      rintro x y ⟨q1, q2, q3, ⟨δ1, h1, rfl⟩, ⟨δ2, h2, rfl⟩, ⟨δ3, e3, h3, he3, rfl, -⟩, rfl⟩
      have P : |(1 + δ1) * (1 + δ2) * (1 + δ3) - 1| ≤ (1 + F.u) ^ 3 - 1 :=
        w_rel_pow (w_rel_pow (w_rel0 h1) (w_rel0 h2)) (w_rel0 h3)
      have e : (x - v_mu) * (1 + δ1) * ((x - v_mu) * (1 + δ2)) * (1 + δ3) + e3 - (x - v_mu) ^ 2
          = (x - v_mu) ^ 2 * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1) + e3 := by ring
      rw [e]
      have := w_aadd (w_amul (le_of_eq (abs_of_nonneg (sq_nonneg (x - v_mu)))) P) he3
      rw [abs_of_nonneg (sq_nonneg (x - v_mu))]
      linarith
    have hθ : 0 ≤ (1 + F.u) ^ 3 - 1 := by
      have := one_le_pow₀ (by linarith : (1:ℝ) ≤ 1 + F.u) (n := 3); linarith
    have hs := fsum_err F D _ (fun x => (x - v_mu) ^ 2) ((1 + F.u) ^ 3 - 1) F.η hθ hη hterm A v_q hs4
    have e : (A.map fun x => |(x - v_mu) ^ 2|) = (A.map fun x => (x - v_mu) ^ 2) := by
      apply List.map_congr_left; intro x _; exact abs_of_nonneg (sq_nonneg _)
    rw [e] at hs
    exact hs

/-- The variance part of the invariant closes from the children to the parent: with
`Qv = QL + QR + X`, children of depth at most `d − 1`, `d ≥ 1` and `K ≥ 2`, the children's
`(K + 3 + 2·depth)·Q` plus the merge's own `2(QL + QR) + 7X` is at most `(K + 3 + 2d)·Qv`. -/
theorem wvar_step (K dL dR d QL QR X : ℝ) (hK : 2 ≤ K) (hd : 1 ≤ d) (hL : dL ≤ d - 1)
    (hR : dR ≤ d - 1) (hQL : 0 ≤ QL) (hQR : 0 ≤ QR) (hX : 0 ≤ X) :
    (K + 3 + 2 * dL) * QL + (K + 3 + 2 * dR) * QR + (2 * (QL + QR) + 7 * X) ≤
      (K + 3 + 2 * d) * (QL + QR + X) := by
  have a := mul_le_mul_of_nonneg_right (by linarith : K + 3 + 2 * dL ≤ K + 1 + 2 * d) hQL
  have b := mul_le_mul_of_nonneg_right (by linarith : K + 3 + 2 * dR ≤ K + 1 + 2 * d) hQR
  have c := mul_le_mul_of_nonneg_right (by linarith : (7:ℝ) ≤ K + 3 + 2 * d) hX
  nlinarith

/-- The exact centred sum of squares adds along a merge: `Q(A ++ B) = Q(A) + Q(B) + Δ²·nA·nB/n`,
`Δ` the difference of the two means. -/
theorem wQ_merge (A B : List ℝ) (hA : A ≠ []) (hB : B ≠ []) :
    ((A ++ B).map fun x => (x - amean (A ++ B)) ^ 2).sum =
      (A.map fun x => (x - amean A) ^ 2).sum + (B.map fun x => (x - amean B) ^ 2).sum
        + (amean B - amean A) * (amean B - amean A)
          * ((A.length : ℝ) * (B.length : ℝ) / ((A.length : ℝ) + (B.length : ℝ))) := by
  have hnA : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  have hnB : (0:ℝ) < B.length := by exact_mod_cast List.length_pos_iff.mpr hB
  have hAB : A ++ B ≠ [] := List.append_ne_nil_of_left_ne_nil hA B
  -- every sum of squares about a centre c, through block_centre
  have eA := block_centre A (amean (A ++ B)) hA
  have eB := block_centre B (amean (A ++ B)) hB
  have esum : ((A ++ B).map fun x => (x - amean (A ++ B)) ^ 2).sum =
      (A.map fun x => (x - amean (A ++ B)) ^ 2).sum + (B.map fun x => (x - amean (A ++ B)) ^ 2).sum := by
    rw [List.map_append, List.sum_append]
  rw [esum, eA, eB]
  have hm : amean (A ++ B) = ((A.length : ℝ) * amean A + (B.length : ℝ) * amean B)
      / ((A.length : ℝ) + (B.length : ℝ)) := by
    unfold amean
    rw [List.sum_append, List.length_append]
    push_cast
    field_simp
  rw [hm]
  field_simp
  ring

-- The mean's error along the tree (night of 29-30 Nov): at depth k the computed mean is within
-- 2(D + 1 + 8k)·u·V + 12(k + 1)·η·(1 + V) of the exact one, V a bound on |x|.
theorem w_pow_bound (x : ℝ) (m : ℕ) (hx : 0 ≤ x) (hm : (m:ℝ) * x ≤ 1) :
    (1 + x) ^ m ≤ 1 + (m:ℝ) * x + ((m:ℝ) * x) ^ 2 := by
  have h1 : (1 + x) ^ m ≤ Real.exp x ^ m :=
    pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp x]) m
  rw [← Real.exp_nat_mul] at h1
  have h0 : 0 ≤ (m:ℝ) * x := by positivity
  have := Real.abs_exp_sub_one_sub_id_le (x := (m:ℝ) * x) (by rw [abs_of_nonneg h0]; exact hm)
  linarith [(abs_le.mp this).2]

theorem w_amean_append (A B : List ℝ) (hA : A ≠ []) (hB : B ≠ []) :
    amean (A ++ B) = amean A + (amean B - amean A) *
      ((B.length : ℝ) / ((A.length : ℝ) + (B.length : ℝ))) := by
  have ha : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  have hb : (0:ℝ) < B.length := by exact_mod_cast List.length_pos_iff.mpr hB
  unfold amean
  rw [List.sum_append, List.length_append]
  push_cast
  field_simp
  ring

theorem w_abs_sum_le (A : List ℝ) (V : ℝ) (hV : ∀ x ∈ A, |x| ≤ V) :
    (A.map fun x => |x|).sum ≤ (A.length : ℝ) * V := by
  induction A with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have h1 := hV a (by simp)
    have h2 := ih (fun x hx => hV x (List.mem_cons_of_mem _ hx))
    push_cast
    linarith

theorem w_amean_abs (A : List ℝ) (hA : A ≠ []) (V : ℝ) (hV : ∀ x ∈ A, |x| ≤ V) :
    |amean A| ≤ V ∧ (A.map fun x => |x|).sum / A.length ≤ V := by
  have ha : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  have h1 := w_abs_sum_le A V hV
  have h2 : |A.sum| ≤ (A.map fun x => |x|).sum := by
    have := abs_sum_le (fun x => x) A
    simpa using this
  constructor
  · unfold amean
    rw [abs_div, abs_of_pos ha, div_le_iff₀ ha]
    linarith
  · rw [div_le_iff₀ ha]
    linarith

theorem w_leaf_mean (u η Dr V Av m P e : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η)
    (hDr : 0 ≤ Dr) (hDu : Dr * u ≤ 1 / 16) (hV : 0 ≤ V) (hA0 : 0 ≤ Av) (hA : Av ≤ V)
    (hm : |m| ≤ V) (hP : P ≤ 1 + Dr * u + (Dr * u) ^ 2)
    (he : e ≤ (P - 1) * Av * (1 + u) + u * |m| + η) :
    e ≤ 2 * (Dr + 1) * u * V + 12 * η * (1 + V) := by
  have hDu0 : 0 ≤ Dr * u := mul_nonneg hDr hu0
  have hsq : (Dr * u) ^ 2 ≤ (1 / 16) * (Dr * u) := by
    have := mul_le_mul_of_nonneg_left hDu hDu0
    nlinarith
  have h1 : P - 1 ≤ (17 / 16) * (Dr * u) := by linarith
  have h2 : (P - 1) * Av ≤ (17 / 16) * (Dr * u) * V :=
    mul_le_mul h1 hA hA0 (by positivity)
  have h3 : (P - 1) * Av * (1 + u) ≤ (17 / 16) * (Dr * u) * V * (1 + u) :=
    mul_le_mul_of_nonneg_right h2 (by linarith)
  have h4 : (17 / 16) * (Dr * u) * V * (1 + u) ≤ 2 * (Dr * u) * V := by
    have h0 : 0 ≤ Dr * u * V := mul_nonneg hDu0 hV
    have : Dr * u * V * u ≤ Dr * u * V * (1 / 256) := mul_le_mul_of_nonneg_left hu h0
    nlinarith
  have h5 : u * |m| ≤ u * V := mul_le_mul_of_nonneg_left hm hu0
  have h6 : 0 ≤ η * V := mul_nonneg hη hV
  have h7 : 0 ≤ u * V := mul_nonneg hu0 hV
  nlinarith

set_option maxHeartbeats 1000000 in
theorem w_merge_mean (u η V Dr kr μL μR mL mR p μ : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256)
    (hη : 0 ≤ η) (hηu : η ≤ u) (hDr : 0 ≤ Dr) (hk : 0 ≤ kr) (hV : 0 ≤ V)
    (hdep : (kr + 1 + Dr + 1) * u ≤ 1 / 16)
    (hL : |μL - mL| ≤ 2 * (Dr + 1 + 8 * kr) * u * V + 12 * (kr + 1) * η * (1 + V))
    (hR : |μR - mR| ≤ 2 * (Dr + 1 + 8 * kr) * u * V + 12 * (kr + 1) * η * (1 + V))
    (hmL : |mL| ≤ V) (hmR : |mR| ≤ V) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hW : |μ - (μL + (μR - μL) * p)| ≤ u * |μL + (μR - μL) * p|
      + (1 + u) * (|μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η)) :
    |μ - (mL + (mR - mL) * p)| ≤
      2 * (Dr + 1 + 8 * (kr + 1)) * u * V + 12 * (kr + 1 + 1) * η * (1 + V) := by
  set c := 2 * (Dr + 1 + 8 * kr) * u * V + 12 * (kr + 1) * η * (1 + V) with hc
  have hc0 : 0 ≤ c := le_trans (abs_nonneg _) hL
  have hDu0 : 0 ≤ Dr * u := mul_nonneg hDr hu0
  have hku0 : 0 ≤ kr * u := mul_nonneg hk hu0
  have hkη : kr * η ≤ kr * u := mul_le_mul_of_nonneg_left hηu hk
  have hA1 : 2 * (Dr + 1 + 8 * kr) * u ≤ 1 := by nlinarith
  have hA2 : 12 * (kr + 1) * η ≤ 3 / 4 := by nlinarith
  have hB2 : 12 * (kr + 1) * u ≤ 3 / 4 := by nlinarith
  have hV1 : (0:ℝ) ≤ 1 + V := by linarith
  have hcV : c ≤ V + (3 / 4) * (1 + V) := by
    have h1 := mul_le_mul_of_nonneg_right hA1 hV
    have h2 := mul_le_mul_of_nonneg_right hA2 hV1
    rw [hc]
    nlinarith
  have huc : u * c ≤ u * V + (3 / 4) * (η * (1 + V)) := by
    have e : u * c = (2 * (Dr + 1 + 8 * kr) * u) * (u * V)
        + (12 * (kr + 1) * u) * (η * (1 + V)) := by
      rw [hc]; ring
    rw [e]
    have h1 := mul_le_mul_of_nonneg_right hA1 (mul_nonneg hu0 hV)
    have h2 := mul_le_mul_of_nonneg_right hB2 (mul_nonneg hη hV1)
    linarith
  have hηc : η * c ≤ η * V + (3 / 4) * (η * (1 + V)) := by
    have := mul_le_mul_of_nonneg_left hcV hη
    nlinarith
  have hS : |μL + (μR - μL) * p - (mL + (mR - mL) * p)| ≤ c := by
    have e : μL + (μR - μL) * p - (mL + (mR - mL) * p) = (1 - p) * (μL - mL) + p * (μR - mR) := by
      ring
    rw [e]
    calc |(1 - p) * (μL - mL) + p * (μR - mR)|
        ≤ |(1 - p) * (μL - mL)| + |p * (μR - mR)| := abs_add_le _ _
      _ = (1 - p) * |μL - mL| + p * |μR - mR| := by
          rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - p), abs_of_nonneg hp0]
      _ ≤ (1 - p) * c + p * c :=
          add_le_add (mul_le_mul_of_nonneg_left hL (by linarith)) (mul_le_mul_of_nonneg_left hR hp0)
      _ = c := by ring
  have hm : |mL + (mR - mL) * p| ≤ V := by
    have e : mL + (mR - mL) * p = (1 - p) * mL + p * mR := by ring
    rw [e]
    calc |(1 - p) * mL + p * mR| ≤ |(1 - p) * mL| + |p * mR| := abs_add_le _ _
      _ = (1 - p) * |mL| + p * |mR| := by
          rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - p), abs_of_nonneg hp0]
      _ ≤ (1 - p) * V + p * V :=
          add_le_add (mul_le_mul_of_nonneg_left hmL (by linarith)) (mul_le_mul_of_nonneg_left hmR hp0)
      _ = V := by ring
  have hA : |μL + (μR - μL) * p| ≤ V + c := by
    have := abs_add_le (μL + (μR - μL) * p - (mL + (mR - mL) * p)) (mL + (mR - mL) * p)
    simp only [sub_add_cancel] at this
    linarith
  have hD : |μR - μL| ≤ 2 * V + 2 * c := by
    have e : μR - μL = ((μR - mR) - (μL - mL)) + (mR - mL) := by ring
    rw [e]
    have h1 := abs_add_le ((μR - mR) - (μL - mL)) (mR - mL)
    have h2 := abs_sub (μR - mR) (μL - mL)
    have h3 := abs_sub mR mL
    linarith
  have hu2 : u ^ 2 ≤ u / 256 := by nlinarith
  have hu3 : u ^ 3 ≤ u / 65536 := by nlinarith
  have hP3 : (1 + u) ^ 3 - 1 ≤ (49 / 16) * u := by
    have e : (1 + u) ^ 3 - 1 = 3 * u + 3 * u ^ 2 + u ^ 3 := by ring
    rw [e]; linarith
  have hP3' : 0 ≤ (1 + u) ^ 3 - 1 := by
    have e : (1 + u) ^ 3 - 1 = 3 * u + 3 * u ^ 2 + u ^ 3 := by ring
    rw [e]; positivity
  have hP2 : (1 + u) ^ 2 ≤ 33 / 32 := by nlinarith
  have hDa : 0 ≤ |μR - μL| := abs_nonneg _
  have t1 : u * |μL + (μR - μL) * p| ≤ u * (V + c) := mul_le_mul_of_nonneg_left hA hu0
  have t2 : |μR - μL| * ((1 + u) ^ 3 - 1) ≤ (2 * V + 2 * c) * ((49 / 16) * u) :=
    mul_le_mul hD hP3 hP3' (by linarith)
  have t3 : |μR - μL| * (1 + u) ^ 2 * η ≤ (2 * V + 2 * c) * (33 / 32) * η := by
    have := mul_le_mul hD hP2 (by positivity) (by linarith)
    exact mul_le_mul_of_nonneg_right this hη
  have inner : |μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η ≤
      (2 * V + 2 * c) * ((49 / 16) * u) + (2 * V + 2 * c) * (33 / 32) * η + η := by linarith
  have h0 : 0 ≤ |μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η := by positivity
  have t4 : (1 + u) * (|μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η) ≤
      (257 / 256) * ((2 * V + 2 * c) * ((49 / 16) * u) + (2 * V + 2 * c) * (33 / 32) * η + η) :=
    mul_le_mul (by linarith) inner h0 (by norm_num)
  have hfin := abs_add_le (μ - (μL + (μR - μL) * p)) (μL + (μR - μL) * p - (mL + (mR - mL) * p))
  have e : μ - (μL + (μR - μL) * p) + (μL + (μR - μL) * p - (mL + (mR - mL) * p))
      = μ - (mL + (mR - mL) * p) := by ring
  rw [e] at hfin
  have htarget : 2 * (Dr + 1 + 8 * (kr + 1)) * u * V + 12 * (kr + 1 + 1) * η * (1 + V)
      = c + 16 * (u * V) + 12 * (η * (1 + V)) := by
    rw [hc]; ring
  rw [htarget]
  have hηV : 0 ≤ η * V := mul_nonneg hη hV
  have huV : 0 ≤ u * V := mul_nonneg hu0 hV
  nlinarith [huc, hηc, t1, t4, hW, hS, hfin]

set_option maxHeartbeats 1000000 in
theorem wmean_tree (F : Rounding) (D kmax : ℕ) (V : ℝ) (hu : F.u ≤ 1 / 256) (hηu : F.η ≤ F.u)
    (hV : 0 ≤ V) (hdep : ((kmax : ℝ) + D + 1) * F.u ≤ 1 / 16) :
    ∀ (t : Tree ℝ) (st : State_a), Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, |x| ≤ V) → ∀ k : ℕ, t.depth ≤ k → k ≤ kmax →
      st.n = (t.flat.length : ℝ) ∧
      |st.mu - amean t.flat| ≤
        2 * ((D : ℝ) + 1 + 8 * (k : ℝ)) * F.u * V + 12 * ((k : ℝ) + 1) * F.η * (1 + V) := by
  have hu0 := F.hu
  have hη := F.hη
  intro t
  induction t with
  | leaf A =>
    intro st h hne hV' k _ hk
    cases h with
    | leaf h =>
      have hA : A ≠ [] := hne A (by simp [Tree.leaves])
      obtain ⟨hn, hμ, -⟩ := wblock_local F D A st hA h
      simp only [Tree.flat] at hV' ⊢
      refine ⟨hn, ?_⟩
      obtain ⟨hm, hav⟩ := w_amean_abs A hA V hV'
      have hkm : (0:ℝ) ≤ kmax := Nat.cast_nonneg _
      have hDu : (D : ℝ) * F.u ≤ 1 / 16 := by nlinarith
      have hP := w_pow_bound F.u D hu0 (by nlinarith)
      have hav0 : 0 ≤ (A.map fun x => |x|).sum / A.length := by
        apply div_nonneg _ (Nat.cast_nonneg _)
        exact map_sum_nonneg (fun x => |x|) (fun x => abs_nonneg x) A
      have h1 := w_leaf_mean F.u F.η D V ((A.map fun x => |x|).sum / A.length) (amean A)
        ((1 + F.u) ^ D) |st.mu - amean A| hu0 hu hη (Nat.cast_nonneg D) hDu hV hav0 hav hm hP hμ
      have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      have h2 : 0 ≤ F.u * V * k := by positivity
      have h3 : 0 ≤ F.η * (1 + V) * k := by
        have : (0:ℝ) ≤ 1 + V := by linarith
        positivity
      nlinarith
  | node l r ihl ihr =>
    intro st h hne hV' k hk hkm
    cases h with
    | @node _ _ sa sc _ hL hR hm =>
      simp only [Tree.depth] at hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have hl1 := le_max_left l.depth r.depth
      have hr1 := le_max_right l.depth r.depth
      have hneL : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hneR : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hVL : ∀ x ∈ l.flat, |x| ≤ V := fun x hx => hV' x (by simp [Tree.flat, hx])
      have hVR : ∀ x ∈ r.flat, |x| ≤ V := fun x hx => hV' x (by simp [Tree.flat, hx])
      obtain ⟨hnL, hμL⟩ := ihl sa hL hneL hVL k' (by omega) (by omega)
      obtain ⟨hnR, hμR⟩ := ihr sc hR hneR hVR k' (by omega) (by omega)
      have hlne := Tree.flat_ne_nil hneL
      have hrne := Tree.flat_ne_nil hneR
      have hlpos : (0:ℝ) < l.flat.length := by exact_mod_cast List.length_pos_iff.mpr hlne
      have hrpos : (0:ℝ) < r.flat.length := by exact_mod_cast List.length_pos_iff.mpr hrne
      obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, hvn, h1, h2, h3, h4,
        hvmu, -, -, -, -, -, -, -, -, -, rfl⟩ := hm
      simp only [Tree.flat]
      refine ⟨by rw [hvn, hnL, hnR, List.length_append]; push_cast; ring, ?_⟩
      obtain ⟨δ1, hδ1, rfl⟩ := h1
      obtain ⟨δ2, e2, hδ2, he2, rfl, -⟩ := h2
      obtain ⟨δ3, e3, hδ3, he3, rfl, -⟩ := h3
      obtain ⟨δ4, hδ4, rfl⟩ := h4
      subst hvmu
      have hp0 : 0 ≤ sc.n / v_n := by
        rw [hvn, hnL, hnR]; positivity
      have hp1 : sc.n / v_n ≤ 1 := by
        rw [hvn, hnL, hnR, div_le_one (by linarith)]; linarith
      have hW := wmu_local F.u F.η sa.mu (sc.mu - sa.mu) (sc.n / v_n) δ1 δ2 δ3 δ4 e2 e3 hu0
        (by linarith) hη hp0 hp1 hδ1 hδ2 hδ3 hδ4 he2 he3
      have hmean := w_amean_append l.flat r.flat hlne hrne
      have hpe : sc.n / v_n = (r.flat.length : ℝ) / ((l.flat.length : ℝ) + (r.flat.length : ℝ)) := by
        rw [hvn, hnL, hnR]
      rw [hmean, ← hpe]
      obtain ⟨hmL, -⟩ := w_amean_abs l.flat hlne V hVL
      obtain ⟨hmR, -⟩ := w_amean_abs r.flat hrne V hVR
      have hkd : ((k' : ℝ) + 1 + D + 1) * F.u ≤ 1 / 16 := by
        have : ((k' + 1 : ℕ) : ℝ) ≤ kmax := by exact_mod_cast hkm
        push_cast at this
        nlinarith
      have := w_merge_mean F.u F.η V D k' sa.mu sc.mu (amean l.flat) (amean r.flat) (sc.n / v_n) _
        hu0 hu hη hηu (Nat.cast_nonneg D) (Nat.cast_nonneg k') hV hkd hμL hμR hmL hmR hp0 hp1 hW
      push_cast
      exact this

-- The block's case of the sum-of-squares invariant in closed form: for every centre c within R of
-- the block's mean, its error is within u·(K + 3 + 2k)·Q + 2(D + 1)·u·V·n·|m − c| plus
-- n·(16(D + 3)²·u²·V² + 4η·(1 + V²)), from wblock_local's two bounds and wblock_step.
set_option maxHeartbeats 1000000 in
theorem w_leaf_E (u η Dr Kr kr n Q m μ V R Av PD P3 c e : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hη1 : η ≤ 1 / 256) (hDr : 0 ≤ Dr)
    (hKD : Dr ≤ Kr) (hk : 0 ≤ kr) (hDu : (Dr + 1) * u ≤ 1 / 16) (hn : 0 < n) (hQ0 : 0 ≤ Q)
    (hQ : Q ≤ n * V ^ 2) (hV : 0 ≤ V) (hR : R ≤ 2 * V) (hmc : |m - c| ≤ R) (hm : |m| ≤ V)
    (hA0 : 0 ≤ Av) (hA : Av ≤ V) (hPD1 : 1 ≤ PD) (hPD : PD ≤ 1 + Dr * u + (Dr * u) ^ 2)
    (hP3 : P3 ≤ 1 + (Dr + 3) * u + ((Dr + 3) * u) ^ 2)
    (hμ : |μ - m| ≤ (PD - 1) * Av * (1 + u) + u * |m| + η)
    (he : e ≤ (P3 - 1) * (Q + n * (μ - m) ^ 2) + PD * (n * η)
      + 2 * n * ((PD - 1) * Av * (1 + u) + u * |m| + η)
        * (|m - c| + ((PD - 1) * Av * (1 + u) + u * |m| + η))) :
    e ≤ u * (Kr + 3 + 2 * kr) * Q + 2 * (Dr + 1) * u * V * (n * |m - c|)
      + n * (16 * (Dr + 3) ^ 2 * (u ^ 2 * V ^ 2) + 4 * η * (1 + V ^ 2)) := by
  set L := (PD - 1) * Av * (1 + u) + u * |m| + η with hL
  set a := |m - c| with ha
  have ha0 : 0 ≤ a := abs_nonneg _
  have haV : a ≤ 2 * V := le_trans hmc hR
  have hDu0 : 0 ≤ Dr * u := mul_nonneg hDr hu0
  have hDu' : Dr * u ≤ 1 / 16 := by linarith
  set w := (Dr + 1) * u with hw
  have hw0 : 0 ≤ w := by positivity
  have hw16 : w ≤ 1 / 16 := hDu
  have hwV : 0 ≤ w * V := mul_nonneg hw0 hV
  -- the mean's error: first order (D + 1)·u·V, second order 2(D + 1)²·u²·V
  have hL0 : 0 ≤ L := by
    have h1 : 0 ≤ (PD - 1) * Av * (1 + u) :=
      mul_nonneg (mul_nonneg (by linarith) hA0) (by linarith)
    have h2 : 0 ≤ u * |m| := mul_nonneg hu0 (abs_nonneg _)
    linarith
  have hLb : L ≤ w * V + 2 * w ^ 2 * V + η := by
    have hsq0 : 0 ≤ Dr * u + (Dr * u) ^ 2 := by positivity
    have h1 : (PD - 1) * Av ≤ (Dr * u + (Dr * u) ^ 2) * V :=
      mul_le_mul (by linarith) hA hA0 hsq0
    have h2 : (PD - 1) * Av * (1 + u) ≤ (Dr * u + (Dr * u) ^ 2) * V * (1 + u) :=
      mul_le_mul_of_nonneg_right h1 (by linarith)
    have f1 : 0 ≤ Dr * u ^ 2 * V := by positivity
    have f2 : 0 ≤ Dr ^ 2 * u ^ 2 * V := by positivity
    have f3 : Dr ^ 2 * u ^ 2 * V * u ≤ Dr ^ 2 * u ^ 2 * V * (1 / 256) :=
      mul_le_mul_of_nonneg_left hu f2
    have f4 : 0 ≤ u ^ 2 * V := by positivity
    have h5 : u * |m| ≤ u * V := mul_le_mul_of_nonneg_left hm hu0
    rw [hw]
    linarith
  have hLb' : L ≤ (9 / 8) * (w * V) + η := by
    have : w * (w * V) ≤ (1 / 16) * (w * V) := mul_le_mul_of_nonneg_right hw16 hwV
    linarith
  have hL2 : L ^ 2 ≤ 3 * (w * V) ^ 2 + 3 * η ^ 2 := by
    have h1 : L ^ 2 ≤ ((9 / 8) * (w * V) + η) ^ 2 := pow_le_pow_left₀ hL0 hLb' 2
    have h2 := sq_nonneg (w * V - η)
    have h3 := sq_nonneg (w * V)
    have h4 := sq_nonneg η
    linarith
  have hsq : (μ - m) ^ 2 ≤ L ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) hμ 2
  -- the pieces of he
  have hP3m : P3 - 1 ≤ (Dr + 3) * u + (Dr + 3) ^ 2 * u ^ 2 := by linarith
  have hD3 : (Dr + 3) * u ≤ 3 / 16 := by linarith
  have hD30 : 0 ≤ (Dr + 3) * u := by positivity
  have hP3q : P3 - 1 ≤ 1 / 4 := by
    have := mul_le_mul hD3 hD3 hD30 (by norm_num)
    linarith
  have tA : (P3 - 1) * Q ≤ (Dr + 3) * u * Q + (Dr + 3) ^ 2 * u ^ 2 * (n * V ^ 2) := by
    have h1 := mul_le_mul_of_nonneg_right hP3m hQ0
    have h2 : (Dr + 3) ^ 2 * u ^ 2 * Q ≤ (Dr + 3) ^ 2 * u ^ 2 * (n * V ^ 2) :=
      mul_le_mul_of_nonneg_left hQ (by positivity)
    linarith
  have tB : (P3 - 1) * (n * (μ - m) ^ 2) ≤ (1 / 4) * (n * (3 * (w * V) ^ 2 + 3 * η ^ 2)) := by
    have h1 : n * (μ - m) ^ 2 ≤ n * L ^ 2 := mul_le_mul_of_nonneg_left hsq hn.le
    have h1' : n * L ^ 2 ≤ n * (3 * (w * V) ^ 2 + 3 * η ^ 2) := mul_le_mul_of_nonneg_left hL2 hn.le
    have h2 : 0 ≤ n * (μ - m) ^ 2 := by positivity
    have h3 := mul_le_mul_of_nonneg_right hP3q h2
    linarith
  have tC : PD * (n * η) ≤ (9 / 8) * (n * η) := by
    have h1 := mul_le_mul hDu' hDu' hDu0 (by norm_num)
    have : PD ≤ 9 / 8 := by linarith
    exact mul_le_mul_of_nonneg_right this (by positivity)
  have tD1 : 2 * n * L * a ≤ 2 * (w * V) * (n * a) + (2 * w ^ 2 * V + η) * (4 * (n * V)) := by
    have h1 : L * a ≤ (w * V + 2 * w ^ 2 * V + η) * a := mul_le_mul_of_nonneg_right hLb ha0
    have h2 : (2 * w ^ 2 * V + η) * a ≤ (2 * w ^ 2 * V + η) * (2 * V) :=
      mul_le_mul_of_nonneg_left haV (by positivity)
    have h3 := mul_le_mul_of_nonneg_left h1 hn.le
    have h4 := mul_le_mul_of_nonneg_left h2 hn.le
    linarith
  have tD2 : 2 * n * L * L ≤ 2 * (n * (3 * (w * V) ^ 2 + 3 * η ^ 2)) := by
    have h1 : n * L ^ 2 ≤ n * (3 * (w * V) ^ 2 + 3 * η ^ 2) := mul_le_mul_of_nonneg_left hL2 hn.le
    linarith
  have he' : e ≤ (P3 - 1) * Q + (P3 - 1) * (n * (μ - m) ^ 2) + PD * (n * η)
      + 2 * n * L * a + 2 * n * L * L := by
    have : (P3 - 1) * (Q + n * (μ - m) ^ 2) + PD * (n * η) + 2 * n * L * (a + L)
        = (P3 - 1) * Q + (P3 - 1) * (n * (μ - m) ^ 2) + PD * (n * η)
          + 2 * n * L * a + 2 * n * L * L := by ring
    linarith
  -- the first order
  have hfo : (Dr + 3) * u * Q ≤ u * (Kr + 3 + 2 * kr) * Q := by
    have h1 := mul_le_mul_of_nonneg_left hKD hu0
    have h2 : 0 ≤ u * kr := mul_nonneg hu0 hk
    have : (Dr + 3) * u ≤ u * (Kr + 3 + 2 * kr) := by linarith
    exact mul_le_mul_of_nonneg_right this hQ0
  have hfo2 : 2 * (w * V) * (n * a) = 2 * (Dr + 1) * u * V * (n * a) := by rw [hw]; ring
  -- the second order, per element
  have hη2 : η ^ 2 ≤ η / 256 := by
    have := mul_le_mul_of_nonneg_left hη1 hη
    linarith
  have hw2 : w ^ 2 ≤ (Dr + 3) ^ 2 * u ^ 2 := by
    have h1 : w ≤ (Dr + 3) * u := by rw [hw]; linarith
    have := mul_le_mul h1 h1 hw0 hD30
    linarith
  have hsecond : (Dr + 3) ^ 2 * u ^ 2 * (n * V ^ 2) + (1 / 4) * (n * (3 * (w * V) ^ 2 + 3 * η ^ 2))
      + (9 / 8) * (n * η) + (2 * w ^ 2 * V + η) * (4 * (n * V))
      + 2 * (n * (3 * (w * V) ^ 2 + 3 * η ^ 2))
      ≤ n * (16 * (Dr + 3) ^ 2 * (u ^ 2 * V ^ 2) + 4 * η * (1 + V ^ 2)) := by
    have hnV : 0 ≤ n * V ^ 2 := by positivity
    have h1 : w ^ 2 * (n * V ^ 2) ≤ (Dr + 3) ^ 2 * u ^ 2 * (n * V ^ 2) :=
      mul_le_mul_of_nonneg_right hw2 hnV
    have h2 : n * η ^ 2 ≤ n * (η / 256) := mul_le_mul_of_nonneg_left hη2 hn.le
    have h3 : 0 ≤ n * η * V := by positivity
    have h4 : 0 ≤ n * η := by positivity
    have h5 : 0 ≤ (Dr + 3) ^ 2 * u ^ 2 * (n * V ^ 2) := by positivity
    have h6 : n * η * V ≤ (1 / 2) * (n * η) + (1 / 2) * (n * η * V ^ 2) := by
      have h7 := sq_nonneg (V - 1)
      have h8 := mul_le_mul_of_nonneg_left (show 2 * V ≤ 1 + V ^ 2 by linarith) h4
      linarith
    have h9 : 0 ≤ n * η * V ^ 2 := by positivity
    linarith
  linarith

-- The merge's closed form needs the children's invariant at their own means, where bdev and idev
-- are at most n·R and depth·n·R (R = hi − lo, every mean within the data's range).
theorem w_amean_range (A : List ℝ) (hA : A ≠ []) (lo hi : ℝ) (h : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) :
    lo ≤ amean A ∧ amean A ≤ hi := by
  have ha : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  have e1 : ∀ L : List ℝ, (∀ x ∈ L, lo ≤ x ∧ x ≤ hi) →
      (L.length : ℝ) * lo ≤ L.sum ∧ L.sum ≤ (L.length : ℝ) * hi := by
    intro L
    induction L with
    | nil => intro _; simp
    | cons a l ih =>
      intro hL
      have h1 := hL a (by simp)
      have h2 := ih (fun x hx => hL x (List.mem_cons_of_mem _ hx))
      simp only [List.sum_cons, List.length_cons]
      push_cast
      constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  obtain ⟨h1, h2⟩ := e1 A h
  unfold amean
  constructor
  · rw [le_div_iff₀ ha]; linarith
  · rw [div_le_iff₀ ha]; linarith

theorem w_bdev_le (lo hi c : ℝ) (hc : lo ≤ c ∧ c ≤ hi) :
    ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi) →
      bdev c t ≤ (t.flat.length : ℝ) * (hi - lo) := by
  intro t
  induction t with
  | leaf b =>
    intro hne hx
    have hb : b ≠ [] := hne b (by simp [Tree.leaves])
    simp only [bdev, Tree.flat] at hx ⊢
    obtain ⟨h1, h2⟩ := w_amean_range b hb lo hi hx
    have : |amean b - c| ≤ hi - lo := by
      rw [abs_le]; constructor <;> linarith [hc.1, hc.2]
    exact mul_le_mul_of_nonneg_left this (Nat.cast_nonneg _)
  | node l r ihl ihr =>
    intro hne hx
    have hl := ihl (fun b hb => hne b (by simp [Tree.leaves, hb]))
      (fun x hx' => hx x (by simp [Tree.flat, hx']))
    have hr := ihr (fun b hb => hne b (by simp [Tree.leaves, hb]))
      (fun x hx' => hx x (by simp [Tree.flat, hx']))
    simp only [bdev, Tree.flat, List.length_append]
    push_cast
    linarith

theorem w_idev_le (lo hi c : ℝ) (hc : lo ≤ c ∧ c ≤ hi) :
    ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi) →
      idev c t ≤ (t.depth : ℝ) * (t.flat.length : ℝ) * (hi - lo) := by
  intro t
  induction t with
  | leaf b => intro _ _; simp [idev, Tree.depth]
  | node l r ihl ihr =>
    intro hne hx
    have hneL : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
    have hneR : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
    have hxL : ∀ x ∈ l.flat, lo ≤ x ∧ x ≤ hi := fun x hx' => hx x (by simp [Tree.flat, hx'])
    have hxR : ∀ x ∈ r.flat, lo ≤ x ∧ x ≤ hi := fun x hx' => hx x (by simp [Tree.flat, hx'])
    have hl := ihl hneL hxL
    have hr := ihr hneR hxR
    have hne' : l.flat ++ r.flat ≠ [] :=
      List.append_ne_nil_of_left_ne_nil (Tree.flat_ne_nil hneL) _
    have hx' : ∀ x ∈ l.flat ++ r.flat, lo ≤ x ∧ x ≤ hi := by
      intro x hx''
      rcases List.mem_append.mp hx'' with h | h
      · exact hxL x h
      · exact hxR x h
    obtain ⟨h1, h2⟩ := w_amean_range (l.flat ++ r.flat) hne' lo hi hx'
    have hm : |amean (l.flat ++ r.flat) - c| ≤ hi - lo := by
      rw [abs_le]; constructor <;> linarith [hc.1, hc.2]
    have hR0 : 0 ≤ hi - lo := by linarith [hc.1, hc.2]
    have hLn : (0:ℝ) ≤ l.flat.length := Nat.cast_nonneg _
    have hRn : (0:ℝ) ≤ r.flat.length := Nat.cast_nonneg _
    have hdl : (l.depth : ℝ) ≤ max (l.depth : ℝ) (r.depth : ℝ) := le_max_left _ _
    have hdr : (r.depth : ℝ) ≤ max (l.depth : ℝ) (r.depth : ℝ) := le_max_right _ _
    have t1 : (l.depth : ℝ) * l.flat.length * (hi - lo)
        ≤ max (l.depth : ℝ) (r.depth : ℝ) * l.flat.length * (hi - lo) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hdl hLn) hR0
    have t2 : (r.depth : ℝ) * r.flat.length * (hi - lo)
        ≤ max (l.depth : ℝ) (r.depth : ℝ) * r.flat.length * (hi - lo) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hdr hRn) hR0
    have t3 : ((l.flat.length : ℝ) + r.flat.length) * |amean (l.flat ++ r.flat) - c|
        ≤ ((l.flat.length : ℝ) + r.flat.length) * (hi - lo) :=
      mul_le_mul_of_nonneg_left hm (by positivity)
    simp only [idev, Tree.depth, Tree.flat, List.length_append]
    push_cast
    linarith

-- The merge's closed form, first piece: wq_local's bound (with the computed children's q and means)
-- against the exact merge: 2u·(QL + QR) + 7u·X at first order, where the children's q are bounded
-- through their invariant at their own means (qL ≤ QL + EqL) and the means' errors are at most C;
-- the rest per element (n = nL + nR), R2k the children's rest per element.
set_option maxHeartbeats 1000000 in
theorem w_merge_Lq (u η V R Dr Kr kr nL nR QL QR qL qR mL mR μL μR C R2k : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hη1 : η ≤ 1 / 256) (hV : 0 ≤ V)
    (hR0 : 0 ≤ R) (hRV : R ≤ 2 * V) (hDr : 0 ≤ Dr) (hKr : 0 ≤ Kr) (hk : 0 ≤ kr)
    (hnL : 1 ≤ nL) (hnR : 1 ≤ nR) (hQL0 : 0 ≤ QL) (hQR0 : 0 ≤ QR)
    (hQL : QL ≤ nL * V ^ 2) (hQR : QR ≤ nR * V ^ 2) (hC0 : 0 ≤ C) (hR2 : 0 ≤ R2k)
    (hcL : |μL - mL| ≤ C) (hcR : |μR - mR| ≤ C) (hmm : |mR - mL| ≤ R)
    (hqL : qL ≤ QL + (u * (Kr + 3 + 2 * kr) * QL + 2 * (Dr + 1) * V * u * (nL * R)
      + (2 * V + 6 * R) * u * (kr * (nL * R)) + nL * R2k))
    (hqR : qR ≤ QR + (u * (Kr + 3 + 2 * kr) * QR + 2 * (Dr + 1) * V * u * (nR * R)
      + (2 * V + 6 * R) * u * (kr * (nR * R)) + nR * R2k)) :
    (qL + qR) * ((1 + u) ^ 2 - 1)
      + (μR - μL) * (μR - μL) * (nL * nR / (nL + nR)) * ((1 + u) ^ 7 - 1)
      + (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + nL * nR / (nL + nR) + 2 * η)
      + (1 + u) * η
    ≤ 2 * u * (QL + QR) + 7 * u * ((mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))
      + (nL + nR) * (u ^ 2 * V ^ 2 * (23 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
        + (513 / 256) * u * R2k + (71 / 10) * u * (R * C + C ^ 2)
        + η * ((21 / 10) * R ^ 2 + (41 / 5) * C ^ 2 + 4 / 5)) := by
  set n := nL + nR with hn
  have hn0 : 0 < n := by linarith
  set K := nL * nR / n with hK
  have hK0 : 0 ≤ K := by positivity
  have hK4 : K ≤ n / 4 := by
    rw [hK, div_le_div_iff₀ hn0 (by norm_num : (0:ℝ) < 4), hn]
    linarith [sq_nonneg (nL - nR)]
  set Δ := mR - mL with hΔ
  set e := (μR - mR) - (μL - mL) with he
  have hD : μR - μL = Δ + e := by rw [hΔ, he]; ring
  have he2 : |e| ≤ 2 * C := by
    have := abs_sub (μR - mR) (μL - mL)
    linarith
  have hΔR : |Δ| ≤ R := hmm
  -- Δ̂² against Δ²
  have hsq : (μR - μL) * (μR - μL) ≤ Δ * Δ + 4 * R * C + 4 * C ^ 2 := by
    rw [hD]
    have h1 : Δ * e ≤ R * (2 * C) := by
      have := abs_mul Δ e
      have h2 : |Δ| * |e| ≤ R * (2 * C) := mul_le_mul hΔR he2 (abs_nonneg _) hR0
      have h3 := le_abs_self (Δ * e)
      linarith
    have h4 : e * e ≤ (2 * C) * (2 * C) := by
      have := abs_mul_abs_self e
      have h5 : |e| * |e| ≤ (2 * C) * (2 * C) := mul_le_mul he2 he2 (abs_nonneg _) (by linarith)
      linarith
    linarith
  have hsq2 : (μR - μL) * (μR - μL) ≤ 2 * R ^ 2 + 8 * C ^ 2 := by
    have h1 : Δ * Δ ≤ R ^ 2 := by
      have := abs_mul_abs_self Δ
      have h2 : |Δ| * |Δ| ≤ R * R := mul_le_mul hΔR hΔR (abs_nonneg _) hR0
      linarith
    linarith [sq_nonneg (R - 2 * C)]
  have hX : Δ * Δ * K ≤ n * V ^ 2 := by
    have h1 : Δ * Δ ≤ 4 * V ^ 2 := by
      have := abs_mul_abs_self Δ
      have h2 : |Δ| * |Δ| ≤ (2 * V) * (2 * V) :=
        mul_le_mul (le_trans hΔR hRV) (le_trans hΔR hRV) (abs_nonneg _) (by linarith)
      linarith
    have h3 := mul_le_mul h1 hK4 hK0 (by positivity)
    linarith
  -- the powers of 1 + u
  have hu2 : u ^ 2 ≤ u / 256 := by
    have := mul_le_mul_of_nonneg_left hu hu0
    linarith
  have hp2 : (1 + u) ^ 2 - 1 ≤ (513 / 256) * u := by linarith
  have hp2' : 0 ≤ (1 + u) ^ 2 - 1 := by linarith [sq_nonneg u]
  have hp7 : (1 + u) ^ 7 - 1 ≤ 7 * u + 22 * u ^ 2 := by
    have e7 : (1 + u) ^ 7 - 1 = 7 * u + 21 * u ^ 2 + u ^ 3 * (35 + 35 * u + 21 * u ^ 2 + 7 * u ^ 3 + u ^ 4) := by
      ring
    rw [e7]
    have hu1 : u ≤ 1 := by linarith
    have hu3 : u ^ 3 ≤ u ^ 2 := by
      have := mul_le_mul_of_nonneg_left hu1 (sq_nonneg u)
      linarith
    have hu4 : u ^ 4 ≤ u ^ 3 := by
      have := mul_le_mul_of_nonneg_left hu1 (pow_nonneg hu0 3)
      linarith
    have h1 : 35 + 35 * u + 21 * u ^ 2 + 7 * u ^ 3 + u ^ 4 ≤ 36 := by linarith
    have h2 : u ^ 3 ≤ u ^ 2 / 256 := by
      have := mul_le_mul_of_nonneg_left hu (sq_nonneg u)
      linarith
    have h3 : 0 ≤ u ^ 3 := by positivity
    have h4 := mul_le_mul_of_nonneg_left h1 h3
    linarith
  have hp7' : 0 ≤ (1 + u) ^ 7 - 1 := by
    have : 1 ≤ (1 + u) ^ 7 := one_le_pow₀ (by linarith)
    linarith
  have hp6 : (1 + u) ^ 6 ≤ 1024 / 1000 := by
    have h1 : (1 + u) ^ 6 ≤ (1 + 1 / 256) ^ 6 := pow_le_pow_left₀ (by linarith) (by linarith) 6
    have h2 : (1 + (1:ℝ) / 256) ^ 6 ≤ 1024 / 1000 := by norm_num
    linarith
  have hp6' : 0 ≤ (1 + u) ^ 6 := by positivity
  -- (i) the children's sums of squares
  have t1 : (qL + qR) * ((1 + u) ^ 2 - 1) ≤ 2 * u * (QL + QR)
      + n * (u ^ 2 * V ^ 2 * (1 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
        + (513 / 256) * u * R2k) := by
    have hEq : qL + qR ≤ (QL + QR) + (u * (Kr + 3 + 2 * kr) * (QL + QR)
        + 2 * (Dr + 1) * V * u * (n * R) + (2 * V + 6 * R) * u * (kr * (n * R)) + n * R2k) := by
      rw [hn]; linarith
    have hE0 : u * (Kr + 3 + 2 * kr) * (QL + QR) + 2 * (Dr + 1) * V * u * (n * R)
        + (2 * V + 6 * R) * u * (kr * (n * R)) + n * R2k
        ≤ n * (u * V ^ 2 * (Kr + 4 * Dr + 7 + 30 * kr) + R2k) := by
      have hQ : QL + QR ≤ n * V ^ 2 := by rw [hn]; linarith
      have a1 : u * (Kr + 3 + 2 * kr) * (QL + QR) ≤ u * (Kr + 3 + 2 * kr) * (n * V ^ 2) :=
        mul_le_mul_of_nonneg_left hQ (by positivity)
      have a2 : 2 * (Dr + 1) * V * u * (n * R) ≤ 2 * (Dr + 1) * V * u * (n * (2 * V)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hRV hn0.le) (by positivity)
      have a3 : (2 * V + 6 * R) * u * (kr * (n * R)) ≤ (2 * V + 6 * (2 * V)) * u * (kr * (n * (2 * V))) := by
        apply mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) hu0)
          (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hRV hn0.le) hk) (by positivity)
          (by positivity)
      linarith
    have hq0 : (qL + qR) * ((1 + u) ^ 2 - 1)
        ≤ ((QL + QR) + n * (u * V ^ 2 * (Kr + 4 * Dr + 7 + 30 * kr) + R2k)) * ((1 + u) ^ 2 - 1) :=
      mul_le_mul_of_nonneg_right (by linarith) hp2'
    have hQ : QL + QR ≤ n * V ^ 2 := by rw [hn]; linarith
    have hQQ : 0 ≤ QL + QR := by linarith
    have e1 : (QL + QR) * ((1 + u) ^ 2 - 1) = 2 * u * (QL + QR) + u ^ 2 * (QL + QR) := by ring
    have a4 : u ^ 2 * (QL + QR) ≤ u ^ 2 * (n * V ^ 2) := mul_le_mul_of_nonneg_left hQ (by positivity)
    have hW0 : 0 ≤ n * (u * V ^ 2 * (Kr + 4 * Dr + 7 + 30 * kr) + R2k) := by positivity
    have a5 := mul_le_mul_of_nonneg_left hp2 hW0
    linarith
  -- (ii) the merge's own product
  have t2 : (μR - μL) * (μR - μL) * K * ((1 + u) ^ 7 - 1)
      ≤ 7 * u * (Δ * Δ * K) + n * (22 * u ^ 2 * V ^ 2 + (71 / 10) * u * (R * C + C ^ 2)) := by
    have h1 : (μR - μL) * (μR - μL) * K ≤ (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K :=
      mul_le_mul_of_nonneg_right hsq hK0
    have h2 := mul_le_mul_of_nonneg_right h1 hp7'
    have hΔΔ : 0 ≤ Δ * Δ := mul_self_nonneg Δ
    have hpos : 0 ≤ (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K := by
      have h8 : 0 ≤ 4 * R * C := by positivity
      have h9 : 0 ≤ 4 * C ^ 2 := by positivity
      exact mul_nonneg (by linarith) hK0
    have h3 : (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K * ((1 + u) ^ 7 - 1)
        ≤ (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K * (7 * u + 22 * u ^ 2) :=
      mul_le_mul_of_nonneg_left hp7 hpos
    have hΔK : 0 ≤ Δ * Δ * K := mul_nonneg hΔΔ hK0
    have h4 : Δ * Δ * K * (22 * u ^ 2) ≤ n * V ^ 2 * (22 * u ^ 2) :=
      mul_le_mul_of_nonneg_right hX (by positivity)
    have hRC : 0 ≤ 4 * R * C + 4 * C ^ 2 := by positivity
    have h5 : (4 * R * C + 4 * C ^ 2) * K ≤ (4 * R * C + 4 * C ^ 2) * (n / 4) :=
      mul_le_mul_of_nonneg_left hK4 hRC
    have h6 : 7 * u + 22 * u ^ 2 ≤ (71 / 10) * u := by linarith
    have h7 : (4 * R * C + 4 * C ^ 2) * K * (7 * u + 22 * u ^ 2)
        ≤ (4 * R * C + 4 * C ^ 2) * (n / 4) * ((71 / 10) * u) := by
      apply mul_le_mul h5 h6 (by positivity) (by positivity)
    linarith
  -- (iii) the absolute errors
  have t3 : (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + K + 2 * η) + (1 + u) * η
      ≤ n * (η * ((21 / 10) * R ^ 2 + (41 / 5) * C ^ 2 + 4 / 5)) := by
    have hn2 : 2 ≤ n := by rw [hn]; linarith
    have h1 : 2 * ((μR - μL) * (μR - μL)) + K + 2 * η ≤ 2 * (2 * R ^ 2 + 8 * C ^ 2) + n / 4 + 2 * η := by
      linarith
    have h10 : 0 ≤ 2 * ((μR - μL) * (μR - μL)) + K + 2 * η := by
      have := mul_self_nonneg (μR - μL)
      linarith
    have h2 : (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + K + 2 * η)
        ≤ (1024 / 1000) * η * (2 * (2 * R ^ 2 + 8 * C ^ 2) + n / 4 + 2 * η) := by
      apply mul_le_mul (mul_le_mul_of_nonneg_right hp6 hη) h1 h10 (by positivity)
    have h3 : (1 + u) * η ≤ (257 / 256) * η := mul_le_mul_of_nonneg_right (by linarith) hη
    have hηη : η * η ≤ η / 256 := by
      have := mul_le_mul_of_nonneg_left hη1 hη
      linarith
    have hRR : 0 ≤ η * R ^ 2 := by positivity
    have hCC : 0 ≤ η * C ^ 2 := by positivity
    have h4 : (4 * R ^ 2 + 16 * C ^ 2) * η ≤ n * ((1 / 2) * ((4 * R ^ 2 + 16 * C ^ 2) * η)) := by
      have h0 : 0 ≤ (4 * R ^ 2 + 16 * C ^ 2) * η := by positivity
      have := mul_le_mul_of_nonneg_left hn2 h0
      linarith
    have h5 : η ≤ n * (η / 2) := by
      have := mul_le_mul_of_nonneg_left hn2 hη
      linarith
    have h6 : 0 ≤ n * (η * R ^ 2) := by positivity
    have h7 : 0 ≤ n * (η * C ^ 2) := by positivity
    have h8 : 0 ≤ n * η := by positivity
    linarith
  have hsplit : (μR - μL) * (μR - μL) * (nL * nR / (nL + nR)) * ((1 + u) ^ 7 - 1)
      = (μR - μL) * (μR - μL) * K * ((1 + u) ^ 7 - 1) := by rw [hK, hn]
  rw [hsplit]
  have e2 : (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + nL * nR / (nL + nR) + 2 * η)
      = (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + K + 2 * η) := by rw [hK, hn]
  rw [e2]
  have e3 : (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)) = Δ * Δ * K := by rw [hK, hn, hΔ]
  rw [e3]
  linarith [t1, t2, t3]

-- The merge's closed form, second piece: the mean's own rounding error Lμ (wmu_local's bound, with the
-- computed children's means) in wcentre_step's terms 2n·|μ* − c|·Lμ + n·Lμ²: the merge's own idev
-- term (2V + 6R)·u·n·|m − c| at first order, the rest per element written with
-- L2 = 7uC + 6.1u²(R + 2C) and Lη = 1.012η(R + 2C) + 1.004η.
set_option maxHeartbeats 1000000 in
theorem w_merge_Lmu (u η V R n p mL mR μL μR c C : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hV : 0 ≤ V) (hR0 : 0 ≤ R)
    (hn : 0 < n) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hC0 : 0 ≤ C)
    (hcL : |μL - mL| ≤ C) (hcR : |μR - mR| ≤ C) (hmL : |mL| ≤ V) (hmR : |mR| ≤ V)
    (hmm : |mR - mL| ≤ R) (hmc : |mL + (mR - mL) * p - c| ≤ R) :
    2 * n * |μL + (μR - μL) * p - c| * (u * |μL + (μR - μL) * p|
        + (1 + u) * (|μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η))
      + n * (u * |μL + (μR - μL) * p|
        + (1 + u) * (|μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η)) ^ 2
    ≤ (2 * V + 6 * R) * u * (n * |mL + (mR - mL) * p - c|)
      + n * (2 * R * ((7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η))
        + 2 * C * (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η))
        + (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)) ^ 2) := by
  set L2 := 7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C) with hL2
  set Lη := (1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η with hLη
  set Lb := u * (V + 3 * R) + L2 + Lη with hLb
  set μs := μL + (μR - μL) * p with hμs
  set mv := mL + (mR - mL) * p with hmv
  set a := |mv - c| with ha
  set Lμ := u * |μs| + (1 + u) * (|μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η)
    with hLμ
  have ha0 : 0 ≤ a := abs_nonneg _
  have hL20 : 0 ≤ L2 := by positivity
  have hLη0 : 0 ≤ Lη := by positivity
  -- the computed means' merge against the exact one
  have hS : |μs - mv| ≤ C := by
    have e : μs - mv = (1 - p) * (μL - mL) + p * (μR - mR) := by rw [hμs, hmv]; ring
    rw [e]
    calc |(1 - p) * (μL - mL) + p * (μR - mR)|
        ≤ |(1 - p) * (μL - mL)| + |p * (μR - mR)| := abs_add_le _ _
      _ = (1 - p) * |μL - mL| + p * |μR - mR| := by
          rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - p), abs_of_nonneg hp0]
      _ ≤ (1 - p) * C + p * C :=
          add_le_add (mul_le_mul_of_nonneg_left hcL (by linarith)) (mul_le_mul_of_nonneg_left hcR hp0)
      _ = C := by ring
  have hmvV : |mv| ≤ V := by
    have e : mv = (1 - p) * mL + p * mR := by rw [hmv]; ring
    rw [e]
    calc |(1 - p) * mL + p * mR| ≤ |(1 - p) * mL| + |p * mR| := abs_add_le _ _
      _ = (1 - p) * |mL| + p * |mR| := by
          rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - p), abs_of_nonneg hp0]
      _ ≤ (1 - p) * V + p * V :=
          add_le_add (mul_le_mul_of_nonneg_left hmL (by linarith)) (mul_le_mul_of_nonneg_left hmR hp0)
      _ = V := by ring
  have hA : |μs| ≤ V + C := by
    have := abs_add_le (μs - mv) mv
    simp only [sub_add_cancel] at this
    linarith
  have hD : |μR - μL| ≤ R + 2 * C := by
    have e : μR - μL = ((μR - mR) - (μL - mL)) + (mR - mL) := by ring
    rw [e]
    have h1 := abs_add_le ((μR - mR) - (μL - mL)) (mR - mL)
    have h2 := abs_sub (μR - mR) (μL - mL)
    linarith
  have hsc : |μs - c| ≤ a + C := by
    have e : μs - c = (μs - mv) + (mv - c) := by ring
    rw [e]
    have := abs_add_le (μs - mv) (mv - c)
    linarith
  -- the powers of 1 + u
  have hu2 : u ^ 2 ≤ u / 256 := by
    have := mul_le_mul_of_nonneg_left hu hu0
    linarith
  have hu3 : u ^ 3 ≤ u ^ 2 / 256 := by
    have := mul_le_mul_of_nonneg_left hu (sq_nonneg u)
    linarith
  have hu4 : u ^ 4 ≤ u ^ 3 / 256 := by
    have := mul_le_mul_of_nonneg_left hu (pow_nonneg hu0 3)
    linarith
  have hP3 : (1 + u) * ((1 + u) ^ 3 - 1) ≤ 3 * u + (61 / 10) * u ^ 2 := by
    have e : (1 + u) * ((1 + u) ^ 3 - 1) = 3 * u + 6 * u ^ 2 + 4 * u ^ 3 + u ^ 4 := by ring
    rw [e]
    have : 0 ≤ u ^ 3 := by positivity
    linarith
  have hP30 : 0 ≤ (1 + u) * ((1 + u) ^ 3 - 1) := by
    have e : (1 + u) * ((1 + u) ^ 3 - 1) = 3 * u + 6 * u ^ 2 + 4 * u ^ 3 + u ^ 4 := by ring
    rw [e]
    positivity
  have hPc : (1 + u) * (1 + u) ^ 2 ≤ 1012 / 1000 := by
    have e : (1 + u) * (1 + u) ^ 2 = 1 + 3 * u + 3 * u ^ 2 + u ^ 3 := by ring
    rw [e]
    have : 0 ≤ u ^ 3 := by positivity
    linarith
  have hPc0 : 0 ≤ (1 + u) * (1 + u) ^ 2 := by positivity
  -- Lμ against its first order u·(V + 3R)
  have hLμb : Lμ ≤ Lb := by
    have e : Lμ = u * |μs| + |μR - μL| * ((1 + u) * ((1 + u) ^ 3 - 1))
        + |μR - μL| * η * ((1 + u) * (1 + u) ^ 2) + (1 + u) * η := by rw [hLμ]; ring
    rw [e]
    have hDa : 0 ≤ |μR - μL| := abs_nonneg _
    have t1 : u * |μs| ≤ u * (V + C) := mul_le_mul_of_nonneg_left hA hu0
    have t2 : |μR - μL| * ((1 + u) * ((1 + u) ^ 3 - 1)) ≤ (R + 2 * C) * (3 * u + (61 / 10) * u ^ 2) :=
      mul_le_mul hD hP3 hP30 (by positivity)
    have t3 : |μR - μL| * η * ((1 + u) * (1 + u) ^ 2) ≤ (R + 2 * C) * η * (1012 / 1000) :=
      mul_le_mul (mul_le_mul_of_nonneg_right hD hη) hPc hPc0 (by positivity)
    have t4 : (1 + u) * η ≤ (1004 / 1000) * η := mul_le_mul_of_nonneg_right (by linarith) hη
    rw [hLb, hL2, hLη]
    linarith
  have hLμ0 : 0 ≤ Lμ := by
    have h1 : 0 ≤ u * |μs| := mul_nonneg hu0 (abs_nonneg _)
    have h2 : 0 ≤ (1 + u) * (|μR - μL| * ((1 + u) ^ 3 - 1) + |μR - μL| * (1 + u) ^ 2 * η + η) := by
      have h3 : 0 ≤ (1 + u) ^ 3 - 1 := by
        have : 1 ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
        linarith
      positivity
    linarith
  -- the two terms
  have k1 : 2 * n * |μs - c| * Lμ ≤ 2 * n * (a + C) * Lb := by
    have h1 : |μs - c| * Lμ ≤ (a + C) * Lb := mul_le_mul hsc hLμb hLμ0 (by positivity)
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : (0:ℝ) ≤ 2 * n)
    linarith
  have k2 : n * Lμ ^ 2 ≤ n * Lb ^ 2 :=
    mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hLμ0 hLμb 2) hn.le
  have k3 : 2 * n * a * (L2 + Lη) ≤ 2 * n * R * (L2 + Lη) := by
    have haR : a ≤ R := hmc
    have := mul_le_mul_of_nonneg_left haR (by positivity : (0:ℝ) ≤ 2 * n)
    exact mul_le_mul_of_nonneg_right this (by positivity)
  have e1 : 2 * n * (a + C) * Lb = (2 * V + 6 * R) * u * (n * a) + 2 * n * a * (L2 + Lη)
      + 2 * n * C * Lb := by rw [hLb]; ring
  have e2 : n * (2 * R * (L2 + Lη) + 2 * C * Lb + Lb ^ 2)
      = 2 * n * R * (L2 + Lη) + 2 * n * C * Lb + n * Lb ^ 2 := by ring
  rw [e2]
  linarith

-- A tree of depth d with nonempty blocks covers at least d + 1 elements (the last step needs it: the
-- statement's (n + d)² is then at least (2d + 1)²).
theorem w_len_depth : ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → t.depth + 1 ≤ t.flat.length := by
  intro t
  induction t with
  | leaf b =>
    intro hne
    have hb : b ≠ [] := hne b (by simp [Tree.leaves])
    simp only [Tree.depth, Tree.flat]
    exact List.length_pos_iff.mpr hb
  | node l r ihl ihr =>
    intro hne
    have hl := ihl (fun b hb => hne b (by simp [Tree.leaves, hb]))
    have hr := ihr (fun b hb => hne b (by simp [Tree.leaves, hb]))
    simp only [Tree.depth, Tree.flat, List.length_append]
    omega

-- The merge's rests fit in one step of R2(k) = (16(D + 3)² + 1500k(D + k + 2))·u²V²
-- + (4 + 20k + 30k²)·η(1 + V²): w_merge_Lq's rest A2 and w_merge_Lmu's rest B2, with the children's
-- mean error C = 2(D + 1 + 8k)·u·V + 12(k + 1)·η·(1 + V) (wmean_tree) and their rest R2(k), are
-- within R2(k + 1) − R2(k). Needs (k + 2)·η ≤ u (n·η ≤ u and n ≥ depth + 1).
set_option maxHeartbeats 4000000 in
theorem w_rest_step (u η V R Dr Kr kr C : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hηk : (kr + 2) * η ≤ u) (hV : 0 ≤ V)
    (hR0 : 0 ≤ R) (hRV : R ≤ 2 * V) (hDr : 0 ≤ Dr) (hKr : Kr ≤ Dr + 2) (hk : 0 ≤ kr)
    (hdep : (kr + 1 + Dr + 1) * u ≤ 1 / 16)
    (hC : C = 2 * (Dr + 1 + 8 * kr) * u * V + 12 * (kr + 1) * η * (1 + V)) :
    u ^ 2 * V ^ 2 * (23 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
      + (513 / 256) * u * ((16 * (Dr + 3) ^ 2 + 1500 * kr * (Dr + kr + 2)) * (u ^ 2 * V ^ 2)
          + (4 + 20 * kr + 30 * kr ^ 2) * (η * (1 + V ^ 2)))
      + (71 / 10) * u * (R * C + C ^ 2) + η * ((21 / 10) * R ^ 2 + (41 / 5) * C ^ 2 + 4 / 5)
      + (2 * R * ((7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η))
        + 2 * C * (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η))
        + (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)) ^ 2)
      + ((16 * (Dr + 3) ^ 2 + 1500 * kr * (Dr + kr + 2)) * (u ^ 2 * V ^ 2)
          + (4 + 20 * kr + 30 * kr ^ 2) * (η * (1 + V ^ 2)))
    ≤ (16 * (Dr + 3) ^ 2 + 1500 * (kr + 1) * (Dr + (kr + 1) + 2)) * (u ^ 2 * V ^ 2)
        + (4 + 20 * (kr + 1) + 30 * (kr + 1) ^ 2) * (η * (1 + V ^ 2)) := by
  -- the small quantities
  have hku : kr * u ≤ 1 / 16 := by
    have : 0 ≤ Dr * u := mul_nonneg hDr hu0
    linarith
  have hk1u : (kr + 1) * u ≤ 1 / 16 := by
    have : 0 ≤ Dr * u := mul_nonneg hDr hu0
    linarith
  have hD3u : (Dr + 3) * u ≤ 17 / 256 := by
    have : 0 ≤ kr * u := mul_nonneg hk hu0
    linarith
  have hDku : (Dr + kr + 2) * u ≤ 1 / 16 := by linarith
  have hG1 : 2 * (Dr + 1 + 8 * kr) * u ≤ 1 := by
    have : 0 ≤ Dr * u := mul_nonneg hDr hu0
    have : 0 ≤ kr * u := mul_nonneg hk hu0
    linarith
  have hG2 : 2 * (Dr + 1 + 8 * kr) * u ≤ 1 / 8 + kr / 16 := by
    have : 0 ≤ kr * u := mul_nonneg hk hu0
    have h1 := mul_le_mul_of_nonneg_left hu hk
    linarith
  have hG0 : 0 ≤ 2 * (Dr + 1 + 8 * kr) * u := by positivity
  have hk1η : (kr + 1) * η ≤ u := by linarith
  have hkη00 : 0 ≤ kr * η := mul_nonneg hk hη
  have hη2 : η ≤ u / 2 := by linarith
  have hη512 : η ≤ 1 / 512 := by linarith
  have hVV : V ≤ (1 + V ^ 2) / 2 := by linarith [sq_nonneg (V - 1)]
  have hV0 : 0 ≤ V ^ 2 := sq_nonneg V
  have hZ0 : 0 ≤ η * (1 + V ^ 2) := by positivity
  have hηV : η * V ≤ (1 / 2) * (η * (1 + V ^ 2)) := by
    have := mul_le_mul_of_nonneg_left hVV hη
    linarith
  have hηV200 : 0 ≤ η * V ^ 2 := by positivity
  have hη1V : η * (1 + V) ≤ (3 / 2) * (η * (1 + V ^ 2)) := by linarith
  have hηVV : η * (V + V ^ 2) ≤ (3 / 2) * (η * (1 + V ^ 2)) := by linarith
  have hη1V2 : η * (1 + V) ^ 2 ≤ 2 * (η * (1 + V ^ 2)) := by
    have : (1 + V) ^ 2 ≤ 2 * (1 + V ^ 2) := by linarith [sq_nonneg (V - 1)]
    have := mul_le_mul_of_nonneg_left this hη
    linarith
  -- C = a + b, a = G·u·V, b = H
  set a := 2 * (Dr + 1 + 8 * kr) * u * V with ha
  set H := 12 * (kr + 1) * η * (1 + V) with hH
  have ha0 : 0 ≤ a := by positivity
  have hH0 : 0 ≤ H := by positivity
  have hC0 : 0 ≤ C := by rw [hC]; positivity
  have huH : u * H ≤ (3 / 4) * (η * (1 + V)) := by
    have e : u * H = 12 * ((kr + 1) * u) * (η * (1 + V)) := by rw [hH]; ring
    rw [e]
    have := mul_le_mul_of_nonneg_right hk1u (by positivity : (0:ℝ) ≤ η * (1 + V))
    linarith
  have hH12 : H ≤ 12 * u * (1 + V) := by
    have e : H = 12 * ((kr + 1) * η) * (1 + V) := by rw [hH]; ring
    rw [e]
    have := mul_le_mul_of_nonneg_right hk1η (by positivity : (0:ℝ) ≤ 1 + V)
    linarith
  have hηH : η * H ≤ (18 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : η * H ≤ η * (12 * u * (1 + V)) := mul_le_mul_of_nonneg_left hH12 hη
    have h2 : η * (12 * u * (1 + V)) = 12 * u * (η * (1 + V)) := by ring
    have h3 : 12 * u * (η * (1 + V)) ≤ 12 * (1 / 256) * (η * (1 + V)) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have huVH : u * V * H ≤ (9 / 128) * (kr + 1) * (η * (1 + V ^ 2)) := by
    have e : u * V * H = 12 * u * ((kr + 1) * (η * (V + V ^ 2))) := by rw [hH]; ring
    rw [e]
    have h1 : (kr + 1) * (η * (V + V ^ 2)) ≤ (kr + 1) * ((3 / 2) * (η * (1 + V ^ 2))) :=
      mul_le_mul_of_nonneg_left hηVV (by linarith)
    have h2 : 12 * u * ((kr + 1) * (η * (V + V ^ 2))) ≤ 12 * (1 / 256) * ((kr + 1) * (η * (V + V ^ 2))) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hηVH : η * V * H ≤ (36 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : η * V * H ≤ η * V * (12 * u * (1 + V)) := mul_le_mul_of_nonneg_left hH12 (by positivity)
    have e : η * V * (12 * u * (1 + V)) = 12 * u * (η * (V + V ^ 2)) := by ring
    have h2 : 12 * u * (η * (V + V ^ 2)) ≤ 12 * (1 / 256) * (η * (V + V ^ 2)) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hHH : H * H ≤ 12 * u * (1 + V) * H := mul_le_mul_of_nonneg_right hH12 hH0
  have huHH : u * (H * H) ≤ (36 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : u * (H * H) ≤ u * (12 * u * (1 + V) * H) := mul_le_mul_of_nonneg_left hHH hu0
    have e : u * (12 * u * (1 + V) * H) = 12 * u * (1 + V) * (u * H) := by ring
    have h2 : 12 * u * (1 + V) * (u * H) ≤ 12 * u * (1 + V) * ((3 / 4) * (η * (1 + V))) :=
      mul_le_mul_of_nonneg_left huH (by positivity)
    have e2 : 12 * u * (1 + V) * ((3 / 4) * (η * (1 + V))) = 9 * u * (η * (1 + V) ^ 2) := by ring
    have h3 : 9 * u * (η * (1 + V) ^ 2) ≤ 9 * (1 / 256) * (η * (1 + V) ^ 2) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hηHH : η * (H * H) ≤ (1 / 100) * (η * (1 + V ^ 2)) := by
    have h0 : (0:ℝ) ≤ 12 * u * (1 + V) := by positivity
    have h1 : H * H ≤ (12 * u * (1 + V)) * (12 * u * (1 + V)) := mul_le_mul hH12 hH12 hH0 h0
    have h2 := mul_le_mul_of_nonneg_left h1 hη
    have e3 : η * ((12 * u * (1 + V)) * (12 * u * (1 + V))) = 144 * u ^ 2 * (η * (1 + V) ^ 2) := by ring
    have hu2' : u ^ 2 ≤ 1 / 65536 := by
      have := mul_le_mul hu hu hu0 (by norm_num)
      linarith
    have h6 : 144 * u ^ 2 * (η * (1 + V) ^ 2) ≤ 144 * (1 / 65536) * (η * (1 + V) ^ 2) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  -- (G·u)² ≤ G·u ≤ 1/8 + k/16
  have hGG : (2 * (Dr + 1 + 8 * kr) * u) ^ 2 ≤ 1 / 8 + kr / 16 := by
    have := mul_le_mul_of_nonneg_right hG1 hG0
    linarith
  -- the products with C
  have hP6 : u * V * C ≤ 2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + (9 / 128) * (kr + 1) * (η * (1 + V ^ 2)) := by
    have e : u * V * C = 2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + u * V * H := by rw [hC, ha]; ring
    rw [e]; linarith
  have hP1 : u * R * C ≤ 4 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + (9 / 64) * (kr + 1) * (η * (1 + V ^ 2)) := by
    have h1 : u * R * C ≤ u * (2 * V) * C := by
      have := mul_le_mul_of_nonneg_left hRV hu0
      exact mul_le_mul_of_nonneg_right this hC0
    linarith
  have hCC : C ^ 2 ≤ 2 * a ^ 2 + 2 * (H * H) := by
    rw [hC]; linarith [sq_nonneg (a - H)]
  have hP2 : u * C ^ 2 ≤ 4 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + (36 / 128) * (η * (1 + V ^ 2)) := by
    have h1 : u * C ^ 2 ≤ u * (2 * a ^ 2 + 2 * (H * H)) := mul_le_mul_of_nonneg_left hCC hu0
    have e : u * a ^ 2 = (2 * (Dr + 1 + 8 * kr) * u) * (2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2)) := by
      rw [ha]; ring
    have h2 : (2 * (Dr + 1 + 8 * kr) * u) * (2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2))
        ≤ 1 * (2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2)) :=
      mul_le_mul_of_nonneg_right hG1 (by positivity)
    linarith
  have hP3 : η * C ^ 2 ≤ 2 * (1 / 8 + kr / 16) * (η * V ^ 2) + (2 / 100) * (η * (1 + V ^ 2)) := by
    have h1 : η * C ^ 2 ≤ η * (2 * a ^ 2 + 2 * (H * H)) := mul_le_mul_of_nonneg_left hCC hη
    have e : η * a ^ 2 = (2 * (Dr + 1 + 8 * kr) * u) ^ 2 * (η * V ^ 2) := by rw [ha]; ring
    have h2 : (2 * (Dr + 1 + 8 * kr) * u) ^ 2 * (η * V ^ 2) ≤ (1 / 8 + kr / 16) * (η * V ^ 2) :=
      mul_le_mul_of_nonneg_right hGG (by positivity)
    linarith
  have hP4 : η * R * C ≤ 2 * (1 / 8 + kr / 16) * (η * V ^ 2) + (72 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : η * R * C ≤ η * (2 * V) * C := by
      have := mul_le_mul_of_nonneg_left hRV hη
      exact mul_le_mul_of_nonneg_right this hC0
    have e : η * (2 * V) * C = 2 * (2 * (Dr + 1 + 8 * kr) * u) * (η * V ^ 2) + 2 * (η * V * H) := by
      rw [hC, ha]; ring
    have h2 : 2 * (2 * (Dr + 1 + 8 * kr) * u) * (η * V ^ 2) ≤ 2 * (1 / 8 + kr / 16) * (η * V ^ 2) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hP5 : η * C ≤ (1 / 2) * (1 / 8 + kr / 16) * (η * (1 + V ^ 2)) + (18 / 256) * (η * (1 + V ^ 2)) := by
    have e : η * C = (2 * (Dr + 1 + 8 * kr) * u) * (η * V) + η * H := by rw [hC, ha]; ring
    have h1 : (2 * (Dr + 1 + 8 * kr) * u) * (η * V) ≤ (1 / 8 + kr / 16) * (η * V) :=
      mul_le_mul_of_nonneg_right hG2 (by positivity)
    have h2 : (1 / 8 + kr / 16) * (η * V) ≤ (1 / 8 + kr / 16) * ((1 / 2) * (η * (1 + V ^ 2))) :=
      mul_le_mul_of_nonneg_left hηV (by positivity)
    linarith
  -- the square
  have hS0 : 0 ≤ u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
      + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η) := by positivity
  have huC : u * C ≤ u * V + (3 / 4) * (η * (1 + V)) := by
    have e : u * C = (2 * (Dr + 1 + 8 * kr) * u) * (u * V) + u * H := by rw [hC, ha]; ring
    have h1 : (2 * (Dr + 1 + 8 * kr) * u) * (u * V) ≤ 1 * (u * V) :=
      mul_le_mul_of_nonneg_right hG1 (by positivity)
    linarith
  have hηH' : η * H ≤ (12 / 256) * (η * (1 + V)) := by
    have h1 : η * H ≤ η * (12 * u * (1 + V)) := mul_le_mul_of_nonneg_left hH12 hη
    have e : η * (12 * u * (1 + V)) = 12 * u * (η * (1 + V)) := by ring
    have h3 : 12 * u * (η * (1 + V)) ≤ 12 * (1 / 256) * (η * (1 + V)) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hηC : η * C ≤ η * V + (12 / 256) * (η * (1 + V)) := by
    have e : η * C = (2 * (Dr + 1 + 8 * kr) * u) * (η * V) + η * H := by rw [hC, ha]; ring
    have h1 : (2 * (Dr + 1 + 8 * kr) * u) * (η * V) ≤ 1 * (η * V) :=
      mul_le_mul_of_nonneg_right hG1 (by positivity)
    linarith
  have hSb : u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
      + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)
      ≤ (141 / 10) * (u * V) + (21 / 2) * (η * (1 + V)) := by
    have h1 : u * R ≤ u * (2 * V) := mul_le_mul_of_nonneg_left hRV hu0
    have h2 : u ^ 2 * R ≤ u ^ 2 * (2 * V) := mul_le_mul_of_nonneg_left hRV (by positivity)
    have h3 : u ^ 2 * V ≤ (1 / 256) * (u * V) := by
      have := mul_le_mul_of_nonneg_right hu (by positivity : (0:ℝ) ≤ u * V)
      linarith
    have h4 : u ^ 2 * C ≤ (1 / 256) * (u * C) := by
      have := mul_le_mul_of_nonneg_right hu (by positivity : (0:ℝ) ≤ u * C)
      linarith
    have h5 : η * R ≤ η * (2 * V) := mul_le_mul_of_nonneg_left hRV hη
    have h9 : 0 ≤ η * V := by positivity
    have h10 : 0 ≤ u * V := by positivity
    linarith
  have hSq : (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
      + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)) ^ 2
      ≤ 398 * (u ^ 2 * V ^ 2) + (87 / 100) * (η * (1 + V ^ 2)) := by
    have h1 := pow_le_pow_left₀ hS0 hSb 2
    have h2 : ((141 / 10) * (u * V) + (21 / 2) * (η * (1 + V))) ^ 2
        ≤ 2 * ((141 / 10) * (u * V)) ^ 2 + 2 * ((21 / 2) * (η * (1 + V))) ^ 2 := by
      linarith [sq_nonneg ((141 / 10) * (u * V) - (21 / 2) * (η * (1 + V)))]
    have h3 : (η * (1 + V)) ^ 2 ≤ (1 / 512) * (η * (1 + V) ^ 2) := by
      have e : (η * (1 + V)) ^ 2 = η * (η * (1 + V) ^ 2) := by ring
      rw [e]
      exact mul_le_mul_of_nonneg_right hη512 (by positivity)
    have h4 : 0 ≤ u ^ 2 * V ^ 2 := by positivity
    linarith
  -- the coefficient bounds of the children's rest
  have hA2a : u ^ 2 * V ^ 2 * (23 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
      ≤ u ^ 2 * V ^ 2 * (23 + (513 / 256) * (5 * Dr + 9 + 30 * kr)) :=
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have hP_a : u * (Dr + 3) ^ 2 ≤ (17 / 256) * (Dr + 3) := by
    have := mul_le_mul_of_nonneg_left hD3u (by positivity : (0:ℝ) ≤ Dr + 3)
    linarith
  have hP_b : u * (kr * (Dr + kr + 2)) ≤ kr / 16 := by
    have := mul_le_mul_of_nonneg_left hDku hk
    linarith
  have hQ_a : u * kr ^ 2 ≤ kr / 16 := by
    have := mul_le_mul_of_nonneg_left hku hk
    linarith
  have hQ_b : u * kr ≤ kr / 256 := by
    have := mul_le_mul_of_nonneg_left hu hk
    linarith
  have hU2 : 0 ≤ u ^ 2 * V ^ 2 := by positivity
  have hB1 := mul_le_mul_of_nonneg_right hP_a hU2
  have hB2 := mul_le_mul_of_nonneg_right hP_b hU2
  have hB3 := mul_le_mul_of_nonneg_right hQ_a hZ0
  have hB4 := mul_le_mul_of_nonneg_right hQ_b hZ0
  have hB5 : u * (η * (1 + V ^ 2)) ≤ (1 / 256) * (η * (1 + V ^ 2)) :=
    mul_le_mul_of_nonneg_right hu hZ0
  have hRR : R ^ 2 ≤ 4 * V ^ 2 := by
    have := mul_le_mul hRV hRV hR0 (by linarith)
    linarith
  have hηR2 : η * R ^ 2 ≤ 4 * (η * V ^ 2) := by
    have := mul_le_mul_of_nonneg_left hRR hη
    linarith
  have hηR : η * R ≤ 2 * (η * V) := by
    have := mul_le_mul_of_nonneg_left hRV hη
    linarith
  have huR2 : u ^ 2 * R ^ 2 ≤ 4 * (u ^ 2 * V ^ 2) := by
    have := mul_le_mul_of_nonneg_left hRR (sq_nonneg u)
    linarith
  -- products of u with the C-products
  have hu1 : u * (u * R * C) ≤ (1 / 256) * (u * R * C) :=
    mul_le_mul_of_nonneg_right hu (by positivity)
  have hu2 : u * (u * C ^ 2) ≤ (1 / 256) * (u * C ^ 2) :=
    mul_le_mul_of_nonneg_right hu (by positivity)
  have hηV20 : 0 ≤ η * V ^ 2 := by positivity
  have hηV2 : η * V ^ 2 ≤ η * (1 + V ^ 2) := by linarith
  have hkηV2 : kr * (η * V ^ 2) ≤ kr * (η * (1 + V ^ 2)) := mul_le_mul_of_nonneg_left hηV2 hk
  have hkZ : 0 ≤ kr * (η * (1 + V ^ 2)) := by positivity
  have hkU2 : 0 ≤ kr * (u ^ 2 * V ^ 2) := by positivity
  have hDU2 : 0 ≤ Dr * (u ^ 2 * V ^ 2) := by positivity
  have hkη0 : 0 ≤ kr * η := by positivity
  have hkηV0 : 0 ≤ kr * (η * V ^ 2) := by positivity
  linarith [hA2a, hB1, hB2, hB3, hB4, hB5, hP1, hP2, hP3, hP4, hP5, hP6, hSq, hηR2, hηR,
    huR2, hu1, hu2, hηV, hkηV2, hkZ, hkU2, hDU2, hU2, hZ0, hηV20, hkη0, hkηV0]

-- wq_local without its sign hypothesis: the model does not give 0 ≤ qL + qR (the square of an
-- exact zero may round to e with |e| ≤ η, which `Rounding.mul` allows since 0 ≤ 0·e), so the
-- merge's glue needs the bound with |qL + qR|.
set_option maxHeartbeats 2000000 in
theorem wq_local_abs (u η qL qR Δ nLR n K δ5 δ6 δ7 δ8 δ9 δ10 δ11 δ12 e7 e8 e9 e10 : ℝ)
    (hu0 : 0 ≤ u) (hη0 : 0 ≤ η) (hn : 1 ≤ n) (hK : K = nLR / n) (hK0 : 0 ≤ K)
    (h5 : |δ5| ≤ u) (h6 : |δ6| ≤ u) (h7 : |δ7| ≤ u) (h8 : |δ8| ≤ u) (h9 : |δ9| ≤ u)
    (h10 : |δ10| ≤ u) (h11 : |δ11| ≤ u) (h12 : |δ12| ≤ u)
    (he7 : |e7| ≤ η) (he8 : |e8| ≤ η) (he9 : |e9| ≤ η) (he10 : |e10| ≤ η) :
    |((qL + qR) * (1 + δ11) + ((Δ * (1 + δ5) * (Δ * (1 + δ6)) * (1 + δ9) + e9)
        * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8) * (1 + δ10) + e10)) * (1 + δ12)
        - (qL + qR + Δ * Δ * K)| ≤
      |qL + qR| * ((1 + u) ^ 2 - 1) + Δ * Δ * K * ((1 + u) ^ 7 - 1)
        + (1 + u) ^ 6 * η * (2 * (Δ * Δ) + K + 2 * η) + (1 + u) * η := by
  have hn0 : 0 < n := by linarith
  have r2 : |(1 + δ11) * (1 + δ12) - 1| ≤ (1 + u) ^ 2 - 1 := w_rel_pow (w_rel0 h11) (w_rel0 h12)
  -- the product of the seven factors of X
  have P7 : |(1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10) * (1 + δ12) - 1|
      ≤ (1 + u) ^ 7 - 1 :=
    w_rel_pow (w_rel_pow (w_rel_pow (w_rel_pow (w_rel_pow (w_rel0 h5) (w_rel0 h6)) (w_rel0 h9))
      (w_rel_pow (w_rel0 h7) (w_rel0 h8))) (w_rel0 h10)) (w_rel0 h12)
  have A3 : |(1 + δ5) * (1 + δ6) * (1 + δ9)| ≤ (1 + u) ^ 3 :=
    w_abs_of_rel (w_rel_pow (w_rel_pow (w_rel0 h5) (w_rel0 h6)) (w_rel0 h9))
  have B2 : |(1 + δ10) * (1 + δ12)| ≤ (1 + u) ^ 2 :=
    w_abs_of_rel (w_rel_pow (w_rel0 h10) (w_rel0 h12))
  have c8 : |1 + δ8| ≤ 1 + u := by
    have := w_aadd (a := 1) (b := δ8) (A := 1) (B := u) (by simp) h8
    simpa using this
  have c12 : |1 + δ12| ≤ 1 + u := by
    have := w_aadd (a := 1) (b := δ12) (A := 1) (B := u) (by simp) h12
    simpa using this
  have K7 : |(1 + δ7) * (1 + δ8)| ≤ (1 + u) ^ 2 := w_abs_of_rel (w_rel_pow (w_rel0 h7) (w_rel0 h8))
  have hD0 : 0 ≤ Δ * Δ := mul_self_nonneg Δ
  -- the exact pieces
  have eX : ((Δ * (1 + δ5) * (Δ * (1 + δ6)) * (1 + δ9) + e9)
      * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8) * (1 + δ10) + e10) * (1 + δ12)
      = Δ * Δ * K * ((1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10) * (1 + δ12))
        + ((1 + δ10) * (1 + δ12)) * (Δ * Δ * ((1 + δ5) * (1 + δ6) * (1 + δ9)) * (e7 / n * (1 + δ8) + e8))
        + ((1 + δ10) * (1 + δ12)) * (e9 * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8))
        + e10 * (1 + δ12) := by
    rw [hK]; field_simp; ring
  have eT : ((qL + qR) * (1 + δ11) + ((Δ * (1 + δ5) * (Δ * (1 + δ6)) * (1 + δ9) + e9)
        * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8) * (1 + δ10) + e10)) * (1 + δ12)
        - (qL + qR + Δ * Δ * K)
      = (qL + qR) * ((1 + δ11) * (1 + δ12) - 1)
        + Δ * Δ * K * ((1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10) * (1 + δ12) - 1)
        + ((1 + δ10) * (1 + δ12)) * (Δ * Δ * ((1 + δ5) * (1 + δ6) * (1 + δ9)) * (e7 / n * (1 + δ8) + e8))
        + ((1 + δ10) * (1 + δ12)) * (e9 * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8))
        + e10 * (1 + δ12) := by
    have := eX
    linear_combination (1 + δ12) * 0 + this
  rw [eT]
  -- each piece
  have t1 : |(qL + qR) * ((1 + δ11) * (1 + δ12) - 1)| ≤ |qL + qR| * ((1 + u) ^ 2 - 1) := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left r2 (abs_nonneg _)
  have t2 : |Δ * Δ * K * ((1 + δ5) * (1 + δ6) * (1 + δ9) * ((1 + δ7) * (1 + δ8)) * (1 + δ10)
      * (1 + δ12) - 1)| ≤ Δ * Δ * K * ((1 + u) ^ 7 - 1) := by
    rw [abs_mul, abs_of_nonneg (mul_nonneg hD0 hK0)]
    exact mul_le_mul_of_nonneg_left P7 (mul_nonneg hD0 hK0)
  have en : |e7 / n * (1 + δ8) + e8| ≤ 2 * η * (1 + u) := by
    have a : |e7 / n| ≤ η := by
      calc |e7 / n| = |e7| / n := by rw [abs_div, abs_of_pos hn0]
        _ ≤ |e7| := div_le_self (abs_nonneg _) hn
        _ ≤ η := he7
    have h1 := w_aadd (w_amul a c8) he8
    have h2 : η ≤ η * (1 + u) := le_mul_of_one_le_right hη0 (by linarith)
    linarith
  have t3 : |((1 + δ10) * (1 + δ12)) * (Δ * Δ * ((1 + δ5) * (1 + δ6) * (1 + δ9))
      * (e7 / n * (1 + δ8) + e8))| ≤ (1 + u) ^ 2 * (Δ * Δ * (1 + u) ^ 3 * (2 * η * (1 + u))) := by
    apply w_amul B2
    apply w_amul _ en
    rw [abs_mul, abs_of_nonneg hD0]
    exact mul_le_mul_of_nonneg_left A3 hD0
  have r8b : |(nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8| ≤ K * (1 + u) ^ 2 + 2 * η * (1 + u) := by
    have e : (nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8 = K * ((1 + δ7) * (1 + δ8)) + (e7 / n * (1 + δ8) + e8) := by
      rw [hK]; field_simp; ring
    rw [e]
    refine w_aadd ?_ en
    rw [abs_mul, abs_of_nonneg hK0]
    exact mul_le_mul_of_nonneg_left K7 hK0
  have t4 : |((1 + δ10) * (1 + δ12)) * (e9 * ((nLR * (1 + δ7) + e7) / n * (1 + δ8) + e8))|
      ≤ (1 + u) ^ 2 * (η * (K * (1 + u) ^ 2 + 2 * η * (1 + u))) :=
    w_amul B2 (w_amul he9 r8b)
  have t5 : |e10 * (1 + δ12)| ≤ η * (1 + u) := w_amul he10 c12
  have s := w_aadd (w_aadd (w_aadd (w_aadd t1 t2) t3) t4) t5
  have g1 : (1 + u) ^ 2 * (Δ * Δ * (1 + u) ^ 3 * (2 * η * (1 + u))) = (1 + u) ^ 6 * η * (2 * (Δ * Δ)) := by ring
  have g2 : (1 + u) ^ 2 * (η * (K * (1 + u) ^ 2 + 2 * η * (1 + u)))
      ≤ (1 + u) ^ 6 * η * (K + 2 * η) := by
    have p1 : (1 + u) ^ 4 ≤ (1 + u) ^ 6 := pow_le_pow_right₀ (by linarith) (by norm_num)
    have p2 : (1 + u) ^ 3 ≤ (1 + u) ^ 6 := pow_le_pow_right₀ (by linarith) (by norm_num)
    have e : (1 + u) ^ 2 * (η * (K * (1 + u) ^ 2 + 2 * η * (1 + u)))
        = η * K * (1 + u) ^ 4 + 2 * η * η * (1 + u) ^ 3 := by ring
    rw [e]
    have := mul_le_mul_of_nonneg_left p1 (mul_nonneg hη0 hK0)
    have := mul_le_mul_of_nonneg_left p2 (mul_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hη0) hη0)
    nlinarith
  have g3 : η * (1 + u) = (1 + u) * η := by ring
  linarith

-- The block's glue: a block's summary (fblock_a) satisfies the sum-of-squares invariant in closed
-- form, for every centre c within the data's range: wblock_local, block_centre and wblock_step
-- feed w_leaf_E.
theorem w_sumsq_le (A : List ℝ) (V : ℝ) (hV : ∀ x ∈ A, |x| ≤ V) :
    (A.map fun x => x ^ 2).sum ≤ (A.length : ℝ) * V ^ 2 := by
  induction A with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have h1 := hV a (by simp)
    have h2 := ih (fun x hx => hV x (List.mem_cons_of_mem _ hx))
    have h3 : a ^ 2 ≤ V ^ 2 := by
      have := sq_abs a
      have h4 := abs_nonneg a
      nlinarith
    push_cast
    linarith

theorem w_Q_le (A : List ℝ) (hA : A ≠ []) (V : ℝ) (hV : ∀ x ∈ A, |x| ≤ V) :
    (A.map fun x => (x - amean A) ^ 2).sum ≤ (A.length : ℝ) * V ^ 2 := by
  have hn : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  have e := sum_sq_shift A (amean A)
  have hm : A.sum = (A.length : ℝ) * amean A := by
    unfold amean; field_simp
  have h1 := w_sumsq_le A V hV
  have h2 : 0 ≤ (A.length : ℝ) * amean A ^ 2 := by positivity
  rw [e, hm]
  nlinarith

set_option maxHeartbeats 1000000 in
theorem w_block_E (F : Rounding) (D : ℕ) (A : List ℝ) (st : State_a) (hA : A ≠ [])
    (h : fblock_a F D A st) (V lo hi c Kr kr : ℝ) (hV : ∀ x ∈ A, |x| ≤ V)
    (hlh : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) (hc : lo ≤ c ∧ c ≤ hi) (hRV : hi - lo ≤ 2 * V)
    (hu : F.u ≤ 1 / 256) (hη1 : F.η ≤ 1 / 256) (hDu : ((D : ℝ) + 1) * F.u ≤ 1 / 16)
    (hKD : (D : ℝ) ≤ Kr) (hk : 0 ≤ kr) :
    st.n = (A.length : ℝ) ∧
    |st.q + st.n * (st.mu - c) ^ 2 - (A.map fun x => (x - c) ^ 2).sum| ≤
      F.u * (Kr + 3 + 2 * kr) * (A.map fun x => (x - amean A) ^ 2).sum
        + 2 * ((D : ℝ) + 1) * F.u * V * ((A.length : ℝ) * |amean A - c|)
        + (A.length : ℝ) * (16 * ((D : ℝ) + 3) ^ 2 * (F.u ^ 2 * V ^ 2) + 4 * F.η * (1 + V ^ 2)) := by
  have hu0 := F.hu
  have hη := F.hη
  obtain ⟨hn, hμ, hq⟩ := wblock_local F D A st hA h
  refine ⟨hn, ?_⟩
  rw [hn]
  have hstep := wblock_step A hA st.mu st.q c _ _ hq hμ
  have hcen := block_centre A st.mu hA
  have hnpos : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_iff.mpr hA
  obtain ⟨hm, hav⟩ := w_amean_abs A hA V hV
  obtain ⟨hr1, hr2⟩ := w_amean_range A hA lo hi hlh
  have hV0 : 0 ≤ V := le_trans (abs_nonneg _) hm
  have hR0 : 0 ≤ hi - lo := by linarith [hc.1, hc.2]
  have hmc : |amean A - c| ≤ hi - lo := by
    rw [abs_le]; constructor <;> linarith [hc.1, hc.2]
  have hav0 : 0 ≤ (A.map fun x => |x|).sum / A.length := by
    apply div_nonneg _ (Nat.cast_nonneg _)
    exact map_sum_nonneg (fun x => |x|) (fun x => abs_nonneg x) A
  have hQ0 : 0 ≤ (A.map fun x => (x - amean A) ^ 2).sum :=
    map_sum_nonneg (fun x => (x - amean A) ^ 2) (fun x => sq_nonneg _) A
  have hQ := w_Q_le A hA V hV
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hPD := w_pow_bound F.u D hu0 (by nlinarith)
  have hPD1 : 1 ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith)
  have hP3e : (1 + F.u) ^ D * (1 + ((1 + F.u) ^ 3 - 1)) = (1 + F.u) ^ (D + 3) := by
    rw [pow_add]; ring
  have hP3 := w_pow_bound F.u (D + 3) hu0 (by push_cast; nlinarith)
  push_cast at hP3
  rw [← hP3e] at hP3
  have he : |st.q + (A.length : ℝ) * (st.mu - c) ^ 2 - (A.map fun x => (x - c) ^ 2).sum|
      ≤ ((1 + F.u) ^ D * (1 + ((1 + F.u) ^ 3 - 1)) - 1)
          * ((A.map fun x => (x - amean A) ^ 2).sum + (A.length : ℝ) * (st.mu - amean A) ^ 2)
        + (1 + F.u) ^ D * ((A.length : ℝ) * F.η)
        + 2 * (A.length : ℝ) * (((1 + F.u) ^ D - 1) * ((A.map fun x => |x|).sum / A.length) * (1 + F.u)
            + F.u * |amean A| + F.η)
          * (|amean A - c| + (((1 + F.u) ^ D - 1) * ((A.map fun x => |x|).sum / A.length) * (1 + F.u)
            + F.u * |amean A| + F.η)) := by
    have e2 : (A.map fun x => (x - st.mu) ^ 2).sum
        = (A.map fun x => (x - amean A) ^ 2).sum + (A.length : ℝ) * (st.mu - amean A) ^ 2 := by
      rw [hcen]; ring
    rw [e2] at hstep
    linarith
  exact w_leaf_E F.u F.η D Kr kr (A.length : ℝ) _ (amean A) st.mu V (hi - lo) _ ((1 + F.u) ^ D)
    _ c _ hu0 hu hη hη1 hD0 hKD hk hDu hnpos hQ0 hQ hV0 hRV hmc hm hav0 hav hPD1 hPD hP3 hμ he

-- w_merge_Lq for wq_local_abs's bound (with |qL + qR|): the children's q within their invariant at
-- their own means, |q − Q| ≤ (their rest) + n·C² (the mean's error squared, as the invariant
-- holds for q + n(μ − m)²), which adds (513/256)·u·C² to the rest per element.
set_option maxHeartbeats 1000000 in
theorem w_merge_Lq_abs (u η V R Dr Kr kr nL nR QL QR qL qR mL mR μL μR C R2k : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hη1 : η ≤ 1 / 256) (hV : 0 ≤ V)
    (hR0 : 0 ≤ R) (hRV : R ≤ 2 * V) (hDr : 0 ≤ Dr) (hKr : 0 ≤ Kr) (hk : 0 ≤ kr)
    (hnL : 1 ≤ nL) (hnR : 1 ≤ nR) (hQL0 : 0 ≤ QL) (hQR0 : 0 ≤ QR)
    (hQL : QL ≤ nL * V ^ 2) (hQR : QR ≤ nR * V ^ 2) (hC0 : 0 ≤ C) (hR2 : 0 ≤ R2k)
    (hcL : |μL - mL| ≤ C) (hcR : |μR - mR| ≤ C) (hmm : |mR - mL| ≤ R)
    (hqL : |qL - QL| ≤ u * (Kr + 3 + 2 * kr) * QL + 2 * (Dr + 1) * V * u * (nL * R)
      + (2 * V + 6 * R) * u * (kr * (nL * R)) + nL * R2k + nL * C ^ 2)
    (hqR : |qR - QR| ≤ u * (Kr + 3 + 2 * kr) * QR + 2 * (Dr + 1) * V * u * (nR * R)
      + (2 * V + 6 * R) * u * (kr * (nR * R)) + nR * R2k + nR * C ^ 2) :
    |qL + qR| * ((1 + u) ^ 2 - 1)
      + (μR - μL) * (μR - μL) * (nL * nR / (nL + nR)) * ((1 + u) ^ 7 - 1)
      + (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + nL * nR / (nL + nR) + 2 * η)
      + (1 + u) * η
    ≤ 2 * u * (QL + QR) + 7 * u * ((mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))
      + (nL + nR) * (u ^ 2 * V ^ 2 * (23 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
        + (513 / 256) * u * R2k + (71 / 10) * u * (R * C + C ^ 2) + (513 / 256) * u * C ^ 2
        + η * ((21 / 10) * R ^ 2 + (41 / 5) * C ^ 2 + 4 / 5)) := by
  set n := nL + nR with hn
  have hn0 : 0 < n := by linarith
  set K := nL * nR / n with hK
  have hK0 : 0 ≤ K := by positivity
  have hK4 : K ≤ n / 4 := by
    rw [hK, div_le_div_iff₀ hn0 (by norm_num : (0:ℝ) < 4), hn]
    linarith [sq_nonneg (nL - nR)]
  set Δ := mR - mL with hΔ
  set e := (μR - mR) - (μL - mL) with he
  have hD : μR - μL = Δ + e := by rw [hΔ, he]; ring
  have he2 : |e| ≤ 2 * C := by
    have := abs_sub (μR - mR) (μL - mL)
    linarith
  have hΔR : |Δ| ≤ R := hmm
  -- Δ̂² against Δ²
  have hsq : (μR - μL) * (μR - μL) ≤ Δ * Δ + 4 * R * C + 4 * C ^ 2 := by
    rw [hD]
    have h1 : Δ * e ≤ R * (2 * C) := by
      have := abs_mul Δ e
      have h2 : |Δ| * |e| ≤ R * (2 * C) := mul_le_mul hΔR he2 (abs_nonneg _) hR0
      have h3 := le_abs_self (Δ * e)
      linarith
    have h4 : e * e ≤ (2 * C) * (2 * C) := by
      have := abs_mul_abs_self e
      have h5 : |e| * |e| ≤ (2 * C) * (2 * C) := mul_le_mul he2 he2 (abs_nonneg _) (by linarith)
      linarith
    linarith
  have hsq2 : (μR - μL) * (μR - μL) ≤ 2 * R ^ 2 + 8 * C ^ 2 := by
    have h1 : Δ * Δ ≤ R ^ 2 := by
      have := abs_mul_abs_self Δ
      have h2 : |Δ| * |Δ| ≤ R * R := mul_le_mul hΔR hΔR (abs_nonneg _) hR0
      linarith
    linarith [sq_nonneg (R - 2 * C)]
  have hX : Δ * Δ * K ≤ n * V ^ 2 := by
    have h1 : Δ * Δ ≤ 4 * V ^ 2 := by
      have := abs_mul_abs_self Δ
      have h2 : |Δ| * |Δ| ≤ (2 * V) * (2 * V) :=
        mul_le_mul (le_trans hΔR hRV) (le_trans hΔR hRV) (abs_nonneg _) (by linarith)
      linarith
    have h3 := mul_le_mul h1 hK4 hK0 (by positivity)
    linarith
  -- the powers of 1 + u
  have hu2 : u ^ 2 ≤ u / 256 := by
    have := mul_le_mul_of_nonneg_left hu hu0
    linarith
  have hp2 : (1 + u) ^ 2 - 1 ≤ (513 / 256) * u := by linarith
  have hp2' : 0 ≤ (1 + u) ^ 2 - 1 := by linarith [sq_nonneg u]
  have hp7 : (1 + u) ^ 7 - 1 ≤ 7 * u + 22 * u ^ 2 := by
    have e7 : (1 + u) ^ 7 - 1 = 7 * u + 21 * u ^ 2 + u ^ 3 * (35 + 35 * u + 21 * u ^ 2 + 7 * u ^ 3 + u ^ 4) := by
      ring
    rw [e7]
    have hu1 : u ≤ 1 := by linarith
    have hu3 : u ^ 3 ≤ u ^ 2 := by
      have := mul_le_mul_of_nonneg_left hu1 (sq_nonneg u)
      linarith
    have hu4 : u ^ 4 ≤ u ^ 3 := by
      have := mul_le_mul_of_nonneg_left hu1 (pow_nonneg hu0 3)
      linarith
    have h1 : 35 + 35 * u + 21 * u ^ 2 + 7 * u ^ 3 + u ^ 4 ≤ 36 := by linarith
    have h2 : u ^ 3 ≤ u ^ 2 / 256 := by
      have := mul_le_mul_of_nonneg_left hu (sq_nonneg u)
      linarith
    have h3 : 0 ≤ u ^ 3 := by positivity
    have h4 := mul_le_mul_of_nonneg_left h1 h3
    linarith
  have hp7' : 0 ≤ (1 + u) ^ 7 - 1 := by
    have : 1 ≤ (1 + u) ^ 7 := one_le_pow₀ (by linarith)
    linarith
  have hp6 : (1 + u) ^ 6 ≤ 1024 / 1000 := by
    have h1 : (1 + u) ^ 6 ≤ (1 + 1 / 256) ^ 6 := pow_le_pow_left₀ (by linarith) (by linarith) 6
    have h2 : (1 + (1:ℝ) / 256) ^ 6 ≤ 1024 / 1000 := by norm_num
    linarith
  have hp6' : 0 ≤ (1 + u) ^ 6 := by positivity
  -- (i) the children's sums of squares
  have t1 : |qL + qR| * ((1 + u) ^ 2 - 1) ≤ 2 * u * (QL + QR)
      + n * (u ^ 2 * V ^ 2 * (1 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
        + (513 / 256) * u * R2k + (513 / 256) * u * C ^ 2) := by
    have hEq' : |qL + qR| ≤ (QL + QR) + (u * (Kr + 3 + 2 * kr) * (QL + QR)
        + 2 * (Dr + 1) * V * u * (n * R) + (2 * V + 6 * R) * u * (kr * (n * R)) + n * R2k)
        + n * C ^ 2 := by
      have e : qL + qR = (QL + QR) + ((qL - QL) + (qR - QR)) := by ring
      rw [e]
      have h1 := abs_add_le (QL + QR) ((qL - QL) + (qR - QR))
      have h2 := abs_add_le (qL - QL) (qR - QR)
      rw [abs_of_nonneg (by linarith : (0:ℝ) ≤ QL + QR)] at h1
      rw [hn]
      linarith
    have hE0 : u * (Kr + 3 + 2 * kr) * (QL + QR) + 2 * (Dr + 1) * V * u * (n * R)
        + (2 * V + 6 * R) * u * (kr * (n * R)) + n * R2k
        ≤ n * (u * V ^ 2 * (Kr + 4 * Dr + 7 + 30 * kr) + R2k) := by
      have hQ : QL + QR ≤ n * V ^ 2 := by rw [hn]; linarith
      have a1 : u * (Kr + 3 + 2 * kr) * (QL + QR) ≤ u * (Kr + 3 + 2 * kr) * (n * V ^ 2) :=
        mul_le_mul_of_nonneg_left hQ (by positivity)
      have a2 : 2 * (Dr + 1) * V * u * (n * R) ≤ 2 * (Dr + 1) * V * u * (n * (2 * V)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hRV hn0.le) (by positivity)
      have a3 : (2 * V + 6 * R) * u * (kr * (n * R)) ≤ (2 * V + 6 * (2 * V)) * u * (kr * (n * (2 * V))) := by
        apply mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) hu0)
          (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hRV hn0.le) hk) (by positivity)
          (by positivity)
      linarith
    have hq0 : |qL + qR| * ((1 + u) ^ 2 - 1)
        ≤ ((QL + QR) + n * (u * V ^ 2 * (Kr + 4 * Dr + 7 + 30 * kr) + R2k) + n * C ^ 2)
          * ((1 + u) ^ 2 - 1) :=
      mul_le_mul_of_nonneg_right (by linarith) hp2'
    have hC2 : 0 ≤ n * C ^ 2 := by positivity
    have a6 := mul_le_mul_of_nonneg_left hp2 hC2
    have hQ : QL + QR ≤ n * V ^ 2 := by rw [hn]; linarith
    have hQQ : 0 ≤ QL + QR := by linarith
    have e1 : (QL + QR) * ((1 + u) ^ 2 - 1) = 2 * u * (QL + QR) + u ^ 2 * (QL + QR) := by ring
    have a4 : u ^ 2 * (QL + QR) ≤ u ^ 2 * (n * V ^ 2) := mul_le_mul_of_nonneg_left hQ (by positivity)
    have hW0 : 0 ≤ n * (u * V ^ 2 * (Kr + 4 * Dr + 7 + 30 * kr) + R2k) := by positivity
    have a5 := mul_le_mul_of_nonneg_left hp2 hW0
    linarith
  -- (ii) the merge's own product
  have t2 : (μR - μL) * (μR - μL) * K * ((1 + u) ^ 7 - 1)
      ≤ 7 * u * (Δ * Δ * K) + n * (22 * u ^ 2 * V ^ 2 + (71 / 10) * u * (R * C + C ^ 2)) := by
    have h1 : (μR - μL) * (μR - μL) * K ≤ (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K :=
      mul_le_mul_of_nonneg_right hsq hK0
    have h2 := mul_le_mul_of_nonneg_right h1 hp7'
    have hΔΔ : 0 ≤ Δ * Δ := mul_self_nonneg Δ
    have hpos : 0 ≤ (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K := by
      have h8 : 0 ≤ 4 * R * C := by positivity
      have h9 : 0 ≤ 4 * C ^ 2 := by positivity
      exact mul_nonneg (by linarith) hK0
    have h3 : (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K * ((1 + u) ^ 7 - 1)
        ≤ (Δ * Δ + 4 * R * C + 4 * C ^ 2) * K * (7 * u + 22 * u ^ 2) :=
      mul_le_mul_of_nonneg_left hp7 hpos
    have hΔK : 0 ≤ Δ * Δ * K := mul_nonneg hΔΔ hK0
    have h4 : Δ * Δ * K * (22 * u ^ 2) ≤ n * V ^ 2 * (22 * u ^ 2) :=
      mul_le_mul_of_nonneg_right hX (by positivity)
    have hRC : 0 ≤ 4 * R * C + 4 * C ^ 2 := by positivity
    have h5 : (4 * R * C + 4 * C ^ 2) * K ≤ (4 * R * C + 4 * C ^ 2) * (n / 4) :=
      mul_le_mul_of_nonneg_left hK4 hRC
    have h6 : 7 * u + 22 * u ^ 2 ≤ (71 / 10) * u := by linarith
    have h7 : (4 * R * C + 4 * C ^ 2) * K * (7 * u + 22 * u ^ 2)
        ≤ (4 * R * C + 4 * C ^ 2) * (n / 4) * ((71 / 10) * u) := by
      apply mul_le_mul h5 h6 (by positivity) (by positivity)
    linarith
  -- (iii) the absolute errors
  have t3 : (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + K + 2 * η) + (1 + u) * η
      ≤ n * (η * ((21 / 10) * R ^ 2 + (41 / 5) * C ^ 2 + 4 / 5)) := by
    have hn2 : 2 ≤ n := by rw [hn]; linarith
    have h1 : 2 * ((μR - μL) * (μR - μL)) + K + 2 * η ≤ 2 * (2 * R ^ 2 + 8 * C ^ 2) + n / 4 + 2 * η := by
      linarith
    have h10 : 0 ≤ 2 * ((μR - μL) * (μR - μL)) + K + 2 * η := by
      have := mul_self_nonneg (μR - μL)
      linarith
    have h2 : (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + K + 2 * η)
        ≤ (1024 / 1000) * η * (2 * (2 * R ^ 2 + 8 * C ^ 2) + n / 4 + 2 * η) := by
      apply mul_le_mul (mul_le_mul_of_nonneg_right hp6 hη) h1 h10 (by positivity)
    have h3 : (1 + u) * η ≤ (257 / 256) * η := mul_le_mul_of_nonneg_right (by linarith) hη
    have hηη : η * η ≤ η / 256 := by
      have := mul_le_mul_of_nonneg_left hη1 hη
      linarith
    have hRR : 0 ≤ η * R ^ 2 := by positivity
    have hCC : 0 ≤ η * C ^ 2 := by positivity
    have h4 : (4 * R ^ 2 + 16 * C ^ 2) * η ≤ n * ((1 / 2) * ((4 * R ^ 2 + 16 * C ^ 2) * η)) := by
      have h0 : 0 ≤ (4 * R ^ 2 + 16 * C ^ 2) * η := by positivity
      have := mul_le_mul_of_nonneg_left hn2 h0
      linarith
    have h5 : η ≤ n * (η / 2) := by
      have := mul_le_mul_of_nonneg_left hn2 hη
      linarith
    have h6 : 0 ≤ n * (η * R ^ 2) := by positivity
    have h7 : 0 ≤ n * (η * C ^ 2) := by positivity
    have h8 : 0 ≤ n * η := by positivity
    linarith
  have hsplit : (μR - μL) * (μR - μL) * (nL * nR / (nL + nR)) * ((1 + u) ^ 7 - 1)
      = (μR - μL) * (μR - μL) * K * ((1 + u) ^ 7 - 1) := by rw [hK, hn]
  rw [hsplit]
  have e2 : (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + nL * nR / (nL + nR) + 2 * η)
      = (1 + u) ^ 6 * η * (2 * ((μR - μL) * (μR - μL)) + K + 2 * η) := by rw [hK, hn]
  rw [e2]
  have e3 : (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)) = Δ * Δ * K := by rw [hK, hn, hΔ]
  rw [e3]
  linarith [t1, t2, t3]


-- w_rest_step with w_merge_Lq_abs's extra (513/256)·u·C²: the rests still fit one step of R2.
set_option maxHeartbeats 4000000 in
theorem w_rest_step_abs (u η V R Dr Kr kr C : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hηk : (kr + 2) * η ≤ u) (hV : 0 ≤ V)
    (hR0 : 0 ≤ R) (hRV : R ≤ 2 * V) (hDr : 0 ≤ Dr) (hKr : Kr ≤ Dr + 2) (hk : 0 ≤ kr)
    (hdep : (kr + 1 + Dr + 1) * u ≤ 1 / 16)
    (hC : C = 2 * (Dr + 1 + 8 * kr) * u * V + 12 * (kr + 1) * η * (1 + V)) :
    u ^ 2 * V ^ 2 * (23 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
      + (513 / 256) * u * ((16 * (Dr + 3) ^ 2 + 1500 * kr * (Dr + kr + 2)) * (u ^ 2 * V ^ 2)
          + (4 + 20 * kr + 30 * kr ^ 2) * (η * (1 + V ^ 2)))
      + (71 / 10) * u * (R * C + C ^ 2) + (513 / 256) * u * C ^ 2
      + η * ((21 / 10) * R ^ 2 + (41 / 5) * C ^ 2 + 4 / 5)
      + (2 * R * ((7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η))
        + 2 * C * (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η))
        + (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
          + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)) ^ 2)
      + ((16 * (Dr + 3) ^ 2 + 1500 * kr * (Dr + kr + 2)) * (u ^ 2 * V ^ 2)
          + (4 + 20 * kr + 30 * kr ^ 2) * (η * (1 + V ^ 2)))
    ≤ (16 * (Dr + 3) ^ 2 + 1500 * (kr + 1) * (Dr + (kr + 1) + 2)) * (u ^ 2 * V ^ 2)
        + (4 + 20 * (kr + 1) + 30 * (kr + 1) ^ 2) * (η * (1 + V ^ 2)) := by
  -- the small quantities
  have hku : kr * u ≤ 1 / 16 := by
    have : 0 ≤ Dr * u := mul_nonneg hDr hu0
    linarith
  have hk1u : (kr + 1) * u ≤ 1 / 16 := by
    have : 0 ≤ Dr * u := mul_nonneg hDr hu0
    linarith
  have hD3u : (Dr + 3) * u ≤ 17 / 256 := by
    have : 0 ≤ kr * u := mul_nonneg hk hu0
    linarith
  have hDku : (Dr + kr + 2) * u ≤ 1 / 16 := by linarith
  have hG1 : 2 * (Dr + 1 + 8 * kr) * u ≤ 1 := by
    have : 0 ≤ Dr * u := mul_nonneg hDr hu0
    have : 0 ≤ kr * u := mul_nonneg hk hu0
    linarith
  have hG2 : 2 * (Dr + 1 + 8 * kr) * u ≤ 1 / 8 + kr / 16 := by
    have : 0 ≤ kr * u := mul_nonneg hk hu0
    have h1 := mul_le_mul_of_nonneg_left hu hk
    linarith
  have hG0 : 0 ≤ 2 * (Dr + 1 + 8 * kr) * u := by positivity
  have hk1η : (kr + 1) * η ≤ u := by linarith
  have hkη00 : 0 ≤ kr * η := mul_nonneg hk hη
  have hη2 : η ≤ u / 2 := by linarith
  have hη512 : η ≤ 1 / 512 := by linarith
  have hVV : V ≤ (1 + V ^ 2) / 2 := by linarith [sq_nonneg (V - 1)]
  have hV0 : 0 ≤ V ^ 2 := sq_nonneg V
  have hZ0 : 0 ≤ η * (1 + V ^ 2) := by positivity
  have hηV : η * V ≤ (1 / 2) * (η * (1 + V ^ 2)) := by
    have := mul_le_mul_of_nonneg_left hVV hη
    linarith
  have hηV200 : 0 ≤ η * V ^ 2 := by positivity
  have hη1V : η * (1 + V) ≤ (3 / 2) * (η * (1 + V ^ 2)) := by linarith
  have hηVV : η * (V + V ^ 2) ≤ (3 / 2) * (η * (1 + V ^ 2)) := by linarith
  have hη1V2 : η * (1 + V) ^ 2 ≤ 2 * (η * (1 + V ^ 2)) := by
    have : (1 + V) ^ 2 ≤ 2 * (1 + V ^ 2) := by linarith [sq_nonneg (V - 1)]
    have := mul_le_mul_of_nonneg_left this hη
    linarith
  -- C = a + b, a = G·u·V, b = H
  set a := 2 * (Dr + 1 + 8 * kr) * u * V with ha
  set H := 12 * (kr + 1) * η * (1 + V) with hH
  have ha0 : 0 ≤ a := by positivity
  have hH0 : 0 ≤ H := by positivity
  have hC0 : 0 ≤ C := by rw [hC]; positivity
  have huH : u * H ≤ (3 / 4) * (η * (1 + V)) := by
    have e : u * H = 12 * ((kr + 1) * u) * (η * (1 + V)) := by rw [hH]; ring
    rw [e]
    have := mul_le_mul_of_nonneg_right hk1u (by positivity : (0:ℝ) ≤ η * (1 + V))
    linarith
  have hH12 : H ≤ 12 * u * (1 + V) := by
    have e : H = 12 * ((kr + 1) * η) * (1 + V) := by rw [hH]; ring
    rw [e]
    have := mul_le_mul_of_nonneg_right hk1η (by positivity : (0:ℝ) ≤ 1 + V)
    linarith
  have hηH : η * H ≤ (18 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : η * H ≤ η * (12 * u * (1 + V)) := mul_le_mul_of_nonneg_left hH12 hη
    have h2 : η * (12 * u * (1 + V)) = 12 * u * (η * (1 + V)) := by ring
    have h3 : 12 * u * (η * (1 + V)) ≤ 12 * (1 / 256) * (η * (1 + V)) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have huVH : u * V * H ≤ (9 / 128) * (kr + 1) * (η * (1 + V ^ 2)) := by
    have e : u * V * H = 12 * u * ((kr + 1) * (η * (V + V ^ 2))) := by rw [hH]; ring
    rw [e]
    have h1 : (kr + 1) * (η * (V + V ^ 2)) ≤ (kr + 1) * ((3 / 2) * (η * (1 + V ^ 2))) :=
      mul_le_mul_of_nonneg_left hηVV (by linarith)
    have h2 : 12 * u * ((kr + 1) * (η * (V + V ^ 2))) ≤ 12 * (1 / 256) * ((kr + 1) * (η * (V + V ^ 2))) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hηVH : η * V * H ≤ (36 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : η * V * H ≤ η * V * (12 * u * (1 + V)) := mul_le_mul_of_nonneg_left hH12 (by positivity)
    have e : η * V * (12 * u * (1 + V)) = 12 * u * (η * (V + V ^ 2)) := by ring
    have h2 : 12 * u * (η * (V + V ^ 2)) ≤ 12 * (1 / 256) * (η * (V + V ^ 2)) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hHH : H * H ≤ 12 * u * (1 + V) * H := mul_le_mul_of_nonneg_right hH12 hH0
  have huHH : u * (H * H) ≤ (36 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : u * (H * H) ≤ u * (12 * u * (1 + V) * H) := mul_le_mul_of_nonneg_left hHH hu0
    have e : u * (12 * u * (1 + V) * H) = 12 * u * (1 + V) * (u * H) := by ring
    have h2 : 12 * u * (1 + V) * (u * H) ≤ 12 * u * (1 + V) * ((3 / 4) * (η * (1 + V))) :=
      mul_le_mul_of_nonneg_left huH (by positivity)
    have e2 : 12 * u * (1 + V) * ((3 / 4) * (η * (1 + V))) = 9 * u * (η * (1 + V) ^ 2) := by ring
    have h3 : 9 * u * (η * (1 + V) ^ 2) ≤ 9 * (1 / 256) * (η * (1 + V) ^ 2) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hηHH : η * (H * H) ≤ (1 / 100) * (η * (1 + V ^ 2)) := by
    have h0 : (0:ℝ) ≤ 12 * u * (1 + V) := by positivity
    have h1 : H * H ≤ (12 * u * (1 + V)) * (12 * u * (1 + V)) := mul_le_mul hH12 hH12 hH0 h0
    have h2 := mul_le_mul_of_nonneg_left h1 hη
    have e3 : η * ((12 * u * (1 + V)) * (12 * u * (1 + V))) = 144 * u ^ 2 * (η * (1 + V) ^ 2) := by ring
    have hu2' : u ^ 2 ≤ 1 / 65536 := by
      have := mul_le_mul hu hu hu0 (by norm_num)
      linarith
    have h6 : 144 * u ^ 2 * (η * (1 + V) ^ 2) ≤ 144 * (1 / 65536) * (η * (1 + V) ^ 2) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  -- (G·u)² ≤ G·u ≤ 1/8 + k/16
  have hGG : (2 * (Dr + 1 + 8 * kr) * u) ^ 2 ≤ 1 / 8 + kr / 16 := by
    have := mul_le_mul_of_nonneg_right hG1 hG0
    linarith
  -- the products with C
  have hP6 : u * V * C ≤ 2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + (9 / 128) * (kr + 1) * (η * (1 + V ^ 2)) := by
    have e : u * V * C = 2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + u * V * H := by rw [hC, ha]; ring
    rw [e]; linarith
  have hP1 : u * R * C ≤ 4 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + (9 / 64) * (kr + 1) * (η * (1 + V ^ 2)) := by
    have h1 : u * R * C ≤ u * (2 * V) * C := by
      have := mul_le_mul_of_nonneg_left hRV hu0
      exact mul_le_mul_of_nonneg_right this hC0
    linarith
  have hCC : C ^ 2 ≤ 2 * a ^ 2 + 2 * (H * H) := by
    rw [hC]; linarith [sq_nonneg (a - H)]
  have hP2 : u * C ^ 2 ≤ 4 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2) + (36 / 128) * (η * (1 + V ^ 2)) := by
    have h1 : u * C ^ 2 ≤ u * (2 * a ^ 2 + 2 * (H * H)) := mul_le_mul_of_nonneg_left hCC hu0
    have e : u * a ^ 2 = (2 * (Dr + 1 + 8 * kr) * u) * (2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2)) := by
      rw [ha]; ring
    have h2 : (2 * (Dr + 1 + 8 * kr) * u) * (2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2))
        ≤ 1 * (2 * (Dr + 1 + 8 * kr) * (u ^ 2 * V ^ 2)) :=
      mul_le_mul_of_nonneg_right hG1 (by positivity)
    linarith
  have hP3 : η * C ^ 2 ≤ 2 * (1 / 8 + kr / 16) * (η * V ^ 2) + (2 / 100) * (η * (1 + V ^ 2)) := by
    have h1 : η * C ^ 2 ≤ η * (2 * a ^ 2 + 2 * (H * H)) := mul_le_mul_of_nonneg_left hCC hη
    have e : η * a ^ 2 = (2 * (Dr + 1 + 8 * kr) * u) ^ 2 * (η * V ^ 2) := by rw [ha]; ring
    have h2 : (2 * (Dr + 1 + 8 * kr) * u) ^ 2 * (η * V ^ 2) ≤ (1 / 8 + kr / 16) * (η * V ^ 2) :=
      mul_le_mul_of_nonneg_right hGG (by positivity)
    linarith
  have hP4 : η * R * C ≤ 2 * (1 / 8 + kr / 16) * (η * V ^ 2) + (72 / 256) * (η * (1 + V ^ 2)) := by
    have h1 : η * R * C ≤ η * (2 * V) * C := by
      have := mul_le_mul_of_nonneg_left hRV hη
      exact mul_le_mul_of_nonneg_right this hC0
    have e : η * (2 * V) * C = 2 * (2 * (Dr + 1 + 8 * kr) * u) * (η * V ^ 2) + 2 * (η * V * H) := by
      rw [hC, ha]; ring
    have h2 : 2 * (2 * (Dr + 1 + 8 * kr) * u) * (η * V ^ 2) ≤ 2 * (1 / 8 + kr / 16) * (η * V ^ 2) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hP5 : η * C ≤ (1 / 2) * (1 / 8 + kr / 16) * (η * (1 + V ^ 2)) + (18 / 256) * (η * (1 + V ^ 2)) := by
    have e : η * C = (2 * (Dr + 1 + 8 * kr) * u) * (η * V) + η * H := by rw [hC, ha]; ring
    have h1 : (2 * (Dr + 1 + 8 * kr) * u) * (η * V) ≤ (1 / 8 + kr / 16) * (η * V) :=
      mul_le_mul_of_nonneg_right hG2 (by positivity)
    have h2 : (1 / 8 + kr / 16) * (η * V) ≤ (1 / 8 + kr / 16) * ((1 / 2) * (η * (1 + V ^ 2))) :=
      mul_le_mul_of_nonneg_left hηV (by positivity)
    linarith
  -- the square
  have hS0 : 0 ≤ u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
      + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η) := by positivity
  have huC : u * C ≤ u * V + (3 / 4) * (η * (1 + V)) := by
    have e : u * C = (2 * (Dr + 1 + 8 * kr) * u) * (u * V) + u * H := by rw [hC, ha]; ring
    have h1 : (2 * (Dr + 1 + 8 * kr) * u) * (u * V) ≤ 1 * (u * V) :=
      mul_le_mul_of_nonneg_right hG1 (by positivity)
    linarith
  have hηH' : η * H ≤ (12 / 256) * (η * (1 + V)) := by
    have h1 : η * H ≤ η * (12 * u * (1 + V)) := mul_le_mul_of_nonneg_left hH12 hη
    have e : η * (12 * u * (1 + V)) = 12 * u * (η * (1 + V)) := by ring
    have h3 : 12 * u * (η * (1 + V)) ≤ 12 * (1 / 256) * (η * (1 + V)) :=
      mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    linarith
  have hηC : η * C ≤ η * V + (12 / 256) * (η * (1 + V)) := by
    have e : η * C = (2 * (Dr + 1 + 8 * kr) * u) * (η * V) + η * H := by rw [hC, ha]; ring
    have h1 : (2 * (Dr + 1 + 8 * kr) * u) * (η * V) ≤ 1 * (η * V) :=
      mul_le_mul_of_nonneg_right hG1 (by positivity)
    linarith
  have hSb : u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
      + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)
      ≤ (141 / 10) * (u * V) + (21 / 2) * (η * (1 + V)) := by
    have h1 : u * R ≤ u * (2 * V) := mul_le_mul_of_nonneg_left hRV hu0
    have h2 : u ^ 2 * R ≤ u ^ 2 * (2 * V) := mul_le_mul_of_nonneg_left hRV (by positivity)
    have h3 : u ^ 2 * V ≤ (1 / 256) * (u * V) := by
      have := mul_le_mul_of_nonneg_right hu (by positivity : (0:ℝ) ≤ u * V)
      linarith
    have h4 : u ^ 2 * C ≤ (1 / 256) * (u * C) := by
      have := mul_le_mul_of_nonneg_right hu (by positivity : (0:ℝ) ≤ u * C)
      linarith
    have h5 : η * R ≤ η * (2 * V) := mul_le_mul_of_nonneg_left hRV hη
    have h9 : 0 ≤ η * V := by positivity
    have h10 : 0 ≤ u * V := by positivity
    linarith
  have hSq : (u * (V + 3 * R) + (7 * u * C + (61 / 10) * u ^ 2 * (R + 2 * C))
      + ((1012 / 1000) * η * (R + 2 * C) + (1004 / 1000) * η)) ^ 2
      ≤ 398 * (u ^ 2 * V ^ 2) + (87 / 100) * (η * (1 + V ^ 2)) := by
    have h1 := pow_le_pow_left₀ hS0 hSb 2
    have h2 : ((141 / 10) * (u * V) + (21 / 2) * (η * (1 + V))) ^ 2
        ≤ 2 * ((141 / 10) * (u * V)) ^ 2 + 2 * ((21 / 2) * (η * (1 + V))) ^ 2 := by
      linarith [sq_nonneg ((141 / 10) * (u * V) - (21 / 2) * (η * (1 + V)))]
    have h3 : (η * (1 + V)) ^ 2 ≤ (1 / 512) * (η * (1 + V) ^ 2) := by
      have e : (η * (1 + V)) ^ 2 = η * (η * (1 + V) ^ 2) := by ring
      rw [e]
      exact mul_le_mul_of_nonneg_right hη512 (by positivity)
    have h4 : 0 ≤ u ^ 2 * V ^ 2 := by positivity
    linarith
  -- the coefficient bounds of the children's rest
  have hA2a : u ^ 2 * V ^ 2 * (23 + (513 / 256) * (Kr + 4 * Dr + 7 + 30 * kr))
      ≤ u ^ 2 * V ^ 2 * (23 + (513 / 256) * (5 * Dr + 9 + 30 * kr)) :=
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have hP_a : u * (Dr + 3) ^ 2 ≤ (17 / 256) * (Dr + 3) := by
    have := mul_le_mul_of_nonneg_left hD3u (by positivity : (0:ℝ) ≤ Dr + 3)
    linarith
  have hP_b : u * (kr * (Dr + kr + 2)) ≤ kr / 16 := by
    have := mul_le_mul_of_nonneg_left hDku hk
    linarith
  have hQ_a : u * kr ^ 2 ≤ kr / 16 := by
    have := mul_le_mul_of_nonneg_left hku hk
    linarith
  have hQ_b : u * kr ≤ kr / 256 := by
    have := mul_le_mul_of_nonneg_left hu hk
    linarith
  have hU2 : 0 ≤ u ^ 2 * V ^ 2 := by positivity
  have hB1 := mul_le_mul_of_nonneg_right hP_a hU2
  have hB2 := mul_le_mul_of_nonneg_right hP_b hU2
  have hB3 := mul_le_mul_of_nonneg_right hQ_a hZ0
  have hB4 := mul_le_mul_of_nonneg_right hQ_b hZ0
  have hB5 : u * (η * (1 + V ^ 2)) ≤ (1 / 256) * (η * (1 + V ^ 2)) :=
    mul_le_mul_of_nonneg_right hu hZ0
  have hRR : R ^ 2 ≤ 4 * V ^ 2 := by
    have := mul_le_mul hRV hRV hR0 (by linarith)
    linarith
  have hηR2 : η * R ^ 2 ≤ 4 * (η * V ^ 2) := by
    have := mul_le_mul_of_nonneg_left hRR hη
    linarith
  have hηR : η * R ≤ 2 * (η * V) := by
    have := mul_le_mul_of_nonneg_left hRV hη
    linarith
  have huR2 : u ^ 2 * R ^ 2 ≤ 4 * (u ^ 2 * V ^ 2) := by
    have := mul_le_mul_of_nonneg_left hRR (sq_nonneg u)
    linarith
  -- products of u with the C-products
  have hu1 : u * (u * R * C) ≤ (1 / 256) * (u * R * C) :=
    mul_le_mul_of_nonneg_right hu (by positivity)
  have hu2 : u * (u * C ^ 2) ≤ (1 / 256) * (u * C ^ 2) :=
    mul_le_mul_of_nonneg_right hu (by positivity)
  have hηV20 : 0 ≤ η * V ^ 2 := by positivity
  have hηV2 : η * V ^ 2 ≤ η * (1 + V ^ 2) := by linarith
  have hkηV2 : kr * (η * V ^ 2) ≤ kr * (η * (1 + V ^ 2)) := mul_le_mul_of_nonneg_left hηV2 hk
  have hkZ : 0 ≤ kr * (η * (1 + V ^ 2)) := by positivity
  have hkU2 : 0 ≤ kr * (u ^ 2 * V ^ 2) := by positivity
  have hDU2 : 0 ≤ Dr * (u ^ 2 * V ^ 2) := by positivity
  have hkη0 : 0 ≤ kr * η := by positivity
  have hkηV0 : 0 ≤ kr * (η * V ^ 2) := by positivity
  linarith [hA2a, hB1, hB2, hB3, hB4, hB5, hP1, hP2, hP3, hP4, hP5, hP6, hSq, hηR2, hηR,
    huR2, hu1, hu2, hηV, hkηV2, hkZ, hkU2, hDU2, hU2, hZ0, hηV20, hkη0, hkηV0]

-- The merge's glue: a merge's summary (fmerge_a) of two children that satisfy the invariant in
-- closed form at depth kr (for every centre in the data's range, bdev and idev given as functions
-- of the centre) and the mean's bound C satisfies it at depth kr + 1.
set_option maxHeartbeats 4000000 in
theorem w_merge_E (F : Rounding) (D : ℕ) (Kr kr V lo hi c C : ℝ) (L R st : State_a)
    (XL XR : List ℝ) (BL BR IL IR : ℝ → ℝ)
    (hXL : XL ≠ []) (hXR : XR ≠ []) (hm : fmerge_a F L R st)
    (hnL : L.n = (XL.length : ℝ)) (hnR : R.n = (XR.length : ℝ))
    (hcL : |L.mu - amean XL| ≤ C) (hcR : |R.mu - amean XR| ≤ C)
    (hxL : ∀ x ∈ XL, lo ≤ x ∧ x ≤ hi) (hxR : ∀ x ∈ XR, lo ≤ x ∧ x ≤ hi)
    (hVL : ∀ x ∈ XL, |x| ≤ V) (hVR : ∀ x ∈ XR, |x| ≤ V)
    (hc : lo ≤ c ∧ c ≤ hi) (hRV : hi - lo ≤ 2 * V)
    (hu : F.u ≤ 1 / 256) (hηk : (kr + 2) * F.η ≤ F.u) (hdep : (kr + 1 + (D : ℝ) + 1) * F.u ≤ 1 / 16)
    (hKD : (D : ℝ) ≤ Kr) (hK2 : 2 ≤ Kr) (hKr : Kr ≤ (D : ℝ) + 2) (hk : 0 ≤ kr)
    (hC : C = 2 * ((D : ℝ) + 1 + 8 * kr) * F.u * V + 12 * (kr + 1) * F.η * (1 + V))
    (hBL : ∀ c', lo ≤ c' → c' ≤ hi → 0 ≤ BL c' ∧ BL c' ≤ (XL.length : ℝ) * (hi - lo))
    (hBR : ∀ c', lo ≤ c' → c' ≤ hi → 0 ≤ BR c' ∧ BR c' ≤ (XR.length : ℝ) * (hi - lo))
    (hIL : ∀ c', lo ≤ c' → c' ≤ hi → 0 ≤ IL c' ∧ IL c' ≤ kr * ((XL.length : ℝ) * (hi - lo)))
    (hIR : ∀ c', lo ≤ c' → c' ≤ hi → 0 ≤ IR c' ∧ IR c' ≤ kr * ((XR.length : ℝ) * (hi - lo)))
    (hEL : ∀ c', lo ≤ c' → c' ≤ hi →
      |L.q + L.n * (L.mu - c') ^ 2 - (XL.map fun x => (x - c') ^ 2).sum| ≤
        F.u * (Kr + 3 + 2 * kr) * (XL.map fun x => (x - amean XL) ^ 2).sum
          + 2 * ((D : ℝ) + 1) * V * F.u * BL c' + (2 * V + 6 * (hi - lo)) * F.u * IL c'
          + (XL.length : ℝ) * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * kr * ((D : ℝ) + kr + 2)) * (F.u ^ 2 * V ^ 2)
            + (4 + 20 * kr + 30 * kr ^ 2) * (F.η * (1 + V ^ 2))))
    (hER : ∀ c', lo ≤ c' → c' ≤ hi →
      |R.q + R.n * (R.mu - c') ^ 2 - (XR.map fun x => (x - c') ^ 2).sum| ≤
        F.u * (Kr + 3 + 2 * kr) * (XR.map fun x => (x - amean XR) ^ 2).sum
          + 2 * ((D : ℝ) + 1) * V * F.u * BR c' + (2 * V + 6 * (hi - lo)) * F.u * IR c'
          + (XR.length : ℝ) * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * kr * ((D : ℝ) + kr + 2)) * (F.u ^ 2 * V ^ 2)
            + (4 + 20 * kr + 30 * kr ^ 2) * (F.η * (1 + V ^ 2)))) :
    st.n = ((XL ++ XR).length : ℝ) ∧
    |st.q + st.n * (st.mu - c) ^ 2 - ((XL ++ XR).map fun x => (x - c) ^ 2).sum| ≤
      F.u * (Kr + 3 + 2 * (kr + 1)) * ((XL ++ XR).map fun x => (x - amean (XL ++ XR)) ^ 2).sum
        + 2 * ((D : ℝ) + 1) * V * F.u * (BL c + BR c)
        + (2 * V + 6 * (hi - lo)) * F.u
          * (IL c + IR c + ((XL ++ XR).length : ℝ) * |amean (XL ++ XR) - c|)
        + ((XL ++ XR).length : ℝ)
          * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * (kr + 1) * ((D : ℝ) + (kr + 1) + 2)) * (F.u ^ 2 * V ^ 2)
            + (4 + 20 * (kr + 1) + 30 * (kr + 1) ^ 2) * (F.η * (1 + V ^ 2))) := by
  have hu0 := F.hu
  have hη := F.hη
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  obtain ⟨Ln, Lmu, Lq⟩ := L
  obtain ⟨Rn, Rmu, Rq⟩ := R
  simp only at hnL hnR hcL hcR hEL hER
  subst hnL hnR
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, hvn, h1, h2, h3, h4,
    hvmu, h5, h6, h7, h8, h9, h10, h11, h12, hvq, rfl⟩ := hm
  simp only at hvn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
  subst hvn hvmu hvq
  obtain ⟨δ1, hδ1, rfl⟩ := h1
  obtain ⟨δ2, e2, hδ2, he2, rfl, -⟩ := h2
  obtain ⟨δ3, e3, hδ3, he3, rfl, -⟩ := h3
  obtain ⟨δ4, hδ4, rfl⟩ := h4
  obtain ⟨δ5, hδ5, rfl⟩ := h5
  obtain ⟨δ6, hδ6, rfl⟩ := h6
  obtain ⟨δ7, e7, hδ7, he7, rfl, -⟩ := h7
  obtain ⟨δ8, e8, hδ8, he8, rfl, -⟩ := h8
  obtain ⟨δ9, e9, hδ9, he9, rfl, -⟩ := h9
  obtain ⟨δ10, e10, hδ10, he10, rfl, -⟩ := h10
  obtain ⟨δ11, hδ11, rfl⟩ := h11
  obtain ⟨δ12, hδ12, rfl⟩ := h12
  simp only
  have hlen : ((XL ++ XR).length : ℝ) = (XL.length : ℝ) + (XR.length : ℝ) := by
    rw [List.length_append]; push_cast; ring
  refine ⟨hlen.symm, ?_⟩
  have hnL1 : (1:ℝ) ≤ XL.length := by exact_mod_cast List.length_pos_iff.mpr hXL
  have hnR1 : (1:ℝ) ≤ XR.length := by exact_mod_cast List.length_pos_iff.mpr hXR
  have hQL0 : 0 ≤ (XL.map fun x => (x - amean XL) ^ 2).sum :=
    map_sum_nonneg (fun x => (x - amean XL) ^ 2) (fun x => sq_nonneg _) XL
  have hQR0 : 0 ≤ (XR.map fun x => (x - amean XR) ^ 2).sum :=
    map_sum_nonneg (fun x => (x - amean XR) ^ 2) (fun x => sq_nonneg _) XR
  have hQLV := w_Q_le XL hXL V hVL
  have hQRV := w_Q_le XR hXR V hVR
  obtain ⟨hmLV, -⟩ := w_amean_abs XL hXL V hVL
  obtain ⟨hmRV, -⟩ := w_amean_abs XR hXR V hVR
  obtain ⟨hmL1, hmL2⟩ := w_amean_range XL hXL lo hi hxL
  obtain ⟨hmR1, hmR2⟩ := w_amean_range XR hXR lo hi hxR
  have hV0 : 0 ≤ V := le_trans (abs_nonneg _) hmLV
  have hR0 : 0 ≤ hi - lo := by linarith
  have hmm : |amean XR - amean XL| ≤ hi - lo := by rw [abs_le]; constructor <;> linarith
  have hC0 : 0 ≤ C := le_trans (abs_nonneg _) hcL
  have hmean := w_amean_append XL XR hXL hXR
  have hne : XL ++ XR ≠ [] := List.append_ne_nil_of_left_ne_nil hXL _
  have hxv : ∀ x ∈ XL ++ XR, lo ≤ x ∧ x ≤ hi := by
    intro x hx
    rcases List.mem_append.mp hx with h | h
    · exact hxL x h
    · exact hxR x h
  obtain ⟨hmv1, hmv2⟩ := w_amean_range (XL ++ XR) hne lo hi hxv
  rw [hmean] at hmv1 hmv2
  have hQv := wQ_merge XL XR hXL hXR
  have hSv : ((XL ++ XR).map fun x => (x - c) ^ 2).sum
      = (XL.map fun x => (x - c) ^ 2).sum + (XR.map fun x => (x - c) ^ 2).sum := by
    rw [List.map_append, List.sum_append]
  rw [hSv, hQv, hmean, hlen]
  set nL : ℝ := (XL.length : ℝ) with hnLdef
  set nR : ℝ := (XR.length : ℝ) with hnRdef
  set mL := amean XL with hmLdef
  set mR := amean XR with hmRdef
  set QL := (XL.map fun x => (x - mL) ^ 2).sum with hQLdef
  set QR := (XR.map fun x => (x - mR) ^ 2).sum with hQRdef
  have hn0 : 0 < nL + nR := by linarith
  have hp0 : 0 ≤ nR / (nL + nR) := by positivity
  have hp1 : nR / (nL + nR) ≤ 1 := by rw [div_le_one hn0]; linarith
  have hK0 : 0 ≤ nL * nR / (nL + nR) := by positivity
  -- the mean: wmu_local
  have hW := wmu_local F.u F.η Lmu (Rmu - Lmu) (nR / (nL + nR)) δ1 δ2 δ3 δ4 e2 e3 hu0
    (by linarith) hη hp0 hp1 hδ1 hδ2 hδ3 hδ4 he2 he3
  -- the sum of squares: wq_local_abs
  have hQ := wq_local_abs F.u F.η Lq Rq (Rmu - Lmu) (nL * nR) (nL + nR) (nL * nR / (nL + nR))
    δ5 δ6 δ7 δ8 δ9 δ10 δ11 δ12 e7 e8 e9 e10 hu0 hη (by linarith) rfl hK0
    hδ5 hδ6 hδ7 hδ8 hδ9 hδ10 hδ11 hδ12 he7 he8 he9 he10
  -- the children at c, and the step
  have hELc := hEL c hc.1 hc.2
  have hERc := hER c hc.1 hc.2
  have hstep := wcentre_step nL nR Lmu Rmu Lq Rq _ _ _ _ _ _ _ _ c (by linarith) (by linarith)
    hELc hERc hQ hW
  -- the children's q against their Q (their invariant at their own means)
  have hqL : |Lq - QL| ≤ F.u * (Kr + 3 + 2 * kr) * QL + 2 * ((D : ℝ) + 1) * V * F.u * (nL * (hi - lo))
      + (2 * V + 6 * (hi - lo)) * F.u * (kr * (nL * (hi - lo)))
      + nL * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * kr * ((D : ℝ) + kr + 2)) * (F.u ^ 2 * V ^ 2)
            + (4 + 20 * kr + 30 * kr ^ 2) * (F.η * (1 + V ^ 2))) + nL * C ^ 2 := by
    have h0 := hEL mL hmL1 hmL2
    obtain ⟨b0, b1⟩ := hBL mL hmL1 hmL2
    obtain ⟨i0, i1⟩ := hIL mL hmL1 hmL2
    have hb : 2 * ((D : ℝ) + 1) * V * F.u * BL mL ≤ 2 * ((D : ℝ) + 1) * V * F.u * (nL * (hi - lo)) :=
      mul_le_mul_of_nonneg_left b1 (by positivity)
    have hi' : (2 * V + 6 * (hi - lo)) * F.u * IL mL
        ≤ (2 * V + 6 * (hi - lo)) * F.u * (kr * (nL * (hi - lo))) :=
      mul_le_mul_of_nonneg_left i1 (by positivity)
    have hsq : nL * (Lmu - mL) ^ 2 ≤ nL * C ^ 2 := by
      have : (Lmu - mL) ^ 2 ≤ C ^ 2 := by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hcL 2
      exact mul_le_mul_of_nonneg_left this (by linarith)
    have hsq0 : 0 ≤ nL * (Lmu - mL) ^ 2 := by positivity
    have e : Lq - QL = (Lq + nL * (Lmu - mL) ^ 2 - QL) - nL * (Lmu - mL) ^ 2 := by ring
    rw [e]
    have := abs_sub (Lq + nL * (Lmu - mL) ^ 2 - QL) (nL * (Lmu - mL) ^ 2)
    rw [abs_of_nonneg hsq0] at this
    linarith
  have hqR : |Rq - QR| ≤ F.u * (Kr + 3 + 2 * kr) * QR + 2 * ((D : ℝ) + 1) * V * F.u * (nR * (hi - lo))
      + (2 * V + 6 * (hi - lo)) * F.u * (kr * (nR * (hi - lo)))
      + nR * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * kr * ((D : ℝ) + kr + 2)) * (F.u ^ 2 * V ^ 2)
            + (4 + 20 * kr + 30 * kr ^ 2) * (F.η * (1 + V ^ 2))) + nR * C ^ 2 := by
    have h0 := hER mR hmR1 hmR2
    obtain ⟨b0, b1⟩ := hBR mR hmR1 hmR2
    obtain ⟨i0, i1⟩ := hIR mR hmR1 hmR2
    have hb : 2 * ((D : ℝ) + 1) * V * F.u * BR mR ≤ 2 * ((D : ℝ) + 1) * V * F.u * (nR * (hi - lo)) :=
      mul_le_mul_of_nonneg_left b1 (by positivity)
    have hi' : (2 * V + 6 * (hi - lo)) * F.u * IR mR
        ≤ (2 * V + 6 * (hi - lo)) * F.u * (kr * (nR * (hi - lo))) :=
      mul_le_mul_of_nonneg_left i1 (by positivity)
    have hsq : nR * (Rmu - mR) ^ 2 ≤ nR * C ^ 2 := by
      have : (Rmu - mR) ^ 2 ≤ C ^ 2 := by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hcR 2
      exact mul_le_mul_of_nonneg_left this (by linarith)
    have hsq0 : 0 ≤ nR * (Rmu - mR) ^ 2 := by positivity
    have e : Rq - QR = (Rq + nR * (Rmu - mR) ^ 2 - QR) - nR * (Rmu - mR) ^ 2 := by ring
    rw [e]
    have := abs_sub (Rq + nR * (Rmu - mR) ^ 2 - QR) (nR * (Rmu - mR) ^ 2)
    rw [abs_of_nonneg hsq0] at this
    linarith
  -- the three scalar pieces
  have hη1 : F.η ≤ 1 / 256 := by
    have : 0 ≤ kr * F.η := mul_nonneg hk hη
    linarith
  have hR2k0 : 0 ≤ (16 * ((D : ℝ) + 3) ^ 2 + 1500 * kr * ((D : ℝ) + kr + 2)) * (F.u ^ 2 * V ^ 2)
      + (4 + 20 * kr + 30 * kr ^ 2) * (F.η * (1 + V ^ 2)) := by positivity
  have tq := w_merge_Lq_abs F.u F.η V (hi - lo) D Kr kr nL nR QL QR Lq Rq mL mR Lmu Rmu C _
    hu0 hu hη hη1 hV0 hR0 hRV hD0 (by linarith) hk hnL1 hnR1 hQL0 hQR0 hQLV hQRV hC0 hR2k0
    hcL hcR hmm hqL hqR
  have hmvc : |mL + (mR - mL) * (nR / (nL + nR)) - c| ≤ hi - lo := by
    rw [abs_le]; constructor <;> linarith [hc.1, hc.2]
  have tμ := w_merge_Lmu F.u F.η V (hi - lo) (nL + nR) (nR / (nL + nR)) mL mR Lmu Rmu c C
    hu0 hu hη hV0 hR0 hn0 hp0 hp1 hC0 hcL hcR hmLV hmRV hmm hmvc
  have tr := w_rest_step_abs F.u F.η V (hi - lo) D Kr kr C hu0 hu hη hηk hV0 hR0 hRV hD0 hKr hk
    hdep hC
  have tv := wvar_step Kr kr kr (kr + 1) QL QR ((mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))
    hK2 (by linarith) (by linarith) (by linarith) hQL0 hQR0 (mul_nonneg (mul_self_nonneg _) hK0)
  have tv' := mul_le_mul_of_nonneg_left tv hu0
  have tr' := mul_le_mul_of_nonneg_left tr hn0.le
  have hBLc := (hBL c hc.1 hc.2).1
  have hBRc := (hBR c hc.1 hc.2).1
  linarith [hstep, tq, tμ, tr', tv', hELc, hERc]

theorem w_bdev_nonneg (c : ℝ) : ∀ t : Tree ℝ, 0 ≤ bdev c t := by
  intro t
  induction t with
  | leaf b => simp only [bdev]; positivity
  | node l r ihl ihr => simp only [bdev]; linarith

theorem w_idev_nonneg (c : ℝ) : ∀ t : Tree ℝ, 0 ≤ idev c t := by
  intro t
  induction t with
  | leaf b => simp [idev]
  | node l r ihl ihr =>
    simp only [idev]
    have : 0 ≤ ((l.flat ++ r.flat).length : ℝ) * |amean (l.flat ++ r.flat) - c| := by positivity
    linarith

-- The sum-of-squares invariant along the whole tree, in closed form: at depth k, for every centre
-- c within the data's range, the summary is within u·(K + 3 + 2k)·Q + 2(D + 1)·V·u·bdev
-- + (2V + 6R)·u·idev + n·R2(k).
set_option maxHeartbeats 4000000 in
theorem w_tree_E (F : Rounding) (D kmax : ℕ) (Kr V lo hi : ℝ) (hu : F.u ≤ 1 / 256)
    (hηk : ((kmax : ℝ) + 1) * F.η ≤ F.u) (hdep : ((kmax : ℝ) + D + 1) * F.u ≤ 1 / 16)
    (hRV : hi - lo ≤ 2 * V) (hV : 0 ≤ V) (hKD : (D : ℝ) ≤ Kr) (hK2 : 2 ≤ Kr)
    (hKr : Kr ≤ (D : ℝ) + 2) :
    ∀ (t : Tree ℝ) (st : State_a), Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi) → (∀ x ∈ t.flat, |x| ≤ V) →
      ∀ k : ℕ, t.depth ≤ k → k ≤ kmax → ∀ c, lo ≤ c → c ≤ hi →
      |st.q + st.n * (st.mu - c) ^ 2 - (t.flat.map fun x => (x - c) ^ 2).sum| ≤
        F.u * (Kr + 3 + 2 * (k : ℝ)) * (t.flat.map fun x => (x - amean t.flat) ^ 2).sum
          + 2 * ((D : ℝ) + 1) * V * F.u * bdev c t + (2 * V + 6 * (hi - lo)) * F.u * idev c t
          + (t.flat.length : ℝ) * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * (k : ℝ) * ((D : ℝ) + (k : ℝ) + 2))
              * (F.u ^ 2 * V ^ 2) + (4 + 20 * (k : ℝ) + 30 * (k : ℝ) ^ 2) * (F.η * (1 + V ^ 2))) := by
  have hu0 := F.hu
  have hη := F.hη
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hkm0 : (0:ℝ) ≤ kmax := Nat.cast_nonneg kmax
  have hηu : F.η ≤ F.u := by
    have := mul_nonneg hkm0 hη
    linarith
  have hη1 : F.η ≤ 1 / 256 := by linarith
  intro t
  induction t with
  | leaf A =>
    intro st h hne hx hV' k _ hk c hc1 hc2
    cases h with
    | leaf h =>
      have hA : A ≠ [] := hne A (by simp [Tree.leaves])
      simp only [Tree.flat, bdev, idev] at hx hV' ⊢
      have hk0 : (0:ℝ) ≤ k := Nat.cast_nonneg k
      have hDu : ((D : ℝ) + 1) * F.u ≤ 1 / 16 := by
        have := mul_nonneg hkm0 hu0
        linarith
      obtain ⟨hn, hE⟩ := w_block_E F D A st hA h V lo hi c Kr k hV' hx ⟨hc1, hc2⟩ hRV hu hη1 hDu
        hKD hk0
      have hn0 : (0:ℝ) ≤ A.length := Nat.cast_nonneg _
      have hU : 0 ≤ F.u ^ 2 * V ^ 2 := by positivity
      have hZ : 0 ≤ F.η * (1 + V ^ 2) := by positivity
      have h1 : 0 ≤ (A.length : ℝ) * ((1500 * (k : ℝ) * ((D : ℝ) + (k : ℝ) + 2)) * (F.u ^ 2 * V ^ 2)) := by
        positivity
      have h2 : 0 ≤ (A.length : ℝ) * ((20 * (k : ℝ) + 30 * (k : ℝ) ^ 2) * (F.η * (1 + V ^ 2))) := by
        positivity
      have h3 : 0 ≤ (2 * V + 6 * (hi - lo)) * F.u * 0 := by simp
      linarith
  | node l r ihl ihr =>
    intro st h hne hx hV' k hk hkm c hc1 hc2
    cases h with
    | @node _ _ sa sc _ hL hR hm =>
      simp only [Tree.depth] at hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have hl1 := le_max_left l.depth r.depth
      have hr1 := le_max_right l.depth r.depth
      have hneL : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hneR : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hxL : ∀ x ∈ l.flat, lo ≤ x ∧ x ≤ hi := fun x hx' => hx x (by simp [Tree.flat, hx'])
      have hxR : ∀ x ∈ r.flat, lo ≤ x ∧ x ≤ hi := fun x hx' => hx x (by simp [Tree.flat, hx'])
      have hVL : ∀ x ∈ l.flat, |x| ≤ V := fun x hx' => hV' x (by simp [Tree.flat, hx'])
      have hVR : ∀ x ∈ r.flat, |x| ≤ V := fun x hx' => hV' x (by simp [Tree.flat, hx'])
      have hk'm : k' ≤ kmax := by omega
      have hkm' : ((k' : ℝ) + 1) ≤ kmax := by exact_mod_cast hkm
      -- the children's means (wmean_tree) and counts
      have hdepm : ((kmax : ℝ) + D + 1) * F.u ≤ 1 / 16 := hdep
      obtain ⟨hnL, hμL⟩ := wmean_tree F D kmax V hu hηu hV hdepm l sa hL hneL hVL k' (by omega) hk'm
      obtain ⟨hnR, hμR⟩ := wmean_tree F D kmax V hu hηu hV hdepm r sc hR hneR hVR k' (by omega) hk'm
      have hk'0 : (0:ℝ) ≤ k' := Nat.cast_nonneg k'
      have hR0 : 0 ≤ hi - lo := by linarith
      have hηk' : ((k' : ℝ) + 2) * F.η ≤ F.u := by
        have := mul_le_mul_of_nonneg_right (show ((k' : ℝ) + 2) ≤ (kmax : ℝ) + 1 by linarith) hη
        linarith
      have hdep' : ((k' : ℝ) + 1 + (D : ℝ) + 1) * F.u ≤ 1 / 16 := by
        have := mul_le_mul_of_nonneg_right (show ((k' : ℝ) + 1 + (D : ℝ) + 1) ≤ (kmax : ℝ) + D + 1 by linarith) hu0
        linarith
      have hBL : ∀ c', lo ≤ c' → c' ≤ hi →
          0 ≤ bdev c' l ∧ bdev c' l ≤ (l.flat.length : ℝ) * (hi - lo) :=
        fun c' h1 h2 => ⟨w_bdev_nonneg c' l, w_bdev_le lo hi c' ⟨h1, h2⟩ l hneL hxL⟩
      have hBR : ∀ c', lo ≤ c' → c' ≤ hi →
          0 ≤ bdev c' r ∧ bdev c' r ≤ (r.flat.length : ℝ) * (hi - lo) :=
        fun c' h1 h2 => ⟨w_bdev_nonneg c' r, w_bdev_le lo hi c' ⟨h1, h2⟩ r hneR hxR⟩
      have hIL : ∀ c', lo ≤ c' → c' ≤ hi →
          0 ≤ idev c' l ∧ idev c' l ≤ (k' : ℝ) * ((l.flat.length : ℝ) * (hi - lo)) := by
        intro c' h1 h2
        refine ⟨w_idev_nonneg c' l, ?_⟩
        have h3 := w_idev_le lo hi c' ⟨h1, h2⟩ l hneL hxL
        have h4 : (l.depth : ℝ) ≤ k' := by exact_mod_cast (by omega : l.depth ≤ k')
        have h5 : (l.depth : ℝ) * (l.flat.length : ℝ) * (hi - lo) ≤ (k' : ℝ) * (l.flat.length : ℝ) * (hi - lo) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h4 (Nat.cast_nonneg _)) hR0
        linarith
      have hIR : ∀ c', lo ≤ c' → c' ≤ hi →
          0 ≤ idev c' r ∧ idev c' r ≤ (k' : ℝ) * ((r.flat.length : ℝ) * (hi - lo)) := by
        intro c' h1 h2
        refine ⟨w_idev_nonneg c' r, ?_⟩
        have h3 := w_idev_le lo hi c' ⟨h1, h2⟩ r hneR hxR
        have h4 : (r.depth : ℝ) ≤ k' := by exact_mod_cast (by omega : r.depth ≤ k')
        have h5 : (r.depth : ℝ) * (r.flat.length : ℝ) * (hi - lo) ≤ (k' : ℝ) * (r.flat.length : ℝ) * (hi - lo) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h4 (Nat.cast_nonneg _)) hR0
        linarith
      have hEL := fun c' (h1 : lo ≤ c') (h2 : c' ≤ hi) =>
        ihl sa hL hneL hxL hVL k' (by omega) hk'm c' h1 h2
      have hER := fun c' (h1 : lo ≤ c') (h2 : c' ≤ hi) =>
        ihr sc hR hneR hxR hVR k' (by omega) hk'm c' h1 h2
      have hlne := Tree.flat_ne_nil hneL
      have hrne := Tree.flat_ne_nil hneR
      obtain ⟨-, hE⟩ := w_merge_E F D Kr (k' : ℝ) V lo hi c _ sa sc st l.flat r.flat
        (fun c' => bdev c' l) (fun c' => bdev c' r) (fun c' => idev c' l) (fun c' => idev c' r)
        hlne hrne hm hnL hnR hμL hμR hxL hxR hVL hVR ⟨hc1, hc2⟩ hRV hu hηk' hdep' hKD hK2 hKr hk'0
        rfl hBL hBR hIL hIR hEL hER
      simp only [Tree.flat, bdev, idev]
      push_cast
      linarith

-- The last step, per element: from the root's invariant at c = mean (a = q/n, A = Q/n, b = bdev/n,
-- i = idev/n), the mean's error and the division's rounding, to the statement's bound, given the
-- two budget inequalities.
set_option maxHeartbeats 4000000 in
theorem w_final_scalar (u η n Dr dr K V R A b i a μ m w δ e : ℝ)
    (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hη : 0 ≤ η) (hdη : (dr + 1) * η ≤ u) (hn1 : 1 ≤ n)
    (hdn : dr + 1 ≤ n) (hDr : 0 ≤ Dr) (hdr : 0 ≤ dr) (hK0 : 0 ≤ K) (hKr : K ≤ Dr + 2) (hV : 0 ≤ V)
    (hR0 : 0 ≤ R) (hRV : R ≤ 2 * V) (hA0 : 0 ≤ A) (hA : A ≤ V ^ 2) (hb0 : 0 ≤ b) (hb : b ≤ R)
    (hi0 : 0 ≤ i) (hi : i ≤ dr * R)
    (hT : |a + (μ - m) ^ 2 - A| ≤ u * (K + 3 + 2 * dr) * A + 2 * (Dr + 1) * V * u * b
      + (2 * V + 6 * R) * u * i
      + ((16 * (Dr + 3) ^ 2 + 1500 * dr * (Dr + dr + 2)) * (u ^ 2 * V ^ 2)
        + (4 + 20 * dr + 30 * dr ^ 2) * (η * (1 + V ^ 2))))
    (hμ : |μ - m| ≤ 2 * (Dr + 1 + 8 * dr) * u * V + 12 * (dr + 1) * η * (1 + V))
    (hw : w = a * (1 + δ) + e) (hδ : |δ| ≤ u) (he : |e| ≤ η)
    (hbudU : (1 + u) * (16 * (Dr + 3) ^ 2 + 1500 * dr * (Dr + dr + 2))
      + (K + 3 + 2 * dr + 4 * (Dr + 1) + 28 * dr) + (1 + u) * (8 * (Dr + 1 + 8 * dr) ^ 2)
      ≤ 144 * (dr + 1) ^ 3 * (Dr + dr + 2) ^ 2) :
    |w - A| ≤ u * ((K + 2 * dr + 4) * A + (2 * (Dr + 1) * V * b + (2 * V + 6 * R) * i))
      + 144 * (dr + 1) ^ 3 * (Dr + dr + 2) ^ 2 * u ^ 2 * V * V
      + 8 * (n + dr) ^ 2 * η + 8 * (n + dr) ^ 2 * η * V * V := by
  set Cm := 2 * (Dr + 1 + 8 * dr) * u * V + 12 * (dr + 1) * η * (1 + V) with hCm
  set R2 := (16 * (Dr + 3) ^ 2 + 1500 * dr * (Dr + dr + 2)) * (u ^ 2 * V ^ 2)
      + (4 + 20 * dr + 30 * dr ^ 2) * (η * (1 + V ^ 2)) with hR2
  set Tp := u * (K + 3 + 2 * dr) * A + 2 * (Dr + 1) * V * u * b + (2 * V + 6 * R) * u * i + R2
    with hTp
  have hCm0 : 0 ≤ Cm := le_trans (abs_nonneg _) hμ
  have hsq : (μ - m) ^ 2 ≤ Cm ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hμ 2
  have hsq0 : 0 ≤ (μ - m) ^ 2 := sq_nonneg _
  have h1 : |a - A| ≤ Tp + Cm ^ 2 := by
    have e1 : a - A = (a + (μ - m) ^ 2 - A) - (μ - m) ^ 2 := by ring
    rw [e1]
    have := abs_sub (a + (μ - m) ^ 2 - A) ((μ - m) ^ 2)
    rw [abs_of_nonneg hsq0] at this
    linarith
  have h2 : |a| ≤ A + |a - A| := by
    have := abs_add_le (a - A) A
    rw [abs_of_nonneg hA0] at this
    have e2 : a - A + A = a := by ring
    rw [e2] at this
    linarith
  have h3 : |w - A| ≤ |a - A| + u * |a| + η := by
    rw [hw]
    have e3 : a * (1 + δ) + e - A = (a - A) + a * δ + e := by ring
    rw [e3]
    have h4 := abs_add_le ((a - A) + a * δ) e
    have h5 := abs_add_le (a - A) (a * δ)
    have h6 : |a * δ| ≤ |a| * u := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left hδ (abs_nonneg _)
    linarith
  have hT0 : 0 ≤ Tp + Cm ^ 2 := le_trans (abs_nonneg _) h1
  have h7 : |w - A| ≤ (1 + u) * (Tp + Cm ^ 2) + u * A + η := by
    have h8 : u * |a| ≤ u * (A + |a - A|) := mul_le_mul_of_nonneg_left h2 hu0
    have h9 : u * |a - A| ≤ u * (Tp + Cm ^ 2) := mul_le_mul_of_nonneg_left h1 hu0
    linarith
  -- the second order: u·(Tp's first order), (1 + u)·R2, (1 + u)·Cm², η
  have hU2 : 0 ≤ u ^ 2 * V ^ 2 := by positivity
  have hZ : 0 ≤ η * (1 + V ^ 2) := by positivity
  have k1 : u * (u * (K + 3 + 2 * dr) * A) ≤ (K + 3 + 2 * dr) * (u ^ 2 * V ^ 2) := by
    have := mul_le_mul_of_nonneg_left hA (by positivity : (0:ℝ) ≤ u ^ 2 * (K + 3 + 2 * dr))
    linarith
  have k2 : u * (2 * (Dr + 1) * V * u * b) ≤ 4 * (Dr + 1) * (u ^ 2 * V ^ 2) := by
    have hbV : b ≤ 2 * V := le_trans hb hRV
    have := mul_le_mul_of_nonneg_left hbV (by positivity : (0:ℝ) ≤ 2 * (Dr + 1) * V * u ^ 2)
    linarith
  have k3 : u * ((2 * V + 6 * R) * u * i) ≤ 28 * dr * (u ^ 2 * V ^ 2) := by
    have hiV : i ≤ dr * (2 * V) := le_trans hi (mul_le_mul_of_nonneg_left hRV hdr)
    have hRR : 2 * V + 6 * R ≤ 14 * V := by linarith
    have := mul_le_mul hRR hiV (by positivity) (by positivity)
    have h10 := mul_le_mul_of_nonneg_left this (by positivity : (0:ℝ) ≤ u ^ 2)
    linarith
  have kC : Cm ^ 2 ≤ 8 * (Dr + 1 + 8 * dr) ^ 2 * (u ^ 2 * V ^ 2)
      + 288 * (dr + 1) ^ 2 * (η ^ 2 * (1 + V) ^ 2) := by
    rw [hCm]
    linarith [sq_nonneg (2 * (Dr + 1 + 8 * dr) * u * V - 12 * (dr + 1) * η * (1 + V))]
  -- the η² term against η·(1 + V²)
  have kη : 288 * (dr + 1) ^ 2 * (η ^ 2 * (1 + V) ^ 2) ≤ (9 / 4) * (dr + 1) * (η * (1 + V ^ 2)) := by
    have h11 : (dr + 1) * η ≤ 1 / 256 := by linarith
    have h12 : (1 + V) ^ 2 ≤ 2 * (1 + V ^ 2) := by linarith [sq_nonneg (V - 1)]
    have h13 : (dr + 1) ^ 2 * η ^ 2 ≤ (dr + 1) * η * (1 / 256) := by
      have := mul_le_mul_of_nonneg_left h11 (by positivity : (0:ℝ) ≤ (dr + 1) * η)
      linarith
    have h14 := mul_le_mul h13 h12 (by positivity) (by positivity)
    linarith
  -- the budgets
  have hUb := mul_le_mul_of_nonneg_right hbudU hU2
  have hZb : (1 + u) * (4 + 20 * dr + 30 * dr ^ 2) + (1 + u) * ((9 / 4) * (dr + 1)) + 1
      ≤ 8 * (n + dr) ^ 2 := by
    have h15 : 2 * dr + 1 ≤ n + dr := by linarith
    have h16 : (2 * dr + 1) ^ 2 ≤ (n + dr) ^ 2 := pow_le_pow_left₀ (by positivity) h15 2
    have h17 := mul_le_mul_of_nonneg_right hu (sq_nonneg dr)
    have h18 := mul_le_mul_of_nonneg_right hu hdr
    have h19 := sq_nonneg dr
    linarith
  have hZb' := mul_le_mul_of_nonneg_right hZb hZ
  have hu1 : 0 ≤ 1 + u := by linarith
  have k5 := mul_le_mul_of_nonneg_left kC hu1
  have k6 := mul_le_mul_of_nonneg_left kη hu1
  have hηZ : η ≤ η * (1 + V ^ 2) := by
    have := mul_nonneg hη (sq_nonneg V)
    linarith
  have eV : 144 * (dr + 1) ^ 3 * (Dr + dr + 2) ^ 2 * u ^ 2 * V * V
      = 144 * (dr + 1) ^ 3 * (Dr + dr + 2) ^ 2 * (u ^ 2 * V ^ 2) := by ring
  have eZ : 8 * (n + dr) ^ 2 * η + 8 * (n + dr) ^ 2 * η * V * V = 8 * (n + dr) ^ 2 * (η * (1 + V ^ 2)) := by
    ring
  rw [eV]
  clear_value Tp R2 Cm
  subst hTp hR2 hCm
  linarith [h7, k1, k2, k3, k5, k6, hUb, hZb', hηZ, eZ]

-- The u²V² budget of the last step: R2(d), the first order's own second order and the mean's error
-- squared fit in the statement's 144(d + 1)³(D + d + 2)² (d a natural number).
set_option maxHeartbeats 2000000 in
theorem w_budU (u Dr K : ℝ) (d : ℕ) (hu0 : 0 ≤ u) (hu : u ≤ 1 / 256) (hDr : 0 ≤ Dr)
    (hKr : K ≤ Dr + 2) :
    (1 + u) * (16 * (Dr + 3) ^ 2 + 1500 * (d : ℝ) * (Dr + (d : ℝ) + 2))
      + (K + 3 + 2 * (d : ℝ) + 4 * (Dr + 1) + 28 * (d : ℝ)) + (1 + u) * (8 * (Dr + 1 + 8 * (d : ℝ)) ^ 2)
      ≤ 144 * ((d : ℝ) + 1) ^ 3 * (Dr + (d : ℝ) + 2) ^ 2 := by
  have hD2 := sq_nonneg Dr
  have huD2 : u * Dr ^ 2 ≤ Dr ^ 2 / 256 := by
    have := mul_le_mul_of_nonneg_right hu hD2
    linarith
  have huD : u * Dr ≤ Dr / 256 := by
    have := mul_le_mul_of_nonneg_right hu hDr
    linarith
  rcases Nat.eq_zero_or_pos d with h0 | hpos
  · subst h0
    simp only [Nat.cast_zero]
    linarith
  · have hr1 : (1:ℝ) ≤ d := by exact_mod_cast hpos
    set r : ℝ := (d : ℝ) with hrdef
    have hr0 : 0 ≤ r := by linarith
    -- (r + 1)³ ≥ 4(r + 1) for r ≥ 1
    have hcube : 4 * (r + 1) ≤ (r + 1) ^ 3 := by
      have h1 : 0 ≤ (r + 1) * (r - 1) * (r + 3) := by
        apply mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
      linarith
    have hs2 : 0 ≤ (Dr + r + 2) ^ 2 := sq_nonneg _
    have hR : 144 * (4 * (r + 1)) * (Dr + r + 2) ^ 2 ≤ 144 * (r + 1) ^ 3 * (Dr + r + 2) ^ 2 := by
      have := mul_le_mul_of_nonneg_right hcube hs2
      linarith
    -- monomials
    have m1 : 0 ≤ r * Dr ^ 2 := by positivity
    have m2 : 0 ≤ Dr * r ^ 2 := by positivity
    have m3 : 0 ≤ r ^ 3 := by positivity
    have m4 : 0 ≤ r * Dr := by positivity
    have m5 : 0 ≤ r ^ 2 := by positivity
    have u1 : u * (r * Dr) ≤ r * Dr / 256 := by
      have := mul_le_mul_of_nonneg_right hu m4
      linarith
    have u2 : u * r ^ 2 ≤ r ^ 2 / 256 := by
      have := mul_le_mul_of_nonneg_right hu m5
      linarith
    have u3 : u * r ≤ r / 256 := by
      have := mul_le_mul_of_nonneg_right hu hr0
      linarith
    linarith

-- The last step on the model: the statement, from the tree's invariant at the mean (w_tree_E), the mean's
-- error (wmean_tree), the division's rounding and the two budgets (w_final_scalar, w_budU).
set_option maxHeartbeats 4000000 in
theorem w_final : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (F.u * ((max (D : ℝ) 2 + 2 * (t.depth : ℝ) + 4) * vr X + (2 * ((D : ℝ) + 1) * lmax (X.map abs) * bdev (amean X) t + (2 * lmax (X.map abs) + 6 * (lmax X - lmin X)) * idev (amean X) t) / (X.length : ℝ)) + 144 * ((t.depth : ℝ) + 1) ^ 3 * ((D : ℝ) + (t.depth : ℝ) + 2) ^ 2 * F.u ^ 2 * lmax (X.map abs) * lmax (X.map abs) + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η * lmax (X.map abs) * lmax (X.map abs)) := by
  intro F D lo hi X hX hlh hs hn hnu t ht hne hdep st hst w hw
  obtain ⟨hu256, hue64, hul64, hη100, hηe100⟩ := hs
  have hu0 := F.hu
  have hη := F.hη
  have hue := F.hue
  have hul := F.hul
  have hηe := F.hηe
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hd0 : (0:ℝ) ≤ t.depth := Nat.cast_nonneg _
  -- the row's facts
  have hxV : ∀ x ∈ X, |x| ≤ lmax (X.map abs) := fun x hx => le_lmax (List.mem_map.2 ⟨x, hx, rfl⟩)
  have hxr : ∀ x ∈ X, lmin X ≤ x ∧ x ≤ lmax X := fun x hx => ⟨lmin_le hx, le_lmax hx⟩
  obtain ⟨x0, hx0⟩ := List.exists_mem_of_ne_nil X hX
  have hV0 : 0 ≤ lmax (X.map abs) := le_trans (abs_nonneg _) (hxV x0 hx0)
  have hRV : lmax X - lmin X ≤ 2 * lmax (X.map abs) := by
    have h1 := hxV (lmax X) (lmax_mem hX)
    have h2 := hxV (lmin X) (lmin_mem hX)
    have h3 := le_abs_self (lmax X)
    have h4 := neg_abs_le (lmin X)
    linarith
  have hR0 : 0 ≤ lmax X - lmin X := by linarith [(hxr x0 hx0).1, (hxr x0 hx0).2]
  have hmr := w_amean_range X hX (lmin X) (lmax X) hxr
  have hlen := w_len_depth t hne
  rw [ht] at hlen
  have hn1 : (1:ℝ) ≤ X.length := by exact_mod_cast List.length_pos_iff.mpr hX
  have hnpos : (0:ℝ) < X.length := by linarith
  have hdn : (t.depth : ℝ) + 1 ≤ X.length := by exact_mod_cast hlen
  have hnη : (X.length : ℝ) * F.η ≤ F.u := by
    have := mul_nonneg hnpos.le hηe
    linarith
  have hdη : ((t.depth : ℝ) + 1) * F.η ≤ F.u := by
    have := mul_le_mul_of_nonneg_right hdn hη
    linarith
  have hηu : F.η ≤ F.u := by
    have := mul_nonneg hd0 hη
    linarith
  have hdepu : ((t.depth : ℝ) + D + 1) * F.u ≤ 1 / 16 := by
    have h1 : 0 ≤ ((t.depth : ℝ) + D + 1) * (F.ue + F.ul) := by positivity
    linarith
  have hKr : max (D : ℝ) 2 ≤ (D : ℝ) + 2 := max_le (by linarith) (by linarith)
  -- the tree's invariant at the mean, and the mean's error
  have hxrt : ∀ x ∈ t.flat, lmin X ≤ x ∧ x ≤ lmax X := by rw [ht]; exact hxr
  have hxVt : ∀ x ∈ t.flat, |x| ≤ lmax (X.map abs) := by rw [ht]; exact hxV
  have hT := w_tree_E F D t.depth (max (D : ℝ) 2) (lmax (X.map abs)) (lmin X) (lmax X) hu256 hdη
    hdepu hRV hV0 (le_max_left _ _) (le_max_right _ _) hKr t st hst hne hxrt hxVt t.depth le_rfl le_rfl
    (amean X) hmr.1 hmr.2
  obtain ⟨hstn, hμ⟩ := wmean_tree F D t.depth (lmax (X.map abs)) hu256 hηu hV0 hdepu t st hst hne
    hxVt t.depth le_rfl le_rfl
  rw [ht] at hT hstn hμ
  rw [hstn] at hT
  -- the output's rounding
  obtain ⟨r1, ⟨δ, e, hδ, he, hr1, -⟩, hwr⟩ := hw
  rw [hwr]
  rw [hstn] at hr1
  -- the bounds of bdev, idev and Q
  have hB0 := w_bdev_nonneg (amean X) t
  have hB := w_bdev_le (lmin X) (lmax X) (amean X) hmr t hne hxrt
  have hI0 := w_idev_nonneg (amean X) t
  have hI := w_idev_le (lmin X) (lmax X) (amean X) hmr t hne hxrt
  rw [ht] at hB hI
  have hQ0 : 0 ≤ (X.map fun x => (x - amean X) ^ 2).sum :=
    map_sum_nonneg (fun x => (x - amean X) ^ 2) (fun x => sq_nonneg _) X
  have hQ := w_Q_le X hX (lmax (X.map abs)) hxV
  set n : ℝ := (X.length : ℝ) with hndef
  set V := lmax (X.map abs) with hVdef
  set R := lmax X - lmin X with hRdef
  set Q := (X.map fun x => (x - amean X) ^ 2).sum with hQdef
  set B := bdev (amean X) t with hBdef
  set I := idev (amean X) t with hIdef
  set d : ℝ := (t.depth : ℝ) with hddef
  have hn0 : n ≠ 0 := ne_of_gt hnpos
  -- per element
  have hT' : |st.q / n + (st.mu - amean X) ^ 2 - Q / n| ≤
      F.u * (max (D : ℝ) 2 + 3 + 2 * d) * (Q / n) + 2 * ((D : ℝ) + 1) * V * F.u * (B / n)
        + (2 * V + 6 * R) * F.u * (I / n)
        + ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * d * ((D : ℝ) + d + 2)) * (F.u ^ 2 * V ^ 2)
          + (4 + 20 * d + 30 * d ^ 2) * (F.η * (1 + V ^ 2))) := by
    have e1 : st.q / n + (st.mu - amean X) ^ 2 - Q / n = (st.q + n * (st.mu - amean X) ^ 2 - Q) / n := by
      rw [sub_div, add_div, mul_div_cancel_left₀ _ hn0]
    rw [e1, abs_div, abs_of_pos hnpos, div_le_iff₀ hnpos]
    have e2 : (F.u * (max (D : ℝ) 2 + 3 + 2 * d) * (Q / n) + 2 * ((D : ℝ) + 1) * V * F.u * (B / n)
        + (2 * V + 6 * R) * F.u * (I / n)
        + ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * d * ((D : ℝ) + d + 2)) * (F.u ^ 2 * V ^ 2)
          + (4 + 20 * d + 30 * d ^ 2) * (F.η * (1 + V ^ 2)))) * n
        = F.u * (max (D : ℝ) 2 + 3 + 2 * d) * Q + 2 * ((D : ℝ) + 1) * V * F.u * B
          + (2 * V + 6 * R) * F.u * I
          + n * ((16 * ((D : ℝ) + 3) ^ 2 + 1500 * d * ((D : ℝ) + d + 2)) * (F.u ^ 2 * V ^ 2)
            + (4 + 20 * d + 30 * d ^ 2) * (F.η * (1 + V ^ 2))) := by
      field_simp <;> ring
    rw [e2]
    exact hT
  have hA : Q / n ≤ V ^ 2 := by rw [div_le_iff₀ hnpos]; linarith
  have hA0 : 0 ≤ Q / n := div_nonneg hQ0 hnpos.le
  have hb : B / n ≤ R := by rw [div_le_iff₀ hnpos]; linarith
  have hb0 : 0 ≤ B / n := div_nonneg hB0 hnpos.le
  have hi : I / n ≤ d * R := by
    rw [div_le_iff₀ hnpos]
    have : d * n * R = d * R * n := by ring
    linarith
  have hi0 : 0 ≤ I / n := div_nonneg hI0 hnpos.le
  have hbud := w_budU F.u (D : ℝ) (max (D : ℝ) 2) t.depth hu0 hu256 hD0 hKr
  have key := w_final_scalar F.u F.η n (D : ℝ) d (max (D : ℝ) 2) V R (Q / n) (B / n) (I / n)
    (st.q / n) st.mu (amean X) r1 δ e hu0 hu256 hη hdη hn1 hdn hD0 hd0 (le_trans (by norm_num) (le_max_right _ _)) hKr hV0 hR0 hRV hA0 hA hb0 hb hi0 hi hT' hμ hr1 hδ he hbud
  have hvr : vr X = Q / n := by
    rw [hQdef, hndef]; unfold vr amean; rfl
  rw [hvr]
  have e3 : 2 * ((D : ℝ) + 1) * V * (B / n) + (2 * V + 6 * R) * (I / n)
      = (2 * ((D : ℝ) + 1) * V * B + (2 * V + 6 * R) * I) / n := by
    field_simp <;> ring
  rw [e3] at key
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (F.u * ((max (D : ℝ) 2 + 2 * (t.depth : ℝ) + 4) * vr X + (2 * ((D : ℝ) + 1) * lmax (X.map abs) * bdev (amean X) t + (2 * lmax (X.map abs) + 6 * (lmax X - lmin X)) * idev (amean X) t) / (X.length : ℝ)) + 144 * ((t.depth : ℝ) + 1) ^ 3 * ((D : ℝ) + (t.depth : ℝ) + 2) ^ 2 * F.u ^ 2 * lmax (X.map abs) * lmax (X.map abs) + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η * lmax (X.map abs) * lmax (X.map abs)) := by
  exact w_final

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.VarianceWelford
