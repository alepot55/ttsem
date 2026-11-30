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


-- The block's local bounds: its mean within the sum's D levels and the division, its sum of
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
