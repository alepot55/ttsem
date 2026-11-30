-- PARTIAL, NOT A PROOF of the statement (night of 29-30 Nov 2026, by hand, no model): compiles;
-- `fo_upper_from_below` (log Ẑ − log Z ≥ −B for every run) is proved; `fo_upper_from_above`
-- (log Ẑ − log Z ≤ B) ends in a sorry, so fp_bound is not proved. Judge: not run (a sorry).
import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- Hand-written (night of 29-30 Nov 2026), no model. The direction from below is proved for every
-- run; the direction from above is still open (its theorem ends in a sorry, see the notes there).

theorem jensen_aux (m u c : ℝ) : ∀ X : List ℝ,
    Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum
      + u * (X.map fun x => Real.exp x * (m - x)).sum - c * (X.map Real.exp).sum)
      ≤ (X.map fun x => Real.exp ((x - m) * (1 - u))).sum := by
  intro X
  induction X with
  | nil => simp
  | cons a X ih =>
    simp only [List.map_cons, List.sum_cons]
    have h : Real.exp (-m) * Real.exp c * (Real.exp a * (1 + u * (m - a) - c))
        ≤ Real.exp ((a - m) * (1 - u)) := by
      have e : Real.exp ((a - m) * (1 - u))
          = Real.exp (-m) * Real.exp c * (Real.exp a * Real.exp (u * (m - a) - c)) := by
        rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
      rw [e]
      have := Real.add_one_le_exp (u * (m - a) - c)
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      linarith
    have e2 : Real.exp (-m) * Real.exp c * (Real.exp a + (X.map Real.exp).sum
        + u * (Real.exp a * (m - a) + (X.map fun x => Real.exp x * (m - x)).sum)
        - c * (Real.exp a + (X.map Real.exp).sum))
        = Real.exp (-m) * Real.exp c * (Real.exp a * (1 + u * (m - a) - c))
          + Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum
            + u * (X.map fun x => Real.exp x * (m - x)).sum - c * (X.map Real.exp).sum) := by
      ring
    rw [e2]
    exact add_le_add h ih

theorem leaf_lb2 (m u K c : ℝ) (X : List ℝ) :
    Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum * (1 + K - c)
      - u * (X.map fun x => Real.exp x * (m - x)).sum)
      ≤ Real.exp K * (X.map fun x => Real.exp ((x - m) * (1 + u))).sum := by
  have h := jensen_aux m (-u) (c - K) X
  have e1 : (X.map fun x => Real.exp ((x - m) * (1 - -u)))
      = (X.map fun x => Real.exp ((x - m) * (1 + u))) := by
    congr 1; funext x; rw [sub_neg_eq_add]
  rw [e1] at h
  have ec : Real.exp c = Real.exp K * Real.exp (c - K) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : Real.exp (-m) * Real.exp c * ((X.map Real.exp).sum * (1 + K - c)
      - u * (X.map fun x => Real.exp x * (m - x)).sum)
      = Real.exp K * (Real.exp (-m) * Real.exp (c - K) * ((X.map Real.exp).sum
      + -u * (X.map fun x => Real.exp x * (m - x)).sum - (c - K) * (X.map Real.exp).sum)) := by
    rw [ec]; ring
  rw [e2]
  exact mul_le_mul_of_nonneg_left h (Real.exp_pos K).le

theorem T_shift (a m : ℝ) (X : List ℝ) :
    (X.map fun x => Real.exp x * (m - x)).sum
      = (X.map fun x => Real.exp x * (a - x)).sum + (m - a) * (X.map Real.exp).sum := by
  induction X with
  | nil => simp
  | cons y X ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    ring

theorem esum_nonneg (X : List ℝ) : 0 ≤ (X.map Real.exp).sum :=
  List.sum_nonneg fun x hx => by
    simp only [List.mem_map] at hx
    obtain ⟨y, _, rfl⟩ := hx
    exact (Real.exp_pos y).le

theorem dmass_succ : ∀ (t : Discovery.Tree ℝ) (k : ℕ),
    dmass t (k + 1) = dmass t k + (t.flat.map Real.exp).sum := by
  intro t
  induction t with
  | leaf b =>
    intro k
    simp only [dmass, Tree.flat]
    push_cast
    ring
  | node l r ihl ihr =>
    intro k
    simp only [dmass, Tree.flat, List.map_append, List.sum_append]
    rw [ihl (k + 1), ihr (k + 1)]
    ring

theorem dmass_nonneg : ∀ (t : Discovery.Tree ℝ) (k : ℕ), 0 ≤ dmass t k := by
  intro t
  induction t with
  | leaf b =>
    intro k
    simp only [dmass]
    exact mul_nonneg (Nat.cast_nonneg k) (esum_nonneg b)
  | node l r ihl ihr =>
    intro k
    simp only [dmass]
    exact add_nonneg (ihl _) (ihr _)

theorem dmass_le : ∀ (t : Discovery.Tree ℝ) (k : ℕ),
    dmass t k ≤ ((t.depth : ℝ) + k) * (t.flat.map Real.exp).sum := by
  intro t
  induction t with
  | leaf b =>
    intro k
    simp [dmass, Tree.depth, Tree.flat]
  | node l r ihl ihr =>
    intro k
    have hl := ihl (k + 1)
    have hr := ihr (k + 1)
    have El := esum_nonneg l.flat
    have Er := esum_nonneg r.flat
    have hdl : (l.depth : ℝ) ≤ max (l.depth : ℝ) (r.depth : ℝ) := le_max_left _ _
    have hdr : (r.depth : ℝ) ≤ max (l.depth : ℝ) (r.depth : ℝ) := le_max_right _ _
    simp only [dmass, Tree.flat, Tree.depth, List.map_append, List.sum_append]
    push_cast at hl hr ⊢
    nlinarith [mul_le_mul_of_nonneg_right hdl El, mul_le_mul_of_nonneg_right hdr Er]

theorem sub_np (F : Discovery.Rounding) {z q : ℝ} (hz : z ≤ 0) (h : F.add z q) :
    z * (1 + F.u) ≤ q ∧ q ≤ z * (1 - F.u) := by
  obtain ⟨δ, hδ, rfl⟩ := h
  have h1 := abs_le.mp hδ
  constructor <;> nlinarith [h1.1, h1.2]

theorem mul_nn (F : Discovery.Rounding) {x v : ℝ} (hx : 0 ≤ x) (h : F.mul x v) :
    (1 - F.u) * x - F.η ≤ v ∧ v ≤ (1 + F.u) * x + F.η := by
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := h
  have h1 := abs_le.mp hδ
  have h2 := abs_le.mp he
  constructor <;> nlinarith [h1.1, h1.2, h2.1, h2.2]

theorem pow_le_lin (u : ℝ) (hu : 0 ≤ u) :
    ∀ k : ℕ, (k : ℝ) * u ≤ 1 / 2 → (1 + u) ^ k ≤ 1 + 2 * k * u := by
  intro k
  induction k with
  | zero => intro _; simp
  | succ k ih =>
    intro hk
    push_cast at hk ⊢
    have h1 : (k : ℝ) * u ≤ 1 / 2 := by nlinarith
    have h2 := ih h1
    rw [pow_succ]
    nlinarith [mul_le_mul_of_nonneg_right h2 (by linarith : (0 : ℝ) ≤ 1 + u),
      mul_le_mul_of_nonneg_right h1 hu]

theorem log_one_sub_lb (u : ℝ) (hu : 0 ≤ u) (hu2 : u ≤ 1 / 2) :
    -u - 2 * u ^ 2 ≤ Real.log (1 - u) := by
  have hpos : (0 : ℝ) < 1 - u := by linarith
  have h := Real.one_sub_inv_le_log_of_pos hpos
  have e : 1 - (1 - u)⁻¹ = -u / (1 - u) := by
    field_simp
    ring
  have h2 : -u - 2 * u ^ 2 ≤ -u / (1 - u) := by
    rw [le_div_iff₀ hpos]
    nlinarith [mul_nonneg (sq_nonneg u) (show (0 : ℝ) ≤ 1 - 2 * u by linarith)]
  linarith

theorem sum_aff (c e : ℝ) (f : ℝ → ℝ) (A : List ℝ) :
    c * (A.map f).sum - (A.length : ℝ) * e = (A.map fun x => f x * c - e).sum := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    rw [← ih]
    ring

/-- Any run on one block. -/
theorem blk_any (F : Discovery.Rounding) (D : ℕ) (A : List ℝ) (hA : A ≠ []) (st : State_a)
    (h : fblock_a F D A st) :
    st.m = lmax A ∧
    (1 - F.u) ^ D * (1 - F.ue - F.ηe) ≤ st.d ∧
    st.d ≤ (1 + F.u) ^ D * ((A.length : ℝ) * (1 + F.ue + F.ηe)) ∧
    (1 - F.u) ^ D * ((1 - F.ue) * (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum
      - (A.length : ℝ) * F.ηe) ≤ st.d := by
  obtain ⟨v_m, v_d, r1, r2, h1, h2, hs, h4, rfl⟩ := h
  subst h1 h2 h4
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hηe := F.hηe
  have hMA : ∀ x ∈ A, x ≤ lmax A := fun x hx => le_lmax hx
  have hterm : ∀ x y, (∃ q1 q2, F.add (x - lmax A) q1 ∧ F.exp q1 q2 ∧ y = q2) →
      (if x ≤ lmax A then max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe)
        else 0) ≤ y ∧
      y ≤ (if x ≤ lmax A then Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe
        else Real.exp ((x - lmax A) * (1 + F.u)) * (1 + F.ue) + F.ηe) := by
    intro x y ⟨q1, q2, hq1, hq2, hy⟩
    subst hy
    obtain ⟨l2, u2, n2⟩ := F.exp_bounds hq2
    obtain ⟨δ, hδ, hq⟩ := hq1
    have hδ' := abs_le.mp hδ
    split_ifs with hx
    · have l1 : (x - lmax A) * (1 + F.u) ≤ q1 := by
        rw [hq]; nlinarith [mul_nonneg (sub_nonneg.mpr hx) (sub_nonneg.mpr hδ'.2)]
      have u1 : q1 ≤ (x - lmax A) * (1 - F.u) := by
        rw [hq]; nlinarith [mul_nonneg (sub_nonneg.mpr hx) (show (0 : ℝ) ≤ δ + F.u by linarith [hδ'.1])]
      have e1 := Real.exp_le_exp.mpr l1
      have e2 := Real.exp_le_exp.mpr u1
      constructor
      · apply max_le n2
        linarith [mul_le_mul_of_nonneg_right e1 (show (0 : ℝ) ≤ 1 - F.ue by linarith)]
      · linarith [mul_le_mul_of_nonneg_right e2 (show (0 : ℝ) ≤ 1 + F.ue by linarith)]
    · have u1 : q1 ≤ (x - lmax A) * (1 + F.u) := by
        push_neg at hx
        rw [hq]; nlinarith [mul_nonneg (sub_nonneg.mpr hx.le) (sub_nonneg.mpr hδ'.2)]
      have e2 := Real.exp_le_exp.mpr u1
      exact ⟨n2, by linarith [mul_le_mul_of_nonneg_right e2 (show (0 : ℝ) ≤ 1 + F.ue by linarith)]⟩
  obtain ⟨blo, bhi⟩ := Discovery.fsum_bounds F D _
    (fun x => if x ≤ lmax A then max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe)
      else 0)
    (fun x => if x ≤ lmax A then Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe
      else Real.exp ((x - lmax A) * (1 + F.u)) * (1 + F.ue) + F.ηe)
    (fun x => by by_cases hx : x ≤ lmax A <;> simp [hx]) hterm A _ hs
  have elo : (A.map fun x => if x ≤ lmax A then
        max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe) else 0)
      = (A.map fun x => max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe)) :=
    List.map_congr_left fun x hx => if_pos (hMA x hx)
  have ehi : (A.map fun x => if x ≤ lmax A then
        Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe
      else Real.exp ((x - lmax A) * (1 + F.u)) * (1 + F.ue) + F.ηe)
      = (A.map fun x => Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe) :=
    List.map_congr_left fun x hx => if_pos (hMA x hx)
  rw [elo] at blo
  rw [ehi] at bhi
  have p1 : (0 : ℝ) ≤ (1 - F.u) ^ D := pow_nonneg (by linarith) D
  -- the term of the maximum
  have hmax : 1 - F.ue - F.ηe
      ≤ (A.map fun x => max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe)).sum := by
    have hmem := List.mem_map_of_mem
      (f := fun x => max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe))
      (lmax_mem hA)
    have := List.single_le_sum (fun y hy => by
      simp only [List.mem_map] at hy
      obtain ⟨z, _, rfl⟩ := hy
      exact le_max_left _ _) _ hmem
    simp only [sub_self, zero_mul, Real.exp_zero, one_mul] at this
    linarith [le_max_right (0 : ℝ) (1 - F.ue - F.ηe)]
  -- the lower bound element by element
  have hsum : (1 - F.ue) * (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum
      - (A.length : ℝ) * F.ηe
      ≤ (A.map fun x => max 0 (Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe)).sum := by
    have e : (1 - F.ue) * (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u))).sum
        - (A.length : ℝ) * F.ηe
        = (A.map fun x => Real.exp ((x - lmax A) * (1 + F.u)) * (1 - F.ue) - F.ηe).sum :=
      sum_aff (1 - F.ue) F.ηe (fun x => Real.exp ((x - lmax A) * (1 + F.u))) A
    rw [e]
    exact List.sum_le_sum fun x _ => le_max_right _ _
  have hup : (A.map fun x => Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe).sum
      ≤ (A.length : ℝ) * (1 + F.ue + F.ηe) := by
    have : ∀ x ∈ A, Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe ≤ 1 + F.ue + F.ηe := by
      intro x hx
      have h0 : (x - lmax A) * (1 - F.u) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (by linarith [hMA x hx]) (by linarith)
      have := Real.exp_le_one_iff.mpr h0
      nlinarith
    calc (A.map fun x => Real.exp ((x - lmax A) * (1 - F.u)) * (1 + F.ue) + F.ηe).sum
        ≤ (A.map fun _ => 1 + F.ue + F.ηe).sum := List.sum_le_sum this
      _ = (A.length : ℝ) * (1 + F.ue + F.ηe) := by simp; ring
  refine ⟨rfl, ?_, ?_, ?_⟩
  · exact le_trans (mul_le_mul_of_nonneg_left hmax p1) blo
  · exact le_trans bhi (mul_le_mul_of_nonneg_left hup (pow_nonneg (by linarith) D))
  · exact le_trans (mul_le_mul_of_nonneg_left hsum p1) blo

theorem small_q (F : Discovery.Rounding) (hs : small F) :
    (1 : ℝ) / 2 ≤ (1 - F.u) * (1 - F.ue - F.ηe) ∧ 0 ≤ 1 - F.ue - F.ηe ∧ F.η ≤ 1 / 64 ∧
      F.ηe ≤ 1 / 64 := by
  obtain ⟨hs1, hs2, -, hs4, hs5⟩ := hs
  have hu := F.hu
  have hue := F.hue
  have hηe := F.hηe
  have h64 : (1 : ℝ) / 2 ^ 100 ≤ 1 / 64 := by norm_num
  have q : 0 ≤ F.u * (F.ue + F.ηe) := mul_nonneg hu (by linarith)
  refine ⟨?_, by linarith, by linarith, by linarith⟩
  have e : (1 - F.u) * (1 - F.ue - F.ηe) = 1 - F.u - F.ue - F.ηe + F.u * (F.ue + F.ηe) := by ring
  rw [e]
  linarith

/-- Any run of one merge, with both children's sums at least `lam ≥ 1/2`. -/
theorem mrg_any (F : Discovery.Rounding) (L R st : State_a) (h : fmerge_a F L R st)
    (hs : small F) (lam : ℝ) (hlam : 1 / 2 ≤ lam) (hL : lam ≤ L.d) (hR : lam ≤ R.d) :
    st.m = max L.m R.m ∧
    (1 - F.u) * ((1 - F.u) * (1 - F.ue - F.ηe) * lam - 2 * F.η) ≤ st.d ∧
    st.d ≤ (1 + F.u) ^ 2 * (1 + F.ue + F.ηe) * (L.d + R.d) + 2 * (1 + F.u) * F.η ∧
    (1 - F.u) ^ 2 * (1 - F.ue) * (Real.exp ((L.m - max L.m R.m) * (1 + F.u)) * L.d
        + Real.exp ((R.m - max L.m R.m) * (1 + F.u)) * R.d)
      - (1 - F.u) ^ 2 * F.ηe * (L.d + R.d) - 2 * (1 - F.u) * F.η ≤ st.d := by
  obtain ⟨q0, hq, hηs, -⟩ := small_q F hs
  obtain ⟨v_m, v_d, r1, r2, r3, r4, r5, r6, r7, hm, h1, h2, h3, h4, h5, h6, h7, h8, rfl⟩ := h
  subst hm h8
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  have hLm : L.m - max L.m R.m ≤ 0 := sub_nonpos.mpr (le_max_left _ _)
  have hRm : R.m - max L.m R.m ≤ 0 := sub_nonpos.mpr (le_max_right _ _)
  obtain ⟨a1, b1⟩ := sub_np F hLm h1
  obtain ⟨a4, b4⟩ := sub_np F hRm h4
  obtain ⟨a2, b2, n2⟩ := F.exp_bounds h2
  obtain ⟨a5, b5, n5⟩ := F.exp_bounds h5
  have hLd : 0 ≤ L.d := le_trans (by linarith) hL
  have hRd : 0 ≤ R.d := le_trans (by linarith) hR
  obtain ⟨a3, b3⟩ := mul_nn F (mul_nonneg hLd n2) h3
  obtain ⟨a6, b6⟩ := mul_nn F (mul_nonneg hRd n5) h6
  have pu : (0 : ℝ) ≤ 1 - F.u := by linarith
  have pu' : (0 : ℝ) ≤ 1 + F.u := by linarith
  have e1lo : Real.exp ((L.m - max L.m R.m) * (1 + F.u)) ≤ Real.exp r1 := Real.exp_le_exp.mpr a1
  have e4lo : Real.exp ((R.m - max L.m R.m) * (1 + F.u)) ≤ Real.exp r4 := Real.exp_le_exp.mpr a4
  have e1hi : Real.exp r1 ≤ 1 :=
    Real.exp_le_one_iff.mpr (le_trans b1 (mul_nonpos_of_nonpos_of_nonneg hLm pu))
  have e4hi : Real.exp r4 ≤ 1 :=
    Real.exp_le_one_iff.mpr (le_trans b4 (mul_nonpos_of_nonpos_of_nonneg hRm pu))
  have r2hi : r2 ≤ 1 + F.ue + F.ηe := by
    linarith [mul_le_of_le_one_left (by linarith : (0 : ℝ) ≤ 1 + F.ue) e1hi]
  have r5hi : r5 ≤ 1 + F.ue + F.ηe := by
    linarith [mul_le_of_le_one_left (by linarith : (0 : ℝ) ≤ 1 + F.ue) e4hi]
  have r2lo : Real.exp ((L.m - max L.m R.m) * (1 + F.u)) * (1 - F.ue) - F.ηe ≤ r2 := by
    linarith [mul_le_mul_of_nonneg_right e1lo (by linarith : (0 : ℝ) ≤ 1 - F.ue)]
  have r5lo : Real.exp ((R.m - max L.m R.m) * (1 + F.u)) * (1 - F.ue) - F.ηe ≤ r5 := by
    linarith [mul_le_mul_of_nonneg_right e4lo (by linarith : (0 : ℝ) ≤ 1 - F.ue)]
  -- the child that holds the maximum keeps a factor at least 1 - ue - ηe
  have hchild : (1 - F.ue - F.ηe ≤ r2) ∨ (1 - F.ue - F.ηe ≤ r5) := by
    rcases le_total L.m R.m with hle | hle
    · right
      obtain ⟨δ, -, hq4⟩ := h4
      have : r4 = 0 := by rw [hq4, max_eq_right hle, sub_self, zero_mul]
      rw [this, Real.exp_zero] at a5
      linarith
    · left
      obtain ⟨δ, -, hq1⟩ := h1
      have : r1 = 0 := by rw [hq1, max_eq_left hle, sub_self, zero_mul]
      rw [this, Real.exp_zero] at a2
      linarith
  have p3 : 0 ≤ (1 - F.u) * (L.d * r2) := mul_nonneg pu (mul_nonneg hLd n2)
  have p6 : 0 ≤ (1 - F.u) * (R.d * r5) := mul_nonneg pu (mul_nonneg hRd n5)
  have hsum : (1 - F.u) * (1 - F.ue - F.ηe) * lam - 2 * F.η ≤ r3 + r6 := by
    rcases hchild with hr2 | hr5
    · have hh := mul_le_mul_of_nonneg_left (mul_le_mul hL hr2 hq hLd) pu
      have e : (1 - F.u) * (1 - F.ue - F.ηe) * lam = (1 - F.u) * (lam * (1 - F.ue - F.ηe)) := by
        ring
      linarith
    · have hh := mul_le_mul_of_nonneg_left (mul_le_mul hR hr5 hq hRd) pu
      have e : (1 - F.u) * (1 - F.ue - F.ηe) * lam = (1 - F.u) * (lam * (1 - F.ue - F.ηe)) := by
        ring
      linarith
  have hpos : 0 ≤ r3 + r6 := by
    have h1' := mul_le_mul q0 hlam (by norm_num) (le_trans (by norm_num) q0)
    linarith
  obtain ⟨c7lo, c7hi⟩ := F.add_bounds hpos h7
  refine ⟨rfl, ?_, ?_, ?_⟩
  · linarith [mul_le_mul_of_nonneg_left hsum pu]
  · have hr3 : r3 ≤ (1 + F.u) * (L.d * (1 + F.ue + F.ηe)) + F.η := by
      linarith [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left r2hi hLd) pu']
    have hr6 : r6 ≤ (1 + F.u) * (R.d * (1 + F.ue + F.ηe)) + F.η := by
      linarith [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left r5hi hRd) pu']
    calc v_d ≤ (1 + F.u) * (r3 + r6) := c7hi
      _ ≤ (1 + F.u) * ((1 + F.u) * (L.d * (1 + F.ue + F.ηe)) + F.η
          + ((1 + F.u) * (R.d * (1 + F.ue + F.ηe)) + F.η)) :=
        mul_le_mul_of_nonneg_left (add_le_add hr3 hr6) pu'
      _ = (1 + F.u) ^ 2 * (1 + F.ue + F.ηe) * (L.d + R.d) + 2 * (1 + F.u) * F.η := by ring
  · have hr3 : (1 - F.u) * (L.d * (Real.exp ((L.m - max L.m R.m) * (1 + F.u)) * (1 - F.ue)
        - F.ηe)) - F.η ≤ r3 := by
      linarith [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left r2lo hLd) pu]
    have hr6 : (1 - F.u) * (R.d * (Real.exp ((R.m - max L.m R.m) * (1 + F.u)) * (1 - F.ue)
        - F.ηe)) - F.η ≤ r6 := by
      linarith [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left r5lo hRd) pu]
    calc (1 - F.u) ^ 2 * (1 - F.ue) * (Real.exp ((L.m - max L.m R.m) * (1 + F.u)) * L.d
          + Real.exp ((R.m - max L.m R.m) * (1 + F.u)) * R.d)
        - (1 - F.u) ^ 2 * F.ηe * (L.d + R.d) - 2 * (1 - F.u) * F.η
        = (1 - F.u) * ((1 - F.u) * (L.d * (Real.exp ((L.m - max L.m R.m) * (1 + F.u))
            * (1 - F.ue) - F.ηe)) - F.η
          + ((1 - F.u) * (R.d * (Real.exp ((R.m - max L.m R.m) * (1 + F.u)) * (1 - F.ue)
            - F.ηe)) - F.η)) := by ring
      _ ≤ (1 - F.u) * (r3 + r6) := mul_le_mul_of_nonneg_left (add_le_add hr3 hr6) pu
      _ ≤ v_d := c7lo

/-- The invariant from below, moved from a child's maximum to its parent's. -/
theorem side_lb2 (F : Discovery.Rounding) (D : ℕ) (s : State_a) (v : Discovery.Tree ℝ)
    (m c A : ℝ) (hsm : s.m ≤ m) (hA : 0 ≤ A)
    (hs : ∀ c', Real.exp (-s.m) * Real.exp c' *
      ((v.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue) - c')
        - F.u * (v.flat.map fun x => Real.exp x * (s.m - x)).sum
        + (2 * Real.log (1 - F.u) + Real.log (1 - F.ue)) * dmass v 0) - A ≤ s.d) :
    Real.exp (-m) * Real.exp c *
      ((v.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue) - c)
        - F.u * (v.flat.map fun x => Real.exp x * (m - x)).sum
        + (2 * Real.log (1 - F.u) + Real.log (1 - F.ue))
          * (dmass v 0 + (v.flat.map Real.exp).sum)) - A
      ≤ (1 - F.u) ^ 2 * (1 - F.ue) * (Real.exp ((s.m - m) * (1 + F.u)) * s.d) := by
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have h1u : (0 : ℝ) < 1 - F.u := by linarith
  have h1ue : (0 : ℝ) < 1 - F.ue := by linarith
  have h3 : (1 - F.u) ^ 2 * (1 - F.ue)
      = Real.exp (2 * Real.log (1 - F.u) + Real.log (1 - F.ue)) := by
    rw [Real.exp_add, two_mul, Real.exp_add, Real.exp_log h1u, Real.exp_log h1ue]
    ring
  have hc := hs (c - 2 * Real.log (1 - F.u) - Real.log (1 - F.ue) + F.u * (m - s.m))
  have e0 : Real.exp ((s.m - m) * (1 + F.u)) ≤ 1 :=
    Real.exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith))
  have hE := (Real.exp_pos ((s.m - m) * (1 + F.u))).le
  have hP0 : 0 ≤ (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) :=
    mul_nonneg (mul_nonneg (sq_nonneg _) h1ue.le) hE
  have q2 : (1 - F.u) ^ 2 * (1 - F.ue) ≤ 1 := by
    have : (1 - F.u) ^ 2 ≤ 1 := by nlinarith
    nlinarith [sq_nonneg (1 - F.u)]
  have hP1 : (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) ≤ 1 := by
    calc (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u))
        ≤ 1 * 1 := mul_le_mul q2 e0 hE zero_le_one
      _ = 1 := by ring
  have key := mul_le_mul_of_nonneg_left hc hP0
  have eT := T_shift s.m m v.flat
  have ee : Real.exp (-m) * Real.exp c = (1 - F.u) ^ 2 * (1 - F.ue) *
      Real.exp ((s.m - m) * (1 + F.u)) *
      (Real.exp (-s.m) * Real.exp (c - 2 * Real.log (1 - F.u) - Real.log (1 - F.ue)
        + F.u * (m - s.m))) := by
    rw [h3]
    simp only [← Real.exp_add]
    congr 1
    ring
  have hPA : (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) * A ≤ A := by
    calc (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) * A ≤ 1 * A :=
          mul_le_mul_of_nonneg_right hP1 hA
      _ = A := one_mul A
  calc Real.exp (-m) * Real.exp c *
      ((v.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue) - c)
        - F.u * (v.flat.map fun x => Real.exp x * (m - x)).sum
        + (2 * Real.log (1 - F.u) + Real.log (1 - F.ue))
          * (dmass v 0 + (v.flat.map Real.exp).sum)) - A
      = (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) *
        (Real.exp (-s.m) * Real.exp (c - 2 * Real.log (1 - F.u) - Real.log (1 - F.ue)
          + F.u * (m - s.m)) *
          ((v.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue)
            - (c - 2 * Real.log (1 - F.u) - Real.log (1 - F.ue) + F.u * (m - s.m)))
            - F.u * (v.flat.map fun x => Real.exp x * (s.m - x)).sum
            + (2 * Real.log (1 - F.u) + Real.log (1 - F.ue)) * dmass v 0) - A)
        + ((1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) * A - A) := by
        rw [eT, ee]
        ring
    _ ≤ (1 - F.u) ^ 2 * (1 - F.ue) * Real.exp ((s.m - m) * (1 + F.u)) * s.d + 0 := by
        linarith [key, hPA]
    _ = (1 - F.u) ^ 2 * (1 - F.ue) * (Real.exp ((s.m - m) * (1 + F.u)) * s.d) := by ring

theorem bern_sub (u : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1) :
    ∀ k : ℕ, 1 - (k : ℝ) * u ≤ (1 - u) ^ k := by
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    push_cast
    rw [pow_succ]
    nlinarith [mul_le_mul_of_nonneg_right ih (by linarith : (0 : ℝ) ≤ 1 - u),
      mul_nonneg (Nat.cast_nonneg (α := ℝ) k) (mul_nonneg hu hu)]

theorem mu_bound (F : Discovery.Rounding) (D : ℕ) (k : ℝ) (hk : 0 ≤ k)
    (hd : (k + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16) (hηu : F.η + F.ηe ≤ F.u) :
    (2 * k + D) * F.u + (k + 1) * (F.ue + F.ηe) + 2 * k * F.η ≤ 1 / 4 := by
  have hu := F.hu
  have hue := F.hue
  have hul := F.hul
  have hη := F.hη
  have hηe := F.hηe
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have a1 : k * (F.η + F.ηe) ≤ k * F.u := mul_le_mul_of_nonneg_left hηu hk
  have a2 : 0 ≤ k * F.ul := mul_nonneg hk hul
  have a3 : 0 ≤ (D : ℝ) * F.ue := mul_nonneg hD hue
  have a4 : 0 ≤ (D : ℝ) * F.ul := mul_nonneg hD hul
  have a5 : 0 ≤ k * F.η := mul_nonneg hk hη
  have a6 : 0 ≤ k * F.ηe := mul_nonneg hk hηe
  have a7 : 0 ≤ k * F.ue := mul_nonneg hk hue
  have a8 : 0 ≤ (D : ℝ) * F.u := mul_nonneg hD hu
  have a9 : 0 ≤ k * F.u := mul_nonneg hk hu
  nlinarith

theorem crude_lo_step (u ue ηe η μ d : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256) (hue : 0 ≤ ue)
    (hue' : ue ≤ 1 / 64) (hηe : 0 ≤ ηe) (hηe' : ηe ≤ 1 / 64) (hη : 0 ≤ η) (hμ : 0 ≤ μ)
    (hμ' : μ ≤ 1 / 4) (h : (1 - u) * ((1 - u) * (1 - ue - ηe) * (1 - μ) - 2 * η) ≤ d) :
    1 - (μ + 2 * u + (ue + ηe) + 2 * η) ≤ d := by
  have X0 : 1 - 2 * u - ue - ηe ≤ (1 - u) ^ 2 * (1 - ue - ηe) := by
    nlinarith [mul_nonneg (sq_nonneg u) (show (0 : ℝ) ≤ 1 - ue - ηe by linarith),
      mul_nonneg hu (show (0 : ℝ) ≤ ue + ηe by linarith)]
  have X1 : (1 - u) ^ 2 * (1 - ue - ηe) ≤ 1 := by
    have : (1 - u) ^ 2 ≤ 1 := by nlinarith
    nlinarith [sq_nonneg (1 - u)]
  have Y : (1 - u) ^ 2 * (1 - ue - ηe) - μ ≤ (1 - u) ^ 2 * (1 - ue - ηe) * (1 - μ) := by
    nlinarith [mul_le_mul_of_nonneg_right X1 hμ]
  have e : (1 - u) * ((1 - u) * (1 - ue - ηe) * (1 - μ) - 2 * η)
      = (1 - u) ^ 2 * (1 - ue - ηe) * (1 - μ) - 2 * η + 2 * u * η := by ring
  have Z : 0 ≤ 2 * u * η := by positivity
  nlinarith

theorem crude_hi_step (u ue ηe η μ d dl dr nl nr : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1 / 256)
    (hue : 0 ≤ ue) (hue' : ue ≤ 1 / 64) (hηe : 0 ≤ ηe) (hηe' : ηe ≤ 1 / 64) (hη : 0 ≤ η)
    (hμ : 0 ≤ μ) (hμ' : μ ≤ 1 / 4) (hnl : 1 ≤ nl) (hnr : 1 ≤ nr) (hdl0 : 0 ≤ dl) (hdr0 : 0 ≤ dr)
    (hdl : dl ≤ nl * (1 + 2 * μ)) (hdr : dr ≤ nr * (1 + 2 * μ))
    (h : d ≤ (1 + u) ^ 2 * (1 + ue + ηe) * (dl + dr) + 2 * (1 + u) * η) :
    d ≤ (nl + nr) * (1 + 2 * (μ + 2 * u + (ue + ηe) + 2 * η)) := by
  have hρ0 : 0 ≤ (1 + u) ^ 2 * (1 + ue + ηe) := by positivity
  have s1 : (1 + u) ^ 2 * (1 + ue + ηe) * (dl + dr)
      ≤ (1 + u) ^ 2 * (1 + ue + ηe) * ((nl + nr) * (1 + 2 * μ)) := by
    apply mul_le_mul_of_nonneg_left _ hρ0
    nlinarith
  have s2 : (1 + u) ^ 2 * (1 + ue + ηe) * (1 + 2 * μ) ≤ 1 + 2 * μ + 2 * (2 * u + ue + ηe) := by
    have e : (1 + u) ^ 2 * (1 + ue + ηe) = 1 + (2 * u + u ^ 2 + (ue + ηe) * (1 + u) ^ 2) := by ring
    have t1 : 2 * u + u ^ 2 + (ue + ηe) * (1 + u) ^ 2 ≤ (2 * u + ue + ηe) * (5 / 4) := by
      nlinarith [mul_nonneg (show (0 : ℝ) ≤ ue + ηe by linarith) hu]
    have t2 : 0 ≤ 2 * u + u ^ 2 + (ue + ηe) * (1 + u) ^ 2 := by positivity
    rw [e]
    nlinarith [mul_le_mul_of_nonneg_right t1 (show (0 : ℝ) ≤ 1 + 2 * μ by linarith),
      mul_le_mul_of_nonneg_left (show 1 + 2 * μ ≤ 3 / 2 by linarith)
        (show (0 : ℝ) ≤ 2 * u + ue + ηe by linarith)]
  have s3 : (1 + u) ^ 2 * (1 + ue + ηe) * ((nl + nr) * (1 + 2 * μ))
      ≤ (nl + nr) * (1 + 2 * μ + 2 * (2 * u + ue + ηe)) := by
    have := mul_le_mul_of_nonneg_left s2 (show (0 : ℝ) ≤ nl + nr by linarith)
    nlinarith
  have s4 : 2 * (1 + u) * η ≤ (nl + nr) * (4 * η) := by nlinarith
  nlinarith

-- Every run, by induction on the tree: the maximum, the crude bounds, the invariant from below.
set_option maxHeartbeats 2000000 in
theorem inv_below (F : Discovery.Rounding) (D : ℕ) (hs : small F) (hηu : F.η + F.ηe ≤ F.u) :
    ∀ (v : Discovery.Tree ℝ) (s : State_a), (∀ b ∈ v.leaves, b ≠ []) →
    ((v.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) v s →
    s.m = lmax v.flat ∧
    1 - ((2 * (v.depth : ℝ) + D) * F.u + ((v.depth : ℝ) + 1) * (F.ue + F.ηe)
      + 2 * (v.depth : ℝ) * F.η) ≤ s.d ∧
    s.d ≤ (v.flat.length : ℝ) * (1 + 2 * ((2 * (v.depth : ℝ) + D) * F.u
      + ((v.depth : ℝ) + 1) * (F.ue + F.ηe) + 2 * (v.depth : ℝ) * F.η)) ∧
    ∀ c : ℝ, Real.exp (-s.m) * Real.exp c *
        ((v.flat.map Real.exp).sum * (1 + (D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue) - c)
          - F.u * (v.flat.map fun x => Real.exp x * (s.m - x)).sum
          + (2 * Real.log (1 - F.u) + Real.log (1 - F.ue)) * dmass v 0)
        - ((v.flat.length : ℝ) * (1 + 3 / 2 * (v.depth : ℝ)) * F.ηe
          + 2 * ((v.flat.length : ℝ) - 1) * F.η) ≤ s.d := by
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hη := F.hη
  have hηe := F.hηe
  have hul := F.hul
  obtain ⟨q0, hq, hηs, hηes⟩ := small_q F hs
  have hs' := hs
  obtain ⟨hs1, hs2, -, hs4, hs5⟩ := hs'
  have h1u : (0 : ℝ) < 1 - F.u := by linarith
  have h1ue : (0 : ℝ) < 1 - F.ue := by linarith
  have hK : Real.exp ((D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue))
      = (1 - F.u) ^ D * (1 - F.ue) := by
    rw [Real.exp_add, Real.exp_nat_mul, Real.exp_log h1u, Real.exp_log h1ue]
  intro v
  induction v with
  | leaf b =>
    intro s hne hd h
    cases h with
    | leaf hb =>
      have hb0 : b ≠ [] := hne b (by simp [Tree.leaves])
      obtain ⟨hm, hlo, hhi, hlb⟩ := blk_any F D b hb0 s hb
      have hlen : (1 : ℝ) ≤ (b.length : ℝ) := by
        have := List.length_pos_of_ne_nil hb0
        exact_mod_cast this
      have hd0 : (0 + (D : ℝ) + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 := by
        simpa [Tree.depth] using hd
      have hDu : (D : ℝ) * F.u ≤ 1 / 16 := by
        nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) D) hue,
          mul_nonneg (Nat.cast_nonneg (α := ℝ) D) hul]
      have bern := bern_sub F.u hu (by linarith) D
      have plin := pow_le_lin F.u hu D (by linarith)
      have e0 : dmass (Discovery.Tree.leaf b) 0 = 0 := by simp [dmass]
      simp only [Tree.depth, Tree.flat, Nat.cast_zero]
      refine ⟨hm, ?_, ?_, ?_⟩
      · have := mul_le_mul_of_nonneg_right bern hq
        nlinarith [mul_nonneg (mul_nonneg (Nat.cast_nonneg (α := ℝ) D) hu)
          (show (0 : ℝ) ≤ F.ue + F.ηe by linarith)]
      · have h2 : (1 + F.u) ^ D * ((b.length : ℝ) * (1 + F.ue + F.ηe))
            ≤ (1 + 2 * (D : ℝ) * F.u) * ((b.length : ℝ) * (1 + F.ue + F.ηe)) :=
          mul_le_mul_of_nonneg_right plin (by positivity)
        have h3 : (1 + 2 * (D : ℝ) * F.u) * (1 + F.ue + F.ηe)
            ≤ 1 + 2 * ((D : ℝ) * F.u + (F.ue + F.ηe)) := by
          nlinarith [mul_nonneg (show (0 : ℝ) ≤ 1 - 2 * (D * F.u) by linarith)
            (show (0 : ℝ) ≤ F.ue + F.ηe by linarith)]
        have h4 := mul_le_mul_of_nonneg_left h3 (show (0 : ℝ) ≤ b.length by linarith)
        nlinarith
      · intro c
        rw [hm, e0]
        have key := leaf_lb2 (lmax b) F.u ((D : ℝ) * Real.log (1 - F.u) + Real.log (1 - F.ue)) c b
        rw [hK] at key
        have p : (1 - F.u) ^ D * ((b.length : ℝ) * F.ηe) ≤ (b.length : ℝ) * F.ηe :=
          mul_le_of_le_one_left (mul_nonneg (by linarith) hηe) (pow_le_one₀ h1u.le (by linarith))
        have q : 0 ≤ 2 * ((b.length : ℝ) - 1) * F.η := mul_nonneg (by linarith) hη
        linear_combination key + hlb + p + q
  | node l r ihl ihr =>
    intro s hne hd h
    cases h with
    | @node _ _ sl sr _ hl hr hm =>
      have hl' : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hr' : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hkl : (l.depth : ℝ) + 1 ≤ ((Discovery.Tree.node l r).depth : ℝ) := by
        simp only [Tree.depth]; push_cast; linarith [le_max_left (l.depth : ℝ) (r.depth : ℝ)]
      have hkr : (r.depth : ℝ) + 1 ≤ ((Discovery.Tree.node l r).depth : ℝ) := by
        simp only [Tree.depth]; push_cast; linarith [le_max_right (l.depth : ℝ) (r.depth : ℝ)]
      have hl0 : (0 : ℝ) ≤ l.depth := Nat.cast_nonneg _
      have hr0 : (0 : ℝ) ≤ r.depth := Nat.cast_nonneg _
      have hS : (0 : ℝ) ≤ F.u + F.ue + F.ul := by linarith
      have hdl : ((l.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 :=
        le_trans (mul_le_mul_of_nonneg_right (by linarith) hS) hd
      have hdr : ((r.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 :=
        le_trans (mul_le_mul_of_nonneg_right (by linarith) hS) hd
      obtain ⟨hml, hlol, hhil, hinvl⟩ := ihl sl hl' hdl hl
      obtain ⟨hmr, hlor, hhir, hinvr⟩ := ihr sr hr' hdr hr
      set k := ((Discovery.Tree.node l r).depth : ℝ) with hkdef
      have hk1 : 1 ≤ k := by linarith
      have hdk1 : ((k - 1) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 :=
        le_trans (mul_le_mul_of_nonneg_right (by linarith) hS) hd
      have hμ4 := mu_bound F D (k - 1) (by linarith) hdk1 hηu
      set μ := (2 * (k - 1) + D) * F.u + ((k - 1) + 1) * (F.ue + F.ηe) + 2 * (k - 1) * F.η
        with hμdef
      have hμ0 : 0 ≤ μ := by
        have : 0 ≤ k - 1 := by linarith
        positivity
      have mono : ∀ j : ℝ, 0 ≤ j → j ≤ k - 1 →
          (2 * j + D) * F.u + (j + 1) * (F.ue + F.ηe) + 2 * j * F.η ≤ μ := by
        intro j _ hj
        have hX : (0 : ℝ) ≤ 2 * F.u + (F.ue + F.ηe) + 2 * F.η := by linarith
        have h1 := mul_le_mul_of_nonneg_right hj hX
        rw [hμdef]
        linear_combination h1
      have hμl := mono (l.depth : ℝ) hl0 (by linarith)
      have hμr := mono (r.depth : ℝ) hr0 (by linarith)
      have hlam : (1 : ℝ) / 2 ≤ 1 - μ := by linarith
      have hLl : 1 - μ ≤ sl.d := by linarith
      have hRl : 1 - μ ≤ sr.d := by linarith
      obtain ⟨hm', hcl, hcu, hlb⟩ := mrg_any F sl sr s hm hs (1 - μ) hlam hLl hRl
      have hnl : (1 : ℝ) ≤ (l.flat.length : ℝ) := by
        have := List.length_pos_of_ne_nil (Tree.flat_ne_nil hl'); exact_mod_cast this
      have hnr : (1 : ℝ) ≤ (r.flat.length : ℝ) := by
        have := List.length_pos_of_ne_nil (Tree.flat_ne_nil hr'); exact_mod_cast this
      have hsl : sl.d ≤ (l.flat.length : ℝ) * (1 + 2 * μ) :=
        le_trans hhil (mul_le_mul_of_nonneg_left (by linarith) (by linarith))
      have hsr : sr.d ≤ (r.flat.length : ℝ) * (1 + 2 * μ) :=
        le_trans hhir (mul_le_mul_of_nonneg_left (by linarith) (by linarith))
      have ek : (2 * k + D) * F.u + (k + 1) * (F.ue + F.ηe) + 2 * k * F.η
          = μ + 2 * F.u + (F.ue + F.ηe) + 2 * F.η := by rw [hμdef]; ring
      have hlen : ((Discovery.Tree.node l r).flat.length : ℝ)
          = (l.flat.length : ℝ) + (r.flat.length : ℝ) := by
        simp [Tree.flat, List.length_append]
      refine ⟨?_, ?_, ?_, ?_⟩
      · rw [hm', hml, hmr]
        simp only [Tree.flat]
        rw [lmax_append (Tree.flat_ne_nil hl') (Tree.flat_ne_nil hr')]
      · rw [ek]
        exact crude_lo_step F.u F.ue F.ηe F.η μ s.d hu hs1 hue hs2 hηe hηes hη hμ0 (by linarith)
          hcl
      · rw [ek, hlen]
        exact crude_hi_step F.u F.ue F.ηe F.η μ s.d sl.d sr.d _ _ hu hs1 hue hs2 hηe hηes hη hμ0
          (by linarith) hnl hnr (by linarith) (by linarith) hsl hsr hcu
      · intro c
        have Al0 : 0 ≤ (l.flat.length : ℝ) * (1 + 3 / 2 * (l.depth : ℝ)) * F.ηe
            + 2 * ((l.flat.length : ℝ) - 1) * F.η := by
          have : 0 ≤ (l.flat.length : ℝ) - 1 := by linarith
          positivity
        have Ar0 : 0 ≤ (r.flat.length : ℝ) * (1 + 3 / 2 * (r.depth : ℝ)) * F.ηe
            + 2 * ((r.flat.length : ℝ) - 1) * F.η := by
          have : 0 ≤ (r.flat.length : ℝ) - 1 := by linarith
          positivity
        have il := side_lb2 F D sl l (max sl.m sr.m) c _ (le_max_left _ _) Al0 hinvl
        have ir := side_lb2 F D sr r (max sl.m sr.m) c _ (le_max_right _ _) Ar0 hinvr
        have hdl1 : dmass l 1 = dmass l 0 + (l.flat.map Real.exp).sum := dmass_succ l 0
        have hdr1 : dmass r 1 = dmass r 0 + (r.flat.map Real.exp).sum := dmass_succ r 0
        have hdn : dmass (Discovery.Tree.node l r) 0 = dmass l 1 + dmass r 1 := rfl
        have a1 : (1 - F.u) ^ 2 ≤ 1 := by
          have : 0 ≤ F.u * (2 - F.u) := mul_nonneg hu (by linarith)
          linear_combination this
        have c0 : 0 ≤ sl.d + sr.d := by linarith
        have b1 : sl.d + sr.d ≤ 3 / 2 * ((l.flat.length : ℝ) + (r.flat.length : ℝ)) := by
          have t1 := mul_le_mul_of_nonneg_left (show 1 + 2 * μ ≤ 3 / 2 by linarith)
            (show (0 : ℝ) ≤ l.flat.length by linarith)
          have t2 := mul_le_mul_of_nonneg_left (show 1 + 2 * μ ≤ 3 / 2 by linarith)
            (show (0 : ℝ) ≤ r.flat.length by linarith)
          linarith
        have hηt : (1 - F.u) ^ 2 * F.ηe * (sl.d + sr.d)
            ≤ 3 / 2 * ((l.flat.length : ℝ) + (r.flat.length : ℝ)) * F.ηe := by
          have t3 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right a1 hηe) c0
          have t4 := mul_le_mul_of_nonneg_left b1 hηe
          linear_combination t3 + t4
        have hη2 : 2 * (1 - F.u) * F.η ≤ 2 * F.η := by
          have := mul_nonneg hu hη
          linear_combination 2 * this
        have hA : (l.flat.length : ℝ) * (1 + 3 / 2 * (l.depth : ℝ)) * F.ηe
              + 2 * ((l.flat.length : ℝ) - 1) * F.η
            + ((r.flat.length : ℝ) * (1 + 3 / 2 * (r.depth : ℝ)) * F.ηe
              + 2 * ((r.flat.length : ℝ) - 1) * F.η)
            + 3 / 2 * ((l.flat.length : ℝ) + (r.flat.length : ℝ)) * F.ηe + 2 * F.η
            ≤ ((l.flat.length : ℝ) + (r.flat.length : ℝ)) * (1 + 3 / 2 * k) * F.ηe
              + 2 * (((l.flat.length : ℝ) + (r.flat.length : ℝ)) - 1) * F.η := by
          have h1 := mul_le_mul_of_nonneg_left (show (l.depth : ℝ) ≤ k - 1 by linarith)
            (mul_nonneg (show (0 : ℝ) ≤ l.flat.length by linarith) hηe)
          have h2 := mul_le_mul_of_nonneg_left (show (r.depth : ℝ) ≤ k - 1 by linarith)
            (mul_nonneg (show (0 : ℝ) ≤ r.flat.length by linarith) hηe)
          linear_combination (3 / 2) * h1 + (3 / 2) * h2
        rw [hm', hdn, hdl1, hdr1, hlen]
        simp only [Tree.flat, List.map_append, List.sum_append]
        linear_combination il + ir + hlb + hηt + hη2 + hA

theorem h_sum_pos (f : ℝ → ℝ) (hf : ∀ x, 0 < f x) (X : List ℝ) (hX : X ≠ []) :
    0 < (X.map f).sum := by
  apply List.sum_pos
  · intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨y, _, rfl⟩ := hx
    exact hf y
  · simpa using hX

theorem log_one_sub_frac (A : ℝ) (hA0 : 0 ≤ A) (hA : A ≤ 1 / 8) :
    -(8 / 5) * A ≤ Real.log (1 - 4 / 3 * A) := by
  have hpos : (0 : ℝ) < 1 - 4 / 3 * A := by linarith
  have h := Real.one_sub_inv_le_log_of_pos hpos
  have h3 : 1 / (1 - 4 / 3 * A) ≤ 1 + 8 / 5 * A := by
    rw [div_le_iff₀ hpos]
    nlinarith [mul_nonneg hA0 (show (0 : ℝ) ≤ 1 - 8 * A by linarith)]
  rw [one_div] at h3
  linarith

set_option maxHeartbeats 1000000 in
theorem fo_upper_from_below (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (hX : X ≠ [])
    (hs : small F) (hη : (X.length : ℝ) * (F.η + F.ηe) ≤ F.u) (t : Discovery.Tree ℝ)
    (hf : t.flat = X) (hne : ∀ b ∈ t.leaves, b ≠ [])
    (hd : ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16) (st : State_a)
    (hev : Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st) :
    -(F.u * gapG X + F.u * (D : ℝ) + (2 * F.u + F.ue) * pathw t X + F.ue
      + 2 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) * F.u * (F.u + F.ue)
      + 2 * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2
      + 4 * (X.length : ℝ) * ((t.depth : ℝ) + 2) * (F.η + F.ηe))
      ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum) := by
  subst hf
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  have hη0 := F.hη
  have hηe0 := F.hηe
  have hul := F.hul
  have hs' := hs
  obtain ⟨hs1, hs2, -, hs4, hs5⟩ := hs'
  have hn : (1 : ℝ) ≤ (t.flat.length : ℝ) := by
    have := List.length_pos_of_ne_nil hX
    exact_mod_cast this
  have hηu : F.η + F.ηe ≤ F.u := by
    have := mul_le_mul_of_nonneg_right hn (show (0 : ℝ) ≤ F.η + F.ηe by linarith)
    linarith
  obtain ⟨hm, hlo, hhi, hinv⟩ := inv_below F D hs hηu t st hne hd hev
  have hμ := mu_bound F D (t.depth : ℝ) (Nat.cast_nonneg _) hd hηu
  have hd34 : 3 / 4 ≤ st.d := by linarith
  have hZ : 0 < (t.flat.map Real.exp).sum := h_sum_pos _ (fun x => Real.exp_pos _) _ hX
  have hz : znorm st = st.d * Real.exp st.m := by
    unfold znorm
    rw [zero_sub, Real.exp_neg, one_div, inv_div, div_inv_eq_mul]
  have hG : gapG t.flat
      = (t.flat.map fun x => Real.exp x * (st.m - x)).sum / (t.flat.map Real.exp).sum := by
    unfold gapG
    rw [hm]
  have hPW : pathw t t.flat = dmass t 0 / (t.flat.map Real.exp).sum := rfl
  have hdpos : 0 < st.d := by linarith
  rw [hz, Real.log_mul hdpos.ne' (Real.exp_ne_zero _), Real.log_exp, hG, hPW]
  set n := (t.flat.length : ℝ) with hndef
  set dd := (t.depth : ℝ) with hdddef
  set Z := (t.flat.map Real.exp).sum with hZdef
  set T := (t.flat.map fun x => Real.exp x * (st.m - x)).sum with hTdef
  set l1 := Real.log (1 - F.u) with hl1
  set l2 := Real.log (1 - F.ue) with hl2
  set dm := dmass t 0 with hdm
  set Abs := n * (1 + 3 / 2 * dd) * F.ηe + 2 * (n - 1) * F.η with hAbsdef
  have hdd0 : 0 ≤ dd := Nat.cast_nonneg _
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  set c := (D : ℝ) * l1 + l2 - F.u * (T / Z) + (2 * l1 + l2) * (dm / Z) with hc
  have key := hinv c
  have e1 : Z * (1 + (D : ℝ) * l1 + l2 - c) - F.u * T + (2 * l1 + l2) * dm = Z := by
    rw [hc]
    field_simp
    ring
  rw [e1] at key
  have ha : 0 < Real.exp (-st.m) * Real.exp c * Z :=
    mul_pos (mul_pos (Real.exp_pos _) (Real.exp_pos _)) hZ
  set a := Real.exp (-st.m) * Real.exp c * Z with hadef
  -- the absolute errors are small
  have p2 : 0 ≤ n * F.ηe := by positivity
  have p3 : 0 ≤ n * dd * F.η := by positivity
  have p4 : 0 ≤ n * F.η := by positivity
  have p1 : 0 ≤ n * dd * F.ηe := by positivity
  have hAbs0 : 0 ≤ Abs := by
    have : 0 ≤ n - 1 := by linarith
    positivity
  have hAbs : Abs ≤ 1 / 8 := by
    have q1 : n * F.ηe + n * F.η ≤ F.u := by linear_combination hη
    have q2 : Abs ≤ (2 + 3 / 2 * dd) * (n * F.ηe + n * F.η) := by
      linear_combination p2 + (3 / 2) * p3 + 2 * hη0
    have q3 := mul_le_mul_of_nonneg_left q1 (show (0 : ℝ) ≤ 2 + 3 / 2 * dd by linarith)
    have r1 : 0 ≤ dd * F.u := mul_nonneg hdd0 hu
    have r2 : 0 ≤ (D : ℝ) * F.u := mul_nonneg hD0 hu
    have r3 : 0 ≤ (dd + D + 1) * (F.ue + F.ul) := mul_nonneg (by linarith) (by linarith)
    linear_combination q2 + q3 + 2 * hd + (1 / 2) * r1 + 2 * r2 + 2 * r3
  have hlow : a * (1 - 4 / 3 * Abs) ≤ st.d := by
    by_cases hcase : 3 / 4 ≤ a
    · have h1 := mul_nonneg hAbs0 (show (0 : ℝ) ≤ a - 3 / 4 by linarith)
      linear_combination key + (4 / 3) * h1
    · have hc' : a ≤ 3 / 4 := le_of_lt (not_le.mp hcase)
      have h2 := mul_nonneg ha.le hAbs0
      linear_combination hd34 + hc' + (4 / 3) * h2
  have hpos1 : 0 < 1 - 4 / 3 * Abs := by linarith
  have hlog1 := Real.log_le_log (mul_pos ha hpos1) hlow
  rw [Real.log_mul ha.ne' hpos1.ne'] at hlog1
  have hl3 := log_one_sub_frac Abs hAbs0 hAbs
  have hloga : Real.log a = -st.m + c + Real.log Z := by
    rw [hadef, Real.log_mul (by positivity) hZ.ne',
      Real.log_mul (Real.exp_ne_zero _) (Real.exp_ne_zero _), Real.log_exp, Real.log_exp]
  have hPW0 : 0 ≤ dm / Z := div_nonneg (dmass_nonneg t 0) hZ.le
  have hPWd : dm / Z ≤ dd := by
    rw [div_le_iff₀ hZ]
    have := dmass_le t 0
    simpa using this
  have ll1 := log_one_sub_lb F.u hu (by linarith)
  have ll2 := log_one_sub_lb F.ue hue (by linarith)
  have m1 := mul_le_mul_of_nonneg_left ll1 hD0
  have m2 := mul_le_mul_of_nonneg_right
    (show 2 * (-F.u - 2 * F.u ^ 2) + (-F.ue - 2 * F.ue ^ 2) ≤ 2 * l1 + l2 by linarith) hPW0
  have hc_lb : -(F.u * (T / Z) + F.u * (D : ℝ) + (2 * F.u + F.ue) * (dm / Z) + F.ue)
      - (2 * (D : ℝ) * F.u ^ 2 + 2 * F.ue ^ 2 + (4 * F.u ^ 2 + 2 * F.ue ^ 2) * (dm / Z)) ≤ c := by
    rw [hc]
    linear_combination m1 + ll2 + m2
  have hAbsB : 8 / 5 * Abs ≤ 4 * n * (dd + 2) * (F.η + F.ηe) := by
    linear_combination (8 / 5) * p1 + (32 / 5) * p2 + 4 * p3 + (24 / 5) * p4 + (16 / 5) * hη0
  have hsec : 2 * (D : ℝ) * F.u ^ 2 + 2 * F.ue ^ 2 + (4 * F.u ^ 2 + 2 * F.ue ^ 2) * (dm / Z)
      ≤ 2 * ((D : ℝ) + 2 * dd + 2) ^ 2 * (F.u + F.ue) ^ 2 := by
    have s1 := mul_le_mul_of_nonneg_left hPWd (show (0 : ℝ) ≤ 4 * F.u ^ 2 + 2 * F.ue ^ 2 by positivity)
    have s2 : (D : ℝ) + 2 * dd + 2 ≤ ((D : ℝ) + 2 * dd + 2) ^ 2 := by
      have h := mul_nonneg (show (0 : ℝ) ≤ (D : ℝ) + 2 * dd + 2 by linarith)
        (show (0 : ℝ) ≤ (D : ℝ) + 2 * dd + 1 by linarith)
      linear_combination h
    have s3 : F.u ^ 2 + F.ue ^ 2 ≤ (F.u + F.ue) ^ 2 := by
      have h := mul_nonneg hu hue
      linear_combination 2 * h
    have s4 := mul_le_mul s2 s3 (by positivity) (by positivity)
    have s5 : 0 ≤ ((D : ℝ) + 2 * dd + 2) * (F.u ^ 2 + F.ue ^ 2)
        - (((D : ℝ) + 2 * dd) * F.u ^ 2 + (1 + dd) * F.ue ^ 2) := by
      have : 0 ≤ 2 * F.u ^ 2 + ((D : ℝ) + dd + 1) * F.ue ^ 2 := by positivity
      linear_combination this
    linear_combination s1 + 2 * s4 + 2 * s5
  have hnn : 0 ≤ 2 * n * ((D : ℝ) + 2 * dd + 2) * F.u * (F.u + F.ue) := by positivity
  linarith [hlog1, hl3, hloga, hc_lb, hAbsB, hsec, hnn]

theorem fo_upper_from_above (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (hX : X ≠ [])
    (hs : small F) (hη : (X.length : ℝ) * (F.η + F.ηe) ≤ F.u) (t : Discovery.Tree ℝ)
    (hf : t.flat = X) (hne : ∀ b ∈ t.leaves, b ≠ [])
    (hd : ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16) (st : State_a)
    (hev : Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st) :
    Real.log (znorm st) - Real.log ((X.map Real.exp).sum)
      ≤ F.u * gapG X + F.u * (D : ℝ) + (2 * F.u + F.ue) * pathw t X + F.ue
        + 2 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) * F.u * (F.u + F.ue)
        + 2 * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2
        + 4 * (X.length : ℝ) * ((t.depth : ℝ) + 2) * (F.η + F.ηe) := by
  sorry

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ (F.u * gapG X + F.u * (D : ℝ) + (2 * F.u + F.ue) * pathw t X + F.ue + 2 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) * F.u * (F.u + F.ue) + 2 * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2 + 4 * (X.length : ℝ) * ((t.depth : ℝ) + 2) * (F.η + F.ηe)) := by
  intro F D lo hi X hX _ hs hη t hf hne hd st hev
  rw [abs_le]
  exact ⟨fo_upper_from_below F D X hX hs hη t hf hne hd st hev,
    fo_upper_from_above F D X hX hs hη t hf hne hd st hev⟩

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
