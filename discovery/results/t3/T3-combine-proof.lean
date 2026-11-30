import FPStatements

namespace Discovery.FP.FA4Combine

open Discovery

-- helper lemmas here
theorem aux_t (u η c l x M δ1 δ2 δ3 e1 e2 : ℝ) (hu : 0 ≤ u) (_hη : 0 ≤ η) (hl0 : 0 ≤ l)
    (hl1 : l ≤ 1)
    (hc : |c * l - 1| ≤ u) (h1 : |δ1| ≤ u) (h2 : |δ2| ≤ u) (h3 : |δ3| ≤ u)
    (he1 : |e1| ≤ η) (he2 : |e2| ≤ η) :
    |((x * c * (1 + δ1) + e1 - (M * c * (1 + δ2) + e2)) * (1 + δ3)) * l - (x - M)| ≤
      |x - M| * (2 * u + u ^ 2) + (1 + u) ^ 2 * (u * (|x| + |M|)) + 2 * (1 + u) * η := by
  have key : ((x * c * (1 + δ1) + e1 - (M * c * (1 + δ2) + e2)) * (1 + δ3)) * l - (x - M)
      = (x - M) * ((c * l - 1) + δ3 + (c * l - 1) * δ3)
        + ((1 + δ3) * (1 + (c * l - 1))) * (x * δ1 - M * δ2)
        + (1 + δ3) * ((e1 - e2) * l) := by ring
  rw [key]
  have hA : |(c * l - 1) + δ3 + (c * l - 1) * δ3| ≤ 2 * u + u ^ 2 := by
    have h := abs_add_three (c * l - 1) δ3 ((c * l - 1) * δ3)
    have h' : |(c * l - 1) * δ3| ≤ u * u := by
      rw [abs_mul]; exact mul_le_mul hc h3 (abs_nonneg _) hu
    nlinarith
  have h13 : |1 + δ3| ≤ 1 + u := by
    have h := abs_add_le (1 : ℝ) δ3
    rw [abs_one] at h; linarith
  have h1γ : |1 + (c * l - 1)| ≤ 1 + u := by
    have h := abs_add_le (1 : ℝ) (c * l - 1)
    rw [abs_one] at h; linarith
  have hB : |(1 + δ3) * (1 + (c * l - 1))| ≤ (1 + u) ^ 2 := by
    rw [abs_mul, sq]; exact mul_le_mul h13 h1γ (abs_nonneg _) (by linarith)
  have hC : |x * δ1 - M * δ2| ≤ u * (|x| + |M|) := by
    have h := abs_sub (x * δ1) (M * δ2)
    rw [abs_mul, abs_mul] at h
    have ha := mul_le_mul_of_nonneg_left h1 (abs_nonneg x)
    have hb := mul_le_mul_of_nonneg_left h2 (abs_nonneg M)
    nlinarith
  have hD : |(e1 - e2) * l| ≤ 2 * η := by
    rw [abs_mul, abs_of_nonneg hl0]
    have h := abs_sub e1 e2
    have h' : |e1 - e2| * l ≤ (|e1| + |e2|) * 1 :=
      mul_le_mul h hl1 hl0 (by positivity)
    linarith
  have h0 := abs_add_three ((x - M) * ((c * l - 1) + δ3 + (c * l - 1) * δ3))
    (((1 + δ3) * (1 + (c * l - 1))) * (x * δ1 - M * δ2)) ((1 + δ3) * ((e1 - e2) * l))
  rw [abs_mul (x - M), abs_mul ((1 + δ3) * (1 + (c * l - 1))),
    abs_mul (1 + δ3) ((e1 - e2) * l)] at h0
  have ha := mul_le_mul_of_nonneg_left hA (abs_nonneg (x - M))
  have hb := mul_le_mul hB hC (abs_nonneg _) (by positivity)
  have hc' := mul_le_mul h13 hD (abs_nonneg _) (by linarith)
  linarith

theorem aux_log1 (x k : ℝ) (hx0 : 0 ≤ x) (hk : 1 < k) (hx : k * x ≤ k - 1) :
    -(k * x) ≤ Real.log (1 - x) := by
  have hpos : 0 < 1 - x := by
    by_contra h
    have h' : 1 ≤ x := by linarith [not_lt.1 h]
    nlinarith
  have h := Real.one_sub_inv_le_log_of_pos hpos
  have : (1 - x)⁻¹ ≤ 1 + k * x := by
    rw [inv_le_iff_one_le_mul₀ hpos]
    nlinarith [mul_nonneg hx0 (sub_nonneg.2 hx)]
  linarith

theorem aux_exp1 (E k y : ℝ) : Real.exp (-E) * k * Real.exp y = Real.exp (y - E) * k := by
  rw [sub_eq_add_neg, Real.exp_add]; ring

theorem aux_exp2 (E k y : ℝ) : Real.exp E * k * Real.exp y = Real.exp (y + E) * k := by
  rw [Real.exp_add]; ring

theorem aux_term (F : Discovery.Rounding) (c M x y : ℝ) (hc : |c * Real.log 2 - 1| ≤ F.u)
    (h : ∃ a b t, F.mul (x * c) a ∧ F.mul (M * c) b ∧ F.add (a - b) t ∧
        ∃ δ, |δ| ≤ F.ue ∧ y = Real.exp (t * Real.log 2) * (1 + δ)) :
    Real.exp (x - M - (|x - M| * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (|x| + |M|))
        + 2 * (1 + F.u) * F.η)) * (1 - F.ue) ≤ y ∧
    y ≤ Real.exp (x - M + (|x - M| * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (|x| + |M|))
        + 2 * (1 + F.u) * F.η)) * (1 + F.ue) := by
  obtain ⟨a, b, t, ⟨δ1, e1, h1, he1, rfl, -⟩, ⟨δ2, e2, h2, he2, rfl, -⟩, ⟨δ3, h3, rfl⟩,
    δ, hδ, rfl⟩ := h
  have hl0 : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hl1 : Real.log 2 ≤ 1 := by
    have := Real.log_le_sub_one_of_pos (show (0:ℝ) < 2 by norm_num); linarith
  have h := aux_t F.u F.η c (Real.log 2) x M δ1 δ2 δ3 e1 e2 F.hu F.hη hl0 hl1 hc h1 h2 h3 he1 he2
  rw [abs_le] at h hδ
  have := F.hue1
  constructor
  · exact mul_le_mul (Real.exp_le_exp.2 (by linarith)) (by linarith) (by linarith)
      (Real.exp_pos _).le
  · exact mul_le_mul (Real.exp_le_exp.2 (by linarith)) (by linarith) (by linarith)
      (Real.exp_pos _).le

theorem aux_sum (F : Discovery.Rounding) (c M W A : ℝ) (D : ℕ) (Ls : List ℝ) (s : ℝ)
    (hc : |c * Real.log 2 - 1| ≤ F.u)
    (hmem : ∀ x ∈ Ls, |x - M| ≤ W ∧ |x| ≤ A) (hMA : |M| ≤ A)
    (hsum : Discovery.fsum F D
      (fun L y => ∃ a b t, F.mul (L * c) a ∧ F.mul (M * c) b ∧ F.add (a - b) t ∧
        ∃ δ, |δ| ≤ F.ue ∧ y = Real.exp (t * Real.log 2) * (1 + δ)) Ls s) :
    (1 - F.u) ^ D * (Real.exp (-(W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η)) * (1 - F.ue) * (Ls.map (fun x => Real.exp (x - M))).sum) ≤ s ∧
    s ≤ (1 + F.u) ^ D * (Real.exp (W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η) * (1 + F.ue) * (Ls.map (fun x => Real.exp (x - M))).sum) := by
  have hu := F.hu
  have hu1 := F.hu1
  have hue := F.hue
  have hue1 := F.hue1
  obtain ⟨h1, h2⟩ := fsum_bounds F D _
    (fun x => Real.exp (x - M - (|x - M| * (2 * F.u + F.u ^ 2)
        + (1 + F.u) ^ 2 * (F.u * (|x| + |M|)) + 2 * (1 + F.u) * F.η)) * (1 - F.ue))
    (fun x => Real.exp (x - M + (|x - M| * (2 * F.u + F.u ^ 2)
        + (1 + F.u) ^ 2 * (F.u * (|x| + |M|)) + 2 * (1 + F.u) * F.η)) * (1 + F.ue))
    (fun x => mul_nonneg (Real.exp_pos _).le (by linarith))
    (fun x y h => aux_term F c M x y hc h) Ls s hsum
  have hef : ∀ x ∈ Ls, |x - M| * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (|x| + |M|))
      + 2 * (1 + F.u) * F.η ≤ W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η := by
    intro x hx
    obtain ⟨hw, ha⟩ := hmem x hx
    have e1 := mul_le_mul_of_nonneg_right hw (show 0 ≤ 2 * F.u + F.u ^ 2 by positivity)
    have e2 : (1 + F.u) ^ 2 * (F.u * (|x| + |M|)) ≤ (1 + F.u) ^ 2 * (F.u * (A + A)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) hu) (by positivity)
    linarith
  refine ⟨le_trans (mul_le_mul_of_nonneg_left ?_ (pow_nonneg (by linarith) D)) h1,
    le_trans h2 (mul_le_mul_of_nonneg_left ?_ (pow_nonneg (by linarith) D))⟩
  · rw [← List.sum_map_mul_left]
    apply List.sum_le_sum
    intro x hx
    have h := hef x hx
    show Real.exp (-(W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η)) * (1 - F.ue) * Real.exp (x - M) ≤
      Real.exp (x - M - (|x - M| * (2 * F.u + F.u ^ 2)
        + (1 + F.u) ^ 2 * (F.u * (|x| + |M|)) + 2 * (1 + F.u) * F.η)) * (1 - F.ue)
    have e : Real.exp (-(W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η)) * (1 - F.ue) * Real.exp (x - M) =
        Real.exp (x - M - (W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η)) * (1 - F.ue) := aux_exp1 _ _ _
    rw [e]
    exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (by linarith)) (by linarith)
  · rw [← List.sum_map_mul_left]
    apply List.sum_le_sum
    intro x hx
    have h := hef x hx
    show Real.exp (x - M + (|x - M| * (2 * F.u + F.u ^ 2)
        + (1 + F.u) ^ 2 * (F.u * (|x| + |M|)) + 2 * (1 + F.u) * F.η)) * (1 + F.ue) ≤
      Real.exp (W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η) * (1 + F.ue) * Real.exp (x - M)
    have e : Real.exp (W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η) * (1 + F.ue) * Real.exp (x - M) =
        Real.exp (x - M + (W * (2 * F.u + F.u ^ 2) + (1 + F.u) ^ 2 * (F.u * (A + A))
        + 2 * (1 + F.u) * F.η)) * (1 + F.ue) := aux_exp2 _ _ _
    rw [e]
    exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (by linarith)) (by linarith)

theorem aux_final (u ue ul η A W M D N d logS δ4 δ5 : ℝ)
    (hu : 0 ≤ u) (hu8 : u ≤ 1 / 256) (hue : 0 ≤ ue) (hue6 : ue ≤ 1 / 64) (hul : 0 ≤ ul)
    (hul6 : ul ≤ 1 / 64) (hη : 0 ≤ η) (hW0 : 0 ≤ W) (hWA : W ≤ 2 * A) (hMA : |M| ≤ A)
    (hS0 : 0 ≤ logS) (hSN : logS ≤ N) (hSD : logS ≤ D)
    (hdlo : -(W * (2 * u + u ^ 2) + (1 + u) ^ 2 * (u * (A + A)) + 2 * (1 + u) * η
      + D * (256 / 255 * u) + 64 / 63 * ue) ≤ d)
    (hdhi : d ≤ W * (2 * u + u ^ 2) + (1 + u) ^ 2 * (u * (A + A)) + 2 * (1 + u) * η
      + D * u + ue)
    (h4 : |δ4| ≤ ul) (h5 : |δ5| ≤ u) :
    |((logS + d) * (1 + δ4) + M) * (1 + δ5) - (M + logS)| ≤
      u + 4 * u * A + 2 * u * W + 4 * η + 9 / 8 * ((2 * D + 2) * u + ue + ul * N) := by
  have hA0 : 0 ≤ A := le_trans (abs_nonneg _) hMA
  have hD0 : 0 ≤ D := le_trans hS0 hSD
  have hN0 : 0 ≤ N := le_trans hS0 hSN
  have hp : 0 ≤ u * A := mul_nonneg hu hA0
  have hq : 0 ≤ u * W := mul_nonneg hu hW0
  have hqp : u * W ≤ 2 * (u * A) := by
    have := mul_le_mul_of_nonneg_left hWA hu; linarith
  have hr : 0 ≤ D * u := mul_nonneg hD0 hu
  have hηu : 0 ≤ u * η := mul_nonneg hu hη
  have hAA : 0 ≤ u * (A + A) := by linarith
  -- bound on E
  have hE1 : W * (2 * u + u ^ 2) ≤ 2 * (u * W) + (u * W) / 256 := by
    have h := mul_le_mul_of_nonneg_left hu8 hq
    have e : W * (2 * u + u ^ 2) = 2 * (u * W) + u * W * u := by ring
    rw [e]; linarith
  have hE2 : (1 + u) ^ 2 * (u * (A + A)) ≤ 202 / 100 * (u * A) := by
    have h : (1 + u) ^ 2 ≤ 101 / 100 := by
      have h2 := mul_nonneg hu (sub_nonneg.2 hu8)
      have e : (1 + u) ^ 2 = 1 + 2 * u + u * u := by ring
      rw [e]; linarith
    have := mul_le_mul_of_nonneg_right h hAA
    linarith
  have hE3 : 2 * (1 + u) * η ≤ 201 / 100 * η := by
    have := mul_le_mul_of_nonneg_right hu8 hη
    linarith
  have hE0 : 0 ≤ W * (2 * u + u ^ 2) + (1 + u) ^ 2 * (u * (A + A)) + 2 * (1 + u) * η := by
    have := mul_nonneg hW0 (show 0 ≤ 2 * u + u ^ 2 by positivity)
    have := mul_nonneg (sq_nonneg (1 + u)) hAA
    have := mul_nonneg (show 0 ≤ 2 * (1 + u) by linarith) hη
    linarith
  have hΔ : |d| ≤ W * (2 * u + u ^ 2) + (1 + u) ^ 2 * (u * (A + A)) + 2 * (1 + u) * η
      + D * (256 / 255 * u) + 64 / 63 * ue := by
    rw [abs_le]
    constructor
    · linarith
    · linarith
  have h14 : |1 + δ4| ≤ 65 / 64 := by
    have h := abs_add_le (1 : ℝ) δ4
    rw [abs_one] at h; linarith
  have h15 : |1 + δ5| ≤ 257 / 256 := by
    have h := abs_add_le (1 : ℝ) δ5
    rw [abs_one] at h; linarith
  have hk : |(1 + δ4) * (1 + δ5)| ≤ 51 / 50 := by
    rw [abs_mul]
    have := mul_le_mul h14 h15 (abs_nonneg _) (by norm_num)
    linarith
  have T1 : |d * ((1 + δ4) * (1 + δ5))| ≤
      (W * (2 * u + u ^ 2) + (1 + u) ^ 2 * (u * (A + A)) + 2 * (1 + u) * η
      + D * (256 / 255 * u) + 64 / 63 * ue) * (51 / 50) := by
    rw [abs_mul]
    exact mul_le_mul hΔ hk (abs_nonneg _) (le_trans (abs_nonneg _) hΔ)
  have hmix : |δ4 + δ5 + δ4 * δ5| ≤ ul * (257 / 256) + u := by
    have h := abs_add_three δ4 δ5 (δ4 * δ5)
    have h' : |δ4 * δ5| ≤ ul * (1 / 256) := by
      rw [abs_mul]; exact mul_le_mul h4 (le_trans h5 hu8) (abs_nonneg _) hul
    linarith
  have T2 : |logS * (δ4 + δ5 + δ4 * δ5)| ≤ N * ul * (257 / 256) + D * u := by
    rw [abs_mul, abs_of_nonneg hS0]
    have a1 := mul_le_mul_of_nonneg_left hmix hS0
    have a2 := mul_le_mul_of_nonneg_right hSN (show 0 ≤ ul * (257 / 256) by positivity)
    have a3 := mul_le_mul_of_nonneg_right hSD hu
    linarith
  have T3 : |M * δ5| ≤ A * u := by
    rw [abs_mul]; exact mul_le_mul hMA h5 (abs_nonneg _) hA0
  have key : ((logS + d) * (1 + δ4) + M) * (1 + δ5) - (M + logS)
      = d * ((1 + δ4) * (1 + δ5)) + logS * (δ4 + δ5 + δ4 * δ5) + M * δ5 := by ring
  rw [key]
  have h0 := abs_add_three (d * ((1 + δ4) * (1 + δ5))) (logS * (δ4 + δ5 + δ4 * δ5)) (M * δ5)
  have hv : 0 ≤ N * ul := mul_nonneg hN0 hul
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (c : ℝ) (D : ℕ) (Ls : List ℝ),
    Ls ≠ [] → Ls.length ≤ 2 ^ D → |c * Real.log 2 - 1| ≤ F.u →
    small F → ((D : ℝ) + 4) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    F.u * (lmax (Ls.map abs) + 1) ≤ 1 / 16 →
    ∀ out, fcombine F c D Ls out →
      |out - Real.log ((Ls.map Real.exp).sum)| ≤
        F.u + 4 * F.u * lmax (Ls.map abs) + 2 * F.u * (lmax Ls - lmin Ls) + 4 * F.η +
          (9 / 8) * ((2 * (D : ℝ) + 2) * F.u + F.ue + F.ul * Real.log (Ls.length : ℝ)) := by
  intro F c D Ls hne hlen hc hsmall _ _ out hout
  obtain ⟨hu8, hue6, hul6, _, _⟩ := hsmall
  obtain ⟨s, g, hsum, hlog, hadd⟩ := hout
  have hu := F.hu
  have hη := F.hη
  have hue := F.hue
  have hul := F.hul
  have hMmem : lmax Ls ∈ Ls := lmax_mem hne
  have hmmem : lmin Ls ∈ Ls := lmin_mem hne
  have habs : ∀ x ∈ Ls, |x| ≤ lmax (Ls.map abs) := fun x hx =>
    le_lmax (List.mem_map.2 ⟨x, hx, rfl⟩)
  have hMA := habs _ hMmem
  have hmA := habs _ hmmem
  have hmM : lmin Ls ≤ lmax Ls := lmin_le hMmem
  have hmem : ∀ x ∈ Ls, |x - lmax Ls| ≤ lmax Ls - lmin Ls ∧ |x| ≤ lmax (Ls.map abs) := by
    intro x hx
    refine ⟨?_, habs x hx⟩
    rw [abs_le]
    have := le_lmax hx
    have := lmin_le hx
    constructor <;> linarith
  obtain ⟨hs1, hs2⟩ := aux_sum F c (lmax Ls) (lmax Ls - lmin Ls) (lmax (Ls.map abs)) D Ls s hc
    hmem hMA hsum
  have hS1 : 1 ≤ (Ls.map (fun x => Real.exp (x - lmax Ls))).sum := by
    have := List.single_le_sum (l := Ls.map (fun x => Real.exp (x - lmax Ls)))
      (fun y hy => by
        obtain ⟨x, _, rfl⟩ := List.mem_map.1 hy
        exact (Real.exp_pos _).le) (Real.exp (lmax Ls - lmax Ls))
      (List.mem_map.2 ⟨lmax Ls, hMmem, rfl⟩)
    simpa using this
  have hSn : (Ls.map (fun x => Real.exp (x - lmax Ls))).sum ≤ (Ls.length : ℝ) := by
    have := List.sum_le_length_nsmul (Ls.map (fun x => Real.exp (x - lmax Ls))) 1
      (fun y hy => by
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        exact Real.exp_le_one_iff.2 (by linarith [le_lmax hx]))
    simpa using this
  have hS0 : 0 < (Ls.map (fun x => Real.exp (x - lmax Ls))).sum := by linarith
  have hsumexp : (Ls.map Real.exp).sum =
      Real.exp (lmax Ls) * (Ls.map (fun x => Real.exp (x - lmax Ls))).sum := by
    rw [← List.sum_map_mul_left]
    congr 1
    apply List.map_congr_left
    intro x _
    show Real.exp x = Real.exp (lmax Ls) * Real.exp (x - lmax Ls)
    rw [← Real.exp_add]; congr 1; ring
  have hlogsum : Real.log ((Ls.map Real.exp).sum) =
      lmax Ls + Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum) := by
    rw [hsumexp, Real.log_mul (Real.exp_pos _).ne' hS0.ne', Real.log_exp]
  have h1u : 0 < 1 - F.u := by linarith [F.hu1]
  have h1ue : 0 < 1 - F.ue := by linarith [F.hue1]
  have h1u' : 0 < 1 + F.u := by linarith
  have h1ue' : 0 < 1 + F.ue := by linarith
  have hlowpos := mul_pos (pow_pos h1u D) (mul_pos (mul_pos (Real.exp_pos
    (-((lmax Ls - lmin Ls) * (2 * F.u + F.u ^ 2)
      + (1 + F.u) ^ 2 * (F.u * (lmax (Ls.map abs) + lmax (Ls.map abs)))
      + 2 * (1 + F.u) * F.η))) h1ue) hS0)
  have hspos : 0 < s := lt_of_lt_of_le hlowpos hs1
  have hl1 := Real.log_le_log hlowpos hs1
  have hl2 := Real.log_le_log hspos hs2
  rw [Real.log_mul (pow_pos h1u D).ne' (mul_pos (mul_pos (Real.exp_pos _) h1ue) hS0).ne',
    Real.log_pow, Real.log_mul (mul_pos (Real.exp_pos _) h1ue).ne' hS0.ne',
    Real.log_mul (Real.exp_pos _).ne' h1ue.ne', Real.log_exp] at hl1
  rw [Real.log_mul (pow_pos h1u' D).ne' (mul_pos (mul_pos (Real.exp_pos _) h1ue') hS0).ne',
    Real.log_pow, Real.log_mul (mul_pos (Real.exp_pos _) h1ue').ne' hS0.ne',
    Real.log_mul (Real.exp_pos _).ne' h1ue'.ne', Real.log_exp] at hl2
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg D
  have a1 := mul_le_mul_of_nonneg_left
    (aux_log1 F.u (256 / 255) hu (by norm_num) (by linarith)) hD0
  have a2 := aux_log1 F.ue (64 / 63) hue (by norm_num) (by linarith)
  have a3 := mul_le_mul_of_nonneg_left
    (show Real.log (1 + F.u) ≤ F.u by
      have := Real.log_le_sub_one_of_pos h1u'; linarith) hD0
  have a4 : Real.log (1 + F.ue) ≤ F.ue := by
    have := Real.log_le_sub_one_of_pos h1ue'; linarith
  have hlS0 : 0 ≤ Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum) :=
    Real.log_nonneg hS1
  have hlSN : Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum) ≤
      Real.log (Ls.length : ℝ) := Real.log_le_log hS0 hSn
  have hlND : Real.log (Ls.length : ℝ) ≤ (D : ℝ) := by
    have hlen' : (Ls.length : ℝ) ≤ 2 ^ D := by exact_mod_cast hlen
    have h := Real.log_le_log (lt_of_lt_of_le hS0 hSn) hlen'
    rw [Real.log_pow] at h
    have hl2' : Real.log 2 ≤ 1 := by
      have := Real.log_le_sub_one_of_pos (show (0:ℝ) < 2 by norm_num); linarith
    have := mul_le_mul_of_nonneg_left hl2' hD0
    linarith
  obtain ⟨δ4, h4, rfl⟩ := hlog
  obtain ⟨δ5, h5, rfl⟩ := hadd
  have hfin := aux_final F.u F.ue F.ul F.η (lmax (Ls.map abs)) (lmax Ls - lmin Ls) (lmax Ls)
    (D : ℝ) (Real.log (Ls.length : ℝ))
    (Real.log s - Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum))
    (Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum)) δ4 δ5
    hu hu8 hue hue6 hul hul6 hη (by linarith)
    (by have := abs_le.1 hMA; have := abs_le.1 hmA; linarith) hMA hlS0 hlSN
    (le_trans hlSN hlND) (by linarith) (by linarith) h4 h5
  rw [hlogsum]
  rw [show Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum) +
    (Real.log s - Real.log ((Ls.map (fun x => Real.exp (x - lmax Ls))).sum)) = Real.log s
    by ring] at hfin
  exact hfin

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.FA4Combine
