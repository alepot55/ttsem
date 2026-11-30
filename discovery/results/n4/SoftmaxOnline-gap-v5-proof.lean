import FPStatements

namespace Discovery.FP.SoftmaxOnline

open Discovery Discovery.Library.SoftmaxOnline

-- helper lemmas here

theorem aux_exp_elem (g u : ℝ) (hg : 0 ≤ g) (hu : 0 ≤ u) (hu1 : u ≤ 1/16) :
    Real.exp (-g) * (Real.exp (u*g) - 1 - u*g) ≤ u^2 := by
  have hy : 0 ≤ u*g := mul_nonneg hu hg
  have h1 : 1 - u*g ≤ Real.exp (-(u*g)) := by
    have := Real.add_one_le_exp (-(u*g)); linarith
  have hpos := Real.exp_pos (u*g)
  have h2 : Real.exp (u*g) * Real.exp (-(u*g)) = 1 := by rw [← Real.exp_add]; simp
  have h3 : Real.exp (u*g) * (1 - u*g) ≤ 1 := by
    have := mul_le_mul_of_nonneg_left h1 hpos.le
    linarith
  have h4 : Real.exp (u*g) - 1 - u*g ≤ (u*g)^2 * Real.exp (u*g) := by
    have := mul_nonneg (sub_nonneg.mpr h3) (by linarith : (0:ℝ) ≤ 1 + u*g)
    nlinarith
  have h5 : (1-u)*g/2 ≤ Real.exp ((1-u)*g/2 - 1) := by
    have := Real.add_one_le_exp ((1-u)*g/2 - 1); linarith
  have h6 : Real.exp ((1-u)*g/2) = Real.exp ((1-u)*g/2 - 1) * Real.exp 1 := by
    rw [← Real.exp_add]; congr 1; ring
  have he : (2.25:ℝ) ≤ Real.exp 1 := by
    have h := Real.add_one_le_exp (1/2 : ℝ)
    have e : Real.exp 1 = Real.exp (1/2) * Real.exp (1/2) := by
      rw [← Real.exp_add]; norm_num
    rw [e]; nlinarith
  have h7 : g ≤ Real.exp ((1-u)*g/2) := by
    rw [h6]
    have h0 : 0 ≤ (1-u)*g/2 := by nlinarith
    have hm : (1-u)*g/2 * 2.25 ≤ Real.exp ((1-u)*g/2 - 1) * Real.exp 1 :=
      mul_le_mul h5 he (by norm_num) (Real.exp_pos _).le
    have := mul_nonneg (by linarith : (0:ℝ) ≤ 1/16 - u) hg
    nlinarith
  have h8 : g^2 ≤ Real.exp ((1-u)*g) := by
    have : Real.exp ((1-u)*g) = Real.exp ((1-u)*g/2) * Real.exp ((1-u)*g/2) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [this]; nlinarith
  have h9 : Real.exp (-g) * Real.exp (u*g) * Real.exp ((1-u)*g) = 1 := by
    rw [← Real.exp_add, ← Real.exp_add]
    have : -g + u*g + (1-u)*g = 0 := by ring
    rw [this]; simp
  have hE : 0 < Real.exp (-g) * Real.exp (u*g) := by positivity
  have h10 : g^2 * (Real.exp (-g) * Real.exp (u*g)) ≤ 1 := by
    calc g^2 * (Real.exp (-g) * Real.exp (u*g))
        ≤ Real.exp ((1-u)*g) * (Real.exp (-g) * Real.exp (u*g)) :=
          mul_le_mul_of_nonneg_right h8 hE.le
      _ = 1 := (mul_comm _ _).trans h9
  calc Real.exp (-g) * (Real.exp (u*g) - 1 - u*g)
      ≤ Real.exp (-g) * ((u*g)^2 * Real.exp (u*g)) :=
        mul_le_mul_of_nonneg_left h4 (Real.exp_pos _).le
    _ = u^2 * (g^2 * (Real.exp (-g) * Real.exp (u*g))) := by ring
    _ ≤ u^2 * 1 := mul_le_mul_of_nonneg_left h10 (sq_nonneg u)
    _ = u^2 := by ring

theorem aux_sum_upper (u m : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1/16) (A : List ℝ)
    (h : ∀ x ∈ A, x ≤ m) :
    Real.exp m * (A.map fun x => Real.exp ((1-u)*(x-m))).sum ≤
      (A.map Real.exp).sum + u * (A.map fun x => Real.exp x * (m - x)).sum
        + (A.length:ℝ) * u^2 * Real.exp m := by
  induction A with
  | nil => simp
  | cons a A ih =>
    have ih := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha : a ≤ m := h a List.mem_cons_self
    have e := aux_exp_elem (m - a) u (by linarith) hu hu1
    have key : Real.exp m * Real.exp ((1-u)*(a-m)) ≤
        Real.exp a + u * (Real.exp a * (m-a)) + u^2 * Real.exp m := by
      have e1 : Real.exp m * Real.exp (-(m-a)) = Real.exp a := by
        rw [← Real.exp_add]; congr 1; ring
      have e2 : Real.exp (-(m-a)) * Real.exp (u*(m-a)) = Real.exp ((1-u)*(a-m)) := by
        rw [← Real.exp_add]; congr 1; ring
      have := mul_le_mul_of_nonneg_left e (Real.exp_pos m).le
      rw [← e2, ← e1]; linarith
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    linarith

theorem aux_sum_lower (u m G : ℝ) (A : List ℝ) :
    Real.exp (-(u*G)) * ((1 + u*G) * (A.map Real.exp).sum
        - u * (A.map fun x => Real.exp x * (m - x)).sum) ≤
      Real.exp m * (A.map fun x => Real.exp ((1+u)*(x-m))).sum := by
  induction A with
  | nil => simp
  | cons a A ih =>
    have key : Real.exp (-(u*G)) * ((1 + u*G) * Real.exp a - u * (Real.exp a * (m-a))) ≤
        Real.exp m * Real.exp ((1+u)*(a-m)) := by
      have e1 : Real.exp m * Real.exp ((1+u)*(a-m)) =
          Real.exp a * Real.exp (-(u*G)) * Real.exp (u*G - u*(m-a)) := by
        rw [← Real.exp_add m, ← Real.exp_add a, ← Real.exp_add]; congr 1; ring
      have e2 := Real.add_one_le_exp (u*G - u*(m-a))
      rw [e1]
      have hp : 0 < Real.exp a * Real.exp (-(u*G)) := by positivity
      have := mul_le_mul_of_nonneg_left e2 hp.le
      linarith
    simp only [List.map_cons, List.sum_cons]
    linarith

theorem aux_sum_nonneg_le (c m : ℝ) (hc : 0 ≤ c) (A : List ℝ) (h : ∀ x ∈ A, x ≤ m) :
    0 ≤ (A.map fun x => Real.exp (c*(x-m))).sum ∧
      (A.map fun x => Real.exp (c*(x-m))).sum ≤ A.length := by
  induction A with
  | nil => simp
  | cons a A ih =>
    have ih := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha : a ≤ m := h a List.mem_cons_self
    have h1 : Real.exp (c*(a-m)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      nlinarith [mul_nonneg hc (by linarith : (0:ℝ) ≤ m - a)]
    have h0 := Real.exp_pos (c*(a-m))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    constructor <;> linarith [ih.1, ih.2]

theorem aux_sum_ge_one (c m : ℝ) (A : List ℝ) (hm : m ∈ A) :
    1 ≤ (A.map fun x => Real.exp (c*(x-m))).sum := by
  have h := List.single_le_sum (l := A.map fun x => Real.exp (c*(x-m)))
    (fun y hy => by
      obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
      exact (Real.exp_pos _).le)
    (Real.exp (c*(m-m))) (List.mem_map.mpr ⟨m, hm, rfl⟩)
  have : Real.exp (c*(m-m)) = 1 := by simp
  linarith

theorem aux_sum_shift (c m m' : ℝ) (A : List ℝ) :
    (A.map fun x => Real.exp (c*(x-m))).sum * Real.exp (c*(m-m')) =
      (A.map fun x => Real.exp (c*(x-m'))).sum := by
  induction A with
  | nil => simp
  | cons a A ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ih]
    congr 1
    rw [← Real.exp_add]; congr 1; ring

theorem aux_pos (u ue e : ℝ) (D k : ℕ) (S N : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1/16)
    (hue : 0 ≤ ue) (hue1 : ue ≤ 1/16) (_he : 0 ≤ e) (hS : 1 ≤ S) (_hN : 0 ≤ N)
    (hk : ((k:ℝ) + D + 1) * (u + ue) ≤ 1/4) (hNe : N * e ≤ u) :
    1/4 ≤ (1-u)^(D+2*k) * (1-ue)^(k+1) * S - N * ((k:ℝ)+2) * e := by
  have b1 : 1 + ((D+2*k : ℕ):ℝ) * (-u) ≤ (1 + -u)^(D+2*k) :=
    one_add_mul_le_pow (by linarith) _
  have b2 : 1 + ((k+1 : ℕ):ℝ) * (-ue) ≤ (1 + -ue)^(k+1) :=
    one_add_mul_le_pow (by linarith) _
  push_cast at b1 b2
  have e1 : (1 + -u) = 1 - u := by ring
  have e2 : (1 + -ue) = 1 - ue := by ring
  rw [e1] at b1; rw [e2] at b2
  have hk0 : (0:ℝ) ≤ k := Nat.cast_nonneg k
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have m1 := mul_nonneg hk0 hu
  have m2 := mul_nonneg hD0 hu
  have m3 := mul_nonneg hk0 hue
  have m4 := mul_nonneg hD0 hue
  have hA : 1 + ((D:ℝ) + 2 * k) * -u ≥ 1/2 + 2*u := by linarith
  have hB : 1 + ((k:ℝ) + 1) * -ue ≥ 3/4 := by linarith
  have hAB : (1 + ((D:ℝ) + 2 * k) * -u) * (1 + ((k:ℝ) + 1) * -ue) ≥ 1/2 + 2*u := by
    have hx : ((D:ℝ) + 2 * k) * u ≥ 0 := by positivity
    have hy : ((k:ℝ) + 1) * ue ≥ 0 := by positivity
    have := mul_nonneg hx hy
    linarith
  have hc : 1/2 + 2*u ≤ (1-u)^(D+2*k) * (1-ue)^(k+1) := by
    have := mul_le_mul b1 b2 (by linarith) (by linarith [b1] : (0:ℝ) ≤ (1-u)^(D+2*k))
    linarith
  have hcS : (1-u)^(D+2*k) * (1-ue)^(k+1) ≤ (1-u)^(D+2*k) * (1-ue)^(k+1) * S := by
    have := mul_le_mul_of_nonneg_left hS (by linarith : (0:ℝ) ≤ (1-u)^(D+2*k) * (1-ue)^(k+1))
    linarith
  have hE : N * ((k:ℝ)+2) * e ≤ ((k:ℝ)+2) * u := by
    have := mul_le_mul_of_nonneg_left hNe (by linarith : (0:ℝ) ≤ (k:ℝ)+2)
    linarith
  linarith

theorem aux_pow_low (u : ℝ) (hu : 0 ≤ u) (hu1 : u ≤ 1/16) (n : ℕ) :
    Real.exp (-((9/8) * ((n:ℝ) * u))) ≤ (1 - u)^n := by
  have h1 : Real.exp (-((9/8)*u)) ≤ 1 - u := by
    have h := Real.add_one_le_exp ((9/8)*u)
    have hp := Real.exp_pos (-((9/8)*u))
    have he : Real.exp ((9/8)*u) * Real.exp (-((9/8)*u)) = 1 := by
      rw [← Real.exp_add]; simp
    have a : (1 + (9/8)*u) * Real.exp (-((9/8)*u)) ≤ 1 := by
      have := mul_le_mul_of_nonneg_right h hp.le
      linarith
    have b : 1 ≤ (1 + (9/8)*u) * (1 - u) := by nlinarith
    have := mul_le_mul_of_nonneg_left b hp.le
    have := mul_le_mul_of_nonneg_right a (by linarith : (0:ℝ) ≤ 1 - u)
    linarith
  have : Real.exp (-((9/8) * ((n:ℝ) * u))) = Real.exp (-((9/8)*u))^n := by
    rw [← Real.exp_nat_mul]; congr 1; ring
  rw [this]; exact pow_le_pow_left₀ (Real.exp_pos _).le h1 n

theorem aux_pow_up (u : ℝ) (hu : 0 ≤ u) (n : ℕ) :
    (1 + u)^n ≤ Real.exp ((n:ℝ) * u) := by
  rw [Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp u]) n

theorem aux_sub_exp (P E : ℝ) (h : 1/4 ≤ P - E) (hE : 0 ≤ E) :
    P * Real.exp (-(4*E)) ≤ P - E := by
  have h1 := Real.add_one_le_exp (4*E)
  have hp := Real.exp_pos (-(4*E))
  have he : Real.exp (4*E) * Real.exp (-(4*E)) = 1 := by rw [← Real.exp_add]; simp
  have a : (1 + 4*E) * Real.exp (-(4*E)) ≤ 1 := by
    have := mul_le_mul_of_nonneg_right h1 hp.le
    linarith
  have b : P ≤ (P - E) * (1 + 4*E) := by
    have := mul_nonneg hE (by linarith : (0:ℝ) ≤ 4*(P-E) - 1)
    linarith
  have := mul_le_mul_of_nonneg_right b hp.le
  have := mul_le_mul_of_nonneg_left a (by linarith : (0:ℝ) ≤ P - E)
  linarith

theorem aux_sub (F : Discovery.Rounding) (x q : ℝ) (h : F.add x q) (hx : x ≤ 0) :
    (1 + F.u) * x ≤ q ∧ q ≤ (1 - F.u) * x := by
  have h1 := F.add_err h
  rw [abs_of_nonpos hx] at h1
  have h2 := abs_le.mp h1
  constructor <;> linarith [h2.1, h2.2]

theorem aux_mul_bounds (F : Discovery.Rounding) (x v : ℝ) (hx : 0 ≤ x) (h : F.mul x v) :
    x * (1 - F.u) - F.η ≤ v ∧ v ≤ x * (1 + F.u) + F.η := by
  obtain ⟨δ, e, hδ, he, rfl, _⟩ := h
  have h1 := abs_le.mp hδ
  have h2 := abs_le.mp he
  constructor
  · have := mul_nonneg hx (by linarith [h1.1] : (0:ℝ) ≤ δ + F.u)
    linarith [h2.1]
  · have := mul_nonneg hx (by linarith [h1.2] : (0:ℝ) ≤ F.u - δ)
    linarith [h2.2]

theorem aux_add_up (F : Discovery.Rounding) (x v Y : ℝ) (h : F.add x v) (hxy : x ≤ Y)
    (hY : 0 ≤ Y) : v ≤ (1 + F.u) * Y := by
  obtain ⟨δ, hδ, rfl⟩ := h
  have h1 := abs_le.mp hδ
  have hu := F.hu
  have hu1 := F.hu1
  by_cases hx : 0 ≤ x
  · have q1 := mul_nonneg hx (by linarith [h1.2] : (0:ℝ) ≤ F.u - δ)
    have q2 := mul_nonneg (sub_nonneg.mpr hxy) (by linarith : (0:ℝ) ≤ 1 + F.u)
    linarith
  · have hx' : x ≤ 0 := by linarith
    have q1 := mul_nonneg (by linarith : (0:ℝ) ≤ -x) (by linarith [h1.1] : (0:ℝ) ≤ 1 + δ)
    have q2 := mul_nonneg hY hu
    linarith

theorem aux_low_prod (α S E n d a ue ηe r2 : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hS0 : 0 ≤ S) (hSn : S ≤ n) (hE : 0 ≤ E) (hd : α*S - E ≤ d) (hd0 : 0 ≤ d)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hue : 0 ≤ ue) (hue1 : ue ≤ 1) (hηe : 0 ≤ ηe)
    (h2 : a*(1-ue) - ηe ≤ r2) (h2p : 0 ≤ r2) :
    α*S*a*(1-ue) - n*ηe - E ≤ d*r2 := by
  have hαS0 : 0 ≤ α*S := mul_nonneg hα0 hS0
  have hαSn : α*S ≤ n := by
    have := mul_nonneg (by linarith : (0:ℝ) ≤ 1 - α) hS0
    linarith
  have ha' : 0 ≤ a*(1-ue) := mul_nonneg ha0 (by linarith)
  have ha'' : a*(1-ue) ≤ 1 := by
    have := mul_nonneg ha0 hue
    linarith
  have hdr : 0 ≤ d*r2 := mul_nonneg hd0 h2p
  by_cases c1 : 0 ≤ α*S - E
  · by_cases c2 : 0 ≤ a*(1-ue) - ηe
    · have := mul_le_mul hd h2 c2 hd0
      have q1 := mul_nonneg (by linarith : (0:ℝ) ≤ n - α*S) hηe
      have q2 := mul_nonneg hE (by linarith : (0:ℝ) ≤ 1 - a*(1-ue))
      have q3 := mul_nonneg hE hηe
      linarith
    · have c2' : a*(1-ue) ≤ ηe := by linarith
      have t := mul_le_mul_of_nonneg_left c2' hαS0
      have t2 := mul_le_mul_of_nonneg_right hαSn hηe
      linarith
  · have t := mul_le_mul_of_nonneg_left ha'' hαS0
    have : 0 ≤ n * ηe := mul_nonneg (by linarith) hηe
    linarith

theorem aux_merge_low (F : Discovery.Rounding) (hue1 : F.ue ≤ 1/16)
    (α SL SR EL ER nL nR dL dR aL aR r2 r5 r3 r6 r7 : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hSL0 : 0 ≤ SL) (hSLn : SL ≤ nL) (hSR0 : 0 ≤ SR) (hSRn : SR ≤ nR)
    (hEL : 0 ≤ EL) (hER : 0 ≤ ER)
    (hdL : α*SL - EL ≤ dL) (hdL0 : 0 ≤ dL) (hdR : α*SR - ER ≤ dR) (hdR0 : 0 ≤ dR)
    (haL0 : 0 ≤ aL) (haL1 : aL ≤ 1) (haR0 : 0 ≤ aR) (haR1 : aR ≤ 1)
    (h2 : aL*(1-F.ue) - F.ηe ≤ r2) (h2p : 0 ≤ r2)
    (h5 : aR*(1-F.ue) - F.ηe ≤ r5) (h5p : 0 ≤ r5)
    (h3 : F.mul (dL*r2) r3) (h6 : F.mul (dR*r5) r6) (h7 : F.add (r3+r6) r7)
    (hpos : 0 ≤ α*(1-F.u)^2*(1-F.ue)*(SL*aL+SR*aR) - (EL+ER+(nL+nR)*F.ηe+2*F.η)) :
    α*(1-F.u)^2*(1-F.ue)*(SL*aL+SR*aR) - (EL+ER+(nL+nR)*F.ηe+2*F.η) ≤ r7 := by
  have hu := F.hu; have hu1 := F.hu1; have hue := F.hue
  have hη := F.hη; have hηe := F.hηe
  have pL := aux_low_prod α SL EL nL dL aL F.ue F.ηe r2 hα0 hα1 hSL0 hSLn hEL hdL hdL0
    haL0 haL1 hue (by linarith) hηe h2 h2p
  have pR := aux_low_prod α SR ER nR dR aR F.ue F.ηe r5 hα0 hα1 hSR0 hSRn hER hdR hdR0
    haR0 haR1 hue (by linarith) hηe h5 h5p
  have mL := (aux_mul_bounds F _ _ (mul_nonneg hdL0 h2p) h3).1
  have mR := (aux_mul_bounds F _ _ (mul_nonneg hdR0 h5p) h6).1
  have h1u : (0:ℝ) ≤ 1 - F.u := by linarith
  have qL := mul_le_mul_of_nonneg_right pL h1u
  have qR := mul_le_mul_of_nonneg_right pR h1u
  have nLe : 0 ≤ nL * F.ηe + EL := add_nonneg (mul_nonneg (by linarith) hηe) hEL
  have nRe : 0 ≤ nR * F.ηe + ER := add_nonneg (mul_nonneg (by linarith) hηe) hER
  have zL := mul_nonneg nLe hu
  have zR := mul_nonneg nRe hu
  have hQ0 : 0 ≤ α*(1-F.u)*(1-F.ue)*(SL*aL+SR*aR) := by
    have : (0:ℝ) ≤ 1 - F.ue := by linarith
    positivity
  have q : α*(1-F.u)*(1-F.ue)*(SL*aL+SR*aR) - (EL+ER+(nL+nR)*F.ηe+2*F.η) ≤ r3 + r6 := by
    linarith
  have hQu := mul_nonneg hQ0 hu
  have hEb : 0 ≤ EL+ER+(nL+nR)*F.ηe+2*F.η := by
    have := mul_nonneg (by linarith : (0:ℝ) ≤ nL + nR) hηe
    linarith
  have hsum : 0 ≤ r3 + r6 := by linarith
  have b := (F.add_bounds hsum h7).1
  have := mul_le_mul_of_nonneg_left q h1u
  have := mul_nonneg hEb hu
  linarith

theorem aux_up_prod (Γ S E n d a ue ηe r2 : ℝ) (hΓ : 1 ≤ Γ)
    (hS0 : 0 ≤ S) (hSn : S ≤ n) (hE : 0 ≤ E) (hE1 : E ≤ 1/2) (_hd0 : 0 ≤ d)
    (hd : d ≤ Γ*(S+E))
    (_ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hue : 0 ≤ ue) (hηe : 0 ≤ ηe)
    (h2p : 0 ≤ r2) (h2 : r2 ≤ a*(1+ue) + ηe) :
    d*r2 ≤ Γ*(1+ue)*(S*a + E + (n+1/2)*ηe) := by
  have h1 : d*r2 ≤ Γ*(S+E) * (a*(1+ue)+ηe) :=
    mul_le_mul hd h2 h2p (by positivity)
  have h2' : (S+E)*(a*(1+ue)+ηe) ≤ (1+ue)*(S*a + E + (n+1/2)*ηe) := by
    have q1 := mul_nonneg (mul_nonneg (by linarith : (0:ℝ) ≤ 1+ue) hE)
      (by linarith : (0:ℝ) ≤ 1 - a)
    have q2 := mul_nonneg (by linarith : (0:ℝ) ≤ n + 1/2 - S - E) hηe
    have q3 := mul_nonneg (mul_nonneg hue (by linarith : (0:ℝ) ≤ n + 1/2)) hηe
    linarith
  have := mul_le_mul_of_nonneg_left h2' (by linarith : (0:ℝ) ≤ Γ)
  linarith

theorem aux_merge_up (F : Discovery.Rounding)
    (Γ SL SR EL ER nL nR dL dR aL aR r2 r5 r3 r6 r7 : ℝ)
    (hΓ : 1 ≤ Γ)
    (hSL0 : 0 ≤ SL) (hSLn : SL ≤ nL) (hSR0 : 0 ≤ SR) (hSRn : SR ≤ nR)
    (hEL : 0 ≤ EL) (hEL1 : EL ≤ 1/2) (hER : 0 ≤ ER) (hER1 : ER ≤ 1/2)
    (hdL0 : 0 ≤ dL) (hdL : dL ≤ Γ*(SL+EL)) (hdR0 : 0 ≤ dR) (hdR : dR ≤ Γ*(SR+ER))
    (haL0 : 0 ≤ aL) (haL1 : aL ≤ 1) (haR0 : 0 ≤ aR) (haR1 : aR ≤ 1)
    (h2p : 0 ≤ r2) (h2 : r2 ≤ aL*(1+F.ue) + F.ηe)
    (h5p : 0 ≤ r5) (h5 : r5 ≤ aR*(1+F.ue) + F.ηe)
    (h3 : F.mul (dL*r2) r3) (h6 : F.mul (dR*r5) r6) (h7 : F.add (r3+r6) r7) :
    r7 ≤ Γ*(1+F.u)^2*(1+F.ue)*(SL*aL+SR*aR + (EL+ER+(nL+nR+1)*F.ηe+2*F.η)) := by
  have hu := F.hu; have hue := F.hue
  have hη := F.hη; have hηe := F.hηe
  have pL := aux_up_prod Γ SL EL nL dL aL F.ue F.ηe r2 hΓ hSL0 hSLn hEL hEL1 hdL0 hdL
    haL0 haL1 hue hηe h2p h2
  have pR := aux_up_prod Γ SR ER nR dR aR F.ue F.ηe r5 hΓ hSR0 hSRn hER hER1 hdR0 hdR
    haR0 haR1 hue hηe h5p h5
  have mL := (aux_mul_bounds F _ _ (mul_nonneg hdL0 h2p) h3).2
  have mR := (aux_mul_bounds F _ _ (mul_nonneg hdR0 h5p) h6).2
  have h1u : (0:ℝ) ≤ 1 + F.u := by linarith
  have qL := mul_le_mul_of_nonneg_right pL h1u
  have qR := mul_le_mul_of_nonneg_right pR h1u
  have hnL : 0 ≤ nL := by linarith
  have hnR : 0 ≤ nR := by linarith
  have hY0 : 0 ≤ Γ*(1+F.ue)*(1+F.u)*(SL*aL+SR*aR+EL+ER+(nL+nR+1)*F.ηe) + 2*F.η := by
    have : (0:ℝ) ≤ Γ := by linarith
    positivity
  have hxy : r3 + r6 ≤ Γ*(1+F.ue)*(1+F.u)*(SL*aL+SR*aR+EL+ER+(nL+nR+1)*F.ηe) + 2*F.η := by
    linarith
  have b := aux_add_up F _ _ _ h7 hxy hY0
  have g1 : 1 ≤ Γ*(1+F.u)*(1+F.ue) :=
    one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le hΓ (by linarith))
      (by linarith)
  have g2 := mul_le_mul_of_nonneg_left g1 (by positivity : (0:ℝ) ≤ 2*F.η*(1+F.u))
  linarith

theorem aux_flat_ne (t : Discovery.Tree ℝ) (h : ∀ b ∈ t.leaves, b ≠ []) : t.flat ≠ [] := by
  induction t with
  | leaf b => exact h b (by simp [Tree.leaves])
  | node l r ihl _ =>
    have hl := ihl (fun b hb => h b (by simp only [Tree.leaves, List.mem_append]; exact Or.inl hb))
    simp only [Tree.flat]
    intro hh
    exact hl (List.append_eq_nil_iff.mp hh).1

theorem aux_leaf_lo (u ue ηe m : ℝ) (A : List ℝ) (h : ∀ x ∈ A, x ≤ m) :
    (1-ue) * (A.map fun x => Real.exp ((1+u)*(x-m))).sum - (A.length:ℝ) * ηe ≤
      (A.map fun x => max 0 (Real.exp ((x-m) - u*|x-m|) * (1-ue) - ηe)).sum := by
  induction A with
  | nil => simp
  | cons a A ih =>
    have ih := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha : a ≤ m := h a List.mem_cons_self
    have habs : |a - m| = m - a := by rw [abs_of_nonpos (by linarith)]; ring
    have e : (a - m) - u*|a-m| = (1+u)*(a-m) := by rw [habs]; ring
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    rw [e]
    have := le_max_right 0 (Real.exp ((1+u)*(a-m)) * (1-ue) - ηe)
    linarith

theorem aux_leaf_hi (u ue ηe m : ℝ) (A : List ℝ) (h : ∀ x ∈ A, x ≤ m) :
    (A.map fun x => Real.exp ((x-m) + u*|x-m|) * (1+ue) + ηe).sum ≤
      (1+ue) * (A.map fun x => Real.exp ((1-u)*(x-m))).sum + (A.length:ℝ) * ηe := by
  induction A with
  | nil => simp
  | cons a A ih =>
    have ih := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha : a ≤ m := h a List.mem_cons_self
    have habs : |a - m| = m - a := by rw [abs_of_nonpos (by linarith)]; ring
    have e : (a - m) + u*|a-m| = (1-u)*(a-m) := by rw [habs]; ring
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    rw [e]
    linarith

set_option maxHeartbeats 1600000 in
theorem aux_inv (F : Discovery.Rounding) (D : ℕ) (hu1 : F.u ≤ 1/16) (hue1 : F.ue ≤ 1/16) :
    ∀ (t : Discovery.Tree ℝ), (∀ b ∈ t.leaves, b ≠ []) → ∀ (k : ℕ), t.depth ≤ k →
      ((k:ℝ) + D + 1) * (F.u + F.ue) ≤ 1/4 → (t.flat.length : ℝ) * (F.η + F.ηe) ≤ F.u →
      ∀ st : State_a, Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
        st.m = lmax t.flat ∧
        (1 - F.u)^(D+2*k) * (1 - F.ue)^(k+1) *
            (t.flat.map fun x => Real.exp ((1+F.u)*(x - lmax t.flat))).sum
          - (t.flat.length:ℝ) * ((k:ℝ)+2) * (F.η+F.ηe) ≤ st.d ∧
        st.d ≤ (1 + F.u)^(D+2*k) * (1 + F.ue)^(k+1) *
            ((t.flat.map fun x => Real.exp ((1-F.u)*(x - lmax t.flat))).sum
              + 2 * (t.flat.length:ℝ) * ((k:ℝ)+1) * (F.η+F.ηe)) := by
  have hu := F.hu; have hue := F.hue
  have hη := F.hη; have hηe := F.hηe
  have hu1' := F.hu1
  have h1u : (0:ℝ) ≤ 1 - F.u := by linarith
  have h1ue : (0:ℝ) ≤ 1 - F.ue := by linarith
  intro t
  induction t with
  | leaf b =>
    intro hne k hk hK hN st h
    cases h with
    | leaf hb =>
    obtain ⟨v_m, v_d, r1, r2, h1, h2, hs, h4, rfl⟩ := hb
    subst h1; subst h2; subst h4
    have hflat : (Tree.leaf b).flat = b := rfl
    rw [hflat] at hN ⊢
    have hterm : ∀ x y, (∃ q1 q2, F.add (x - lmax b) q1 ∧ F.exp q1 q2 ∧ y = q2) →
        max 0 (Real.exp ((x - lmax b) - F.u*|x - lmax b|) * (1-F.ue) - F.ηe) ≤ y ∧
        y ≤ Real.exp ((x - lmax b) + F.u*|x - lmax b|) * (1+F.ue) + F.ηe := by
      rintro x y ⟨q1, q2, ha, he, rfl⟩
      have hq := abs_le.mp (F.add_err ha)
      obtain ⟨l, u', p⟩ := F.exp_bounds he
      have x1 : Real.exp ((x - lmax b) - F.u*|x - lmax b|) ≤ Real.exp q1 :=
        Real.exp_le_exp.mpr (by linarith [hq.1])
      have x2 : Real.exp q1 ≤ Real.exp ((x - lmax b) + F.u*|x - lmax b|) :=
        Real.exp_le_exp.mpr (by linarith [hq.2])
      constructor
      · apply max_le p
        linarith [mul_le_mul_of_nonneg_right x1 h1ue]
      · linarith [mul_le_mul_of_nonneg_right x2 (by linarith : (0:ℝ) ≤ 1 + F.ue)]
    obtain ⟨fl, fu⟩ := fsum_bounds F D _ _ _ (fun x => le_max_left _ _) hterm b _ hs
    have hle : ∀ x ∈ b, x ≤ lmax b := fun x hx => le_lmax hx
    have l1 := aux_leaf_lo F.u F.ue F.ηe (lmax b) b hle
    have l2 := aux_leaf_hi F.u F.ue F.ηe (lmax b) b hle
    have sp := aux_sum_nonneg_le (1+F.u) (lmax b) (by linarith) b hle
    have sm := aux_sum_nonneg_le (1-F.u) (lmax b) (by linarith) b hle
    have hn0 : (0:ℝ) ≤ (b.length:ℝ) := Nat.cast_nonneg _
    have hk0 : (0:ℝ) ≤ (k:ℝ) := Nat.cast_nonneg _
    refine ⟨rfl, ?_, ?_⟩
    · show _ ≤ v_d
      have hc0 : 0 ≤ (1-F.u)^D := pow_nonneg h1u _
      have hc1 : (1-F.u)^D ≤ 1 := pow_le_one₀ h1u (by linarith)
      have hp0 : 0 ≤ (1-F.u)^(2*k) := pow_nonneg h1u _
      have hp1 : (1-F.u)^(2*k) ≤ 1 := pow_le_one₀ h1u (by linarith)
      have hq0 : 0 ≤ (1-F.ue)^k := pow_nonneg h1ue _
      have hq1 : (1-F.ue)^k ≤ 1 := pow_le_one₀ h1ue (by linarith)
      have hpq : (1-F.u)^(2*k) * (1-F.ue)^k ≤ 1 := by
        have := mul_le_mul hp1 hq1 hq0 (by norm_num : (0:ℝ) ≤ 1)
        linarith
      rw [pow_add, pow_succ]
      have hX : 0 ≤ (1-F.u)^D * ((1-F.ue) *
          (b.map fun x => Real.exp ((1+F.u)*(x - lmax b))).sum) :=
        mul_nonneg hc0 (mul_nonneg h1ue sp.1)
      have A1 := mul_le_mul_of_nonneg_right hpq hX
      have A2 := mul_le_mul_of_nonneg_left l1 hc0
      have A3 : (1-F.u)^D * ((b.length:ℝ) * F.ηe) ≤ (b.length:ℝ) * F.ηe :=
        mul_le_of_le_one_left (mul_nonneg hn0 hηe) hc1
      have A4 : (b.length:ℝ) * F.ηe ≤ (b.length:ℝ) * ((k:ℝ)+2) * (F.η+F.ηe) := by
        have := mul_nonneg (mul_nonneg hn0 hk0) (add_nonneg hη hηe)
        have := mul_nonneg hn0 hη
        have := mul_nonneg hn0 hηe
        linarith
      linarith
    · show v_d ≤ _
      have h1u' : (1:ℝ) ≤ 1 + F.u := by linarith
      have h1ue' : (1:ℝ) ≤ 1 + F.ue := by linarith
      have hc0 : 1 ≤ (1+F.u)^D := one_le_pow₀ h1u'
      have hp1 : 1 ≤ (1+F.u)^(2*k) := one_le_pow₀ h1u'
      have hq1 : 1 ≤ (1+F.ue)^k := one_le_pow₀ h1ue'
      have hpq : 1 ≤ (1+F.u)^(2*k) * (1+F.ue)^k := one_le_mul_of_one_le_of_one_le hp1 hq1
      rw [pow_add, pow_succ]
      have B0 : (0:ℝ) ≤ (b.length:ℝ) * F.ηe := mul_nonneg hn0 hηe
      have B00 : (b.length:ℝ) * F.ηe ≤ 2 * (b.length:ℝ) * ((k:ℝ)+1) * (F.η+F.ηe) := by
        have := mul_nonneg (mul_nonneg hn0 hk0) (add_nonneg hη hηe)
        have := mul_nonneg hn0 hη
        linarith
      have hE0 : (0:ℝ) ≤ 2 * (b.length:ℝ) * ((k:ℝ)+1) * (F.η+F.ηe) := by linarith
      have hX : 0 ≤ (1+F.u)^D * ((1+F.ue) *
          ((b.map fun x => Real.exp ((1-F.u)*(x - lmax b))).sum
            + 2 * (b.length:ℝ) * ((k:ℝ)+1) * (F.η+F.ηe))) :=
        mul_nonneg (by linarith) (mul_nonneg (by linarith) (add_nonneg sm.1 hE0))
      have A1 := mul_le_mul_of_nonneg_right hpq hX
      have A2 := mul_le_mul_of_nonneg_left l2 (by linarith : (0:ℝ) ≤ (1+F.u)^D)
      have A3 : (1+F.u)^D * ((1+F.ue) * (b.map fun x => Real.exp ((1-F.u)*(x - lmax b))).sum
          + (b.length:ℝ) * F.ηe) ≤ (1+F.u)^D * ((1+F.ue) *
          ((b.map fun x => Real.exp ((1-F.u)*(x - lmax b))).sum
            + 2 * (b.length:ℝ) * ((k:ℝ)+1) * (F.η+F.ηe))) := by
        apply mul_le_mul_of_nonneg_left _ (by linarith)
        have := mul_nonneg hue hE0
        linarith
      linarith
  | node l r ihl ihr =>
    intro hne k hk hK hN st h
    cases h with
    | @node _ _ a c _ hL hR hmg =>
    obtain ⟨v_m, v_d, r1, r2, r3, r4, r5, r6, r7, hvm, h1, h2, h3, h4, h5, h6, h7, hvd, rfl⟩ := hmg
    subst hvm; subst hvd
    simp only [Tree.depth] at hk
    obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
    have hkl : l.depth ≤ k' := by omega
    have hkr : r.depth ≤ k' := by omega
    have hnel : ∀ b ∈ l.leaves, b ≠ [] := fun b hb =>
      hne b (by simp only [Tree.leaves, List.mem_append]; exact Or.inl hb)
    have hner : ∀ b ∈ r.leaves, b ≠ [] := fun b hb =>
      hne b (by simp only [Tree.leaves, List.mem_append]; exact Or.inr hb)
    have hfl := aux_flat_ne l hnel
    have hfr := aux_flat_ne r hner
    have hnL : (1:ℝ) ≤ (l.flat.length:ℝ) := by
      exact_mod_cast Nat.succ_le_of_lt (List.length_pos_iff.mpr hfl)
    have hnR : (1:ℝ) ≤ (r.flat.length:ℝ) := by
      exact_mod_cast Nat.succ_le_of_lt (List.length_pos_iff.mpr hfr)
    have hflat : (Tree.node l r).flat = l.flat ++ r.flat := rfl
    rw [hflat, List.length_append] at hN
    rw [hflat, List.length_append]
    have hK0 := hK
    push_cast at hN hK
    have hk0 : (0:ℝ) ≤ (k':ℝ) := Nat.cast_nonneg _
    have hD0 : (0:ℝ) ≤ (D:ℝ) := Nat.cast_nonneg _
    have hee : 0 ≤ F.η + F.ηe := add_nonneg hη hηe
    have hK' : ((k':ℝ) + D + 1) * (F.u + F.ue) ≤ 1/4 := by
      have := add_nonneg hu hue
      linarith
    have hNL : (l.flat.length:ℝ) * (F.η + F.ηe) ≤ F.u := by
      have := mul_nonneg (by linarith : (0:ℝ) ≤ (r.flat.length:ℝ)) hee
      linarith
    have hNR : (r.flat.length:ℝ) * (F.η + F.ηe) ≤ F.u := by
      have := mul_nonneg (by linarith : (0:ℝ) ≤ (l.flat.length:ℝ)) hee
      linarith
    obtain ⟨hmL, hloL, hupL⟩ := ihl hnel k' hkl hK' hNL a hL
    obtain ⟨hmR, hloR, hupR⟩ := ihr hner k' hkr hK' hNR c hR
    have hleL : ∀ x ∈ l.flat, x ≤ a.m := fun x hx => hmL ▸ le_lmax hx
    have hleR : ∀ x ∈ r.flat, x ≤ c.m := fun x hx => hmR ▸ le_lmax hx
    have hmemL : a.m ∈ l.flat := hmL ▸ lmax_mem hfl
    have hmemR : c.m ∈ r.flat := hmR ▸ lmax_mem hfr
    rw [lmax_append hfl hfr, ← hmL, ← hmR]
    rw [← hmL] at hloL hupL
    rw [← hmR] at hloR hupR
    rw [List.map_append, List.sum_append, List.map_append, List.sum_append]
    -- sums
    have spL := aux_sum_nonneg_le (1+F.u) a.m (by linarith) l.flat hleL
    have spR := aux_sum_nonneg_le (1+F.u) c.m (by linarith) r.flat hleR
    have smL := aux_sum_nonneg_le (1-F.u) a.m (by linarith) l.flat hleL
    have smR := aux_sum_nonneg_le (1-F.u) c.m (by linarith) r.flat hleR
    have s1L := aux_sum_ge_one (1+F.u) a.m l.flat hmemL
    have s1R := aux_sum_ge_one (1+F.u) c.m r.flat hmemR
    rw [← aux_sum_shift (1+F.u) a.m (max a.m c.m) l.flat,
      ← aux_sum_shift (1+F.u) c.m (max a.m c.m) r.flat,
      ← aux_sum_shift (1-F.u) a.m (max a.m c.m) l.flat,
      ← aux_sum_shift (1-F.u) c.m (max a.m c.m) r.flat]
    -- rounding of the references
    have hle1 : a.m - max a.m c.m ≤ 0 := by linarith [le_max_left a.m c.m]
    have hle4 : c.m - max a.m c.m ≤ 0 := by linarith [le_max_right a.m c.m]
    obtain ⟨b1l, b1u⟩ := aux_sub F _ _ h1 hle1
    obtain ⟨b4l, b4u⟩ := aux_sub F _ _ h4 hle4
    obtain ⟨e2l, e2u, e2p⟩ := F.exp_bounds h2
    obtain ⟨e5l, e5u, e5p⟩ := F.exp_bounds h5
    have x1 := Real.exp_le_exp.mpr b1l
    have x2 := Real.exp_le_exp.mpr b1u
    have x4 := Real.exp_le_exp.mpr b4l
    have x5 := Real.exp_le_exp.mpr b4u
    have h1ue' : (0:ℝ) ≤ 1 + F.ue := by linarith
    have lo2 : Real.exp ((1+F.u)*(a.m - max a.m c.m)) * (1 - F.ue) - F.ηe ≤ r2 := by
      linarith [mul_le_mul_of_nonneg_right x1 h1ue]
    have up2 : r2 ≤ Real.exp ((1-F.u)*(a.m - max a.m c.m)) * (1 + F.ue) + F.ηe := by
      linarith [mul_le_mul_of_nonneg_right x2 h1ue']
    have lo5 : Real.exp ((1+F.u)*(c.m - max a.m c.m)) * (1 - F.ue) - F.ηe ≤ r5 := by
      linarith [mul_le_mul_of_nonneg_right x4 h1ue]
    have up5 : r5 ≤ Real.exp ((1-F.u)*(c.m - max a.m c.m)) * (1 + F.ue) + F.ηe := by
      linarith [mul_le_mul_of_nonneg_right x5 h1ue']
    have aLp0 : 0 ≤ Real.exp ((1+F.u)*(a.m - max a.m c.m)) := (Real.exp_pos _).le
    have aRp0 : 0 ≤ Real.exp ((1+F.u)*(c.m - max a.m c.m)) := (Real.exp_pos _).le
    have aLm0 : 0 ≤ Real.exp ((1-F.u)*(a.m - max a.m c.m)) := (Real.exp_pos _).le
    have aRm0 : 0 ≤ Real.exp ((1-F.u)*(c.m - max a.m c.m)) := (Real.exp_pos _).le
    have aLp1 : Real.exp ((1+F.u)*(a.m - max a.m c.m)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      have := mul_nonneg (by linarith : (0:ℝ) ≤ 1 + F.u) (neg_nonneg.mpr hle1)
      linarith
    have aRp1 : Real.exp ((1+F.u)*(c.m - max a.m c.m)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      have := mul_nonneg (by linarith : (0:ℝ) ≤ 1 + F.u) (neg_nonneg.mpr hle4)
      linarith
    have aLm1 : Real.exp ((1-F.u)*(a.m - max a.m c.m)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      have := mul_nonneg h1u (neg_nonneg.mpr hle1)
      linarith
    have aRm1 : Real.exp ((1-F.u)*(c.m - max a.m c.m)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      have := mul_nonneg h1u (neg_nonneg.mpr hle4)
      linarith
    have s1 : 1 ≤ (l.flat.map fun x => Real.exp ((1+F.u)*(x - a.m))).sum
          * Real.exp ((1+F.u)*(a.m - max a.m c.m))
        + (r.flat.map fun x => Real.exp ((1+F.u)*(x - c.m))).sum
          * Real.exp ((1+F.u)*(c.m - max a.m c.m)) := by
      have p1 := mul_nonneg spL.1 aLp0
      have p2 := mul_nonneg spR.1 aRp0
      rcases le_total a.m c.m with hac | hac
      · have e0 : Real.exp ((1+F.u)*(c.m - max a.m c.m)) = 1 := by
          rw [max_eq_right hac]; simp
        rw [e0] at p2 ⊢
        linarith
      · have e0 : Real.exp ((1+F.u)*(a.m - max a.m c.m)) = 1 := by
          rw [max_eq_left hac]; simp
        rw [e0] at p1 ⊢
        linarith
    -- positivity of the children
    have posL := aux_pos F.u F.ue (F.η+F.ηe) D k' _ (l.flat.length:ℝ) hu hu1 hue hue1 hee s1L
      (by linarith) hK' hNL
    have posR := aux_pos F.u F.ue (F.η+F.ηe) D k' _ (r.flat.length:ℝ) hu hu1 hue hue1 hee s1R
      (by linarith) hK' hNR
    have hdL0 : 0 ≤ a.d := by linarith
    have hdR0 : 0 ≤ c.d := by linarith
    have hα0 : 0 ≤ (1 - F.u)^(D+2*k') * (1 - F.ue)^(k'+1) :=
      mul_nonneg (pow_nonneg h1u _) (pow_nonneg h1ue _)
    have hα1 : (1 - F.u)^(D+2*k') * (1 - F.ue)^(k'+1) ≤ 1 := by
      have := mul_le_mul (pow_le_one₀ (n := D+2*k') h1u (by linarith))
        (pow_le_one₀ (n := k'+1) h1ue (by linarith)) (pow_nonneg h1ue _)
        (by norm_num : (0:ℝ) ≤ 1)
      linarith
    have hΓ1 : 1 ≤ (1 + F.u)^(D+2*k') * (1 + F.ue)^(k'+1) :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (one_le_pow₀ (by linarith))
    have hk2 : (0:ℝ) ≤ (k':ℝ) + 2 := by linarith
    have hl0 : (0:ℝ) ≤ (l.flat.length:ℝ) := by linarith
    have hr0 : (0:ℝ) ≤ (r.flat.length:ℝ) := by linarith
    have hELl : 0 ≤ (l.flat.length:ℝ) * ((k':ℝ)+2) * (F.η+F.ηe) :=
      mul_nonneg (mul_nonneg hl0 hk2) hee
    have hERl : 0 ≤ (r.flat.length:ℝ) * ((k':ℝ)+2) * (F.η+F.ηe) :=
      mul_nonneg (mul_nonneg hr0 hk2) hee
    have hku : ((k':ℝ)+1) * F.u ≤ 1/4 := by
      have := mul_nonneg hD0 hu
      have := mul_nonneg (by linarith : (0:ℝ) ≤ (k':ℝ) + D + 1) hue
      linarith
    have hk1 : (0:ℝ) ≤ (k':ℝ) + 1 := by linarith
    have hELu : 0 ≤ 2 * (l.flat.length:ℝ) * ((k':ℝ)+1) * (F.η+F.ηe) :=
      mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hl0) hk1) hee
    have hERu : 0 ≤ 2 * (r.flat.length:ℝ) * ((k':ℝ)+1) * (F.η+F.ηe) :=
      mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hr0) hk1) hee
    have hELu1 : 2 * (l.flat.length:ℝ) * ((k':ℝ)+1) * (F.η+F.ηe) ≤ 1/2 := by
      have := mul_le_mul_of_nonneg_left hNL hk1
      linarith
    have hERu1 : 2 * (r.flat.length:ℝ) * ((k':ℝ)+1) * (F.η+F.ηe) ≤ 1/2 := by
      have := mul_le_mul_of_nonneg_left hNR hk1
      linarith
    have posN := aux_pos F.u F.ue (F.η+F.ηe) D (k'+1) _
      ((l.flat.length:ℝ) + (r.flat.length:ℝ)) hu hu1 hue hue1 hee s1
      (by linarith) hK0 hN
    have hpowl : (1 - F.u)^(D+2*(k'+1)) * (1 - F.ue)^(k'+1+1) =
        (1 - F.u)^(D+2*k') * (1 - F.ue)^(k'+1) * (1-F.u)^2 * (1-F.ue) := by ring
    have hpowu : (1 + F.u)^(D+2*(k'+1)) * (1 + F.ue)^(k'+1+1) =
        (1 + F.u)^(D+2*k') * (1 + F.ue)^(k'+1) * (1+F.u)^2 * (1+F.ue) := by ring
    rw [hpowl] at posN
    rw [hpowl, hpowu]
    push_cast at posN ⊢
    have hpre : 0 ≤ (1 + F.u)^(D+2*k') * (1 + F.ue)^(k'+1) * (1+F.u)^2 * (1+F.ue) :=
      mul_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) (by linarith)
    have hη2 := mul_nonneg (by linarith : (0:ℝ) ≤ (l.flat.length:ℝ) + r.flat.length - 2) hη
    have hη1 := mul_nonneg (by linarith : (0:ℝ) ≤ (l.flat.length:ℝ) + r.flat.length - 1) hη
    have hηe1 := mul_nonneg (by linarith : (0:ℝ) ≤ (l.flat.length:ℝ) + r.flat.length - 1) hηe
    have ml := aux_merge_low F hue1 _ _ _ _ _ _ _ a.d c.d _ _ r2 r5 r3 r6 v_d hα0 hα1
      spL.1 spL.2 spR.1 spR.2 hELl hERl hloL hdL0 hloR hdR0 aLp0 aLp1 aRp0 aRp1
      lo2 e2p lo5 e5p h3 h6 h7 (by linarith)
    have mu := aux_merge_up F _ _ _ _ _ _ _ a.d c.d _ _ r2 r5 r3 r6 v_d hΓ1
      smL.1 smL.2 smR.1 smR.2 hELu hELu1 hERu hERu1 hdL0 hupL hdR0 hupR
      aLm0 aLm1 aRm0 aRm1 e2p up2 e5p up5 h3 h6 h7
    refine ⟨rfl, ?_, ?_⟩
    · show _ ≤ v_d
      linarith
    · show v_d ≤ _
      refine mu.trans (mul_le_mul_of_nonneg_left ?_ hpre)
      linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 4 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
      |Real.log (znorm st) - Real.log ((X.map Real.exp).sum)| ≤ ((F.u * (gapG X)) + ((X.length : ℝ) * (F.u ^ 2)) + (((9 : ℝ) * ((1 : ℝ) / 8)) * ((D : ℝ) + ((2 : ℝ) * (t.depth : ℝ)) + (1 : ℝ)) * F.u) + (((9 : ℝ) * ((1 : ℝ) / 8)) * ((t.depth : ℝ) + (1 : ℝ)) * F.ue) + ((4 : ℝ) * (X.length : ℝ) * ((t.depth : ℝ) + (2 : ℝ)) * (F.η + F.ηe))) := by
  intro F D lo hi X hX _ hsmall hN t ht hne hK st h
  obtain ⟨hu1, hue1, _⟩ := hsmall
  have hu := F.hu; have hue := F.hue; have hη := F.hη; have hηe := F.hηe; have hul := F.hul
  have hu1' := F.hu1
  have hk0 : (0:ℝ) ≤ (t.depth:ℝ) := Nat.cast_nonneg _
  have hD0 : (0:ℝ) ≤ (D:ℝ) := Nat.cast_nonneg _
  have hn0 : (0:ℝ) ≤ (X.length:ℝ) := Nat.cast_nonneg _
  have hee : 0 ≤ F.η + F.ηe := add_nonneg hη hηe
  have hK' : ((t.depth:ℝ) + D + 1) * (F.u + F.ue) ≤ 1/4 := by
    have := mul_nonneg (by linarith : (0:ℝ) ≤ (t.depth:ℝ) + D + 1) hul
    linarith
  obtain ⟨hm, hlo, hup⟩ := aux_inv F D hu1 hue1 t hne t.depth le_rfl hK'
    (by rw [ht]; exact hN) st h
  rw [ht] at hm hlo hup
  have hle : ∀ x ∈ X, x ≤ lmax X := fun x hx => le_lmax hx
  have hZm : Real.exp (lmax X) ≤ (X.map Real.exp).sum :=
    List.single_le_sum (fun y hy => by
      obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
      exact (Real.exp_pos _).le) _ (List.mem_map.mpr ⟨lmax X, lmax_mem hX, rfl⟩)
  have hM : 0 < Real.exp (lmax X) := Real.exp_pos _
  have hZpos : 0 < (X.map Real.exp).sum := lt_of_lt_of_le hM hZm
  have hW : (X.map fun x => Real.exp x * (lmax X - x)).sum
      = gapG X * (X.map Real.exp).sum := by
    rw [gapG, div_mul_cancel₀ _ hZpos.ne']
  have hJ := aux_sum_lower F.u (lmax X) (gapG X) X
  have hU := aux_sum_upper F.u (lmax X) hu hu1 X hle
  rw [hW] at hJ hU
  have hS1 := aux_sum_ge_one (1+F.u) (lmax X) X (lmax_mem hX)
  have hSm := aux_sum_nonneg_le (1-F.u) (lmax X) (by linarith) X hle
  have hpos := aux_pos F.u F.ue (F.η+F.ηe) D t.depth _ (X.length:ℝ) hu hu1 hue hue1 hee hS1
    hn0 hK' hN
  have hc1 := aux_pow_low F.u hu hu1 (D+2*t.depth)
  have hc2 := aux_pow_low F.ue hue hue1 (t.depth+1)
  have hg1 := aux_pow_up F.u hu (D+2*t.depth)
  have hg2 := aux_pow_up F.ue hue (t.depth+1)
  have hz : znorm st = st.d * Real.exp (lmax X) := by
    rw [znorm, one_div_div, zero_sub, Real.exp_neg, div_inv_eq_mul, hm]
  have hE1 : 0 ≤ (X.length:ℝ) * ((t.depth:ℝ)+2) * (F.η+F.ηe) :=
    mul_nonneg (mul_nonneg hn0 (by linarith)) hee
  have hE2 : 0 ≤ 2 * (X.length:ℝ) * ((t.depth:ℝ)+1) * (F.η+F.ηe) :=
    mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hn0) (by linarith)) hee
  have hnu : 0 ≤ (X.length:ℝ) * F.u^2 := mul_nonneg hn0 (sq_nonneg _)
  have hcl := mul_le_mul hc1 hc2 (Real.exp_pos _).le
    (pow_nonneg (by linarith : (0:ℝ) ≤ 1 - F.u) _)
  have hgu := mul_le_mul hg1 hg2 (pow_nonneg (by linarith : (0:ℝ) ≤ 1 + F.ue) _)
    (Real.exp_pos _).le
  have hc0 : 0 ≤ (1 - F.u)^(D+2*t.depth) * (1 - F.ue)^(t.depth+1) :=
    le_trans (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le) hcl
  have hΓ0 : 0 ≤ (1 + F.u)^(D+2*t.depth) * (1 + F.ue)^(t.depth+1) :=
    mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)
  have m1 := mul_nonneg hD0 hu
  have m2 := mul_nonneg hk0 hu
  have m3 := mul_nonneg hk0 hue
  have m4 := mul_nonneg (mul_nonneg hn0 hk0) hee
  have m5 := mul_nonneg hn0 hee
  rw [hz]
  generalize (X.map fun x => Real.exp ((1+F.u)*(x - lmax X))).sum = Sp at *
  generalize (X.map fun x => Real.exp ((1-F.u)*(x - lmax X))).sum = Sm at *
  generalize (X.map Real.exp).sum = Z at *
  generalize gapG X = G at *
  generalize (X.length:ℝ) = n at *
  generalize Real.exp (lmax X) = M at *
  generalize (1 - F.u)^(D+2*t.depth) * (1 - F.ue)^(t.depth+1) = c at *
  generalize (1 + F.u)^(D+2*t.depth) * (1 + F.ue)^(t.depth+1) = Γ at *
  have hJ' : Real.exp (-(F.u*G)) * Z ≤ M * Sp := by
    have e : (1 + F.u*G) * Z - F.u * (G * Z) = Z := by ring
    rwa [e] at hJ
  have hsub := aux_sub_exp (c*Sp) _ hpos hE1
  have hlow : Z * Real.exp (-(9/8 * (((D+2*t.depth : ℕ):ℝ) * F.u)
        + 9/8 * (((t.depth+1 : ℕ):ℝ) * F.ue) + F.u*G
        + 4 * (n * ((t.depth:ℝ)+2) * (F.η+F.ηe)))) ≤ st.d * M := by
    have hx : Real.exp (-(9/8 * (((D+2*t.depth : ℕ):ℝ) * F.u)
        + 9/8 * (((t.depth+1 : ℕ):ℝ) * F.ue) + F.u*G
        + 4 * (n * ((t.depth:ℝ)+2) * (F.η+F.ηe))))
        = Real.exp (-(9/8 * (((D+2*t.depth : ℕ):ℝ) * F.u)))
          * Real.exp (-(9/8 * (((t.depth+1 : ℕ):ℝ) * F.ue)))
          * Real.exp (-(F.u*G))
          * Real.exp (-(4 * (n * ((t.depth:ℝ)+2) * (F.η+F.ηe)))) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [hx]
    have t0 : 0 ≤ Real.exp (-(F.u*G)) * Z
        * Real.exp (-(4 * (n * ((t.depth:ℝ)+2) * (F.η+F.ηe)))) :=
      mul_nonneg (mul_nonneg (Real.exp_pos _).le hZpos.le) (Real.exp_pos _).le
    have t1 := mul_le_mul_of_nonneg_right hcl t0
    have t2 := mul_le_mul_of_nonneg_left hJ'
      (mul_nonneg hc0 (Real.exp_pos (-(4 * (n * ((t.depth:ℝ)+2) * (F.η+F.ηe))))).le)
    have t3 := mul_le_mul_of_nonneg_right (hsub.trans hlo) hM.le
    linarith
  have hupp : st.d * M ≤ Z * Real.exp ((((D+2*t.depth : ℕ):ℝ) * F.u)
        + (((t.depth+1 : ℕ):ℝ) * F.ue)
        + (F.u*G + n * F.u^2 + 2 * n * ((t.depth:ℝ)+1) * (F.η+F.ηe))) := by
    rw [Real.exp_add, Real.exp_add]
    have y1 := Real.add_one_le_exp (F.u*G + n * F.u^2 + 2 * n * ((t.depth:ℝ)+1) * (F.η+F.ηe))
    have a1 := mul_le_mul_of_nonneg_right hup hM.le
    have a2 : (Sm + 2 * n * ((t.depth:ℝ)+1) * (F.η+F.ηe)) * M
        ≤ Z * (F.u*G + n * F.u^2 + 2 * n * ((t.depth:ℝ)+1) * (F.η+F.ηe) + 1) := by
      have q1 := mul_le_mul_of_nonneg_left hZm hnu
      have q2 := mul_le_mul_of_nonneg_left hZm hE2
      linarith
    have a3 := mul_le_mul_of_nonneg_left a2 hΓ0
    have a4 := mul_le_mul_of_nonneg_left y1 (mul_nonneg hΓ0 hZpos.le)
    have a5 := mul_le_mul_of_nonneg_right hgu (mul_nonneg hZpos.le
      (Real.exp_pos (F.u*G + n * F.u^2 + 2 * n * ((t.depth:ℝ)+1) * (F.η+F.ηe))).le)
    linarith
  have hzpos : 0 < st.d * M :=
    lt_of_lt_of_le (mul_pos hZpos (Real.exp_pos _)) hlow
  have L1 := Real.log_le_log (mul_pos hZpos (Real.exp_pos _)) hlow
  have L2 := Real.log_le_log hzpos hupp
  rw [Real.log_mul hZpos.ne' (Real.exp_pos _).ne', Real.log_exp] at L1 L2
  push_cast at L1 L2
  rw [abs_le]
  constructor <;> linarith

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.SoftmaxOnline
