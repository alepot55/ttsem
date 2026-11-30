import FPStatements

namespace Discovery.FP.VarianceWelford

open Discovery Discovery.Library.VarianceWelford

-- helper lemmas here


theorem pw_aux (g : ℝ) (hg : 0 ≤ g) (m : ℕ) (hm : (m:ℝ)*g ≤ 1) :
    (1+g)^m ≤ 1 + m*g + (m*g)^2 := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hm' : (m:ℝ)*g ≤ 1 := by
      have : (0:ℝ) ≤ g := hg
      push_cast at hm; nlinarith
    have h := ih hm'
    have hm0 : (0:ℝ) ≤ m := Nat.cast_nonneg m
    rw [pow_succ]
    push_cast
    have h1 : (1+g)^m * (1+g) ≤ (1 + m*g + (m*g)^2) * (1+g) :=
      mul_le_mul_of_nonneg_right h (by linarith)
    have h2 : 0 ≤ (m:ℝ)*g := mul_nonneg hm0 hg
    nlinarith [mul_nonneg h2 (sub_nonneg.2 hm'), mul_nonneg hg hg, mul_nonneg (mul_nonneg h2 hg) (sub_nonneg.2 hm')]

theorem abs_sum_map_le {E : Type*} (f : E → ℝ) (l : List E) :
    |(l.map f).sum| ≤ (l.map (fun x => |f x|)).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact le_trans (abs_add_le _ _) (by linarith)

theorem feval_err (F : Rounding) {E : Type*} (term : E → ℝ → Prop) (f g : E → ℝ)
    (hg : ∀ x, 0 ≤ g x)
    (t : Tree E) (w : ℝ) (hterm : ∀ x y, x ∈ t.flat → term x y → |y - f x| ≤ g x)
    (h : Tree.FEval (fun b y => ∃ x, b = [x] ∧ term x y) (fun a c y => F.add (a + c) y) t w) :
    |w - (t.flat.map f).sum| ≤ (1+F.u)^t.depth * (t.flat.map (fun x => |f x| + g x)).sum
        - (t.flat.map (fun x => |f x|)).sum := by
  induction h with
  | leaf hb =>
    obtain ⟨x, rfl, hx⟩ := hb
    simp [Tree.flat, Tree.depth]
    have := hterm x _ (by simp [Tree.flat]) hx
    linarith
  | @node l r a c w hl hr hadd ih1 ih2 =>
    obtain ⟨δ, hδ, hw⟩ := hadd
    have ih1 := ih1 (fun x y hx => hterm x y (by simp [Tree.flat]; exact Or.inl hx))
    have ih2 := ih2 (fun x y hx => hterm x y (by simp [Tree.flat]; exact Or.inr hx))
    simp only [Tree.flat, Tree.depth, List.map_append, List.sum_append] at *
    set Sl := (l.flat.map f).sum
    set Sr := (r.flat.map f).sum
    set Fl := (l.flat.map (fun x => |f x|)).sum
    set Fr := (r.flat.map (fun x => |f x|)).sum
    set Al := (l.flat.map (fun x => |f x| + g x)).sum
    set Ar := (r.flat.map (fun x => |f x| + g x)).sum
    have hSl : |Sl| ≤ Fl := by
      have := abs_sum_map_le f l.flat
      simpa [Sl, Fl] using this
    have hSr : |Sr| ≤ Fr := by
      have := abs_sum_map_le f r.flat
      simpa [Sr, Fr] using this
    have hAl : 0 ≤ Al := List.sum_nonneg (by
      intro x hx
      simp only [List.mem_map] at hx
      obtain ⟨y, _, rfl⟩ := hx
      exact add_nonneg (abs_nonneg _) (hg y))
    have hAr : 0 ≤ Ar := List.sum_nonneg (by
      intro x hx
      simp only [List.mem_map] at hx
      obtain ⟨y, _, rfl⟩ := hx
      exact add_nonneg (abs_nonneg _) (hg y))
    have hu0 := F.hu
    have hP : (1:ℝ) ≤ 1 + F.u := by linarith
    have hml : (1+F.u)^l.depth ≤ (1+F.u)^(max l.depth r.depth) :=
      pow_le_pow_right₀ hP (le_max_left _ _)
    have hmr : (1+F.u)^r.depth ≤ (1+F.u)^(max l.depth r.depth) :=
      pow_le_pow_right₀ hP (le_max_right _ _)
    have e1 : |a - Sl| ≤ (1+F.u)^(max l.depth r.depth) * Al - Fl := by
      have := mul_le_mul_of_nonneg_right hml hAl
      linarith
    have e2 : |c - Sr| ≤ (1+F.u)^(max l.depth r.depth) * Ar - Fr := by
      have := mul_le_mul_of_nonneg_right hmr hAr
      linarith
    have key : w - (Sl + Sr) = ((a - Sl) + (c - Sr)) * (1 + δ) + δ * (Sl + Sr) := by
      rw [hw]; ring
    rw [key]
    have h3 : |((a - Sl) + (c - Sr)) * (1 + δ)| ≤ (|a - Sl| + |c - Sr|) * (1 + F.u) := by
      rw [abs_mul]
      have : |1 + δ| ≤ 1 + F.u := by
        calc |1+δ| ≤ |(1:ℝ)| + |δ| := abs_add_le _ _
          _ ≤ 1 + F.u := by simp; linarith
      exact mul_le_mul (abs_add_le _ _) this (abs_nonneg _) (by positivity)
    have h4 : |δ * (Sl + Sr)| ≤ F.u * (Fl + Fr) := by
      rw [abs_mul]
      exact mul_le_mul hδ (le_trans (abs_add_le _ _) (by linarith)) (abs_nonneg _) hu0
    have h5 := abs_add_le (((a - Sl) + (c - Sr)) * (1 + δ)) (δ * (Sl + Sr))
    have h6 : (|a - Sl| + |c - Sr|) * (1 + F.u) ≤
        ((1+F.u)^(max l.depth r.depth) * Al - Fl + ((1+F.u)^(max l.depth r.depth) * Ar - Fr)) * (1 + F.u) :=
      mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    rw [pow_succ]
    nlinarith

theorem fsum_err (F : Rounding) {E : Type*} (D : ℕ) (term : E → ℝ → Prop) (f g : E → ℝ)
    (hg : ∀ x, 0 ≤ g x)
    (A : List E) (w : ℝ) (hterm : ∀ x y, x ∈ A → term x y → |y - f x| ≤ g x)
    (h : fsum F D term A w) :
    |w - (A.map f).sum| ≤ ((1+F.u)^D - 1) * (A.map (fun x => |f x|)).sum
      + (1+F.u)^D * (A.map g).sum := by
  obtain ⟨t, hflat, _, hd, hev⟩ := h
  have := feval_err F term f g hg t w (fun x y hx => hterm x y (hflat ▸ hx)) hev
  rw [hflat] at this
  have hP : (1:ℝ) ≤ 1 + F.u := by linarith [F.hu]
  have hpd : (1+F.u)^t.depth ≤ (1+F.u)^D := pow_le_pow_right₀ hP hd
  have hS : (A.map (fun x => |f x| + g x)).sum = (A.map (fun x => |f x|)).sum + (A.map g).sum := by
    rw [List.sum_map_add]
  have hnn : 0 ≤ (A.map (fun x => |f x| + g x)).sum := List.sum_nonneg (by
      intro x hx
      simp only [List.mem_map] at hx
      obtain ⟨y, _, rfl⟩ := hx
      exact add_nonneg (abs_nonneg _) (hg y))
  have h7 := mul_le_mul_of_nonneg_right hpd hnn
  rw [hS] at h7 this
  nlinarith


theorem pr2 (a b u : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (ha : |a| ≤ u) (hb : |b| ≤ u) :
    |(1+a)*(1+b) - 1| ≤ 201/100*u := by
  have e : (1+a)*(1+b) - 1 = a + b + a*b := by ring
  have hab : |a*b| ≤ u*u := by rw [abs_mul]; exact mul_le_mul ha hb (abs_nonneg _) hu0
  rw [e]
  have := abs_add_le (a+b) (a*b)
  have := abs_add_le a b
  nlinarith [mul_nonneg hu0 (sub_nonneg.2 hu)]

theorem pr3 (a b c u : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (ha : |a| ≤ u) (hb : |b| ≤ u)
    (hc : |c| ≤ u) : |(1+a)*(1+b)*(1+c) - 1| ≤ 302/100*u := by
  have e : (1+a)*(1+b)*(1+c) - 1 = ((1+a)*(1+b) - 1) + c + ((1+a)*(1+b) - 1)*c := by ring
  have h2 := pr2 a b u hu0 hu ha hb
  have hab : |((1+a)*(1+b) - 1)*c| ≤ (201/100*u)*u := by
    rw [abs_mul]; exact mul_le_mul h2 hc (abs_nonneg _) (by positivity)
  rw [e]
  have := abs_add_le (((1+a)*(1+b) - 1) + c) (((1+a)*(1+b) - 1)*c)
  have := abs_add_le ((1+a)*(1+b) - 1) c
  nlinarith [mul_nonneg hu0 (sub_nonneg.2 hu)]

theorem pr4 (a b c d u : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (ha : |a| ≤ u) (hb : |b| ≤ u)
    (hc : |c| ≤ u) (hd : |d| ≤ u) : |(1+a)*(1+b)*(1+c)*(1+d) - 1| ≤ 405/100*u := by
  have e : (1+a)*(1+b)*(1+c)*(1+d) - 1 =
      ((1+a)*(1+b)*(1+c) - 1) + d + ((1+a)*(1+b)*(1+c) - 1)*d := by ring
  have h2 := pr3 a b c u hu0 hu ha hb hc
  have hab : |((1+a)*(1+b)*(1+c) - 1)*d| ≤ (302/100*u)*u := by
    rw [abs_mul]; exact mul_le_mul h2 hd (abs_nonneg _) (by positivity)
  rw [e]
  have := abs_add_le (((1+a)*(1+b)*(1+c) - 1) + d) (((1+a)*(1+b)*(1+c) - 1)*d)
  have := abs_add_le ((1+a)*(1+b)*(1+c) - 1) d
  nlinarith [mul_nonneg hu0 (sub_nonneg.2 hu)]

theorem mean_step (F : Rounding) (hu : F.u ≤ 1/256) (n p Lμ Rμ Lf Rf M E r1 r2 r3 r4 : ℝ)
    (hn : 2 ≤ n) (hηn : n * F.η ≤ F.u) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hE : 0 ≤ E)
    (hL : |Lf - Lμ| ≤ E) (hR : |Rf - Rμ| ≤ E) (hLM : |Lμ| ≤ M) (hRM : |Rμ| ≤ M)
    (h1 : F.add (Rf - Lf) r1) (h2 : F.mul p r2) (h3 : F.mul (r1 * r2) r3)
    (h4 : F.add (Lf + r3) r4) :
    |r4 - (Lμ + (Rμ - Lμ) * p)| ≤ (1 + 81/10 * F.u) * E + 81/10 * F.u * M + (1 + F.u) * F.η := by
  obtain ⟨a1, ha1, e1⟩ := h1
  obtain ⟨a2, e2, ha2, he2, e2', -⟩ := h2
  obtain ⟨a3, e3, ha3, he3, e3', -⟩ := h3
  obtain ⟨a4, ha4, e4⟩ := h4
  have hu0 := F.hu
  have hη0 := F.hη
  have hηu : F.η ≤ F.u / 2 := by nlinarith
  set u := F.u
  set η := F.η
  set dt := Rf - Lf with hdt
  have hM0 : 0 ≤ M := le_trans (abs_nonneg _) hLM
  -- X
  have hX : |Lf + dt * p - (Lμ + (Rμ - Lμ) * p)| ≤ E := by
    have : Lf + dt * p - (Lμ + (Rμ - Lμ) * p) = (1 - p) * (Lf - Lμ) + p * (Rf - Rμ) := by
      rw [hdt]; ring
    rw [this]
    calc _ ≤ |(1 - p) * (Lf - Lμ)| + |p * (Rf - Rμ)| := abs_add_le _ _
      _ = (1-p) * |Lf - Lμ| + p * |Rf - Rμ| := by
          rw [abs_mul, abs_mul, abs_of_nonneg hp0, abs_of_nonneg (by linarith)]
      _ ≤ (1-p) * E + p * E := by
          apply add_le_add
          · exact mul_le_mul_of_nonneg_left hL (by linarith)
          · exact mul_le_mul_of_nonneg_left hR hp0
      _ = E := by ring
  -- Y
  have hθ := pr3 a1 a2 a3 u hu0 hu ha1 ha2 ha3
  have hY : |r3 - dt * p| ≤ 353/100 * u * (2*M + 2*E) + η := by
    have hr3 : r3 - dt * p = dt * p * ((1+a1)*(1+a2)*(1+a3) - 1) + dt * ((1+a1)*(1+a3)*e2) + e3 := by
      rw [e3', e1, e2']; ring
    rw [hr3]
    have hdt1 : |dt| ≤ 2*M + 2*E := by
      have : dt = (Rf - Rμ) - (Lf - Lμ) + (Rμ - Lμ) := by rw [hdt]; ring
      rw [this]
      calc _ ≤ |(Rf - Rμ) - (Lf - Lμ)| + |Rμ - Lμ| := abs_add_le _ _
        _ ≤ (|Rf - Rμ| + |Lf - Lμ|) + (|Rμ| + |Lμ|) :=
            add_le_add (abs_sub _ _) (abs_sub _ _)
        _ ≤ _ := by linarith
    have t1 : |dt * p * ((1+a1)*(1+a2)*(1+a3) - 1)| ≤ |dt| * (302/100*u) := by
      rw [abs_mul, abs_mul, abs_of_nonneg hp0]
      have : p * |(1+a1)*(1+a2)*(1+a3) - 1| ≤ 302/100*u := by
        calc _ ≤ 1 * (302/100*u) := mul_le_mul hp1 hθ (abs_nonneg _) (by norm_num)
          _ = _ := by ring
      calc |dt| * p * |(1+a1)*(1+a2)*(1+a3) - 1| = |dt| * (p * |(1+a1)*(1+a2)*(1+a3) - 1|) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left this (abs_nonneg _)
    have t2 : |dt * ((1+a1)*(1+a3)*e2)| ≤ |dt| * (51/100 * u) := by
      rw [abs_mul]
      apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
      rw [abs_mul, abs_mul]
      have b1 : |1 + a1| ≤ 1 + u := le_trans (abs_add_le _ _) (by simp; linarith)
      have b3 : |1 + a3| ≤ 1 + u := le_trans (abs_add_le _ _) (by simp; linarith)
      have : |1 + a1| * |1 + a3| ≤ (1+u)*(1+u) := mul_le_mul b1 b3 (abs_nonneg _) (by linarith)
      have h5 : |1 + a1| * |1 + a3| * |e2| ≤ (1+u)*(1+u) * η :=
        mul_le_mul this he2 (abs_nonneg _) (by positivity)
      have h7 : (1+u)*(1+u) ≤ 101/100 := by nlinarith
      have h8 : (1+u)*(1+u) * η ≤ 101/100 * (u/2) :=
        mul_le_mul h7 hηu hη0 (by norm_num)
      linarith
    have t3 : |e3| ≤ η := he3
    have := abs_add_le (dt * p * ((1+a1)*(1+a2)*(1+a3) - 1) + dt * ((1+a1)*(1+a3)*e2)) e3
    have := abs_add_le (dt * p * ((1+a1)*(1+a2)*(1+a3) - 1)) (dt * ((1+a1)*(1+a3)*e2))
    have h6 : |dt| * (353/100 * u) ≤ 353/100 * u * (2*M + 2*E) := by
      have := mul_le_mul_of_nonneg_left hdt1 (by positivity : (0:ℝ) ≤ 353/100 * u)
      linarith
    have h9 : |dt| * (302/100*u) + |dt| * (51/100 * u) = |dt| * (353/100 * u) := by ring
    linarith
  -- final
  have hμ' : |Lμ + (Rμ - Lμ) * p| ≤ M := by
    have : Lμ + (Rμ - Lμ) * p = (1-p) * Lμ + p * Rμ := by ring
    rw [this]
    calc _ ≤ |(1 - p) * Lμ| + |p * Rμ| := abs_add_le _ _
      _ = (1-p) * |Lμ| + p * |Rμ| := by
          rw [abs_mul, abs_mul, abs_of_nonneg hp0, abs_of_nonneg (by linarith)]
      _ ≤ (1-p) * M + p * M := by
          apply add_le_add
          · exact mul_le_mul_of_nonneg_left hLM (by linarith)
          · exact mul_le_mul_of_nonneg_left hRM hp0
      _ = M := by ring
  have hfin : r4 - (Lμ + (Rμ - Lμ) * p) =
      ((Lf + dt * p - (Lμ + (Rμ - Lμ) * p)) + (r3 - dt * p)) * (1 + a4) + a4 * (Lμ + (Rμ - Lμ) * p) := by
    rw [e4]; ring
  rw [hfin]
  have b4 : |1 + a4| ≤ 1 + u := le_trans (abs_add_le _ _) (by simp; linarith)
  have s1 : |((Lf + dt * p - (Lμ + (Rμ - Lμ) * p)) + (r3 - dt * p)) * (1 + a4)| ≤ (E + (353/100 * u * (2*M + 2*E) + η)) * (1+u) := by
    rw [abs_mul]
    exact mul_le_mul (le_trans (abs_add_le _ _) (add_le_add hX hY)) b4 (abs_nonneg _) (by
      have := abs_nonneg (r3 - dt * p); linarith [le_trans (abs_nonneg _) hX])
  have s2 : |a4 * (Lμ + (Rμ - Lμ) * p)| ≤ u * M := by
    rw [abs_mul]; exact mul_le_mul ha4 hμ' (abs_nonneg _) hu0
  have := abs_add_le (((Lf + dt * p - (Lμ + (Rμ - Lμ) * p)) + (r3 - dt * p)) * (1 + a4)) (a4 * (Lμ + (Rμ - Lμ) * p))
  have k1 := mul_nonneg hE (mul_nonneg hu0 (sub_nonneg.2 hu))
  have k2 := mul_nonneg hM0 (mul_nonneg hu0 (sub_nonneg.2 hu))
  have k3 : (E + (353/100 * u * (2*M + 2*E) + η)) * (1+u) + u * M ≤
      (1 + 81/10 * u) * E + 81/10 * u * M + (1 + u) * η := by
    nlinarith [mul_nonneg hE hu0, mul_nonneg hM0 hu0, mul_nonneg hη0 hu0]
  linarith


theorem abs_one_add_le (a u : ℝ) (h : |a| ≤ u) : |1 + a| ≤ 1 + u := by
  have := abs_add_le (1:ℝ) a
  rw [abs_one] at this
  linarith

theorem abs_add5(a b c d e : ℝ) : |a + b + c + d + e| ≤ |a| + |b| + |c| + |d| + |e| := by
  have h1 := abs_add_le (a + b + c + d) e
  have h2 := abs_add_le (a + b + c) d
  have h3 := abs_add_le (a + b) c
  have h4 := abs_add_le a b
  linarith

set_option maxHeartbeats 1600000 in
theorem T_step (F : Rounding) (hu : F.u ≤ 1/256) (Ln Rn n δ dt E r5 r6 r7 r8 r9 r10 : ℝ)
    (hLn : 1 ≤ Ln) (hRn : 1 ≤ Rn) (hn : n = Ln + Rn) (hηn : n * F.η ≤ F.u) (hE : 0 ≤ E)
    (hd : |dt - δ| ≤ 2 * E)
    (h5 : F.add dt r5) (h6 : F.add dt r6) (h7 : F.mul (Ln * Rn) r7) (h8 : F.mul (r7 / n) r8)
    (h9 : F.mul (r5 * r6) r9) (h10 : F.mul (r9 * r8) r10) :
    |r10 - δ * δ * (Ln * Rn / n)| ≤ 78/10 * F.u * (δ * δ * (Ln * Rn / n))
      + 106/100 * n * (E * |δ| + E^2) + 8/10 * n * F.η := by
  obtain ⟨a5, ha5, e5⟩ := h5
  obtain ⟨a6, ha6, e6⟩ := h6
  obtain ⟨a7, e7, ha7, he7, e7', -⟩ := h7
  obtain ⟨a8, e8, ha8, he8, e8', -⟩ := h8
  obtain ⟨a9, e9, ha9, he9, e9', -⟩ := h9
  obtain ⟨a10, e10, ha10, he10, e10', -⟩ := h10
  have hu0 := F.hu
  have hη0 := F.hη
  set u := F.u
  set η := F.η
  have hn2 : 2 ≤ n := by rw [hn]; linarith
  have hnpos : 0 < n := by linarith
  have hηu : η ≤ u / 2 := by nlinarith
  set w := Ln * Rn / n with hwdef
  have hw1 : 1/2 ≤ w := by
    rw [hwdef, le_div_iff₀ hnpos]; rw [hn]; nlinarith [mul_nonneg (sub_nonneg.2 hLn) (sub_nonneg.2 hRn)]
  have hw2 : w ≤ n / 4 := by
    rw [hwdef, div_le_iff₀ hnpos]; rw [hn]; nlinarith [sq_nonneg (Ln - Rn)]
  have hw0 : 0 ≤ w := by linarith
  -- the weight
  have hŵ : |r8 - w| ≤ 352/100 * u * w := by
    have hP := pr2 a7 a8 u hu0 hu ha7 ha8
    have : r8 - w = w * ((1+a7)*(1+a8) - 1) + (e7 / n * (1 + a8) + e8) := by
      rw [e8', e7', hwdef]; field_simp; ring
    rw [this]
    have t1 : |w * ((1+a7)*(1+a8) - 1)| ≤ w * (201/100 * u) := by
      rw [abs_mul, abs_of_nonneg hw0]; exact mul_le_mul_of_nonneg_left hP hw0
    have t2 : |e7 / n * (1 + a8) + e8| ≤ 151/100 * η := by
      have b8 : |1 + a8| ≤ 1 + u := le_trans (abs_add_le _ _) (by simp; linarith)
      have c1 : |e7 / n| ≤ η / 2 := by
        rw [abs_div, abs_of_pos hnpos, div_le_iff₀ hnpos]
        have : η / 2 * n ≥ η := by nlinarith
        linarith
      have c2 : |e7 / n * (1 + a8)| ≤ (η/2) * (1+u) := by
        rw [abs_mul]; exact mul_le_mul c1 b8 (abs_nonneg _) (by positivity)
      have := abs_add_le (e7 / n * (1 + a8)) e8
      have hq := mul_nonneg hη0 (sub_nonneg.2 hu)
      have : η / 2 * (1 + u) = η / 2 + η * u / 2 := by ring
      linarith
    have t3 : 151/100 * η ≤ 151/100 * u * w := by
      have := mul_le_mul_of_nonneg_left hw1 hu0
      linarith
    have := abs_add_le (w * ((1+a7)*(1+a8) - 1)) (e7 / n * (1 + a8) + e8)
    linarith
  have hŵabs : |r8| ≤ (1 + 352/100 * u) * w := by
    have : |r8| ≤ |r8 - w| + |w| := by
      have := abs_add_le (r8 - w) w; simpa using this
    rw [abs_of_nonneg hw0] at this
    linarith
  -- decomposition
  have hP4 := pr4 a5 a6 a9 a10 u hu0 hu ha5 ha6 ha9 ha10
  set P4 := (1+a5)*(1+a6)*(1+a9)*(1+a10) with hP4def
  have hdec : r10 - δ * δ * w = dt^2 * r8 * (P4 - 1) + (dt^2 - δ^2) * r8 + δ^2 * (r8 - w)
      + e9 * r8 * (1 + a10) + e10 := by
    rw [e10', e9', e5, e6, hP4def]; ring
  have hΔ : |dt^2 - δ^2| ≤ 4 * (E * |δ| + E^2) := by
    have : dt^2 - δ^2 = (dt - δ) * (2 * δ + (dt - δ)) := by ring
    rw [this, abs_mul]
    have h2 : |2 * δ + (dt - δ)| ≤ 2 * |δ| + 2 * E := by
      calc _ ≤ |2 * δ| + |dt - δ| := abs_add_le _ _
        _ ≤ 2 * |δ| + 2 * E := by rw [abs_mul]; norm_num; linarith
    calc |dt - δ| * |2 * δ + (dt - δ)| ≤ (2 * E) * (2 * |δ| + 2 * E) :=
          mul_le_mul hd h2 (abs_nonneg _) (by positivity)
      _ = 4 * (E * |δ| + E^2) := by ring
  set Z := E * |δ| + E^2 with hZ
  have hZ0 : 0 ≤ Z := by positivity
  set T := δ * δ * w with hT
  have hT0 : 0 ≤ T := by rw [hT]; exact mul_nonneg (mul_self_nonneg δ) hw0
  have hdt2 : dt^2 ≤ δ^2 + 4 * Z := by
    have := le_abs_self (dt^2 - δ^2)
    linarith
  have s1 : |dt^2 * r8 * (P4 - 1)| ≤ (δ^2 + 4 * Z) * ((1 + 352/100 * u) * w) * (405/100 * u) := by
    rw [abs_mul, abs_mul, abs_of_nonneg (sq_nonneg dt)]
    have q1 : 0 ≤ δ^2 + 4 * Z := add_nonneg (sq_nonneg δ) (by linarith)
    have q2 : 0 ≤ 1 + 352/100 * u := by linarith
    have a : dt^2 * |r8| ≤ (δ^2 + 4 * Z) * ((1 + 352/100 * u) * w) :=
      mul_le_mul hdt2 hŵabs (abs_nonneg _) q1
    exact mul_le_mul a hP4 (abs_nonneg _) (mul_nonneg q1 (mul_nonneg q2 hw0))
  have s2 : |(dt^2 - δ^2) * r8| ≤ 4 * Z * ((1 + 352/100 * u) * w) := by
    rw [abs_mul]; exact mul_le_mul hΔ hŵabs (abs_nonneg _) (by positivity)
  have s3 : |δ^2 * (r8 - w)| ≤ δ^2 * (352/100 * u * w) := by
    rw [abs_mul, abs_of_nonneg (sq_nonneg δ)]
    exact mul_le_mul_of_nonneg_left hŵ (sq_nonneg δ)
  have s4 : |e9 * r8 * (1 + a10)| ≤ η * ((1 + 352/100 * u) * w) * (1 + u) := by
    rw [abs_mul, abs_mul]
    have b10 : |1 + a10| ≤ 1 + u := abs_one_add_le a10 u ha10
    have q2 : 0 ≤ 1 + 352/100 * u := by linarith
    exact mul_le_mul (mul_le_mul he9 hŵabs (abs_nonneg _) hη0) b10 (abs_nonneg _)
      (mul_nonneg hη0 (mul_nonneg q2 hw0))
  have s5 : |e10| ≤ η := he10
  have hc : |r10 - δ * δ * w| ≤ |dt^2 * r8 * (P4 - 1)| + |(dt^2 - δ^2) * r8| + |δ^2 * (r8 - w)|
      + |e9 * r8 * (1 + a10)| + |e10| := by
    rw [hdec]
    exact abs_add5 _ _ _ _ _
  have hδw : δ^2 * w = T := by rw [hT]; ring
  have k1 : n * η ≤ u := hηn
  have k2 : η * w ≤ η * (n/4) := mul_le_mul_of_nonneg_left hw2 hη0
  have k3 : w * Z ≤ (n/4) * Z := mul_le_mul_of_nonneg_right hw2 hZ0
  have hu' := sub_nonneg.2 hu
  have f1 := mul_nonneg hT0 (mul_nonneg hu0 hu')
  have f2 := mul_nonneg (mul_nonneg hw0 hZ0) hu'
  have f3 := mul_nonneg (mul_nonneg hw0 hZ0) (mul_nonneg hu0 hu')
  have f4 := mul_nonneg (mul_nonneg hη0 hw0) hu'
  have f5 := mul_nonneg (mul_nonneg hη0 hw0) (mul_nonneg hu0 hu')
  have f6 := mul_nonneg hT0 hu0
  have f7 := mul_nonneg (mul_nonneg hw0 hZ0) hu0
  have f8 := mul_nonneg (mul_nonneg hη0 hw0) hu0
  have k10 : η ≤ n * η / 2 := by
    have := mul_nonneg hη0 (sub_nonneg.2 hn2)
    linarith only [this]
  have e1 : (δ^2 + 4 * Z) * ((1 + 352/100 * u) * w) * (405/100 * u)
      = 405/100 * u * (1 + 352/100 * u) * T + 1620/100 * u * (1 + 352/100 * u) * (w * Z) := by
    linear_combination (405/100*u*(1 + 352/100*u)) * hδw
  have e2 : 4 * Z * ((1 + 352/100 * u) * w) = 4 * (1 + 352/100 * u) * (w * Z) := by ring
  have e3 : δ^2 * (352/100 * u * w) = 352/100 * u * T := by
    linear_combination (352/100*u) * hδw
  have e4 : η * ((1 + 352/100 * u) * w) * (1 + u) = (1 + 452/100 * u + 352/100 * u^2) * (η * w) := by ring
  linarith only [hc, s1, s2, s3, s4, s5, e1, e2, e3, e4, f1, f2, f3, f4, f5, f6, f7, f8, k2, k3, k10, mul_nonneg hη0 hw0, hT0, hZ0, hw0, hu0, hu]


theorem q_step (F : Rounding) (hu : F.u ≤ 1/256) (S T Z n C r r10 qL qR r11 r12 : ℝ)
    (hS : 0 ≤ S) (hT : 0 ≤ T) (hC : 0 ≤ C) (hZ : 0 ≤ Z) (hr0 : 12 * F.u ≤ r) (hr1 : r ≤ 1/4)
    (hSq : |qL + qR - S| ≤ r * S + C)
    (hT10 : |r10 - T| ≤ 78/10 * F.u * T + Z)
    (h11 : F.add (qL + qR) r11) (h12 : F.add (r11 + r10) r12) :
    |r12 - (S + T)| ≤ (r + 3 * F.u) * (S + T) + (1 + F.u)^2 * C + 101/100 * Z := by
  obtain ⟨b1, hb1, e1⟩ := h11
  obtain ⟨b2, hb2, e2⟩ := h12
  have hu0 := F.hu
  set u := F.u
  have hr : 0 ≤ r := by linarith
  have hkey : r12 - (S + T) = ((qL + qR - S) * (1 + b1) + b1 * S + (r10 - T)) * (1 + b2) + b2 * (S + T) := by
    rw [e2, e1]; ring
  rw [hkey]
  have c1 : |(qL + qR - S) * (1 + b1) + b1 * S + (r10 - T)| ≤
      (r * S + C) * (1 + u) + u * S + (78/10 * u * T + Z) := by
    have a1 := abs_add_le ((qL + qR - S) * (1 + b1) + b1 * S) (r10 - T)
    have a2 := abs_add_le ((qL + qR - S) * (1 + b1)) (b1 * S)
    have a3 : |(qL + qR - S) * (1 + b1)| ≤ (r * S + C) * (1 + u) := by
      rw [abs_mul]; exact mul_le_mul hSq (abs_one_add_le b1 u hb1) (abs_nonneg _)
        (add_nonneg (mul_nonneg hr hS) hC)
    have a4 : |b1 * S| ≤ u * S := by
      rw [abs_mul, abs_of_nonneg hS]; exact mul_le_mul_of_nonneg_right hb1 hS
    linarith
  have c2 : |((qL + qR - S) * (1 + b1) + b1 * S + (r10 - T)) * (1 + b2)| ≤
      ((r * S + C) * (1 + u) + u * S + (78/10 * u * T + Z)) * (1 + u) := by
    rw [abs_mul]
    exact mul_le_mul c1 (abs_one_add_le b2 u hb2) (abs_nonneg _) (by
      have := abs_nonneg ((qL + qR - S) * (1 + b1) + b1 * S + (r10 - T)); linarith)
  have c3 : |b2 * (S + T)| ≤ u * (S + T) := by
    rw [abs_mul, abs_of_nonneg (add_nonneg hS hT)]
    exact mul_le_mul_of_nonneg_right hb2 (add_nonneg hS hT)
  have := abs_add_le (((qL + qR - S) * (1 + b1) + b1 * S + (r10 - T)) * (1 + b2)) (b2 * (S + T))
  have hu' := sub_nonneg.2 hu
  have hr1' := sub_nonneg.2 hr1
  have hr0' := sub_nonneg.2 hr0
  have k1 := mul_nonneg hS hu0
  have k2 := mul_nonneg hT hu0
  have k3 := mul_nonneg (mul_nonneg hS hu0) hu'
  have k4 := mul_nonneg (mul_nonneg hT hu0) hu'
  have k5 := mul_nonneg hZ hu0
  have k6 := mul_nonneg hC hu0
  have k7 := mul_nonneg (mul_nonneg hC hu0) hu0
  have k9 := mul_nonneg hS (mul_nonneg hr1' (mul_nonneg hu0 hu0))
  have k10 := mul_nonneg hS (mul_nonneg hr1' hu0)
  have k11 := mul_nonneg hT (mul_nonneg hr0' hu0)
  have k12 := mul_nonneg hS (mul_nonneg hr0' hu0)
  have k13 := mul_nonneg hS (mul_nonneg hu0 hu')
  have k14 := mul_nonneg hZ (mul_nonneg hu0 hu')
  have k15 := mul_nonneg hT (mul_nonneg hu0 hu')
  have k16 := mul_nonneg hS hr1'
  have k17 := mul_nonneg hT hr0'
  have k18 := mul_nonneg hS hr0'
  nlinarith


set_option maxHeartbeats 1600000 in
theorem merge_inv (F : Rounding) (hu : F.u ≤ 1/256)
    (Ln Rn Lm Rm Lq Rq Lμ Rμ LQ RQ M H α β r s t α' β' r' s' t'
      r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 : ℝ)
    (hLn : 1 ≤ Ln) (hRn : 1 ≤ Rn) (hηn : (Ln + Rn) * F.η ≤ F.u)
    (hM0 : 0 ≤ M) (hH0 : 0 ≤ H) (hLM : |Lμ| ≤ M) (hRM : |Rμ| ≤ M) (hδH : |Rμ - Lμ| ≤ H)
    (hLQ : 0 ≤ LQ) (hRQ : 0 ≤ RQ)
    (hα0 : 0 ≤ α) (hβ0 : 0 ≤ β) (hβη : β * F.η ≤ 1/4)
    (hr0 : 12 * F.u ≤ r) (hr1 : r ≤ 1/4) (hs0 : 0 ≤ s) (ht0 : 0 ≤ t)
    (hmL : |Lm - Lμ| ≤ α * M + β * F.η) (hmR : |Rm - Rμ| ≤ α * M + β * F.η)
    (hqL : |Lq - LQ| ≤ r * LQ + Ln * (s * M^2 + t * F.η * (1 + H)^2))
    (hqR : |Rq - RQ| ≤ r * RQ + Rn * (s * M^2 + t * F.η * (1 + H)^2))
    (hα' : (1 + 81/10 * F.u) * α + 81/10 * F.u ≤ α')
    (hβ' : (1 + 81/10 * F.u) * β + (1 + F.u) ≤ β')
    (hr' : r + 3 * F.u ≤ r')
    (hs' : (1 + F.u)^2 * s + 215/100 * α + 134/100 * α^2 ≤ s')
    (ht' : (1 + F.u)^2 * t + 161/100 * β + 81/100 ≤ t')
    (h1 : F.add (Rm - Lm) r1) (h2 : F.mul (Rn / (Ln + Rn)) r2) (h3 : F.mul (r1 * r2) r3)
    (h4 : F.add (Lm + r3) r4) (h5 : F.add (Rm - Lm) r5) (h6 : F.add (Rm - Lm) r6)
    (h7 : F.mul (Ln * Rn) r7) (h8 : F.mul (r7 / (Ln + Rn)) r8) (h9 : F.mul (r5 * r6) r9)
    (h10 : F.mul (r9 * r8) r10) (h11 : F.add (Lq + Rq) r11) (h12 : F.add (r11 + r10) r12) :
    |r4 - (Lμ + (Rμ - Lμ) * (Rn / (Ln + Rn)))| ≤ α' * M + β' * F.η ∧
    |r12 - (LQ + RQ + (Rμ - Lμ) * (Rμ - Lμ) * (Ln * Rn / (Ln + Rn)))| ≤
      r' * (LQ + RQ + (Rμ - Lμ) * (Rμ - Lμ) * (Ln * Rn / (Ln + Rn)))
        + (Ln + Rn) * (s' * M^2 + t' * F.η * (1 + H)^2) := by
  have hu0 := F.hu
  have hη0 := F.hη
  have hn2 : 2 ≤ Ln + Rn := by linarith
  have hnpos : 0 < Ln + Rn := by linarith
  have hp0 : 0 ≤ Rn / (Ln + Rn) := by positivity
  have hp1 : Rn / (Ln + Rn) ≤ 1 := by rw [div_le_one hnpos]; linarith
  have hE : 0 ≤ α * M + β * F.η := by positivity
  constructor
  · have := mean_step F hu (Ln + Rn) (Rn / (Ln + Rn)) Lμ Rμ Lm Rm M (α * M + β * F.η) r1 r2 r3 r4
      hn2 hηn hp0 hp1 hE hmL hmR hLM hRM h1 h2 h3 h4
    have a1 := mul_le_mul_of_nonneg_right hα' hM0
    have a2 := mul_le_mul_of_nonneg_right hβ' hη0
    linarith only [this, a1, a2]
  · have hw0 : 0 ≤ Ln * Rn / (Ln + Rn) := by positivity
    have hT0 : 0 ≤ (Rμ - Lμ) * (Rμ - Lμ) * (Ln * Rn / (Ln + Rn)) :=
      mul_nonneg (mul_self_nonneg _) hw0
    have hdt : |(Rm - Lm) - (Rμ - Lμ)| ≤ 2 * (α * M + β * F.η) := by
      have : (Rm - Lm) - (Rμ - Lμ) = (Rm - Rμ) - (Lm - Lμ) := by ring
      rw [this]
      have := abs_sub (Rm - Rμ) (Lm - Lμ)
      linarith only [this, hmL, hmR]
    have hT := T_step F hu Ln Rn (Ln + Rn) (Rμ - Lμ) (Rm - Lm) (α * M + β * F.η) r5 r6 r7 r8 r9 r10
      hLn hRn rfl hηn hE hdt h5 h6 h7 h8 h9 h10
    have hA0 : 0 ≤ s * M^2 + t * F.η * (1 + H)^2 := by positivity
    have hSq : |Lq + Rq - (LQ + RQ)| ≤ r * (LQ + RQ) + (Ln + Rn) * (s * M^2 + t * F.η * (1 + H)^2) := by
      have : Lq + Rq - (LQ + RQ) = (Lq - LQ) + (Rq - RQ) := by ring
      rw [this]
      have := abs_add_le (Lq - LQ) (Rq - RQ)
      linarith only [this, hqL, hqR]
    have hr : 0 ≤ r := by linarith
    have hδM : |Rμ - Lμ| ≤ 2 * M := by
      have := abs_sub Rμ Lμ
      linarith only [this, hLM, hRM]
    have hZ0 : 0 ≤ 106/100 * (Ln + Rn) * ((α * M + β * F.η) * |Rμ - Lμ| + (α * M + β * F.η)^2)
        + 8/10 * (Ln + Rn) * F.η := by positivity
    have hq := q_step F hu (LQ + RQ) ((Rμ - Lμ) * (Rμ - Lμ) * (Ln * Rn / (Ln + Rn)))
      (106/100 * (Ln + Rn) * ((α * M + β * F.η) * |Rμ - Lμ| + (α * M + β * F.η)^2)
        + 8/10 * (Ln + Rn) * F.η) (Ln + Rn)
      ((Ln + Rn) * (s * M^2 + t * F.η * (1 + H)^2)) r r10 Lq Rq r11 r12
      (add_nonneg hLQ hRQ) hT0 (mul_nonneg (by linarith) hA0) hZ0 hr0 hr1 hSq (by linarith only [hT]) h11 h12
    have hEd : (α * M + β * F.η) * |Rμ - Lμ| ≤ 2 * α * M^2 + β * F.η * H := by
      have h1 : (α * M) * |Rμ - Lμ| ≤ (α * M) * (2 * M) := mul_le_mul_of_nonneg_left hδM (by positivity)
      have h2 : (β * F.η) * |Rμ - Lμ| ≤ (β * F.η) * H := mul_le_mul_of_nonneg_left hδH (by positivity)
      linarith only [h1, h2]
    have hE2 : (α * M + β * F.η)^2 ≤ 5/4 * α^2 * M^2 + 5 * β^2 * F.η^2 := by
      nlinarith only [sq_nonneg (α * M / 2 - 2 * (β * F.η))]
    have hHH : H ≤ (1 + H)^2 / 4 := by nlinarith only [sq_nonneg (1 - H)]
    have hH1 : 1 ≤ (1 + H)^2 := by nlinarith only [hH0]
    have hβη0 : 0 ≤ β * F.η := by positivity
    have hβη2 : β^2 * F.η^2 ≤ 1/4 * (β * F.η) := by
      have := mul_le_mul_of_nonneg_left hβη hβη0
      nlinarith only [this]
    have e4 : β * F.η * H ≤ β * F.η * ((1 + H)^2 / 4) := mul_le_mul_of_nonneg_left hHH hβη0
    have e5 : β^2 * F.η^2 * 1 ≤ β^2 * F.η^2 * (1 + H)^2 := mul_le_mul_of_nonneg_left hH1 (by positivity)
    have e6 : (β * F.η) * 1 ≤ (β * F.η) * (1 + H)^2 := mul_le_mul_of_nonneg_left hH1 hβη0
    have e7 : F.η * 1 ≤ F.η * (1 + H)^2 := mul_le_mul_of_nonneg_left hH1 hη0
    have e8 : β^2 * F.η^2 * (1 + H)^2 ≤ 1/4 * (β * F.η) * (1 + H)^2 :=
      mul_le_mul_of_nonneg_right hβη2 (by positivity)
    have kX : (α * M + β * F.η) * |Rμ - Lμ| + (α * M + β * F.η)^2 ≤
        (2 * α + 5/4 * α^2) * M^2 + 3/2 * (β * F.η) * (1 + H)^2 := by
      linarith only [hEd, hE2, e4, e5, e6, e8]
    have hn0 : 0 ≤ Ln + Rn := by linarith
    have kX' := mul_le_mul_of_nonneg_left kX hn0
    have f1 : 0 ≤ (Ln + Rn) * (α * M^2) := by positivity
    have f2 : 0 ≤ (Ln + Rn) * (α^2 * M^2) := by positivity
    have f3 : 0 ≤ (Ln + Rn) * (β * F.η * (1 + H)^2) := by positivity
    have f4 : 0 ≤ (Ln + Rn) * (F.η * (1 + H)^2) := by positivity
    have hZb : 101/100 * (106/100 * (Ln + Rn) * ((α * M + β * F.η) * |Rμ - Lμ| + (α * M + β * F.η)^2)
        + 8/10 * (Ln + Rn) * F.η) ≤
        (Ln + Rn) * ((215/100 * α + 134/100 * α^2) * M^2 + (161/100 * β + 81/100) * F.η * (1 + H)^2) := by
      have g1 : (Ln + Rn) * F.η ≤ (Ln + Rn) * (F.η * (1 + H)^2) :=
        by have := mul_le_mul_of_nonneg_left e7 hn0; linarith only [this]
      linarith only [kX', f1, f2, f3, f4, g1]
    have hs'M := mul_le_mul_of_nonneg_right hs' (sq_nonneg M)
    have ht'η : ((1 + F.u)^2 * t + 161/100 * β + 81/100) * (F.η * (1 + H)^2) ≤ t' * (F.η * (1 + H)^2) :=
      mul_le_mul_of_nonneg_right ht' (by positivity)
    have hQ0 : 0 ≤ LQ + RQ + (Rμ - Lμ) * (Rμ - Lμ) * (Ln * Rn / (Ln + Rn)) := by linarith
    have hr'Q := mul_le_mul_of_nonneg_right hr' hQ0
    have hnA := mul_le_mul_of_nonneg_left hs'M hn0
    have hnB := mul_le_mul_of_nonneg_left ht'η hn0
    linarith only [hq, hZb, hr'Q, hnA, hnB]


theorem sum_le_card' (l : List ℝ) (c : ℝ) (h : ∀ x ∈ l, x ≤ c) : l.sum ≤ l.length * c := by
  have := List.sum_le_length_nsmul l c h
  simpa [nsmul_eq_mul] using this

theorem card_le_sum' (l : List ℝ) (c : ℝ) (h : ∀ x ∈ l, c ≤ x) : l.length * c ≤ l.sum := by
  have := List.length_nsmul_le_sum l c h
  simpa [nsmul_eq_mul] using this

theorem pwD (u : ℝ) (hu0 : 0 ≤ u) (D : ℕ) (hD : (D:ℝ) * u ≤ 1/16) :
    1 ≤ (1+u)^D ∧ (1+u)^D ≤ 1 + 17/16 * D * u := by
  refine ⟨one_le_pow₀ (by linarith), ?_⟩
  have h := pw_aux u hu0 D (by linarith)
  have h0 : 0 ≤ (D:ℝ) * u := mul_nonneg (Nat.cast_nonneg D) hu0
  nlinarith

theorem block_mean (F : Rounding) (D : ℕ) (M : ℝ) (A : List ℝ) (hA : A ≠ [])
    (hM : ∀ x ∈ A, |x| ≤ M)
    (hu : F.u ≤ 1/256) (hD : (D:ℝ) * F.u ≤ 1/16) (hηn : (A.length:ℝ) * F.η ≤ F.u)
    (r2 r3 : ℝ) (hs2 : fsum F D (fun x y => y = x) A r2) (hm3 : F.mul (r2 / (A.length:ℝ)) r3) :
    |r3 - A.sum / A.length| ≤ 6/5 * ((D:ℝ) + 1) * F.u * M + F.η := by
  have hu0 := F.hu
  have hη0 := F.hη
  have hn1 : (1:ℝ) ≤ A.length := by
    have := List.length_pos_of_ne_nil hA
    exact_mod_cast this
  have hnpos : (0:ℝ) < A.length := by linarith
  have hM0 : 0 ≤ M := by
    obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil A hA
    exact le_trans (abs_nonneg _) (hM a ha)
  obtain ⟨hP1, hP2⟩ := pwD F.u hu0 D hD
  have hfs := fsum_err F D (fun x y => y = x) (fun x => x) (fun _ => 0) (fun _ => le_refl _) A r2
    (by intro x y _ h; subst h; simp) hs2
  simp only [List.map_id', List.map_const', List.sum_replicate, smul_zero, mul_zero, add_zero] at hfs
  have hAbs : (A.map fun x => |x|).sum ≤ A.length * M := by
    have := sum_le_card' (A.map fun x => |x|) M (by
      intro y hy; simp only [List.mem_map] at hy; obtain ⟨x, hx, rfl⟩ := hy; exact hM x hx)
    simpa using this
  have hSabs : |A.sum| ≤ A.length * M := by
    have h1 := abs_sum_map_le (fun x : ℝ => x) A
    simp only [List.map_id'] at h1
    exact le_trans h1 hAbs
  have hAbs0 : 0 ≤ (A.map fun x => |x|).sum := List.sum_nonneg (by
    intro y hy; simp only [List.mem_map] at hy; obtain ⟨x, hx, rfl⟩ := hy; exact abs_nonneg _)
  have hP2' : (1+F.u)^D - 1 ≤ 17/16 * D * F.u := by linarith
  have hb0 : 0 ≤ 17/16 * (D:ℝ) * F.u := mul_nonneg (mul_nonneg (by norm_num) (Nat.cast_nonneg D)) hu0
  have h2 : |r2 - A.sum| ≤ 17/16 * D * F.u * (A.length * M) := by
    have := mul_le_mul hP2' hAbs hAbs0 hb0
    linarith only [this, hfs]
  obtain ⟨δ, e, hδ, he, hr3, -⟩ := hm3
  have hμ : |A.sum / A.length| ≤ M := by
    rw [abs_div, abs_of_pos hnpos, div_le_iff₀ hnpos]; linarith only [hSabs]
  have h3 : |r2 / A.length - A.sum / A.length| ≤ 17/16 * D * F.u * M := by
    rw [← sub_div, abs_div, abs_of_pos hnpos, div_le_iff₀ hnpos]; linarith only [h2]
  have h4 : |r2 / A.length| ≤ M + 17/16 * D * F.u * M := by
    have := abs_sub_abs_le_abs_sub (r2 / A.length) (A.sum / A.length)
    linarith only [this, h3, hμ]
  have hkey : r3 - A.sum / A.length = (r2 / A.length - A.sum / A.length) + δ * (r2 / A.length) + e := by
    rw [hr3]; ring
  rw [hkey]
  have h5 : |δ * (r2 / A.length)| ≤ F.u * (M + 17/16 * D * F.u * M) := by
    rw [abs_mul]; exact mul_le_mul hδ h4 (abs_nonneg _) hu0
  have h6 := abs_add_le ((r2 / A.length - A.sum / A.length) + δ * (r2 / A.length)) e
  have h7 := abs_add_le (r2 / A.length - A.sum / A.length) (δ * (r2 / A.length))
  have hDu : (D:ℝ) * F.u * (F.u * M) ≤ 1/16 * (F.u * M) :=
    mul_le_mul_of_nonneg_right hD (mul_nonneg hu0 hM0)
  have hDM : 0 ≤ (D:ℝ) * F.u * M := mul_nonneg (mul_nonneg (Nat.cast_nonneg D) hu0) hM0
  have hum : 0 ≤ F.u * M := mul_nonneg hu0 hM0
  have hdd : 0 ≤ (D:ℝ) * (F.u * M) := mul_nonneg (Nat.cast_nonneg D) hum
  linarith only [h3, h5, h6, h7, he, hDu, hum, hdd]


set_option maxHeartbeats 1600000 in
theorem block_q (F : Rounding) (D : ℕ) (lo hi M : ℝ) (A : List ℝ) (hA : A ≠ [])
    (hx : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) (hlo : |lo| ≤ M) (hhi : |hi| ≤ M)
    (hu : F.u ≤ 1/256) (hD : (D:ℝ) * F.u ≤ 1/16) (hηn : (A.length:ℝ) * F.η ≤ F.u)
    (v r4 : ℝ) (hv : |v - A.sum / A.length| ≤ 6/5 * ((D:ℝ) + 1) * F.u * M + 3 * F.η)
    (hs4 : fsum F D (fun x y => ∃ q1 q2 q3, F.add (x - v) q1 ∧ F.add (x - v) q2 ∧
        F.mul (q1 * q2) q3 ∧ y = q3) A r4) :
    |r4 - (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum| ≤
      3 * ((D:ℝ) + 4) * F.u * (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum
      + A.length * (59/2 * ((D:ℝ) + 6) * F.u * M^2 + 10 * F.η * (1 + (hi - lo))^2) := by
  have hu0 := F.hu
  have hη0 := F.hη
  have hn1 : (1:ℝ) ≤ A.length := by
    have := List.length_pos_of_ne_nil hA
    exact_mod_cast this
  have hnpos : (0:ℝ) < A.length := by linarith
  have hM0 : 0 ≤ M := le_trans (abs_nonneg lo) hlo
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  obtain ⟨hP1, hP2⟩ := pwD F.u hu0 D hD
  set u := F.u with hu_def
  set η := F.η with hη_def
  set n : ℝ := (A.length : ℝ) with hn_def
  set μ := A.sum / n with hμ_def
  set H := hi - lo with hH
  have hMlo : -M ≤ lo := by linarith [neg_abs_le lo]
  have hMhi : hi ≤ M := by linarith [le_abs_self hi]
  have hH0 : 0 ≤ H := by
    obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil A hA
    linarith [(hx a ha).1, (hx a ha).2]
  have hS1 : n * lo ≤ A.sum := card_le_sum' A lo (fun x hx' => (hx x hx').1)
  have hS2 : A.sum ≤ n * hi := sum_le_card' A hi (fun x hx' => (hx x hx').2)
  have hμlo : lo ≤ μ := by rw [hμ_def, le_div_iff₀ hnpos]; linarith
  have hμhi : μ ≤ hi := by rw [hμ_def, div_le_iff₀ hnpos]; linarith
  set α := 6/5 * ((D:ℝ) + 1) * u with hα
  have hα0 : 0 ≤ α := by positivity
  have hαle : α ≤ 8/100 := by nlinarith
  set E0 := α * M + 3 * η with hE0
  have hE00 : 0 ≤ E0 := by positivity
  set Yc := 4 * α * M^2 + 6 * η * H + E0^2 with hYc
  have hYc0 : 0 ≤ Yc := by positivity
  set G0 := 102/100 * Yc + η with hG0
  have hG00 : 0 ≤ G0 := by positivity
  set Qs := (A.map fun x => (x - μ) * (x - μ)).sum with hQs
  have hQs0 : 0 ≤ Qs := List.sum_nonneg (by
    intro y hy; simp only [List.mem_map] at hy; obtain ⟨x, hx', rfl⟩ := hy; exact mul_self_nonneg _)
  have hfs := fsum_err F D _ (fun x => (x - μ) * (x - μ)) (fun x => 302/100 * u * ((x - μ) * (x - μ)) + G0)
    (fun x => by have := mul_self_nonneg (x - μ); positivity) A r4 (by
      intro x y hxA ⟨q1, q2, q3, h1, h2, h3, hy⟩
      obtain ⟨b1, hb1, e1⟩ := h1
      obtain ⟨b2, hb2, e2⟩ := h2
      obtain ⟨b3, e3, hb3, he3, e3', -⟩ := h3
      have hd1 : |x - μ| ≤ H := by
        rw [abs_le]; constructor <;> linarith [(hx x hxA).1, (hx x hxA).2]
      have hd2 : |x - μ| ≤ 2 * M := by
        rw [abs_le]; constructor <;> linarith [(hx x hxA).1, (hx x hxA).2]
      have hzd : |(x - v) - (x - μ)| ≤ E0 := by
        have : (x - v) - (x - μ) = μ - v := by ring
        rw [this, abs_sub_comm]; linarith only [hv]
      have hP := pr3 b1 b2 b3 u hu0 hu hb1 hb2 hb3
      have hyz : y - (x - μ) * (x - μ) = (x - v)^2 * ((1+b1)*(1+b2)*(1+b3) - 1) + ((x - v)^2 - (x - μ)^2) + e3 := by
        rw [hy, e3', e1, e2]; ring
      have hY : |(x - v)^2 - (x - μ)^2| ≤ Yc := by
        have : (x - v)^2 - (x - μ)^2 = ((x - v) - (x - μ)) * (((x - v) - (x - μ)) + 2 * (x - μ)) := by ring
        rw [this, abs_mul]
        have h2' : |((x - v) - (x - μ)) + 2 * (x - μ)| ≤ E0 + 2 * |x - μ| := by
          calc _ ≤ |(x - v) - (x - μ)| + |2 * (x - μ)| := abs_add_le _ _
            _ ≤ E0 + 2 * |x - μ| := by rw [abs_mul, abs_two]; linarith only [hzd]
        calc |(x - v) - (x - μ)| * |((x - v) - (x - μ)) + 2 * (x - μ)| ≤ E0 * (E0 + 2 * |x - μ|) :=
              mul_le_mul hzd h2' (abs_nonneg _) hE00
          _ = E0^2 + 2 * (α * M * |x - μ|) + 2 * (3 * η * |x - μ|) := by rw [hE0]; ring
          _ ≤ E0^2 + 2 * (α * M * (2 * M)) + 2 * (3 * η * H) := by
              have a1 : α * M * |x - μ| ≤ α * M * (2 * M) := mul_le_mul_of_nonneg_left hd2 (by positivity)
              have a2 : 3 * η * |x - μ| ≤ 3 * η * H := mul_le_mul_of_nonneg_left hd1 (by positivity)
              linarith
          _ = Yc := by rw [hYc]; ring
      have hz2 : (x - v)^2 ≤ (x - μ) * (x - μ) + Yc := by
        have h5 := le_trans (le_abs_self ((x - v)^2 - (x - μ)^2)) hY
        have h6 := sq (x - μ)
        linarith only [h5, h6]
      have t1 : |(x - v)^2 * ((1+b1)*(1+b2)*(1+b3) - 1)| ≤ ((x - μ) * (x - μ) + Yc) * (302/100 * u) := by
        rw [abs_mul, abs_of_nonneg (sq_nonneg _)]
        exact mul_le_mul hz2 hP (abs_nonneg _) (add_nonneg (mul_self_nonneg _) hYc0)
      have a1 := abs_add_le ((x - v)^2 * ((1+b1)*(1+b2)*(1+b3) - 1) + ((x - v)^2 - (x - μ)^2)) e3
      have a2 := abs_add_le ((x - v)^2 * ((1+b1)*(1+b2)*(1+b3) - 1)) ((x - v)^2 - (x - μ)^2)
      have hfin : |y - (x - μ) * (x - μ)| ≤ 302/100 * u * ((x - μ) * (x - μ)) + G0 := by
        rw [hyz]
        have k1 : 0 ≤ u * Yc := mul_nonneg hu0 hYc0
        have k2 : u * Yc ≤ 1/256 * Yc := mul_le_mul_of_nonneg_right hu hYc0
        rw [hG0]
        linarith only [a1, a2, t1, hY, he3, k1, k2, hYc0]
      exact hfin) hs4
  have hAbsf : (A.map fun x => |(x - μ) * (x - μ)|).sum = Qs := by
    rw [hQs]; congr 1
    apply List.map_congr_left
    intro x _; exact abs_of_nonneg (mul_self_nonneg _)
  have hSg : (A.map fun x => 302/100 * u * ((x - μ) * (x - μ)) + G0).sum = 302/100 * u * Qs + n * G0 := by
    rw [List.sum_map_add, List.sum_map_mul_left]
    simp [hQs, hn_def]
  rw [hAbsf, hSg] at hfs
  have hηu : η ≤ u := by nlinarith only [hn1, hη0, hηn]
  have hη256 : η ≤ 1/256 := le_trans hηu hu
  have hP7 : (1+u)^D ≤ 107/100 := by
    have : 17/16 * (D:ℝ) * u ≤ 17/256 := by nlinarith only [hD]
    linarith only [hP2, this]
  have hE0sq : E0^2 ≤ 5/4 * α^2 * M^2 + 45 * η^2 := by
    rw [hE0]; nlinarith only [sq_nonneg (α * M / 2 - 6 * η)]
  have hHH : H ≤ (1 + H)^2 / 4 := by nlinarith only [sq_nonneg (1 - H)]
  have hH1 : 1 ≤ (1 + H)^2 := by nlinarith only [hH0]
  have c1 : η * H ≤ η * ((1 + H)^2 / 4) := mul_le_mul_of_nonneg_left hHH hη0
  have c2 : η * 1 ≤ η * (1 + H)^2 := mul_le_mul_of_nonneg_left hH1 hη0
  have c3 : η^2 ≤ 1/256 * η := by nlinarith only [hη256, hη0]
  have c4 : 1/256 * η ≤ 1/256 * (η * (1 + H)^2) := by linarith only [c2]
  have hαM : (4 * α + 5/4 * α^2) * M^2 ≤ 41/10 * α * M^2 := by
    have : 5/4 * α^2 ≤ 1/10 * α := by nlinarith only [hαle, hα0]
    exact mul_le_mul_of_nonneg_right (by linarith only [this]) (sq_nonneg M)
  have hαD : 41/10 * α ≤ 5 * (((D:ℝ) + 1) * u) := by rw [hα]; nlinarith only [hD0, hu0]
  have hMs : 0 ≤ M^2 := sq_nonneg M
  have hcoef : 41/10 * α * M^2 * (1107/1000) ≤ 59/2 * ((D:ℝ) + 6) * u * M^2 := by
    have : 41/10 * α * (1107/1000) ≤ 59/2 * ((D:ℝ) + 6) * u := by
      rw [hα]; nlinarith only [hD0, hu0, mul_nonneg hD0 hu0]
    nlinarith only [mul_le_mul_of_nonneg_right this hMs]
  have hG : 107/100 * G0 ≤ 59/2 * ((D:ℝ) + 6) * u * M^2 + 10 * η * (1 + H)^2 := by
    rw [hG0, hYc]
    have e1 : η * (1 + H)^2 ≥ 0 := by positivity
    nlinarith only [hE0sq, hαM, hcoef, c1, c2, c3, c4, hMs, hα0, hη0, mul_nonneg hη0 hH0, hH1, e1]
  have hn0 : 0 ≤ n := by linarith
  have hQcoef : (1+u)^D - 1 ≤ 17/16 * D * u := by linarith only [hP2]
  have hfin1 : ((1+u)^D - 1) * Qs ≤ 17/16 * D * u * Qs := mul_le_mul_of_nonneg_right hQcoef hQs0
  have hfin2 : (1+u)^D * (302/100 * u * Qs) ≤ 107/100 * (302/100 * u * Qs) :=
    mul_le_mul_of_nonneg_right hP7 (by positivity)
  have hfin3 : (1+u)^D * (n * G0) ≤ 107/100 * (n * G0) := mul_le_mul_of_nonneg_right hP7 (mul_nonneg hn0 hG00)
  have hfin4 := mul_le_mul_of_nonneg_left hG hn0
  have hDuQ : 0 ≤ (D:ℝ) * u * Qs := by positivity
  have huQ : 0 ≤ u * Qs := by positivity
  have hfs' : |r4 - Qs| ≤ ((1+u)^D - 1) * Qs + (1+u)^D * (302/100 * u * Qs + n * G0) := hfs
  rw [mul_add] at hfs'
  linarith only [hfs', hfin1, hfin2, hfin3, hfin4, hDuQ, huQ]


theorem arith_alpha (u : ℝ) (D k : ℕ) :
    (1 + 81/10 * u) * (((1 + 81/10 * u)^k - 1) + 6/5 * ((D:ℝ) + 1) * u * (1 + 81/10 * u)^k)
      + 81/10 * u ≤ ((1 + 81/10 * u)^(k+1) - 1) + 6/5 * ((D:ℝ) + 1) * u * (1 + 81/10 * u)^(k+1) := by
  rw [pow_succ]; apply le_of_eq; ring

theorem arith_beta (u : ℝ) (hu0 : 0 ≤ u) (k : ℕ) (hk : ((k:ℝ) + 1) * u ≤ 1/16) :
    (1 + 81/10 * u) * (3 * ((k:ℝ) + 1)) + (1 + u) ≤ 3 * (((k+1 : ℕ):ℝ) + 1) := by
  push_cast
  nlinarith only [hk, hu0]

theorem arith_t (u : ℝ) (hu0 : 0 ≤ u) (k : ℕ) (hk : ((k:ℝ) + 1) * u ≤ 1/16) (hu : u ≤ 1/256) :
    (1 + u)^2 * (10 * ((k:ℝ) + 1)^2) + 161/100 * (3 * ((k:ℝ) + 1)) + 81/100
      ≤ 10 * (((k+1 : ℕ):ℝ) + 1)^2 := by
  push_cast
  have hk0 : (0:ℝ) ≤ k := Nat.cast_nonneg k
  have h1 : ((k:ℝ) + 1) * (((k:ℝ) + 1) * u) ≤ ((k:ℝ) + 1) * (1/16) :=
    mul_le_mul_of_nonneg_left hk (by linarith)
  have h2 : u * (((k:ℝ) + 1) * (((k:ℝ) + 1) * u)) ≤ 1/256 * (((k:ℝ) + 1) * (((k:ℝ) + 1) * u)) :=
    mul_le_mul_of_nonneg_right hu (by positivity)
  nlinarith only [h1, h2, hk0]

theorem arith_s (u : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (D k : ℕ)
    (hk : ((k:ℝ) + D + 2) * u ≤ 1/16) :
    (1 + u)^2 * (59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * u)
      + 215/100 * (((1 + 81/10 * u)^k - 1) + 6/5 * ((D:ℝ) + 1) * u * (1 + 81/10 * u)^k)
      + 134/100 * (((1 + 81/10 * u)^k - 1) + 6/5 * ((D:ℝ) + 1) * u * (1 + 81/10 * u)^k)^2
      ≤ 59/2 * (((k+1 : ℕ):ℝ) + 1) * (((k+1 : ℕ):ℝ) + D + 6) * u := by
  have hk0 : (0:ℝ) ≤ k := Nat.cast_nonneg k
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  set G := (1 + 81/10 * u)^k with hG
  have hG1 : 1 ≤ G := one_le_pow₀ (by linarith)
  have hkg : (k:ℝ) * (81/10 * u) ≤ 1 := by nlinarith only [hk, hD0, hu0]
  have hGle := pw_aux (81/10 * u) (by linarith) k hkg
  have hku : (k:ℝ) * u ≤ 1/16 := by nlinarith only [hk, hD0, hu0]
  have hx : (k:ℝ) * (81/10 * u) ≤ 51/100 := by nlinarith only [hku]
  have hx0 : 0 ≤ (k:ℝ) * (81/10 * u) := by positivity
  have hG2 : G - 1 ≤ 123/10 * ((k:ℝ) * u) := by
    have : ((k:ℝ) * (81/10 * u))^2 ≤ 51/100 * ((k:ℝ) * (81/10 * u)) := by nlinarith only [hx, hx0]
    nlinarith only [hGle, this]
  have hG3 : G ≤ 178/100 := by
    have : ((k:ℝ) * (81/10 * u))^2 ≤ 51/100 * 51/100 := by nlinarith only [hx, hx0]
    nlinarith only [hGle, this, hx]
  set α := (G - 1) + 6/5 * ((D:ℝ) + 1) * u * G with hα
  have hDu : 0 ≤ ((D:ℝ) + 1) * u := by positivity
  have hα0 : 0 ≤ α := by
    have : 0 ≤ 6/5 * ((D:ℝ) + 1) * u * G := by positivity
    linarith
  have hαc : α ≤ 123/10 * ((k:ℝ) * u) + 22/10 * (((D:ℝ) + 1) * u) := by
    have : 6/5 * ((D:ℝ) + 1) * u * G ≤ 6/5 * ((D:ℝ) + 1) * u * (178/100) :=
      mul_le_mul_of_nonneg_left hG3 (by positivity)
    nlinarith only [hG2, this, hDu, hα]
  have hα1 : α ≤ 77/100 := by
    have : (k:ℝ) * u + ((D:ℝ) + 1) * u ≤ 1/16 := by nlinarith only [hk]
    nlinarith only [hαc, this, hDu, hku, hu0, hk0]
  have hα2 : α^2 ≤ 77/100 * α := by nlinarith only [hα1, hα0]
  have hkD : ((k:ℝ) + D + 6) * u ≤ 5/64 := by nlinarith only [hk, hu]
  have hkDu : 0 ≤ ((k:ℝ) + D + 6) * u := by positivity
  have hs1 : (2 * u + u^2) * (59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * u) ≤ 5 * (((k:ℝ) + 1) * u) := by
    have a1 : (59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * u) * u ≤ 59/2 * ((k:ℝ) + 1) * u * (5/64) := by
      have : ((k:ℝ) + D + 6) * u ≤ 5/64 := hkD
      nlinarith only [mul_le_mul_of_nonneg_left hkD (by positivity : (0:ℝ) ≤ 59/2 * ((k:ℝ) + 1) * u)]
    have a2 : 0 ≤ 59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * u := by positivity
    have a3 : u * (59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * u) ≤ 1/256 * (59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * u) :=
      mul_le_mul_of_nonneg_right hu a2
    have a4 : 0 ≤ ((k:ℝ) + 1) * u := by positivity
    nlinarith only [a1, a3, a2, a4, hkDu, hkD]
  push_cast
  nlinarith only [hs1, hα2, hαc, hα0, hku, hu0, hk0, hD0, hDu, mul_nonneg hk0 hu0, mul_nonneg hD0 hu0]


theorem blk_n (A : List ℝ) : (block_a A).n = (A.length : ℝ) := by simp [block_a]
theorem blk_mu (A : List ℝ) : (block_a A).mu = A.sum / A.length := by simp [block_a]
theorem blk_q (A : List ℝ) : (block_a A).q =
    (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum := by simp [block_a]

theorem blk_facts (lo hi M : ℝ) (A : List ℝ) (hA : A ≠ []) (hx : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi)
    (hlo : |lo| ≤ M) (hhi : |hi| ≤ M) :
    1 ≤ (block_a A).n ∧ lo ≤ (block_a A).mu ∧ (block_a A).mu ≤ hi ∧ |(block_a A).mu| ≤ M ∧
      0 ≤ (block_a A).q := by
  have hn1 : (1:ℝ) ≤ A.length := by
    have := List.length_pos_of_ne_nil hA
    exact_mod_cast this
  have hnpos : (0:ℝ) < A.length := by linarith
  have hS1 : A.length * lo ≤ A.sum := card_le_sum' A lo (fun x hx' => (hx x hx').1)
  have hS2 : A.sum ≤ A.length * hi := sum_le_card' A hi (fun x hx' => (hx x hx').2)
  have hlo' : lo ≤ A.sum / A.length := by rw [le_div_iff₀ hnpos]; linarith
  have hhi' : A.sum / A.length ≤ hi := by rw [div_le_iff₀ hnpos]; linarith
  refine ⟨by rw [blk_n]; exact hn1, by rw [blk_mu]; exact hlo', by rw [blk_mu]; exact hhi', ?_, ?_⟩
  · rw [blk_mu, abs_le]
    constructor <;> linarith [neg_abs_le lo, le_abs_self hi]
  · rw [blk_q]
    exact List.sum_nonneg (by
      intro y hy; simp only [List.mem_map] at hy; obtain ⟨x, _, rfl⟩ := hy; exact mul_self_nonneg _)

theorem block_inv (F : Rounding) (D : ℕ) (lo hi M : ℝ) (A : List ℝ) (hA : A ≠ [])
    (hx : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) (hlo : |lo| ≤ M) (hhi : |hi| ≤ M)
    (hu : F.u ≤ 1/256) (hD : (D:ℝ) * F.u ≤ 1/16) (hηn : (A.length:ℝ) * F.η ≤ F.u)
    (st : State_a) (h : fblock_a F D A st) :
    st.n = (block_a A).n ∧
    |st.mu - (block_a A).mu| ≤ 6/5 * ((D:ℝ) + 1) * F.u * M + F.η ∧
    |st.q - (block_a A).q| ≤ 3 * ((D:ℝ) + 4) * F.u * (block_a A).q
      + (block_a A).n * (59/2 * ((D:ℝ) + 6) * F.u * M^2 + 10 * F.η * (1 + (hi - lo))^2) := by
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, hr1, hvn, hs2, hm3, hvmu, hs4, hvq, hst⟩ := h
  have hM : ∀ x ∈ A, |x| ≤ M := fun x hx' =>
    abs_le.2 ⟨by linarith [(hx x hx').1, neg_abs_le lo], by linarith [(hx x hx').2, le_abs_self hi]⟩
  have hmean := block_mean F D M A hA hM hu hD hηn r2 r3 hs2 (by rw [← hr1] at *; rw [hvn] at hm3; exact hm3)
  have hη0 := F.hη
  have hn1 : (1:ℝ) ≤ A.length := by
    have := List.length_pos_of_ne_nil hA
    exact_mod_cast this
  have hηu : F.η ≤ F.u := by nlinarith only [hn1, hη0, hηn]
  subst hst
  refine ⟨?_, ?_, ?_⟩
  · simp only []; rw [blk_n, hvn, hr1]
  · simp only []; rw [blk_mu, hvmu]; exact hmean
  · simp only []
    rw [blk_q, blk_n, hvq]
    have hv : |v_mu - A.sum / A.length| ≤ 6/5 * ((D:ℝ) + 1) * F.u * M + 3 * F.η := by
      rw [hvmu]; linarith only [hmean, hη0]
    have := block_q F D lo hi M A hA hx hlo hhi hu hD hηn v_mu r4 hv hs4
    exact this


theorem flat_ne : ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → t.flat ≠ []
  | Tree.leaf b, h => by simpa [Tree.flat] using h b (by simp [Tree.leaves])
  | Tree.node l r, h => by
    have h1 : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => h b (by simp [Tree.leaves, hb])
    have h2 : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => h b (by simp [Tree.leaves, hb])
    have := flat_ne l h1
    simp [Tree.flat, this]

set_option maxHeartbeats 3200000 in
theorem tree_inv (F : Rounding) (D : ℕ) (lo hi M : ℝ) (hlo : |lo| ≤ M) (hhi : |hi| ≤ M)
    (hu : F.u ≤ 1/256) (t : Tree ℝ) (st : State_a)
    (h : Tree.FEval (fblock_a F D) (fmerge_a F) t st) :
    (∀ b ∈ t.leaves, b ≠ []) → (∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi) →
    (t.flat.length : ℝ) * F.η ≤ F.u → ∀ k : ℕ, t.depth ≤ k → ((k:ℝ) + D + 1) * F.u ≤ 1/16 →
    st.n = (block_a t.flat).n ∧
    |st.mu - (block_a t.flat).mu| ≤
      (((1 + 81/10 * F.u)^k - 1) + 6/5 * ((D:ℝ) + 1) * F.u * (1 + 81/10 * F.u)^k) * M
        + 3 * ((k:ℝ) + 1) * F.η ∧
    |st.q - (block_a t.flat).q| ≤ 3 * ((k:ℝ) + D + 4) * F.u * (block_a t.flat).q
      + (block_a t.flat).n * (59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * F.u * M^2
        + 10 * ((k:ℝ) + 1)^2 * F.η * (1 + (hi - lo))^2) := by
  have hu0 := F.hu
  have hη0 := F.hη
  induction h with
  | @leaf b w hb =>
    intro hleaf hx hηn k hk hkD
    have hbne : b ≠ [] := hleaf b (by simp [Tree.leaves])
    simp only [Tree.flat] at hx hηn ⊢
    have hk0 : (0:ℝ) ≤ k := Nat.cast_nonneg k
    have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
    have hD : (D:ℝ) * F.u ≤ 1/16 := by nlinarith only [hkD, hk0, hu0]
    obtain ⟨h1, h2, h3⟩ := block_inv F D lo hi M b hbne hx hlo hhi hu hD hηn w hb
    obtain ⟨hn1, -, -, -, hQ0⟩ := blk_facts lo hi M b hbne hx hlo hhi
    refine ⟨h1, ?_, ?_⟩
    · have hG1 : 1 ≤ (1 + 81/10 * F.u)^k := one_le_pow₀ (by linarith)
      have hM0 : 0 ≤ M := le_trans (abs_nonneg lo) hlo
      have a1 : 6/5 * ((D:ℝ) + 1) * F.u ≤
          ((1 + 81/10 * F.u)^k - 1) + 6/5 * ((D:ℝ) + 1) * F.u * (1 + 81/10 * F.u)^k := by
        have : 0 ≤ 6/5 * ((D:ℝ) + 1) * F.u * ((1 + 81/10 * F.u)^k - 1) :=
          mul_nonneg (by positivity) (by linarith)
        nlinarith only [this, hG1]
      have a2 := mul_le_mul_of_nonneg_right a1 hM0
      have a3 : F.η ≤ 3 * ((k:ℝ) + 1) * F.η := by nlinarith only [hk0, hη0]
      linarith only [h2, a2, a3]
    · have hn0 : 0 ≤ (block_a b).n := by linarith
      have hM2 : 0 ≤ M^2 := sq_nonneg M
      have hH2 : 0 ≤ F.η * (1 + (hi - lo))^2 := by positivity
      have b1 : 3 * ((D:ℝ) + 4) * F.u * (block_a b).q ≤ 3 * ((k:ℝ) + D + 4) * F.u * (block_a b).q :=
        mul_le_mul_of_nonneg_right (by nlinarith only [hk0, hu0]) hQ0
      have b2 : 59/2 * ((D:ℝ) + 6) * F.u * M^2 ≤ 59/2 * ((k:ℝ) + 1) * ((k:ℝ) + D + 6) * F.u * M^2 := by
        apply mul_le_mul_of_nonneg_right _ hM2
        have : ((D:ℝ) + 6) ≤ ((k:ℝ) + 1) * ((k:ℝ) + D + 6) := by nlinarith only [hk0, hD0]
        nlinarith only [mul_le_mul_of_nonneg_left this hu0]
      have b3 : 10 * F.η * (1 + (hi - lo))^2 ≤ 10 * ((k:ℝ) + 1)^2 * F.η * (1 + (hi - lo))^2 := by
        have : (1:ℝ) ≤ ((k:ℝ) + 1)^2 := by nlinarith only [hk0]
        nlinarith only [mul_le_mul_of_nonneg_right this hH2]
      have b4 := mul_le_mul_of_nonneg_left (add_le_add b2 b3) hn0
      linarith only [h3, b1, b4]
  | @node l r a c w hl hr hm ih1 ih2 =>
    intro hleaf hx hηn k hk hkD
    have hlf1 : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hleaf b (by simp [Tree.leaves, hb])
    have hlf2 : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hleaf b (by simp [Tree.leaves, hb])
    have hln := flat_ne l hlf1
    have hrn := flat_ne r hlf2
    simp only [Tree.flat] at hx hηn ⊢
    simp only [Tree.depth] at hk
    obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
    have hjl : l.depth ≤ j := by omega
    have hjr : r.depth ≤ j := by omega
    have hj0 : (0:ℝ) ≤ j := Nat.cast_nonneg j
    have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
    have hkD' : ((j:ℝ) + 1 + D + 1) * F.u ≤ 1/16 := by push_cast at hkD; linarith only [hkD]
    have hjD : ((j:ℝ) + D + 1) * F.u ≤ 1/16 := by nlinarith only [hkD', hu0]
    have hxl : ∀ x ∈ l.flat, lo ≤ x ∧ x ≤ hi := fun x hx' => hx x (List.mem_append_left _ hx')
    have hxr : ∀ x ∈ r.flat, lo ≤ x ∧ x ≤ hi := fun x hx' => hx x (List.mem_append_right _ hx')
    have hlen : ((l.flat ++ r.flat).length : ℝ) = (l.flat.length : ℝ) + (r.flat.length : ℝ) := by
      rw [List.length_append]; push_cast; ring
    have hηn2 : ((l.flat.length : ℝ) + (r.flat.length : ℝ)) * F.η ≤ F.u := by
      rw [← hlen]; exact hηn
    have hηl : (l.flat.length : ℝ) * F.η ≤ F.u := by
      have : (0:ℝ) ≤ (r.flat.length : ℝ) * F.η := mul_nonneg (Nat.cast_nonneg _) hη0
      nlinarith only [hηn2, this]
    have hηr : (r.flat.length : ℝ) * F.η ≤ F.u := by
      have : (0:ℝ) ≤ (l.flat.length : ℝ) * F.η := mul_nonneg (Nat.cast_nonneg _) hη0
      nlinarith only [hηn2, this]
    obtain ⟨hna, hma, hqa⟩ := ih1 hlf1 hxl hηl j hjl hjD
    obtain ⟨hnc, hmc, hqc⟩ := ih2 hlf2 hxr hηr j hjr hjD
    obtain ⟨hL1, hL2, hL3, hL4, hL5⟩ := blk_facts lo hi M l.flat hln hxl hlo hhi
    obtain ⟨hR1, hR2, hR3, hR4, hR5⟩ := blk_facts lo hi M r.flat hrn hxr hlo hhi
    obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12,
      hvn, h1, h2, h3, h4, hvmu, h5, h6, h7, h8, h9, h10, h11, h12, hvq, hst⟩ := hm
    have hmerge := merge_block_a l.flat r.flat hln hrn
    have hLnR : (block_a l.flat).n + (block_a r.flat).n = (l.flat ++ r.flat).length := by
      rw [blk_n, blk_n, List.length_append]; push_cast; ring
    have hvn' : v_n = (block_a l.flat).n + (block_a r.flat).n := by rw [hvn, hna, hnc]
    have h2' : F.mul ((block_a r.flat).n / ((block_a l.flat).n + (block_a r.flat).n)) r2 := by
      rw [← hvn', ← hnc]; exact h2
    have h7' : F.mul ((block_a l.flat).n * (block_a r.flat).n) r7 := by
      rw [← hna, ← hnc]; exact h7
    have h8' : F.mul (r7 / ((block_a l.flat).n + (block_a r.flat).n)) r8 := by
      rw [← hvn']; exact h8
    have hηn' : ((block_a l.flat).n + (block_a r.flat).n) * F.η ≤ F.u := by
      rw [hLnR]; exact hηn
    have hη2 : F.η ≤ F.u := by
      have : (1:ℝ) ≤ (block_a l.flat).n + (block_a r.flat).n := by linarith
      nlinarith only [this, hη0, hηn']
    have hM0 : 0 ≤ M := le_trans (abs_nonneg lo) hlo
    have hH0 : 0 ≤ hi - lo := by linarith only [hL2, hL3, hR2, hR3]
    have hδH : |(block_a r.flat).mu - (block_a l.flat).mu| ≤ hi - lo := by
      rw [abs_le]; constructor <;> linarith only [hL2, hL3, hR2, hR3]
    have hk1 : ((j:ℝ) + 1) * F.u ≤ 1/16 := by nlinarith only [hkD', hu0, hD0]
    have hα0 : 0 ≤ ((1 + 81/10 * F.u)^j - 1) + 6/5 * ((D:ℝ) + 1) * F.u * (1 + 81/10 * F.u)^j := by
      have : 1 ≤ (1 + 81/10 * F.u)^j := one_le_pow₀ (by linarith)
      have : 0 ≤ 6/5 * ((D:ℝ) + 1) * F.u * (1 + 81/10 * F.u)^j := by positivity
      linarith
    have key := merge_inv F hu (block_a l.flat).n (block_a r.flat).n (a.mu) (c.mu) (a.q) (c.q)
      (block_a l.flat).mu (block_a r.flat).mu (block_a l.flat).q (block_a r.flat).q M (hi - lo)
      (((1 + 81/10 * F.u)^j - 1) + 6/5 * ((D:ℝ) + 1) * F.u * (1 + 81/10 * F.u)^j)
      (3 * ((j:ℝ) + 1))
      (3 * ((j:ℝ) + D + 4) * F.u)
      (59/2 * ((j:ℝ) + 1) * ((j:ℝ) + D + 6) * F.u)
      (10 * ((j:ℝ) + 1)^2)
      (((1 + 81/10 * F.u)^(j+1) - 1) + 6/5 * ((D:ℝ) + 1) * F.u * (1 + 81/10 * F.u)^(j+1))
      (3 * (((j+1:ℕ):ℝ) + 1))
      (3 * (((j+1:ℕ):ℝ) + D + 4) * F.u)
      (59/2 * (((j+1:ℕ):ℝ) + 1) * (((j+1:ℕ):ℝ) + D + 6) * F.u)
      (10 * (((j+1:ℕ):ℝ) + 1)^2)
      r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12
      hL1 hR1 hηn' hM0 hH0 hL4 hR4 hδH hL5 hR5 hα0 (by positivity)
      (by nlinarith only [hk1, hη2, hη0, hu0])
      (by nlinarith only [hu0, hj0, hD0, mul_nonneg hj0 hu0, mul_nonneg hD0 hu0])
      (by nlinarith only [hjD, hu0, hu])
      (by positivity) (by positivity)
      hma hmc hqa hqc
      (arith_alpha F.u D j) (arith_beta F.u hu0 j hk1)
      (by push_cast; nlinarith only [hu0])
      (arith_s F.u hu0 hu D j (by nlinarith only [hkD', hu0]))
      (arith_t F.u hu0 j hk1 hu)
      h1 h2' h3 h4 h5 h6 h7' h8' h9 h10 h11 h12
    subst hst
    rw [← hmerge]
    simp only [merge_a]
    refine ⟨hvn', ?_, ?_⟩
    · rw [hvmu]; exact key.1
    · rw [hvq]; exact key.2


theorem vr_eq (X : List ℝ) : vr X = (block_a X).q / (X.length : ℝ) := by
  unfold vr
  rw [blk_q]
  congr 2
  apply List.map_congr_left
  intro x _
  ring

theorem fin_arith (u η V M2 H2 d D : ℝ) (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (hη0 : 0 ≤ η)
    (hV : 0 ≤ V) (hM2 : 0 ≤ M2) (hH2 : 1 ≤ H2) (hd : 0 ≤ d) (hD : 0 ≤ D)
    (hdD : (d + D + 1) * u ≤ 1/16) :
    (1 + u) * (3 * (d + D + 4) * u * V + 59/2 * (d + 1) * (d + D + 6) * u * M2
        + 10 * (d + 1)^2 * η * H2) + u * V + η ≤
      3 * (d + D + 6) * u * V + 30 * (d + 1) * (d + D + 6) * u * M2 + 20 * (d + 1)^2 * η * H2 := by
  have e1 : (1 + u) * (3 * (d + D + 4) * u) + u ≤ 3 * (d + D + 6) * u := by
    have : (d + D + 4) * u ≤ 1/16 + 3/256 := by nlinarith only [hdD, hu]
    nlinarith only [this, hu0, hu, mul_nonneg hu0 (add_nonneg hd hD)]
  have e2 : (1 + u) * (59/2 * (d + 1) * (d + D + 6) * u) ≤ 30 * (d + 1) * (d + D + 6) * u := by
    have h0 : 0 ≤ (d + 1) * (d + D + 6) * u := by positivity
    nlinarith only [h0, hu]
  have e3 : (1 + u) * (10 * (d + 1)^2) + 1 ≤ 20 * (d + 1)^2 := by
    have : 1 ≤ (d + 1)^2 := by nlinarith only [hd]
    nlinarith only [this, hu, hu0]
  have f1 := mul_le_mul_of_nonneg_right e1 hV
  have f2 := mul_le_mul_of_nonneg_right e2 hM2
  have f3 := mul_le_mul_of_nonneg_right e3 (mul_nonneg hη0 (by linarith : 0 ≤ H2))
  have f4 : η ≤ η * H2 := by nlinarith only [hη0, hH2]
  nlinarith only [f1, f2, f3, f4]

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (((3 : ℝ) * ((t.depth : ℝ) + (D : ℝ) + (6 : ℝ)) * F.u * (vr X)) + ((30 : ℝ) * ((t.depth : ℝ) + (1 : ℝ)) * ((t.depth : ℝ) + (D : ℝ) + (6 : ℝ)) * F.u * ((max |lo| |hi|) ^ 2)) + ((20 : ℝ) * (((t.depth : ℝ) + (1 : ℝ)) ^ 2) * F.η * (((1 : ℝ) + (hi - lo)) ^ 2))) := by
  intro F D lo hi X hX hxs hsmall hηX hXu t hflat hleaf hdep st hev w hw
  have hu0 := F.hu
  have hη0 := F.hη
  have hue0 := F.hue
  have hul0 := F.hul
  have hηe0 := F.hηe
  have hu : F.u ≤ 1/256 := by have := hsmall.1; linarith
  have hd0 : (0:ℝ) ≤ t.depth := Nat.cast_nonneg _
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hdu : ((t.depth : ℝ) + D + 1) * F.u ≤ 1/16 := by
    have : 0 ≤ ((t.depth : ℝ) + D + 1) * (F.ue + F.ul) := by positivity
    nlinarith only [hdep, this]
  have hηn : (t.flat.length : ℝ) * F.η ≤ F.u := by
    rw [hflat]
    have : 0 ≤ (X.length : ℝ) * F.ηe := mul_nonneg (Nat.cast_nonneg _) hηe0
    nlinarith only [hηX, this]
  have hlo : |lo| ≤ max |lo| |hi| := le_max_left _ _
  have hhi : |hi| ≤ max |lo| |hi| := le_max_right _ _
  have hxs' : ∀ x ∈ t.flat, lo ≤ x ∧ x ≤ hi := by rw [hflat]; exact hxs
  obtain ⟨hn, hm, hq⟩ := tree_inv F D lo hi (max |lo| |hi|) hlo hhi hu t st hev hleaf hxs' hηn
    t.depth le_rfl hdu
  rw [hflat] at hq hn
  obtain ⟨r1, hmul, hwr⟩ := hw
  rw [hwr]
  obtain ⟨δ, e, hδ, he, hr1, -⟩ := hmul
  have hN1 : (1:ℝ) ≤ X.length := by
    have := List.length_pos_of_ne_nil hX
    exact_mod_cast this
  have hNpos : (0:ℝ) < X.length := by linarith
  obtain ⟨-, -, -, -, hQ0⟩ := blk_facts lo hi (max |lo| |hi|) X hX hxs hlo hhi
  rw [blk_n] at hq hn
  rw [vr_eq]
  set N : ℝ := (X.length : ℝ) with hN
  set Q := (block_a X).q with hQ
  set M := max |lo| |hi| with hM
  set V := Q / N with hV
  have hV0 : 0 ≤ V := div_nonneg hQ0 hNpos.le
  set R := 3 * ((t.depth : ℝ) + D + 4) * F.u with hR
  set S1 := 59/2 * ((t.depth : ℝ) + 1) * ((t.depth : ℝ) + D + 6) * F.u * M^2 with hS1
  set T1 := 10 * ((t.depth : ℝ) + 1)^2 * F.η * (1 + (hi - lo))^2 with hT1
  have hB : |st.q / N - V| ≤ R * V + (S1 + T1) := by
    have e1 : st.q / N - V = (st.q - Q) / N := by rw [hV]; ring
    rw [e1, abs_div, abs_of_pos hNpos, div_le_iff₀ hNpos]
    have e2 : (R * V + (S1 + T1)) * N = R * Q + N * (S1 + T1) := by
      rw [hV]; field_simp
    rw [e2]; exact hq
  have hq1 : |st.q / N| ≤ V + |st.q / N - V| := by
    have := abs_add_le V (st.q / N - V)
    rw [abs_of_nonneg hV0] at this
    have e : V + (st.q / N - V) = st.q / N := by ring
    rw [e] at this; exact this
  have hw1 : r1 - V = (st.q / N - V) + (δ * (st.q / N) + e) := by
    rw [hr1, hn]; ring
  have hw2 : |δ * (st.q / N)| ≤ F.u * (V + |st.q / N - V|) := by
    rw [abs_mul]; exact mul_le_mul hδ hq1 (abs_nonneg _) hu0
  have hw3 := abs_add_le (st.q / N - V) (δ * (st.q / N) + e)
  have hw4 := abs_add_le (δ * (st.q / N)) e
  have hH0' : 0 ≤ hi - lo := by
    obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil X hX
    linarith only [(hxs a ha).1, (hxs a ha).2]
  have hfin := fin_arith F.u F.η V (M^2) ((1 + (hi - lo))^2) (t.depth : ℝ) D hu0 hu hη0 hV0
    (sq_nonneg M) (by nlinarith only [hH0']) hd0 hD0 hdu
  have hBn := abs_nonneg (st.q / N - V)
  have k1 := mul_le_mul_of_nonneg_left hB (by linarith : (0:ℝ) ≤ 1 + F.u)
  rw [hw1]
  have hS : S1 = 59/2 * ((t.depth : ℝ) + 1) * ((t.depth : ℝ) + D + 6) * F.u * M^2 := hS1
  have hT : T1 = 10 * ((t.depth : ℝ) + 1)^2 * F.η * (1 + (hi - lo))^2 := hT1
  have hRr : R = 3 * ((t.depth : ℝ) + D + 4) * F.u := hR
  rw [hS, hT, hRr] at k1
  nlinarith only [hw2, hw3, hw4, he, k1, hfin, hBn, hu0]

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.VarianceWelford
