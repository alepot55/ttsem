import FPStatements

namespace Discovery.FP.VarianceWelford

open Discovery Discovery.Library.VarianceWelford

-- helper lemmas here

theorem amul {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) : |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) (le_trans (abs_nonneg _) ha)

theorem aadd {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) : |a + b| ≤ A + B :=
  le_trans (abs_add_le a b) (add_le_add ha hb)

theorem aone {δ u : ℝ} (hδ : |δ| ≤ u) : |1 + δ| ≤ 1 + u :=
  aadd (by simp) hδ

theorem rel0 {δ u : ℝ} (hδ : |δ| ≤ u) : |(1 + δ) - 1| ≤ (1 + u) ^ 1 - 1 := by
  simpa using hδ

theorem rel_mul {x y a b : ℝ} (hx : |x - 1| ≤ a) (hy : |y - 1| ≤ b) :
    |x * y - 1| ≤ (1 + a) * (1 + b) - 1 := by
  have hy' : |y| ≤ 1 + b := by
    have := aadd (a := 1) (b := y - 1) (A := 1) (B := b) (by simp) hy
    simpa using this
  have h : x * y - 1 = (x - 1) * y + (y - 1) := by ring
  rw [h]
  have := aadd (amul hx hy') hy
  linarith

theorem rel_pow {x y u : ℝ} {i j : ℕ} (hx : |x - 1| ≤ (1 + u) ^ i - 1)
    (hy : |y - 1| ≤ (1 + u) ^ j - 1) : |x * y - 1| ≤ (1 + u) ^ (i + j) - 1 :=
  (rel_mul hx hy).trans (le_of_eq (by ring))

theorem rel2 {δ1 δ2 u : ℝ} (h1 : |δ1| ≤ u) (h2 : |δ2| ≤ u) :
    |(1 + δ1) * (1 + δ2) - 1| ≤ (1 + u) ^ 2 - 1 :=
  rel_pow (rel0 h1) (rel0 h2)

theorem rel3 {δ1 δ2 δ3 u : ℝ} (h1 : |δ1| ≤ u) (h2 : |δ2| ≤ u) (h3 : |δ3| ≤ u) :
    |(1 + δ1) * (1 + δ2) * (1 + δ3) - 1| ≤ (1 + u) ^ 3 - 1 :=
  rel_pow (rel2 h1 h2) (rel0 h3)

theorem abs_of_rel {x b : ℝ} (hx : |x - 1| ≤ b - 1) : |x| ≤ b := by
  have := aadd (a := 1) (b := x - 1) (A := 1) (B := b - 1) (by simp) hx
  simpa using this

theorem pow_bound {u : ℝ} (hu : 0 ≤ u) :
    ∀ j : ℕ, (j : ℝ) * u ≤ 1 / 8 → (1 + u) ^ j ≤ 1 + 8 / 7 * (j * u)
  | 0, _ => by simp
  | j + 1, h => by
    push_cast at h
    have hj : (0:ℝ) ≤ j := Nat.cast_nonneg j
    have ih := pow_bound hu j (by nlinarith)
    rw [pow_succ]
    push_cast
    have h1 := mul_le_mul_of_nonneg_right ih (by linarith : (0:ℝ) ≤ 1 + u)
    have h2 : (j:ℝ) * u * u ≤ 1 / 8 * u := mul_le_mul_of_nonneg_right (by nlinarith) hu
    nlinarith

theorem sum_le_len (f : ℝ → ℝ) (c : ℝ) : ∀ A : List ℝ, (∀ x ∈ A, f x ≤ c) →
    (A.map f).sum ≤ A.length * c
  | [], _ => by simp
  | a :: A, h => by
    have ih := sum_le_len f c A (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha := h a (by simp)
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    linarith

theorem len_le_sum (f : ℝ → ℝ) (c : ℝ) : ∀ A : List ℝ, (∀ x ∈ A, c ≤ f x) →
    A.length * c ≤ (A.map f).sum
  | [], _ => by simp
  | a :: A, h => by
    have ih := len_le_sum f c A (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha := h a (by simp)
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    linarith

theorem abs_sum_le (f : ℝ → ℝ) : ∀ A : List ℝ, |(A.map f).sum| ≤ (A.map fun x => |f x|).sum
  | [] => by simp
  | a :: A => by
    have ih := abs_sum_le f A
    simp only [List.map_cons, List.sum_cons]
    exact aadd le_rfl ih

theorem map_sum_nonneg (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) : ∀ A : List ℝ, 0 ≤ (A.map f).sum
  | [] => by simp
  | a :: A => by
    have ih := map_sum_nonneg f hf A
    have := hf a
    simp only [List.map_cons, List.sum_cons]
    linarith

theorem sum_sq_shift (μ : ℝ) : ∀ A : List ℝ,
    (A.map fun x => (x - μ) * (x - μ)).sum
      = (A.map fun x => x * x).sum - 2 * μ * A.sum + A.length * μ * μ
  | [] => by simp
  | a :: A => by
    simp only [List.map_cons, List.sum_cons, List.length_cons, sum_sq_shift μ A]
    push_cast
    ring

theorem sum_sq_mean {A : List ℝ} (hA : A ≠ []) (μ : ℝ) :
    (A.map fun x => (x - μ) * (x - μ)).sum
      = (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum
        + A.length * ((μ - A.sum / A.length) * (μ - A.sum / A.length)) := by
  have hn : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  rw [sum_sq_shift, sum_sq_shift]
  have hS : A.sum = A.length * (A.sum / A.length) := by field_simp
  generalize A.sum / (A.length : ℝ) = m at *
  rw [hS]
  ring

theorem mean_range {A : List ℝ} (hA : A ≠ []) {lo hi : ℝ} (h : ∀ x ∈ A, lo ≤ x ∧ x ≤ hi) :
    lo ≤ A.sum / A.length ∧ A.sum / A.length ≤ hi := by
  have hn : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  have h1 := sum_le_len (fun x => x) hi A (fun x hx => (h x hx).2)
  have h2 := len_le_sum (fun x => x) lo A (fun x hx => (h x hx).1)
  simp only [List.map_id'] at h1 h2
  constructor
  · rw [le_div_iff₀ hn]; linarith
  · rw [div_le_iff₀ hn]; linarith

theorem node_arith {a c Sl Sr Cl Cr El Er δ u : ℝ} (ha : |a - Sl| ≤ El) (hc : |c - Sr| ≤ Er)
    (hSl : |Sl| ≤ Cl) (hSr : |Sr| ≤ Cr) (hδ : |δ| ≤ u) :
    |(a + c) * (1 + δ) - (Sl + Sr)| ≤ (El + Er) * (1 + u) + u * (Cl + Cr) := by
  have e : (a + c) * (1 + δ) - (Sl + Sr)
      = ((a - Sl) + (c - Sr)) * (1 + δ) + δ * (Sl + Sr) := by ring
  rw [e]
  exact aadd (amul (aadd ha hc) (aone hδ)) (amul hδ (aadd hSl hSr))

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

theorem blk_eq (A : List ℝ) : block_a A = ⟨(A.length : ℝ), A.sum / A.length,
    (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum⟩ := by
  simp [block_a]

theorem merge_exact (A B : List ℝ) (hA : A ≠ []) (hB : B ≠ []) :
    (A ++ B).sum / ((A ++ B).length : ℝ)
      = A.sum / A.length + (B.sum / B.length - A.sum / A.length)
          * ((B.length : ℝ) / (A.length + B.length)) ∧
    ((A ++ B).map fun x => (x - (A ++ B).sum / ((A ++ B).length : ℝ))
        * (x - (A ++ B).sum / ((A ++ B).length : ℝ))).sum
      = (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum
        + (B.map fun x => (x - B.sum / B.length) * (x - B.sum / B.length)).sum
        + (B.sum / B.length - A.sum / A.length) * (B.sum / B.length - A.sum / A.length)
          * ((A.length : ℝ) * B.length / (A.length + B.length)) := by
  have h := merge_block_a A B hA hB
  rw [blk_eq, blk_eq, blk_eq] at h
  simp only [merge_a, State_a.mk.injEq] at h
  exact ⟨h.2.1.symm, h.2.2.symm⟩

theorem flat_ne_nil : ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → t.flat ≠ []
  | .leaf b, h => h b (by simp [Tree.leaves])
  | .node l r, h => by
    have := flat_ne_nil l (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp [Tree.flat, this]

theorem depth_lt_length : ∀ t : Tree ℝ, (∀ b ∈ t.leaves, b ≠ []) → t.depth + 1 ≤ t.flat.length
  | .leaf b, h => by
    have := List.length_pos_of_ne_nil (h b (by simp [Tree.leaves]))
    simp only [Tree.depth, Tree.flat]
    omega
  | .node l r, h => by
    have h1 := depth_lt_length l (fun b hb => h b (by simp [Tree.leaves, hb]))
    have h2 := depth_lt_length r (fun b hb => h b (by simp [Tree.leaves, hb]))
    simp only [Tree.depth, Tree.flat, List.length_append]
    omega

theorem b0_arith {k D u M Rg η sq : ℝ} (hk : 0 ≤ k) (hD0 : 0 ≤ D) (hu0 : 0 ≤ u) (hM0 : 0 ≤ M)
    (hRg : 0 ≤ Rg) (hη0 : 0 ≤ η) (hη : η ≤ 1/256) (hD : (D + 1) * u ≤ 1/16)
    (hsq : sq ≤ (2 * (D + 1) * u * M + η) ^ 2) :
    sq + η ≤ 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M
           + 112 * (k + 1)^3 * (D + k + 2)^2 * u^2 * M^2
           + (2 + 27 * k + 5 * k^2) * η * (1 + M^2) := by
  have hxs : 2 * (D + 1) * u * M ≤ M / 8 := by
    have := mul_le_mul_of_nonneg_right
      (show 2 * (D + 1) * u ≤ 1 / 8 by linarith) hM0
    linarith
  have q1 : (D + 1) ^ 2 ≤ (k + 1) ^ 3 * (D + k + 2) ^ 2 := by
    have a1 : (D + 1) ^ 2 ≤ (D + k + 2) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    have a2 : (1:ℝ) ≤ (k + 1) ^ 3 := one_le_pow₀ (by linarith)
    have a3 := le_mul_of_one_le_left (sq_nonneg (D + k + 2)) a2
    linarith
  have hu2M2 : 0 ≤ u ^ 2 * M ^ 2 := by positivity
  have q2 := mul_le_mul_of_nonneg_right q1 hu2M2
  have q3 : 2 * (2 * (D + 1) * u * M) * η ≤ 1 / 8 * (η * (1 + M ^ 2)) := by
    have := mul_le_mul_of_nonneg_right hxs hη0
    have h2 : M * η ≤ (1 + M ^ 2) / 2 * η :=
      mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (M - 1)]) hη0
    linarith
  have q4 : η ^ 2 ≤ η / 256 := by nlinarith
  have ht : 0 ≤ η * (1 + M ^ 2) := mul_nonneg hη0 (by positivity)
  have q7 : η ≤ η * (1 + M ^ 2) := by nlinarith [mul_nonneg hη0 (sq_nonneg M)]
  have q5 : 0 ≤ (27 * k + 5 * k ^ 2) * (η * (1 + M ^ 2)) :=
    mul_nonneg (by positivity) ht
  have q6 : 0 ≤ 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M :=
    mul_nonneg (mul_nonneg (mul_nonneg (by positivity) hu0) hRg) hM0
  have hx0sq : (2 * (D + 1) * u * M) ^ 2 = 4 * ((D + 1) ^ 2 * (u ^ 2 * M ^ 2)) := by ring
  have hform : 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M
           + 112 * (k + 1)^3 * (D + k + 2)^2 * u^2 * M^2
           + (2 + 27 * k + 5 * k^2) * η * (1 + M^2)
      = 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M
        + 112 * ((k + 1)^3 * (D + k + 2)^2 * (u^2 * M^2))
        + 2 * (η * (1 + M^2)) + (27 * k + 5 * k ^ 2) * (η * (1 + M ^ 2)) := by ring
  rw [hform]
  generalize 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M = B1 at *
  generalize (k + 1)^3 * (D + k + 2)^2 * (u^2 * M^2) = T2 at *
  generalize (D + 1) ^ 2 * (u ^ 2 * M ^ 2) = X2 at *
  generalize (27 * k + 5 * k ^ 2) * (η * (1 + M ^ 2)) = T5 at *
  generalize η * (1 + M ^ 2) = t at *
  generalize 2 * (D + 1) * u * M = x0 at *
  nlinarith

set_option maxHeartbeats 1000000 in
theorem block_inv (F : Rounding) (D k : ℕ) (A : List ℝ) (st : State_a) (M Rg : ℝ) (hA : A ≠ [])
    (hM : ∀ x ∈ A, |x| ≤ M) (hRg : 0 ≤ Rg) (hu : F.u ≤ 1/256) (hη : F.η ≤ 1/256)
    (hD : ((D:ℝ) + 1) * F.u ≤ 1/16)
    (h : fblock_a F D A st) :
    st.n = A.length ∧
    |st.mu - A.sum / A.length| ≤ (2 * ((D:ℝ) + 1) + 24 * k) * F.u * M + (3 * (k:ℝ) + 1) * F.η ∧
    |st.q - (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum| ≤
      4 * ((D:ℝ) + 2 + k) * F.u
          * (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum
      + (1 + 4 * ((D:ℝ) + 2 + k) * F.u) * (A.length *
          (3/2 * k * (2 * k + 1) * (D + k + 2) * F.u * Rg * M
           + 112 * ((k:ℝ) + 1)^3 * ((D:ℝ) + k + 2)^2 * F.u^2 * M^2
           + (2 + 27 * (k:ℝ) + 5 * (k:ℝ)^2) * F.η * (1 + M^2))) := by
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, h1, h2, hs, hm, h5, hq, h7, rfl⟩ := h
  subst h1
  subst h2
  rw [← h5] at hm
  rw [← h7] at hq
  have hu0 := F.hu
  have hη0 := F.hη
  have hk : (0:ℝ) ≤ k := Nat.cast_nonneg k
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
  have hn : (0:ℝ) < A.length := by exact_mod_cast List.length_pos_of_ne_nil hA
  have hM0 : 0 ≤ M := by
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil A hA
    exact le_trans (abs_nonneg x) (hM x hx)
  have hC : (A.map fun x => |x|).sum ≤ A.length * M := sum_le_len (fun x => |x|) M A hM
  have hSabs : |A.sum| ≤ (A.map fun x => |x|).sum := by
    have := abs_sum_le (fun x => x) A
    simpa using this
  have hg1 : 1 ≤ (1 + F.u) ^ D := one_le_pow₀ (by linarith)
  have hDu : 0 ≤ (D:ℝ) * F.u := mul_nonneg hD0 hu0
  have hku : 0 ≤ (k:ℝ) * F.u := mul_nonneg hk hu0
  have hg : (1 + F.u) ^ D * (1 + F.u) ≤ 1 + 8 / 7 * (((D:ℝ) + 1) * F.u) := by
    have := pow_bound hu0 (D + 1) (by push_cast; linarith)
    rw [pow_succ] at this
    push_cast at this
    exact this
  have hG : (1 + F.u) ^ D * (1 + F.u) ^ 3 ≤ 1 + 8 / 7 * (((D:ℝ) + 3) * F.u) := by
    have := pow_bound hu0 (D + 3) (by push_cast; linarith)
    rw [pow_add] at this
    push_cast at this
    exact this
  have hθ1 : 1 ≤ (1 + F.u) ^ 3 := one_le_pow₀ (by linarith)
  have hθ : 0 ≤ (1 + F.u) ^ 3 - 1 := by linarith
  have e1 := fsum_err F D (fun x y => y = x) (fun x => x) 0 0 le_rfl le_rfl
    (by intro x y hxy; subst hxy; simp) A r2 hs
  simp only [List.map_id'] at e1
  have e1' : |r2 - A.sum| ≤ ((1 + F.u) ^ D - 1) * (A.length * M) := by
    have := mul_le_mul_of_nonneg_left hC (sub_nonneg.2 hg1)
    linarith
  obtain ⟨δ, e, hδ, he, hr3, -⟩ := hm
  have hmabs : |A.sum / A.length| ≤ M := by
    rw [abs_div, abs_of_pos hn, div_le_iff₀ hn]; linarith
  have hd : |r2 / A.length - A.sum / A.length| ≤ ((1 + F.u) ^ D - 1) * M := by
    rw [← sub_div, abs_div, abs_of_pos hn, div_le_iff₀ hn]; linarith
  have hmu : |v_mu - A.sum / A.length| ≤ ((1 + F.u) ^ D * (1 + F.u) - 1) * M + F.η := by
    have e' : v_mu - A.sum / A.length
        = (r2 / A.length - A.sum / A.length) * (1 + δ) + δ * (A.sum / A.length) + e := by
      rw [hr3]; ring
    rw [e']
    have := aadd (aadd (amul hd (aone hδ)) (amul hδ hmabs)) he
    linarith
  have hx0 : ((1 + F.u) ^ D * (1 + F.u) - 1) * M ≤ 2 * ((D:ℝ) + 1) * F.u * M := by
    have := mul_le_mul_of_nonneg_right
      (show (1 + F.u) ^ D * (1 + F.u) - 1 ≤ 2 * ((D:ℝ) + 1) * F.u by linarith) hM0
    linarith
  have hmu2 : |v_mu - A.sum / A.length| ≤ 2 * ((D:ℝ) + 1) * F.u * M + F.η := by linarith
  refine ⟨rfl, ?_, ?_⟩
  · dsimp only
    have p1 : 0 ≤ (k:ℝ) * F.u * M := mul_nonneg hku hM0
    have p2 : 0 ≤ (k:ℝ) * F.η := mul_nonneg hk hη0
    linarith
  · dsimp only
    have e2 := fsum_err F D _ (fun x => (x - v_mu) * (x - v_mu)) ((1 + F.u) ^ 3 - 1) F.η hθ hη0
      (by
        rintro x y ⟨q1, q2, q3, hq1, hq2, hq3, rfl⟩
        obtain ⟨d1, hd1, rfl⟩ := hq1
        obtain ⟨d2, hd2, rfl⟩ := hq2
        obtain ⟨d3, e3, hd3, he3, rfl, -⟩ := hq3
        have e' : (x - v_mu) * (1 + d1) * ((x - v_mu) * (1 + d2)) * (1 + d3) + e3
              - (x - v_mu) * (x - v_mu)
            = (x - v_mu) * (x - v_mu) * ((1 + d1) * (1 + d2) * (1 + d3) - 1) + e3 := by ring
        rw [e']
        have := aadd (amul (le_refl |(x - v_mu) * (x - v_mu)|) (rel3 hd1 hd2 hd3)) he3
        linarith) A v_q hq
    simp only [abs_mul_self] at e2
    rw [sum_sq_mean hA v_mu] at e2
    have hQ := map_sum_nonneg (fun x => (x - A.sum / A.length) * (x - A.sum / A.length))
      (fun x => mul_self_nonneg _) A
    generalize (A.map fun x => (x - A.sum / A.length) * (x - A.sum / A.length)).sum = Q at *
    have hsq0 : 0 ≤ (v_mu - A.sum / A.length) * (v_mu - A.sum / A.length) := mul_self_nonneg _
    have hsq : (v_mu - A.sum / A.length) * (v_mu - A.sum / A.length)
        ≤ (2 * ((D:ℝ) + 1) * F.u * M + F.η) ^ 2 := by
      have := mul_self_le_mul_self (abs_nonneg _) hmu2
      rw [abs_mul_abs_self] at this
      linarith
    generalize (v_mu - A.sum / A.length) * (v_mu - A.sum / A.length) = sq at *
    generalize hnn : (A.length : ℝ) = n at *
    have hA1 : |v_q - Q| ≤ ((1 + F.u) ^ D * (1 + F.u) ^ 3 - 1) * Q
        + (1 + F.u) ^ D * (1 + F.u) ^ 3 * (n * sq) + (1 + F.u) ^ D * (n * F.η) := by
      have e' : v_q - Q = (v_q - (Q + n * sq)) + n * sq := by ring
      rw [e']
      have := aadd e2 (le_of_eq (abs_of_nonneg (mul_nonneg hn.le hsq0)))
      linarith
    have hb := b0_arith hk hD0 hu0 hM0 hRg hη0 hη hD hsq
    generalize 3/2 * (k:ℝ) * (2 * k + 1) * (D + k + 2) * F.u * Rg * M
           + 112 * ((k:ℝ) + 1)^3 * ((D:ℝ) + k + 2)^2 * F.u^2 * M^2
           + (2 + 27 * (k:ℝ) + 5 * (k:ℝ)^2) * F.η * (1 + M^2) = bk at *
    have hGa : (1 + F.u) ^ D * (1 + F.u) ^ 3 ≤ 1 + 4 * ((D:ℝ) + 2 + k) * F.u := by linarith
    have hgG : (1 + F.u) ^ D ≤ (1 + F.u) ^ D * (1 + F.u) ^ 3 :=
      le_mul_of_one_le_right (by linarith) hθ1
    have t1 := mul_le_mul_of_nonneg_right
      (show (1 + F.u) ^ D * (1 + F.u) ^ 3 - 1 ≤ 4 * ((D:ℝ) + 2 + k) * F.u by linarith) hQ
    have t2 := mul_le_mul_of_nonneg_right hgG (mul_nonneg hn.le hη0)
    have t3 : (1 + F.u) ^ D * (1 + F.u) ^ 3 * (n * (sq + F.η))
        ≤ (1 + 4 * ((D:ℝ) + 2 + k) * F.u) * (n * bk) :=
      mul_le_mul hGa (mul_le_mul_of_nonneg_left hb hn.le)
        (mul_nonneg hn.le (by linarith)) (by linarith)
    linarith

theorem merge_mu {μL μR mL mR p δ1 δ2 δ3 δ4 e2 e3 u η ε M lo hi : ℝ}
    (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (hη0 : 0 ≤ η) (hη : 2 * η ≤ u) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hlo : -M ≤ lo) (hhi : hi ≤ M) (hmL : lo ≤ mL ∧ mL ≤ hi) (hmR : lo ≤ mR ∧ mR ≤ hi)
    (hL : |μL - mL| ≤ ε) (hR : |μR - mR| ≤ ε)
    (h1 : |δ1| ≤ u) (h2 : |δ2| ≤ u) (h3 : |δ3| ≤ u) (h4 : |δ4| ≤ u)
    (he2 : |e2| ≤ η) (he3 : |e3| ≤ η) :
    |(μL + ((μR - μL) * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3)) * (1 + δ4)
        - (mL + (mR - mL) * p)| ≤ ε + 9 * u * (M + ε) + (1 + u) * η := by
  have hε : 0 ≤ ε := le_trans (abs_nonneg _) hL
  obtain ⟨hmL1, hmL2⟩ := hmL
  obtain ⟨hmR1, hmR2⟩ := hmR
  have hM0 : 0 ≤ M := by linarith
  obtain ⟨hL1, hL2⟩ := abs_le.mp hL
  obtain ⟨hR1, hR2⟩ := abs_le.mp hR
  have hΔ : |μR - μL| ≤ 2 * M + 2 * ε := abs_le.mpr ⟨by linarith, by linarith⟩
  have hstar : |(μL + (μR - μL) * p) - (mL + (mR - mL) * p)| ≤ ε := by
    have e : (μL + (μR - μL) * p) - (mL + (mR - mL) * p)
        = (1 - p) * (μL - mL) + p * (μR - mR) := by ring
    rw [e]
    have := aadd (amul (le_of_eq (abs_of_nonneg (by linarith : 0 ≤ 1 - p))) hL)
      (amul (le_of_eq (abs_of_nonneg hp0)) hR)
    linarith
  have hmabs : |mL + (mR - mL) * p| ≤ M := by
    have a1 : (1 - p) * mL ≤ (1 - p) * M := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    have a2 : p * mR ≤ p * M := mul_le_mul_of_nonneg_left (by linarith) hp0
    have a3 : (1 - p) * (-M) ≤ (1 - p) * mL :=
      mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    have a4 : p * (-M) ≤ p * mR := mul_le_mul_of_nonneg_left (by linarith) hp0
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hsabs : |μL + (μR - μL) * p| ≤ M + ε := by
    have := aadd hstar hmabs
    rw [sub_add_cancel] at this
    linarith
  have huu : u * u ≤ u / 256 := by nlinarith
  have huuu : u * u * u ≤ u / 256 := by nlinarith [mul_nonneg hu0 hu0]
  have hθ3 : (1 + u) ^ 3 - 1 ≤ 31 / 10 * u := by nlinarith
  have hθ30 : 0 ≤ (1 + u) ^ 3 - 1 := by
    have : (1:ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
    linarith
  have hg2 : (1 + u) * (1 + u) ≤ 11 / 10 := by nlinarith
  have eX : (μR - μL) * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - (μR - μL) * p
      = (μR - μL) * (p * ((1 + δ1) * (1 + δ2) * (1 + δ3) - 1))
        + (μR - μL) * ((1 + δ1) * (1 + δ3)) * e2 + e3 := by ring
  have hX : |(μR - μL) * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - (μR - μL) * p|
      ≤ (2 * M + 2 * ε) * (p * ((1 + u) ^ 3 - 1))
        + (2 * M + 2 * ε) * ((1 + u) * (1 + u)) * η + η := by
    rw [eX]
    exact aadd (aadd (amul hΔ (amul (le_of_eq (abs_of_nonneg hp0)) (rel3 h1 h2 h3)))
      (amul (amul hΔ (amul (aone h1) (aone h3))) he2)) he3
  have w1 : p * ((1 + u) ^ 3 - 1) ≤ 31 / 10 * u := by
    have := mul_le_mul_of_nonneg_right hp1 hθ30
    linarith
  have w2 : (1 + u) * (1 + u) * η ≤ 11 / 10 * η := mul_le_mul_of_nonneg_right hg2 hη0
  have hW : (p * ((1 + u) ^ 3 - 1) + (1 + u) * (1 + u) * η) * (1 + u) ≤ 4 * u := by
    have := mul_le_mul_of_nonneg_right
      (show p * ((1 + u) ^ 3 - 1) + (1 + u) * (1 + u) * η ≤ 365 / 100 * u by linarith)
      (by linarith : (0:ℝ) ≤ 1 + u)
    nlinarith
  have efin : (μL + ((μR - μL) * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3)) * (1 + δ4)
        - (mL + (mR - mL) * p)
      = ((μL + (μR - μL) * p) - (mL + (mR - mL) * p))
        + ((μR - μL) * (1 + δ1) * (p * (1 + δ2) + e2) * (1 + δ3) + e3 - (μR - μL) * p) * (1 + δ4)
        + δ4 * (μL + (μR - μL) * p) := by ring
  rw [efin]
  have hfin := aadd (aadd hstar (amul hX (aone h4))) (amul h4 hsabs)
  have hk := mul_le_mul_of_nonneg_left hW (by linarith : 0 ≤ 2 * M + 2 * ε)
  linarith

theorem r10_bound {d2 Δ2 P ρ9 ρ8 E8 δ10 e9 e10 u η ω s : ℝ}
    (hω : |d2 - Δ2| ≤ ω) (hΔ2 : 0 ≤ Δ2) (hs : |d2| ≤ s) (hP : 0 ≤ P)
    (h9 : |ρ9 - 1| ≤ (1 + u) ^ 3 - 1) (h8 : |ρ8 - 1| ≤ (1 + u) ^ 2 - 1) (hE : |E8| ≤ 2 * η)
    (h10 : |δ10| ≤ u) (he9 : |e9| ≤ η) (he10 : |e10| ≤ η) :
    |(d2 * ρ9 + e9) * (P * ρ8 + E8) * (1 + δ10) + e10 - Δ2 * P| ≤
      (Δ2 * P + ω * P) * ((1 + u) ^ 6 - 1) + ω * P + s * (1 + u) ^ 3 * (2 * η) * (1 + u)
        + η * (P * (1 + u) ^ 2 + 2 * η) * (1 + u) + η := by
  have hρ : |ρ9 * ρ8 * (1 + δ10) - 1| ≤ (1 + u) ^ 6 - 1 := rel_pow (rel_pow h9 h8) (rel0 h10)
  have hd2 : |d2| ≤ Δ2 + ω := by
    have := aadd (a := d2 - Δ2) (b := Δ2) hω (le_of_eq (abs_of_nonneg hΔ2))
    rw [sub_add_cancel] at this
    linarith
  have hPa : |P| ≤ P := le_of_eq (abs_of_nonneg hP)
  have e : (d2 * ρ9 + e9) * (P * ρ8 + E8) * (1 + δ10) + e10 - Δ2 * P
      = d2 * P * (ρ9 * ρ8 * (1 + δ10) - 1) + (d2 - Δ2) * P + d2 * ρ9 * E8 * (1 + δ10)
        + e9 * (P * ρ8 + E8) * (1 + δ10) + e10 := by ring
  rw [e]
  have := aadd (aadd (aadd (aadd (amul (amul hd2 hPa) hρ) (amul hω hPa))
      (amul (amul (amul hs (abs_of_rel h9)) hE) (aone h10)))
      (amul (amul he9 (aadd (amul hPa (abs_of_rel h8)) hE)) (aone h10))) he10
  exact this.trans (le_of_eq (by ring))

theorem q_final {QL QR T P nL nR b a a' u η ε Rg : ℝ}
    (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (hη0 : 0 ≤ η) (hη : 2 * η ≤ u)
    (hQL : 0 ≤ QL) (hQR : 0 ≤ QR) (hT : 0 ≤ T) (_hP : 0 ≤ P) (hP4 : P ≤ (nL + nR) / 4)
    (hn : 2 ≤ nL + nR) (hb : 0 ≤ b) (_ha : 0 ≤ a) (ha' : (1 + u) ^ 2 * (1 + a) ≤ 1 + a')
    (ha8 : 8 * u ≤ a') (hε : 0 ≤ ε) (hRg : 0 ≤ Rg) :
    (a * QL + (1 + a) * (nL * b) + (a * QR + (1 + a) * (nR * b))) * (1 + u) ^ 2
      + (QL + QR) * ((1 + u) ^ 2 - 1)
      + ((T + 2 * ε * (2 * Rg + 2 * ε) * P) * ((1 + u) ^ 6 - 1) + 2 * ε * (2 * Rg + 2 * ε) * P
          + (Rg + 2 * ε) * (Rg + 2 * ε) * (1 + u) ^ 3 * (2 * η) * (1 + u)
          + η * (P * (1 + u) ^ 2 + 2 * η) * (1 + u) + η) * (1 + u)
      + u * T ≤
    a' * (QL + QR + T)
      + (1 + a') * ((nL + nR) * (b + (33/32 * (Rg * ε + ε ^ 2)
          + 33/32 * (Rg + 2 * ε) ^ 2 * η + η))) := by
  have h1u : (1:ℝ) ≤ 1 + u := by linarith
  have hG7 : (1 + u) ^ 7 ≤ 1 + 8 * u := by
    have := pow_bound hu0 7 (by norm_num; linarith)
    norm_num at this
    linarith
  have hG7' : (1 + u) ^ 7 ≤ 33 / 32 := by linarith
  have hG5 : (1 + u) ^ 5 ≤ 33 / 32 :=
    le_trans (pow_le_pow_right₀ h1u (by norm_num)) hG7'
  have hG4 : (1 + u) ^ 4 ≤ 33 / 32 :=
    le_trans (pow_le_pow_right₀ h1u (by norm_num)) hG7'
  have hG2 : (1 + u) ^ 2 ≤ 33 / 32 :=
    le_trans (pow_le_pow_right₀ h1u (by norm_num)) hG7'
  have hG70 : (0:ℝ) ≤ (1 + u) ^ 7 := by positivity
  have hG40 : (0:ℝ) ≤ (1 + u) ^ 4 := by positivity
  have hG20 : (0:ℝ) ≤ (1 + u) ^ 2 := by positivity
  have ha'0 : 0 ≤ a' := by linarith
  have hLHS : (a * QL + (1 + a) * (nL * b) + (a * QR + (1 + a) * (nR * b))) * (1 + u) ^ 2
      + (QL + QR) * ((1 + u) ^ 2 - 1)
      + ((T + 2 * ε * (2 * Rg + 2 * ε) * P) * ((1 + u) ^ 6 - 1) + 2 * ε * (2 * Rg + 2 * ε) * P
          + (Rg + 2 * ε) * (Rg + 2 * ε) * (1 + u) ^ 3 * (2 * η) * (1 + u)
          + η * (P * (1 + u) ^ 2 + 2 * η) * (1 + u) + η) * (1 + u)
      + u * T
      = ((1 + u) ^ 2 * (1 + a) - 1) * (QL + QR) + ((1 + u) ^ 2 * (1 + a)) * ((nL + nR) * b)
        + ((1 + u) ^ 7 - 1) * T + 2 * ε * (2 * Rg + 2 * ε) * P * (1 + u) ^ 7
        + (Rg + 2 * ε) * (Rg + 2 * ε) * η * (2 * (1 + u) ^ 5)
        + η * (P * (1 + u) ^ 4 + η * (2 * (1 + u) ^ 2) + (1 + u)) := by ring
  rw [hLHS]
  have c1 : ((1 + u) ^ 2 * (1 + a) - 1) * (QL + QR) ≤ a' * (QL + QR) :=
    mul_le_mul_of_nonneg_right (by linarith) (by linarith)
  have c2 : ((1 + u) ^ 2 * (1 + a)) * ((nL + nR) * b) ≤ (1 + a') * ((nL + nR) * b) :=
    mul_le_mul_of_nonneg_right ha' (mul_nonneg (by linarith) hb)
  have c3 : ((1 + u) ^ 7 - 1) * T ≤ a' * T := mul_le_mul_of_nonneg_right (by linarith) hT
  have hω0 : 0 ≤ 2 * ε * (2 * Rg + 2 * ε) := mul_nonneg (by linarith) (by linarith)
  have c4 : 2 * ε * (2 * Rg + 2 * ε) * P * (1 + u) ^ 7
      ≤ 2 * ε * (2 * Rg + 2 * ε) * ((nL + nR) / 4) * (33 / 32) :=
    mul_le_mul (mul_le_mul_of_nonneg_left hP4 hω0) hG7' hG70
      (mul_nonneg hω0 (by linarith))
  have hsη : 0 ≤ (Rg + 2 * ε) * (Rg + 2 * ε) * η := mul_nonneg (mul_self_nonneg _) hη0
  have c5 : (Rg + 2 * ε) * (Rg + 2 * ε) * η * (2 * (1 + u) ^ 5)
      ≤ (Rg + 2 * ε) * (Rg + 2 * ε) * η * ((nL + nR) * (33 / 32)) :=
    mul_le_mul_of_nonneg_left (by nlinarith) hsη
  have c6a : P * (1 + u) ^ 4 ≤ (nL + nR) / 4 * (33 / 32) :=
    mul_le_mul hP4 hG4 hG40 (by linarith)
  have c6b : η * (2 * (1 + u) ^ 2) ≤ 1 / 512 * (2 * (33 / 32)) :=
    mul_le_mul (by linarith) (by linarith) (by positivity) (by norm_num)
  have c6 : η * (P * (1 + u) ^ 4 + η * (2 * (1 + u) ^ 2) + (1 + u)) ≤ η * (nL + nR) :=
    mul_le_mul_of_nonneg_left (by linarith) hη0
  have hJ : 0 ≤ 33/32 * (Rg * ε + ε ^ 2) + 33/32 * (Rg + 2 * ε) ^ 2 * η + η := by positivity
  have c7 : 0 ≤ a' * ((nL + nR) * (33/32 * (Rg * ε + ε ^ 2)
      + 33/32 * (Rg + 2 * ε) ^ 2 * η + η)) :=
    mul_nonneg ha'0 (mul_nonneg (by linarith) hJ)
  generalize (1 + u) ^ 7 = G7 at *
  generalize (1 + u) ^ 5 = G5 at *
  generalize (1 + u) ^ 4 = G4 at *
  generalize (1 + u) ^ 2 = G2 at *
  linarith

theorem merge_q {qL qR QL QR nL nR μL μR mL mR δ5 δ6 δ7 δ8 δ9 δ10 δ11 δ12 e7 e8 e9 e10
    u η ε a a' b lo hi : ℝ}
    (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (hη0 : 0 ≤ η) (hη : 2 * η ≤ u)
    (hnL : 1 ≤ nL) (hnR : 1 ≤ nR)
    (hmL : lo ≤ mL ∧ mL ≤ hi) (hmR : lo ≤ mR ∧ mR ≤ hi)
    (hL : |μL - mL| ≤ ε) (hR : |μR - mR| ≤ ε) (hQL : 0 ≤ QL) (hQR : 0 ≤ QR)
    (hqL : |qL - QL| ≤ a * QL + (1 + a) * (nL * b))
    (hqR : |qR - QR| ≤ a * QR + (1 + a) * (nR * b))
    (ha : 0 ≤ a) (hb : 0 ≤ b) (ha' : (1 + u) ^ 2 * (1 + a) ≤ 1 + a') (ha8 : 8 * u ≤ a')
    (h5 : |δ5| ≤ u) (h6 : |δ6| ≤ u) (h7 : |δ7| ≤ u) (h8 : |δ8| ≤ u) (h9 : |δ9| ≤ u)
    (h10 : |δ10| ≤ u) (h11 : |δ11| ≤ u) (h12 : |δ12| ≤ u)
    (he7 : |e7| ≤ η) (he8 : |e8| ≤ η) (he9 : |e9| ≤ η) (he10 : |e10| ≤ η) :
    |((qL + qR) * (1 + δ11) +
        (((μR - μL) * (1 + δ5) * ((μR - μL) * (1 + δ6)) * (1 + δ9) + e9)
          * ((nL * nR * (1 + δ7) + e7) / (nL + nR) * (1 + δ8) + e8) * (1 + δ10) + e10))
          * (1 + δ12)
      - (QL + QR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))| ≤
      a' * (QL + QR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))
      + (1 + a') * ((nL + nR) * (b + (33/32 * ((hi - lo) * ε + ε ^ 2)
          + 33/32 * (hi - lo + 2 * ε) ^ 2 * η + η))) := by
  have hε : 0 ≤ ε := le_trans (abs_nonneg _) hL
  obtain ⟨hmL1, hmL2⟩ := hmL
  obtain ⟨hmR1, hmR2⟩ := hmR
  have hn : 2 ≤ nL + nR := by linarith
  have hRg : 0 ≤ hi - lo := by linarith
  have hP0 : 0 ≤ nL * nR / (nL + nR) :=
    div_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
  have hP4 : nL * nR / (nL + nR) ≤ (nL + nR) / 4 := by
    rw [div_le_iff₀ (by linarith)]
    nlinarith [sq_nonneg (nL - nR)]
  obtain ⟨hL1, hL2⟩ := abs_le.mp hL
  obtain ⟨hR1, hR2⟩ := abs_le.mp hR
  have hΔd : |(μR - μL) - (mR - mL)| ≤ 2 * ε := abs_le.mpr ⟨by linarith, by linarith⟩
  have hΔs : |(μR - μL) + (mR - mL)| ≤ 2 * (hi - lo) + 2 * ε :=
    abs_le.mpr ⟨by linarith, by linarith⟩
  have hΔh : |μR - μL| ≤ hi - lo + 2 * ε := abs_le.mpr ⟨by linarith, by linarith⟩
  have hω : |(μR - μL) * (μR - μL) - (mR - mL) * (mR - mL)|
      ≤ 2 * ε * (2 * (hi - lo) + 2 * ε) := by
    have e : (μR - μL) * (μR - μL) - (mR - mL) * (mR - mL)
        = ((μR - μL) - (mR - mL)) * ((μR - μL) + (mR - mL)) := by ring
    rw [e]
    exact amul hΔd hΔs
  have hs : |(μR - μL) * (μR - μL)| ≤ (hi - lo + 2 * ε) * (hi - lo + 2 * ε) := amul hΔh hΔh
  have hinv : 1 / (nL + nR) ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hn
  have hinv0 : 0 ≤ 1 / (nL + nR) := div_nonneg zero_le_one (by linarith)
  have hE : |e7 * (1 / (nL + nR)) * (1 + δ8) + e8| ≤ 2 * η := by
    have := aadd (amul (amul he7 (le_trans (le_of_eq (abs_of_nonneg hinv0)) hinv)) (aone h8)) he8
    have hηu : η * u ≤ η * 1 := mul_le_mul_of_nonneg_left (by linarith) hη0
    linarith
  have hr10 := r10_bound (u := u) hω (mul_self_nonneg (mR - mL)) hs hP0 (rel3 h5 h6 h9)
    (rel2 h7 h8) hE h10 he9 he10
  have hT0 : 0 ≤ (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)) :=
    mul_nonneg (mul_self_nonneg _) hP0
  have e : ((qL + qR) * (1 + δ11) +
        (((μR - μL) * (1 + δ5) * ((μR - μL) * (1 + δ6)) * (1 + δ9) + e9)
          * ((nL * nR * (1 + δ7) + e7) / (nL + nR) * (1 + δ8) + e8) * (1 + δ10) + e10))
          * (1 + δ12)
      - (QL + QR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))
      = ((qL - QL) + (qR - QR)) * ((1 + δ11) * (1 + δ12))
        + (QL + QR) * ((1 + δ11) * (1 + δ12) - 1)
        + (((μR - μL) * (μR - μL) * ((1 + δ5) * (1 + δ6) * (1 + δ9)) + e9)
            * (nL * nR / (nL + nR) * ((1 + δ7) * (1 + δ8))
                + (e7 * (1 / (nL + nR)) * (1 + δ8) + e8)) * (1 + δ10) + e10
            - (mR - mL) * (mR - mL) * (nL * nR / (nL + nR))) * (1 + δ12)
        + δ12 * ((mR - mL) * (mR - mL) * (nL * nR / (nL + nR))) := by ring
  rw [e]
  have h1112 := rel2 h11 h12
  have hmain := aadd (aadd (aadd (amul (aadd hqL hqR) (abs_of_rel h1112))
      (amul (le_of_eq (abs_of_nonneg (by linarith : 0 ≤ QL + QR))) h1112))
      (amul hr10 (aone h12))) (amul h12 (le_of_eq (abs_of_nonneg hT0)))
  refine hmain.trans ?_
  exact q_final hu0 hu hη0 hη hQL hQR hT0 hP0 hP4 hn hb ha ha' ha8 hε hRg

set_option maxHeartbeats 1000000 in
theorem merge_inv (F : Rounding) (L R st : State_a) (nL nR mL mR QL QR M lo hi ε a a' b : ℝ)
    (hu : F.u ≤ 1/256) (hη : 2 * F.η ≤ F.u) (hnL : 1 ≤ nL) (hnR : 1 ≤ nR)
    (hLn : L.n = nL) (hRn : R.n = nR) (hlo : -M ≤ lo) (hhi : hi ≤ M)
    (hmL : lo ≤ mL ∧ mL ≤ hi) (hmR : lo ≤ mR ∧ mR ≤ hi)
    (hL : |L.mu - mL| ≤ ε) (hR : |R.mu - mR| ≤ ε) (hQL : 0 ≤ QL) (hQR : 0 ≤ QR)
    (hqL : |L.q - QL| ≤ a * QL + (1 + a) * (nL * b))
    (hqR : |R.q - QR| ≤ a * QR + (1 + a) * (nR * b))
    (ha : 0 ≤ a) (hb : 0 ≤ b) (ha' : (1 + F.u) ^ 2 * (1 + a) ≤ 1 + a') (ha8 : 8 * F.u ≤ a')
    (h : fmerge_a F L R st) :
    st.n = nL + nR ∧
    |st.mu - (mL + (mR - mL) * (nR / (nL + nR)))| ≤ ε + 9 * F.u * (M + ε) + (1 + F.u) * F.η ∧
    |st.q - (QL + QR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))| ≤
      a' * (QL + QR + (mR - mL) * (mR - mL) * (nL * nR / (nL + nR)))
      + (1 + a') * ((nL + nR) * (b + (33/32 * ((hi - lo) * ε + ε ^ 2)
          + 33/32 * (hi - lo + 2 * ε) ^ 2 * F.η + F.η))) := by
  obtain ⟨Ln, Lmu, Lq⟩ := L
  obtain ⟨Rn, Rmu, Rq⟩ := R
  dsimp only at hLn hRn hL hR hqL hqR
  subst hLn hRn
  obtain ⟨v_n, v_mu, v_q, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, hvn, h1, h2, h3,
    h4, hvmu, h5, h6, h7, h8, h9, h10, h11, h12, hvq, rfl⟩ := h
  dsimp only at hvn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
  subst hvn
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
  subst hvmu hvq
  have hp0 : 0 ≤ Rn / (Ln + Rn) := div_nonneg (by linarith) (by linarith)
  have hp1 : Rn / (Ln + Rn) ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
  refine ⟨rfl, ?_, ?_⟩
  · exact merge_mu F.hu hu F.hη hη hp0 hp1 hlo hhi hmL hmR hL hR hδ1 hδ2 hδ3 hδ4 he2 he3
  · exact merge_q F.hu hu F.hη hη hnL hnR hmL hmR hL hR hQL hQR hqL hqR ha hb ha' ha8
      hδ5 hδ6 hδ7 hδ8 hδ9 hδ10 hδ11 hδ12 he7 he8 he9 he10

theorem bk_nonneg {k D u M Rg η : ℝ} (hk : 0 ≤ k) (hD : 0 ≤ D) (hu0 : 0 ≤ u) (hM : 0 ≤ M)
    (hRg0 : 0 ≤ Rg) (hη0 : 0 ≤ η) :
    0 ≤ 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M
      + 112 * (k + 1)^3 * (D + k + 2)^2 * u^2 * M^2
      + (2 + 27 * k + 5 * k^2) * η * (1 + M^2) := by
  positivity

theorem a_step {k D u : ℝ} (hk : 0 ≤ k) (hD : 0 ≤ D) (hu0 : 0 ≤ u) (hu : u ≤ 1/256)
    (hK : (k + D + 2) * u ≤ 1/16) :
    (1 + u) ^ 2 * (1 + 4 * (D + 2 + k) * u) ≤ 1 + 4 * (D + 2 + (k + 1)) * u ∧
    8 * u ≤ 4 * (D + 2 + (k + 1)) * u := by
  have hku : 0 ≤ k * u := mul_nonneg hk hu0
  have hDu : 0 ≤ D * u := mul_nonneg hD hu0
  have ha : 4 * (D + 2 + k) * u ≤ 1 / 4 := by linarith
  have h1 := mul_le_mul (show 2 + u ≤ 513 / 256 by linarith)
    (show 1 + 4 * (D + 2 + k) * u ≤ 5 / 4 by linarith) (by linarith) (by norm_num)
  have h2 := mul_le_mul_of_nonneg_left h1 hu0
  constructor
  · nlinarith
  · linarith

theorem eps_step {k D u M η : ℝ} (hk : 0 ≤ k) (hD : 0 ≤ D) (hu0 : 0 ≤ u) (hu : u ≤ 1/256)
    (hM : 0 ≤ M) (hη0 : 0 ≤ η) (hK : (k + D + 2) * u ≤ 1/16) :
    ((2 * (D + 1) + 24 * k) * u * M + (3 * k + 1) * η)
      + 9 * u * (M + ((2 * (D + 1) + 24 * k) * u * M + (3 * k + 1) * η)) + (1 + u) * η
    ≤ (2 * (D + 1) + 24 * (k + 1)) * u * M + (3 * (k + 1) + 1) * η := by
  have hku : 0 ≤ k * u := mul_nonneg hk hu0
  have hDu : 0 ≤ D * u := mul_nonneg hD hu0
  have hαu : (2 * (D + 1) + 24 * k) * u ≤ 3 / 2 := by linarith
  have hβu : (3 * k + 1) * u ≤ 3 / 16 := by linarith
  have p1 := mul_le_mul_of_nonneg_right hαu (mul_nonneg hu0 hM)
  have p2 := mul_le_mul_of_nonneg_right hβu hη0
  have p3 : u * η ≤ 1 / 256 * η := mul_le_mul_of_nonneg_right hu hη0
  have p4 : 0 ≤ u * M := mul_nonneg hu0 hM
  linarith

set_option maxHeartbeats 1000000 in
theorem b_step {k D u M Rg η : ℝ} (hk : 0 ≤ k) (hD : 0 ≤ D) (hu0 : 0 ≤ u) (hM : 0 ≤ M)
    (hRg0 : 0 ≤ Rg) (hRg : Rg ≤ 2 * M) (hη0 : 0 ≤ η) (hη : 2 * η ≤ u)
    (hK : (k + D + 2) * u ≤ 1/16) :
    3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M
      + 112 * (k + 1)^3 * (D + k + 2)^2 * u^2 * M^2
      + (2 + 27 * k + 5 * k^2) * η * (1 + M^2)
      + (33/32 * (Rg * ((2 * (D + 1) + 24 * k) * u * M + (3 * k + 1) * η)
            + ((2 * (D + 1) + 24 * k) * u * M + (3 * k + 1) * η) ^ 2)
          + 33/32 * (Rg + 2 * ((2 * (D + 1) + 24 * k) * u * M + (3 * k + 1) * η)) ^ 2 * η + η)
    ≤ 3/2 * (k + 1) * (2 * (k + 1) + 1) * (D + (k + 1) + 2) * u * Rg * M
      + 112 * ((k + 1) + 1)^3 * (D + (k + 1) + 2)^2 * u^2 * M^2
      + (2 + 27 * (k + 1) + 5 * (k + 1)^2) * η * (1 + M^2) := by
  have hku : 0 ≤ k * u := mul_nonneg hk hu0
  have hDu : 0 ≤ D * u := mul_nonneg hD hu0
  have hαu : (2 * (D + 1) + 24 * k) * u ≤ 3 / 2 := by linarith
  have hβu : (3 * k + 1) * u ≤ 3 / 16 := by linarith
  have hy' : (3 * k + 1) * η ≤ 3 / 32 := by
    have := mul_le_mul_of_nonneg_left (show η ≤ u / 2 by linarith)
      (show 0 ≤ 3 * k + 1 by linarith)
    linarith
  have hy0' : 0 ≤ (3 * k + 1) * η := mul_nonneg (by linarith) hη0
  have hx' : (2 * (D + 1) + 24 * k) * u * M ≤ 3 / 2 * M := mul_le_mul_of_nonneg_right hαu hM
  have hx0' : 0 ≤ (2 * (D + 1) + 24 * k) * u * M :=
    mul_nonneg (mul_nonneg (by linarith) hu0) hM
  have hw : 0 ≤ u * Rg * M := mul_nonneg (mul_nonneg hu0 hRg0) hM
  have hw2 : 0 ≤ u ^ 2 * M ^ 2 := by positivity
  have ht : 0 ≤ η * (1 + M ^ 2) := mul_nonneg hη0 (by positivity)
  have hηt : η ≤ η * (1 + M ^ 2) := by nlinarith [mul_nonneg hη0 (sq_nonneg M)]
  have hkt : 0 ≤ k * (η * (1 + M ^ 2)) := mul_nonneg hk ht
  have hM1 : M ≤ (1 + M ^ 2) / 2 := by nlinarith [sq_nonneg (M - 1)]
  have hp1 : 3/2 * k * (2 * k + 1) * (D + k + 2) + 33/32 * (2 * (D + 1) + 24 * k)
      ≤ 3/2 * (k + 1) * (2 * (k + 1) + 1) * (D + (k + 1) + 2) := by
    nlinarith [mul_nonneg hk hD, sq_nonneg (k - 3/8)]
  have i1 := mul_le_mul_of_nonneg_right hp1 hw
  have hp2 : 112 * (k + 1) ^ 3 * (D + k + 2) ^ 2 + 33/32 * (2 * (D + 1) + 24 * k) ^ 2
      ≤ 112 * ((k + 1) + 1) ^ 3 * (D + (k + 1) + 2) ^ 2 := by
    have a1 : (2 * (D + 1) + 24 * k) ^ 2 ≤ (24 * (D + k + 2)) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    have a3 : (D + k + 2) ^ 2 ≤ (D + (k + 1) + 2) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    have a4 : ((k + 1) + 1) ^ 3 * (D + k + 2) ^ 2 ≤ ((k + 1) + 1) ^ 3 * (D + (k + 1) + 2) ^ 2 :=
      mul_le_mul_of_nonneg_left a3 (by positivity)
    have a5 : 7 * (D + k + 2) ^ 2 ≤ (3 * k ^ 2 + 9 * k + 7) * (D + k + 2) ^ 2 :=
      mul_le_mul_of_nonneg_right (by nlinarith) (sq_nonneg _)
    have e : ((k + 1) + 1) ^ 3 * (D + k + 2) ^ 2
        = (k + 1) ^ 3 * (D + k + 2) ^ 2 + (3 * k ^ 2 + 9 * k + 7) * (D + k + 2) ^ 2 := by ring
    have e2 : (24 * (D + k + 2)) ^ 2 = 576 * (D + k + 2) ^ 2 := by ring
    rw [e2] at a1
    have hK2 : 0 ≤ (D + k + 2) ^ 2 := sq_nonneg _
    generalize (D + (k + 1) + 2) ^ 2 = K3 at *
    generalize (D + k + 2) ^ 2 = K2 at *
    generalize (2 * (D + 1) + 24 * k) ^ 2 = X2 at *
    linarith
  have i2 := mul_le_mul_of_nonneg_right hp2 hw2
  obtain ⟨x, hxdef⟩ : ∃ x, x = (2 * (D + 1) + 24 * k) * u * M := ⟨_, rfl⟩
  obtain ⟨y, hydef⟩ : ∃ y, y = (3 * k + 1) * η := ⟨_, rfl⟩
  rw [← hxdef] at hx' hx0'
  rw [← hydef] at hy' hy0'
  have i1' : 3/2 * k * (2 * k + 1) * (D + k + 2) * (u * Rg * M) + 33/32 * (Rg * x)
      ≤ 3/2 * (k + 1) * (2 * (k + 1) + 1) * (D + (k + 1) + 2) * (u * Rg * M) := by
    rw [hxdef]
    linarith
  have i2' : 112 * (k + 1) ^ 3 * (D + k + 2) ^ 2 * (u ^ 2 * M ^ 2) + 33/32 * (x * x)
      ≤ 112 * ((k + 1) + 1) ^ 3 * (D + (k + 1) + 2) ^ 2 * (u ^ 2 * M ^ 2) := by
    rw [hxdef]
    refine le_trans (le_of_eq ?_) i2
    ring
  have s1 : Rg * y ≤ 2 * M * y := mul_le_mul_of_nonneg_right hRg hy0'
  have s2 : x * y ≤ 3/2 * M * y := mul_le_mul_of_nonneg_right hx' hy0'
  have s3 : y * y ≤ 3/32 * y := mul_le_mul_of_nonneg_right hy' hy0'
  have s5 : M * y ≤ (1 + M^2) / 2 * y := mul_le_mul_of_nonneg_right hM1 hy0'
  have s6 : y ≤ (1 + M ^ 2) * y := by nlinarith [mul_nonneg (sq_nonneg M) hy0']
  have s7 : Rg * y + 2 * (x * y) + y * y ≤ 83/32 * ((1 + M^2) * y) := by linarith
  have s8 : (Rg + 2 * x + 2 * y) ^ 2 ≤ 26 * (1 + M ^ 2) := by
    have h0 : 0 ≤ Rg + 2 * x + 2 * y := by linarith
    have h1 : Rg + 2 * x + 2 * y ≤ 5 * M + 3 / 16 := by linarith
    have := pow_le_pow_left₀ h0 h1 2
    nlinarith
  have s9 : (Rg + 2 * x + 2 * y) ^ 2 * η ≤ 26 * (η * (1 + M ^ 2)) := by
    have := mul_le_mul_of_nonneg_right s8 hη0
    linarith
  have i3 : 33/32 * (Rg * y + 2 * (x * y) + y * y) + 33/32 * ((Rg + 2 * x + 2 * y) ^ 2 * η) + η
      ≤ (32 + 10 * k) * (η * (1 + M ^ 2)) := by
    have hyt : (1 + M ^ 2) * y = (3 * k + 1) * (η * (1 + M ^ 2)) := by rw [hydef]; ring
    rw [hyt] at s7
    generalize η * (1 + M ^ 2) = t at *
    generalize (Rg + 2 * x + 2 * y) ^ 2 * η = Z at *
    linarith
  rw [← hxdef, ← hydef]
  calc 3/2 * k * (2 * k + 1) * (D + k + 2) * u * Rg * M
      + 112 * (k + 1)^3 * (D + k + 2)^2 * u^2 * M^2
      + (2 + 27 * k + 5 * k^2) * η * (1 + M^2)
      + (33/32 * (Rg * (x + y) + (x + y) ^ 2) + 33/32 * (Rg + 2 * (x + y)) ^ 2 * η + η)
      = (3/2 * k * (2 * k + 1) * (D + k + 2) * (u * Rg * M) + 33/32 * (Rg * x))
        + (112 * (k + 1) ^ 3 * (D + k + 2) ^ 2 * (u ^ 2 * M ^ 2) + 33/32 * (x * x))
        + (2 + 27 * k + 5 * k^2) * (η * (1 + M^2))
        + (33/32 * (Rg * y + 2 * (x * y) + y * y)
            + 33/32 * ((Rg + 2 * x + 2 * y) ^ 2 * η) + η) := by ring
    _ ≤ 3/2 * (k + 1) * (2 * (k + 1) + 1) * (D + (k + 1) + 2) * (u * Rg * M)
        + 112 * ((k + 1) + 1) ^ 3 * (D + (k + 1) + 2) ^ 2 * (u ^ 2 * M ^ 2)
        + (2 + 27 * k + 5 * k^2) * (η * (1 + M^2))
        + (32 + 10 * k) * (η * (1 + M ^ 2)) :=
      add_le_add (add_le_add (add_le_add i1' i2') le_rfl) i3
    _ = 3/2 * (k + 1) * (2 * (k + 1) + 1) * (D + (k + 1) + 2) * u * Rg * M
      + 112 * ((k + 1) + 1)^3 * (D + (k + 1) + 2)^2 * u^2 * M^2
      + (2 + 27 * (k + 1) + 5 * (k + 1)^2) * η * (1 + M^2) := by ring

set_option maxHeartbeats 1000000 in
theorem tree_inv (F : Rounding) (D : ℕ) (lo hi M : ℝ) (hlo : -M ≤ lo) (hhi : hi ≤ M)
    (hu : F.u ≤ 1/256) (hη : F.η ≤ 1/256) :
    ∀ (s : Tree ℝ) (k : ℕ) (st : State_a), s.depth ≤ k → ((k:ℝ) + D + 1) * F.u ≤ 1/16 →
      (0 < s.depth → 2 * F.η ≤ F.u) → (∀ b ∈ s.leaves, b ≠ []) →
      (∀ x ∈ s.flat, lo ≤ x ∧ x ≤ hi) →
      Tree.FEval (fblock_a F D) (fmerge_a F) s st →
      st.n = s.flat.length ∧
      |st.mu - s.flat.sum / s.flat.length|
        ≤ (2 * ((D:ℝ) + 1) + 24 * k) * F.u * M + (3 * (k:ℝ) + 1) * F.η ∧
      |st.q - (s.flat.map fun x =>
          (x - s.flat.sum / s.flat.length) * (x - s.flat.sum / s.flat.length)).sum| ≤
        4 * ((D:ℝ) + 2 + k) * F.u
            * (s.flat.map fun x =>
                (x - s.flat.sum / s.flat.length) * (x - s.flat.sum / s.flat.length)).sum
        + (1 + 4 * ((D:ℝ) + 2 + k) * F.u) * (s.flat.length *
            (3/2 * k * (2 * k + 1) * (D + k + 2) * F.u * (hi - lo) * M
             + 112 * ((k:ℝ) + 1)^3 * ((D:ℝ) + k + 2)^2 * F.u^2 * M^2
             + (2 + 27 * (k:ℝ) + 5 * (k:ℝ)^2) * F.η * (1 + M^2)))
  | .leaf b, k, st, _, hK, _, hne, hx, h => by
    cases h with
    | leaf hb =>
      have hbne : b ≠ [] := hne b (by simp [Tree.leaves])
      have hx' : ∀ x ∈ b, lo ≤ x ∧ x ≤ hi := hx
      have hRg : 0 ≤ hi - lo := by
        obtain ⟨x, hxm⟩ := List.exists_mem_of_ne_nil b hbne
        have := hx' x hxm
        linarith
      have hk0 : (0:ℝ) ≤ k := Nat.cast_nonneg k
      have hD1 : ((D:ℝ) + 1) * F.u ≤ 1/16 := by
        have := mul_nonneg hk0 F.hu
        linarith
      exact block_inv F D k b st M (hi - lo) hbne
        (fun x hxm => abs_le.mpr ⟨by linarith [(hx' x hxm).1], by linarith [(hx' x hxm).2]⟩)
        hRg hu hη hD1 hb
  | .node l r, k, st, hk, hK, hη2, hne, hx, h => by
    cases h with
    | node hl hr hm =>
      have hd : max l.depth r.depth + 1 ≤ k := hk
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have hη' : 2 * F.η ≤ F.u := hη2 (Nat.succ_pos _)
      have hc : (((k' + 1 : ℕ)) : ℝ) = (k' : ℝ) + 1 := by push_cast; ring
      rw [hc] at hK ⊢
      have hk0 : (0:ℝ) ≤ k' := Nat.cast_nonneg k'
      have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg D
      have hu0 := F.hu
      have hη0 := F.hη
      have hK' : ((k':ℝ) + D + 1) * F.u ≤ 1/16 := by linarith
      have hK2 : ((k':ℝ) + D + 2) * F.u ≤ 1/16 := by linarith
      have hnel : ∀ b ∈ l.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hner : ∀ b ∈ r.leaves, b ≠ [] := fun b hb => hne b (by simp [Tree.leaves, hb])
      have hxl : ∀ x ∈ l.flat, lo ≤ x ∧ x ≤ hi := fun x hxm => hx x (by simp [Tree.flat, hxm])
      have hxr : ∀ x ∈ r.flat, lo ≤ x ∧ x ≤ hi := fun x hxm => hx x (by simp [Tree.flat, hxm])
      obtain ⟨il1, il2, il3⟩ := tree_inv F D lo hi M hlo hhi hu hη l k' _ (by omega) hK'
        (fun _ => hη') hnel hxl hl
      obtain ⟨ir1, ir2, ir3⟩ := tree_inv F D lo hi M hlo hhi hu hη r k' _ (by omega) hK'
        (fun _ => hη') hner hxr hr
      have hAl := flat_ne_nil l hnel
      have hAr := flat_ne_nil r hner
      have hnl : (1:ℝ) ≤ l.flat.length := by exact_mod_cast List.length_pos_of_ne_nil hAl
      have hnr : (1:ℝ) ≤ r.flat.length := by exact_mod_cast List.length_pos_of_ne_nil hAr
      have hmL := mean_range hAl hxl
      have hmR := mean_range hAr hxr
      have hRg0 : 0 ≤ hi - lo := by linarith [hmL.1, hmL.2]
      have hM0 : 0 ≤ M := by linarith [hmL.1, hmL.2]
      have hQL := map_sum_nonneg
        (fun x => (x - l.flat.sum / l.flat.length) * (x - l.flat.sum / l.flat.length))
        (fun x => mul_self_nonneg _) l.flat
      have hQR := map_sum_nonneg
        (fun x => (x - r.flat.sum / r.flat.length) * (x - r.flat.sum / r.flat.length))
        (fun x => mul_self_nonneg _) r.flat
      obtain ⟨e1, e2⟩ := merge_exact l.flat r.flat hAl hAr
      obtain ⟨as1, as2⟩ := a_step hk0 hD0 hu0 hu hK2
      have ha0 : 0 ≤ 4 * ((D:ℝ) + 2 + k') * F.u := by positivity
      obtain ⟨o1, o2, o3⟩ := merge_inv F _ _ st _ _ _ _ _ _ M lo hi _ _
        (4 * ((D:ℝ) + 2 + ((k':ℝ) + 1)) * F.u) _ hu hη' hnl hnr il1 ir1 hlo hhi hmL hmR
        il2 ir2 hQL hQR il3 ir3 ha0 (bk_nonneg hk0 hD0 hu0 hM0 hRg0 hη0) as1 as2 hm
      simp only [Tree.flat]
      rw [e2, e1, List.length_append, Nat.cast_add]
      refine ⟨o1, o2.trans (eps_step hk0 hD0 hu0 hu hM0 hη0 hK2), o3.trans ?_⟩
      have hbs := b_step hk0 hD0 hu0 hM0 hRg0 (by linarith) hη0 hη' hK2
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hbs (by linarith)) (by linarith))

set_option maxHeartbeats 1000000 in
theorem final_arith {d D n u η V Rg M q' δ e : ℝ} (hd : 0 ≤ d) (hD : 0 ≤ D) (hn : d + 1 ≤ n)
    (hu0 : 0 ≤ u) (hu : u ≤ 1/256) (hK : (d + D + 1) * u ≤ 1/16) (hη0 : 0 ≤ η) (hV : 0 ≤ V)
    (hRg : 0 ≤ Rg) (hM : 0 ≤ M)
    (hq : |q' - V| ≤ 4 * (D + 2 + d) * u * V + (1 + 4 * (D + 2 + d) * u) *
        (3/2 * d * (2 * d + 1) * (D + d + 2) * u * Rg * M
          + 112 * (d + 1)^3 * (D + d + 2)^2 * u^2 * M^2
          + (2 + 27 * d + 5 * d^2) * η * (1 + M^2)))
    (hδ : |δ| ≤ u) (he : |e| ≤ η) :
    |q' * (1 + δ) + e - V| ≤ 6 * (D + d + 2) * u * V
      + 2 * d * (2 * d + 1) * (D + d + 2) * u * Rg * M
      + 144 * (d + 1) ^ 3 * (D + d + 2) ^ 2 * u ^ 2 * M * M
      + 8 * (n + d) ^ 2 * η + 8 * (n + d) ^ 2 * η * M * M := by
  have e1 : q' * (1 + δ) + e - V = (q' - V) * (1 + δ) + δ * V + e := by ring
  rw [e1]
  have h := aadd (aadd (amul hq (aone hδ)) (amul hδ (le_of_eq (abs_of_nonneg hV)))) he
  refine h.trans ?_
  have hT1 : 0 ≤ d * (2 * d + 1) * (D + d + 2) * u * Rg * M := by positivity
  have hT2 : 0 ≤ (d + 1) ^ 3 * (D + d + 2) ^ 2 * u ^ 2 * M ^ 2 := by positivity
  have ht : 0 ≤ η * (1 + M ^ 2) := by positivity
  have hηt : η ≤ η * (1 + M ^ 2) := by nlinarith [mul_nonneg hη0 (sq_nonneg M)]
  have hdu : 0 ≤ d * u := mul_nonneg hd hu0
  have hDu : 0 ≤ D * u := mul_nonneg hD hu0
  have ha : 4 * (D + 2 + d) * u ≤ 17 / 64 := by linarith
  have ha0 : 0 ≤ 4 * (D + 2 + d) * u := by positivity
  have hc : (1 + 4 * (D + 2 + d) * u) * (1 + u) ≤ 32 / 25 := by
    have := mul_le_mul (show 1 + 4 * (D + 2 + d) * u ≤ 81 / 64 by linarith)
      (show 1 + u ≤ 257 / 256 by linarith) (by linarith) (by norm_num)
    norm_num at this ⊢
    linarith
  have hav : (4 * (D + 2 + d) * u * (1 + u) + u) * V ≤ 6 * (D + d + 2) * u * V := by
    apply mul_le_mul_of_nonneg_right _ hV
    have := mul_le_mul_of_nonneg_right ha hu0
    linarith
  have hpoly : 32 / 25 * (2 + 27 * d + 5 * d ^ 2) + 1 ≤ 8 * (n + d) ^ 2 := by
    have : (2 * d + 1) ^ 2 ≤ (n + d) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    nlinarith [sq_nonneg (d - 1/20)]
  have h3 := mul_le_mul_of_nonneg_right hpoly ht
  have eb : 3/2 * d * (2 * d + 1) * (D + d + 2) * u * Rg * M
          + 112 * (d + 1)^3 * (D + d + 2)^2 * u^2 * M^2
          + (2 + 27 * d + 5 * d^2) * η * (1 + M^2)
      = 3/2 * (d * (2 * d + 1) * (D + d + 2) * u * Rg * M)
        + 112 * ((d + 1) ^ 3 * (D + d + 2) ^ 2 * u ^ 2 * M ^ 2)
        + (2 + 27 * d + 5 * d^2) * (η * (1 + M^2)) := by ring
  have et : 6 * (D + d + 2) * u * V
      + 2 * d * (2 * d + 1) * (D + d + 2) * u * Rg * M
      + 144 * (d + 1) ^ 3 * (D + d + 2) ^ 2 * u ^ 2 * M * M
      + 8 * (n + d) ^ 2 * η + 8 * (n + d) ^ 2 * η * M * M
      = 6 * (D + d + 2) * u * V
        + 2 * (d * (2 * d + 1) * (D + d + 2) * u * Rg * M)
        + 144 * ((d + 1) ^ 3 * (D + d + 2) ^ 2 * u ^ 2 * M ^ 2)
        + 8 * (n + d) ^ 2 * (η * (1 + M^2)) := by ring
  rw [eb, et]
  generalize d * (2 * d + 1) * (D + d + 2) * u * Rg * M = T1 at *
  generalize (d + 1) ^ 3 * (D + d + 2) ^ 2 * u ^ 2 * M ^ 2 = T2 at *
  generalize η * (1 + M ^ 2) = t at *
  have hb0 : 0 ≤ 3/2 * T1 + 112 * T2 + (2 + 27 * d + 5 * d^2) * t := by positivity
  have h4 := mul_le_mul_of_nonneg_right hc hb0
  clear ha ha0 hc hpoly hb0 hdu hDu hK hq h hn
  generalize 6 * (D + d + 2) * u * V = W at *
  generalize 4 * (D + 2 + d) * u = A at *
  generalize 8 * (n + d) ^ 2 = N at *
  generalize 2 + 27 * d + 5 * d ^ 2 = C at *
  linarith

theorem fp_bound : ∀ (F : Discovery.Rounding) (D : ℕ) (lo hi : ℝ) (X : List (ℝ)), X ≠ [] →
    (∀ x ∈ X, lo ≤ x ∧ x ≤ hi) → small F → (X.length : ℝ) * (F.η + F.ηe) ≤ F.u → (X.length : ℝ) * F.u ≤ 1 →
    ∀ (t : Discovery.Tree (ℝ)), t.flat = X → (∀ b ∈ t.leaves, b ≠ []) →
    ((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st →
    ∀ (w : ℝ), fout_var F st w →
      |w - vr X| ≤ (((6 : ℝ) * ((D : ℝ) + (t.depth : ℝ) + (2 : ℝ)) * F.u * (umom 1 2 (amean X) X)) + ((2 : ℝ) * (t.depth : ℝ) * (((2 : ℝ) * (t.depth : ℝ)) + (1 : ℝ)) * ((D : ℝ) + (t.depth : ℝ) + (2 : ℝ)) * F.u * (lmax X - lmin X) * (lmax (X.map abs))) + ((144 : ℝ) * (((t.depth : ℝ) + (1 : ℝ)) ^ 3) * (((D : ℝ) + (t.depth : ℝ) + (2 : ℝ)) ^ 2) * (F.u ^ 2) * (lmax (X.map abs)) * (lmax (X.map abs))) + ((8 : ℝ) * (((X.length : ℝ) + (t.depth : ℝ)) ^ 2) * F.η) + ((8 : ℝ) * (((X.length : ℝ) + (t.depth : ℝ)) ^ 2) * F.η * (lmax (X.map abs)) * (lmax (X.map abs)))) := by
  intro F D lo hi X hX _ hsmall hlen _ t hflat hleaves hdep st hev w hw
  obtain ⟨hu, -, -, hη, -⟩ := hsmall
  have hu0 := F.hu
  have hη0 := F.hη
  have hxM : ∀ x ∈ X, lmin X ≤ x ∧ x ≤ lmax X := fun x hx => ⟨lmin_le hx, le_lmax hx⟩
  have habs : ∀ x ∈ X, |x| ≤ lmax (X.map abs) :=
    fun x hx => le_lmax (List.mem_map.mpr ⟨x, hx, rfl⟩)
  have hlo : -lmax (X.map abs) ≤ lmin X := by
    have := habs _ (lmin_mem hX)
    linarith [neg_abs_le (lmin X)]
  have hhi : lmax X ≤ lmax (X.map abs) := le_trans (le_abs_self _) (habs _ (lmax_mem hX))
  have hη256 : F.η ≤ 1/256 := hη.trans (by norm_num)
  have hd0 : (0:ℝ) ≤ t.depth := Nat.cast_nonneg _
  have hD0 : (0:ℝ) ≤ D := Nat.cast_nonneg _
  have hn : (t.depth:ℝ) + 1 ≤ X.length := by
    have := depth_lt_length t hleaves
    rw [hflat] at this
    exact_mod_cast this
  have hK : ((t.depth:ℝ) + D + 1) * F.u ≤ 1/16 := by
    have h1 := mul_nonneg (by linarith : (0:ℝ) ≤ (t.depth:ℝ) + D + 1) F.hue
    have h2 := mul_nonneg (by linarith : (0:ℝ) ≤ (t.depth:ℝ) + D + 1) F.hul
    linarith
  have hη2 : 0 < t.depth → 2 * F.η ≤ F.u := by
    intro hpos
    have h1 : (1:ℝ) ≤ t.depth := by exact_mod_cast hpos
    have h2 := mul_nonneg (by linarith : (0:ℝ) ≤ (X.length:ℝ) - 2) hη0
    have h3 := mul_nonneg (by linarith : (0:ℝ) ≤ (X.length:ℝ)) F.hηe
    linarith
  obtain ⟨i1, -, i3⟩ := tree_inv F D (lmin X) (lmax X) (lmax (X.map abs)) hlo hhi hu hη256
    t t.depth st le_rfl hK hη2 hleaves (by rw [hflat]; exact hxM) hev
  rw [hflat] at i1 i3
  obtain ⟨r1, hr, rfl⟩ := hw
  obtain ⟨δ, e, hδ, he, rfl, -⟩ := hr
  have hn0 : (0:ℝ) < X.length := by linarith
  have hQ := map_sum_nonneg (fun x => (x - X.sum / X.length) * (x - X.sum / X.length))
    (fun x => mul_self_nonneg _) X
  have hvr : vr X
      = (X.map fun x => (x - X.sum / X.length) * (x - X.sum / X.length)).sum / X.length := by
    unfold vr
    simp only [sq]
  have hum : umom 1 2 (amean X) X
      = (X.map fun x => (x - X.sum / X.length) * (x - X.sum / X.length)).sum / X.length := by
    unfold umom amean
    simp only [pow_one, sq, abs_mul_abs_self]
  rw [hvr, hum, i1]
  generalize (X.map fun x => (x - X.sum / X.length) * (x - X.sum / X.length)).sum = Q at *
  have hM0 : 0 ≤ lmax (X.map abs) := le_trans (abs_nonneg _) (habs _ (lmax_mem hX))
  have hRg : 0 ≤ lmax X - lmin X := by linarith [(hxM _ (lmax_mem hX)).1]
  have hdm : Q / (X.length:ℝ) * X.length = Q := div_mul_cancel₀ Q hn0.ne'
  have hq : |st.q / X.length - Q / X.length| ≤
      4 * ((D:ℝ) + 2 + t.depth) * F.u * (Q / X.length)
      + (1 + 4 * ((D:ℝ) + 2 + t.depth) * F.u) *
        (3/2 * t.depth * (2 * t.depth + 1) * (D + t.depth + 2) * F.u * (lmax X - lmin X)
            * lmax (X.map abs)
          + 112 * ((t.depth:ℝ) + 1)^3 * ((D:ℝ) + t.depth + 2)^2 * F.u^2 * lmax (X.map abs)^2
          + (2 + 27 * (t.depth:ℝ) + 5 * (t.depth:ℝ)^2) * F.η * (1 + lmax (X.map abs)^2)) := by
    rw [← sub_div, abs_div, abs_of_pos hn0, div_le_iff₀ hn0]
    refine i3.trans (le_of_eq ?_)
    linear_combination (-(4 * ((D:ℝ) + 2 + t.depth) * F.u)) * hdm
  exact final_arith hd0 hD0 hn hu0 hu hK hη0 (div_nonneg hQ hn0.le) hRg hM0 hq hδ he

theorem fp_bound_holds : fp_bound_statement := fp_bound

#print axioms fp_bound_holds

end Discovery.FP.VarianceWelford
