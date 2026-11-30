# ruff: noqa: E501  (the Lean statements are generated verbatim; their lines stay as proved)
"""T3 of the plan of 29 Nov 2026: the fold's theorems, again and further.

What N3 proved (`fa4.py`) is renamed: a fold with conditional rescaling, logits exact, an exp of
libm grade, after FlashAttention-4's rule — for every τ ≥ 0 and every blocking. It is not the
public kernel (see `fa4kernel.py`). This module states, for provers:

* ``nd-k`` (T3.4, T3.5): N3's fold with the schedule left open — at every block the loop *may*
  rescale to the running maximum, and *must* when the block's maximum exceeds the reference by
  more than τ: FlashAttention-2 (always), every k blocks, FA4's rule, a rule tested on rounded
  values — and the rescales counted (``st.k``). The bound with K is the plan's hypothesis, given
  from outside, verbatim: u·G + 2u·τ + n·u² + ((17/16)(D + d) + 3K + 3)·u + (17/16)(K + 1)·ue.
* ``fold-v5`` (T3.6): N3's error statement under version 5's hypotheses (u, ue, ul ≤ 1/16, no
  bound on η, depth·(u + ue + ul) ≤ 1/4), constants 9/8: bfloat16 and float16, with ul = 0
  where the program computes no log.
* ``attention-v5`` (T3.6): N6's attention bound under version 5's hypotheses.
* ``kernel`` (T3.2, T3.3): the kernel's model read from the source: base 2 with the scale c a
  float, p = fl(m·c) per block, the exponents fl(S·c − p) (one rounding, an FMA), two exps with
  their own errors (the elements' ueE, the rescale's ueR), the rescale's exponent
  fl(fl(m_old − m_new)·c) and the threshold tested on it, the carried sum as one leaf of the
  block's addition tree (FA4's lane 0: N/8 + 3 additions); the schedule open as in ``nd-k``.
* ``combine`` (T3.7): the split-KV combine of finalized LSEs, as `flash_fwd_combine.py` does it.
  Version 1 had no term for the products' absolute error η: two provers refuted it (u = 0,
  η = 2^-100 makes its right side 0; diary, 29 Nov); version 2 adds 4η.

Written and proved by hand on the night of 29-30 Nov (``NOTTE.md``; proofs in ``results/o2/``):

* ``kernel-noE`` (T2.3a): ``kernel`` with ueE out of the depth hypothesis, ueE ≤ 1/128.
* ``kernel-variant`` (T2.3b): the carried sum added once after the block's reduction
  (``KFoldV``), (D + k + 3·blocks + 1)·u in place of (D·blocks + k + 2·blocks + 1)·u, the depth
  hypothesis with D + 3.
* ``kernel-tight``, ``kernel-variant-tight``: the same, with 64/63 in place of 9/8 and the
  rescales' 3·k in place of 2·blocks.
* ``kernel-tightm``, ``kernel-variant-tightm``: and the level through the running maxima only,
  ``lvlm`` (the larger of |m·c·ln 2| for the first block's maximum and the row's) in place of
  ``lvl`` (the largest |logit|), in the bound; the hypotheses keep ``lvl``.

    python -m discovery.kfold --kind nd-k --attempts 3
    python -m discovery.kfold --check           # compile every statement module
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from discovery import agentprove, bound, fa4, fp_export, gaprun

OUT = Path(__file__).parent / "results" / "t3"
MODEL = gaprun.MODEL

# --------------------------------------------------------------------------- N3's fold, open schedule

FOLD_NDK = """/-- The state of the loop: the reference `m`, the running sum `d`, the rescales so far `k`. -/
@[ext] structure LoopState where
  m : ℝ
  d : ℝ
  k : ℕ

/-- The first block `A`: the reference is its maximum; no rescale yet. -/
def ffirst (F : Discovery.Rounding) (D : ℕ) (A : List ℝ) (st : LoopState) : Prop :=
  st.m = lmax A ∧ st.k = 0 ∧
    Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - st.m) q1 ∧ F.exp q1 q2 ∧ y = q2) A st.d

/-- One later block `A` from `s`. The loop may rescale to the running maximum at any block, and
must when the block's maximum exceeds the reference by more than `tau`; a rescale is counted. -/
def fstep (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (s : LoopState) (A : List ℝ)
    (st : LoopState) : Prop :=
  ∃ r d1 w,
    ((r = max s.m (lmax A) ∧ st.k = s.k + 1 ∧
        ∃ q1 q2, F.add (s.m - r) q1 ∧ F.exp q1 q2 ∧ F.mul (s.d * q2) d1) ∨
      (lmax A - s.m ≤ tau ∧ r = s.m ∧ d1 = s.d ∧ st.k = s.k)) ∧
    Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w ∧
    F.add (d1 + w) st.d ∧ st.m = r

/-- The loop over the blocks, a left fold. -/
inductive FFold (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) : List (List ℝ) → LoopState → Prop
  | first {A : List ℝ} {st : LoopState} : ffirst F D A st → FFold F D tau [A] st
  | step {Bs : List (List ℝ)} {A : List ℝ} {s st : LoopState} :
      FFold F D tau Bs s → fstep F D tau s A st → FFold F D tau (Bs ++ [A]) st
"""

_NDK_HYPS = """  ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →"""

# the plan's hypothesis, verbatim; K is the run's count of rescales
NDK = (
    _NDK_HYPS
    + """
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤
        {B} + 2 * F.u * tau + ((17 / 16) * ((D : ℝ) + ((Bs.length : ℝ) - 1)) + 3 * (st.k : ℝ) + 3) * F.u +
          (17 / 16) * ((st.k : ℝ) + 1) * F.ue"""
)

# the same fold under version 5's hypotheses (bfloat16, float16), N3's bound with 9/8
SMALL5_DEF = f"""
/-- The rounding is small: float32, bfloat16 and float16 satisfy this (version 5). -/
def small (F : Discovery.Rounding) : Prop := {gaprun.SMALL5}
"""

FOLD_V5 = """  ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → F.u * tau ≤ 1 / 16 → Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 4 →
    ∀ (st : LoopState), FFold F D tau Bs st →
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ {B}"""
B_FOLD_V5 = "u*G + 2*u*tau + n*u^2 + (9/8)*(D + 4*d + 3)*u + (9/8)*(d+1)*ue"

# the fold's running sum under version 5's hypotheses: what keeps a run of a narrow format finite
SUM_V5 = FOLD_V5.replace(
    "|Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ {B}",
    "st.d ≤ 2 * {B} * Real.exp tau",
)

# version 2 (constant 4) was judged true but too tight to prove by both attempts (10–14% slack
# at the hypothesis' edge, the η term at 86% of 5nη); version 3 widens the constants
B_ATT_V5 = (
    "5*(V*u*G + S*u*G + V*n*u^2 + S*((d+1)*ue + (2*d+D+2)*u)) + 10*n*eta"
    " + 6*(d+1)*n*etae*V + 6*S*n*(eta+(d+1)*etae)"
)

# --------------------------------------------------------------------------- the kernel's model

KERNEL_DEFS = """/-- The kernel's state for one row: the stored maximum `m` (raw scores), the row sum `l`,
the reference `p` the last block's exponents were taken against, the rescales so far `k`. -/
@[ext] structure KState where
  m : ℝ
  l : ℝ
  p : ℝ
  k : ℕ

/-- `v` is a possible result of an `exp2` at `x` with relative error at most `ue` (the hardware's
`ex2.approx`, or the polynomial on the positions the kernel sends to it). -/
def fex2 (ue ηe x v : ℝ) : Prop :=
  ∃ δ e, |δ| ≤ ue ∧ |e| ≤ ηe ∧ v = Real.exp (x * Real.log 2) * (1 + δ) + e ∧ 0 ≤ v

/-- One score `S` of a block whose reference is `p`: the exponent `fma(S, c, −p)`, one rounding
of the exact `S·c − p`, then its `exp2`. -/
def kterm (F : Discovery.Rounding) (ueE c p S y : ℝ) : Prop :=
  ∃ x, F.add (S * c - p) x ∧ fex2 ueE F.ηe x y

/-- The first block `A`: the stored maximum is its maximum, `p = fl(m·c)`, and the block's
scores add along a tree of depth at most `D`. -/
def kfirst (F : Discovery.Rounding) (ueE c : ℝ) (D : ℕ) (A : List ℝ) (st : KState) : Prop :=
  st.m = lmax A ∧ st.k = 0 ∧ F.mul (st.m * c) st.p ∧
    Discovery.fsum F D (fun s y => kterm F ueE c st.p s y) A st.l

/-- One later block `A` from `s`. The new maximum is exact; the rescale's exponent is
`a = fl(fl(m_old − m_new)·c)`. The kernel may rescale at any block and must when `a < −tau2`
(the threshold tested on the rounded `a`); a rescale multiplies the carried sum by `exp2 a`
(error `ueR`), rounded. The carried sum is one leaf of the block's addition tree. -/
def kstep (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) (s : KState) (A : List ℝ)
    (st : KState) : Prop :=
  ∃ mn a1 a init,
    mn = max s.m (lmax A) ∧ F.add (s.m - mn) a1 ∧ F.mul (a1 * c) a ∧
    ((st.m = mn ∧ st.k = s.k + 1 ∧ ∃ α, fex2 ueR F.ηe a α ∧ F.mul (s.l * α) init) ∨
      (-tau2 ≤ a ∧ st.m = s.m ∧ st.k = s.k ∧ init = s.l)) ∧
    F.mul (st.m * c) st.p ∧
    Discovery.fsum F D (fun e y => Sum.elim (fun v => y = v) (fun S => kterm F ueE c st.p S y) e)
      (Sum.inl init :: A.map Sum.inr) st.l

/-- The kernel's loop over the blocks, in the order it visits them. -/
inductive KFold (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) :
    List (List ℝ) → KState → Prop
  | first {A : List ℝ} {st : KState} : kfirst F ueE c D A st → KFold F ueE ueR c tau2 D [A] st
  | step {Bs : List (List ℝ)} {A : List ℝ} {s st : KState} :
      KFold F ueE ueR c tau2 D Bs s → kstep F ueE ueR c tau2 D s A st →
        KFold F ueE ueR c tau2 D (Bs ++ [A]) st

/-- The row's natural logits for the scale `c` the kernel uses: `S·c·ln 2`. -/
noncomputable def nat (c : ℝ) (X : List ℝ) : List ℝ := X.map fun s => s * c * Real.log 2

/-- The logits' level: the largest absolute natural logit. -/
noncomputable def lvl (c : ℝ) (X : List ℝ) : ℝ := lmax ((nat c X).map abs)
"""

_K_HYPS = """  ∀ (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) (Bs : List (List ℝ)) (X : List ℝ),
    0 < c → 0 ≤ tau2 → 0 ≤ ueE → ueE ≤ 1 / 64 → 0 ≤ ueR → ueR ≤ 1 / 64 →
    Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X → small F →
    F.u * (tau2 + lvl c X + 1) ≤ 1 / 16 →
    (X.length : ℝ) * Real.exp (2 * tau2 + 1) * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) * (D + 2) + 2) * (F.u + ueE + ueR) ≤ 1 / 16 →
    ∀ (st : KState), KFold F ueE ueR c tau2 D Bs st →"""

# My candidate for the kernel (written before T4's loop, diary 29 Nov, 09:35 UTC): the three new
# terms are D·(number of blocks)·u (the carried sum meets the block's tree at every block), 2u·lvl
# (the residuals of fl(m·c) of two references), and the two exps apart (ueE once, ueR per
# rescale); the rescale's exponent rounds twice (fl(m_old − m_new), then ·c), hence 2u·G and,
# with the lag, 3u·τ. Everything first order times 9/8, and 4n·u² for the second order of G.
KERNEL = (
    _K_HYPS
    + """
      |st.p * Real.log 2 + Real.log st.l - Real.log (((nat c X).map Real.exp).sum)| ≤
        (9 / 8) * (2 * F.u * gapG (nat c X) + 3 * F.u * (tau2 * Real.log 2) + 2 * F.u * lvl c X +
          ((D : ℝ) * (Bs.length : ℝ) + (st.k : ℝ) + 2 * (Bs.length : ℝ) + 1) * F.u +
          (st.k : ℝ) * ueR + ueE) + 4 * (X.length : ℝ) * F.u ^ 2"""
)

# T2.3 of the oracle plan (night of 29-30 Nov): the same theorem with ueE taken out of the depth
# hypothesis. The price is ueE ≤ 1/128 instead of 1/64: the proof's budget of 1/4 for the sum of
# the exponent's parts was met by the old hypothesis jointly with u, and with ueE up to 1/64 it is
# exceeded by a hair. With the polynomial's ueE = 1,471 u the depth hypothesis then no longer caps
# the row at 33 blocks of 128. Proved by hand from the T3 proof (results/o2/T23-kernel-noE-*).
KERNEL_NOE = KERNEL.replace(
    "((Bs.length : ℝ) * (D + 2) + 2) * (F.u + ueE + ueR) ≤ 1 / 16",
    "((Bs.length : ℝ) * (D + 2) + 2) * (F.u + ueR) ≤ 1 / 16",
).replace("0 ≤ ueE → ueE ≤ 1 / 64 →", "0 ≤ ueE → ueE ≤ 1 / 128 →")

# The variant that adds the carried sum once after the block's reduction (the commented line of
# `update_row_sum`; Path B of native MXFP8 PV for O's normalization): the block's scores add along
# a tree of depth at most D, then one rounded addition of the carried sum. Its bound charges the
# carried sum one addition per block instead of D: (D + 3·blocks + k + 1)·u in place of
# (D·blocks + k + 2·blocks + 1)·u. Proved by hand on the night of 29-30 Nov (results/o2/T23-kernel-variant-*),
# with the depth hypothesis D + 3; at FA4's shape the variant's block tree has depth 18, the
# kernel's (carried sum in lane 0) 19, so it is then the kernel's own hypothesis.
KERNEL_V_DEFS = """/-- One later block `A` from `s` in the variant: the block's scores add along a tree of depth
at most `D`, then the carried sum (rescaled or not) is added once, rounded. -/
def kstepV (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) (s : KState) (A : List ℝ)
    (st : KState) : Prop :=
  ∃ mn a1 a init r,
    mn = max s.m (lmax A) ∧ F.add (s.m - mn) a1 ∧ F.mul (a1 * c) a ∧
    ((st.m = mn ∧ st.k = s.k + 1 ∧ ∃ α, fex2 ueR F.ηe a α ∧ F.mul (s.l * α) init) ∨
      (-tau2 ≤ a ∧ st.m = s.m ∧ st.k = s.k ∧ init = s.l)) ∧
    F.mul (st.m * c) st.p ∧
    Discovery.fsum F D (fun S y => kterm F ueE c st.p S y) A r ∧ F.add (init + r) st.l

/-- The variant's loop over the blocks, in the order it visits them. -/
inductive KFoldV (F : Discovery.Rounding) (ueE ueR c tau2 : ℝ) (D : ℕ) :
    List (List ℝ) → KState → Prop
  | first {A : List ℝ} {st : KState} : kfirst F ueE c D A st → KFoldV F ueE ueR c tau2 D [A] st
  | step {Bs : List (List ℝ)} {A : List ℝ} {s st : KState} :
      KFoldV F ueE ueR c tau2 D Bs s → kstepV F ueE ueR c tau2 D s A st →
        KFoldV F ueE ueR c tau2 D (Bs ++ [A]) st
"""
KERNEL_V = (
    KERNEL_NOE.replace("KFold F ueE ueR c tau2 D Bs st", "KFoldV F ueE ueR c tau2 D Bs st")
    .replace(
        # one more u per block in the depth hypothesis: the variant's exponent D·v + B·v costs a v per
        # block that B·D·v did not (the hand proof's budget, night of 29-30 Nov, 23:20 UTC)
        "((Bs.length : ℝ) * (D + 2) + 2) * (F.u + ueR) ≤ 1 / 16",
        "((Bs.length : ℝ) * (D + 3) + 2) * (F.u + ueR) ≤ 1 / 16",
    )
    .replace(
        "((D : ℝ) * (Bs.length : ℝ) + (st.k : ℝ) + 2 * (Bs.length : ℝ) + 1) * F.u",
        "((D : ℝ) + (st.k : ℝ) + 3 * (Bs.length : ℝ) + 1) * F.u",
    )
)

# Step 7 of the night of 29-30 Nov: the kernel-noE theorem tightened on the sink row. In its proof
# the factor 9/8 absorbs only relative second-order terms (256/255, 2 + u, (1 + u/3)(1 + 3u)),
# which 64/63 absorbs too while u ≤ 1/256; and the 2·blocks·u absorbed only the rescales' q
# (v + 3u/2 + η·ln 2 each, k ≤ blocks − 1), which 3·k·u absorbs, plus constants that 2u
# absorbs. On the sink row (no rescale) the bound drops by 2·blocks·u and the factor.
KERNEL_TIGHT = KERNEL_NOE.replace(
    "(9 / 8) * (2 * F.u * gapG (nat c X)", "(64 / 63) * (2 * F.u * gapG (nat c X)"
).replace(
    "((D : ℝ) * (Bs.length : ℝ) + (st.k : ℝ) + 2 * (Bs.length : ℝ) + 1) * F.u",
    "((D : ℝ) * (Bs.length : ℝ) + 3 * (st.k : ℝ) + 2) * F.u",
)

# The variant tightened the same way (night of 29-30 Nov, step 7): 64/63, and the carried sum's one
# addition per block, D + blocks, with 3·k for the rescales.
KERNEL_V_TIGHT = KERNEL_V.replace(
    "(9 / 8) * (2 * F.u * gapG (nat c X)", "(64 / 63) * (2 * F.u * gapG (nat c X)"
).replace(
    "((D : ℝ) + (st.k : ℝ) + 3 * (Bs.length : ℝ) + 1) * F.u",
    "((D : ℝ) + (Bs.length : ℝ) + 3 * (st.k : ℝ) + 1) * F.u",
)

# Step 7, the sink row: the level enters only through p = fl(m*c) at the running maxima, which lie
# between the first block's maximum and the row's; lvlm is the larger of the two, |m*c*ln 2|. On a
# row whose maximum is in the block visited first and near zero it is about 0 where lvl, the
# largest |logit|, is the logits' range.
LVLM_DEF = """
/-- The level of the maxima the kernel holds: the larger of |m*c*ln 2| for the maximum of the block
visited first and for the row's maximum (every running maximum lies between the two). -/
noncomputable def lvlm (c : ℝ) (Bs : List (List ℝ)) (X : List ℝ) : ℝ :=
  max |lmax (Bs.headD []) * c * Real.log 2| |lmax X * c * Real.log 2|
"""
KERNEL_TIGHTM = KERNEL_TIGHT.replace("2 * F.u * lvl c X +", "2 * F.u * lvlm c Bs X +")
KERNEL_V_TIGHTM = KERNEL_V_TIGHT.replace("2 * F.u * lvl c X +", "2 * F.u * lvlm c Bs X +")

# T2.3c of the oracle plan (night of 29-30 Nov, after step 10): every score carries a flag, true on
# the positions the kernel sends to the polynomial; its exp2 has error ueP there and ueE elsewhere.
# The bound is kernel-tightm's with ueE replaced by the softmax-weighted error
# ueE + (ueP - ueE)·pmass, pmass the mass on the flagged positions, plus (ueP - ueE)² for the
# upper direction (log Σ p·e^(x_i) exceeds Σ p·x_i by at most (max − min)²/8, Hoeffding). Stated
# and checked against the oracle; not proved (the proof needs per-element exponents in the
# invariant).
KERNEL_P_DEFS = """
/-- One score's term with its position's exp2: error `ueP` where the flag is `true` (the
polynomial), `ueE` elsewhere (the hardware). -/
def ktermP (F : Discovery.Rounding) (ueE ueP c p : ℝ) (e : ℝ × Bool) (y : ℝ) : Prop :=
  ∃ x, F.add (e.1 * c - p) x ∧ fex2 (if e.2 then ueP else ueE) F.ηe x y

/-- The first block with flags. -/
def kfirstP (F : Discovery.Rounding) (ueE ueP c : ℝ) (D : ℕ) (A : List (ℝ × Bool))
    (st : KState) : Prop :=
  st.m = lmax (A.map Prod.fst) ∧ st.k = 0 ∧ F.mul (st.m * c) st.p ∧
    Discovery.fsum F D (fun e y => ktermP F ueE ueP c st.p e y) A st.l

/-- One later block with flags; the carried sum is one leaf of the block's addition tree. -/
def kstepP (F : Discovery.Rounding) (ueE ueP ueR c tau2 : ℝ) (D : ℕ) (s : KState)
    (A : List (ℝ × Bool)) (st : KState) : Prop :=
  ∃ mn a1 a init,
    mn = max s.m (lmax (A.map Prod.fst)) ∧ F.add (s.m - mn) a1 ∧ F.mul (a1 * c) a ∧
    ((st.m = mn ∧ st.k = s.k + 1 ∧ ∃ α, fex2 ueR F.ηe a α ∧ F.mul (s.l * α) init) ∨
      (-tau2 ≤ a ∧ st.m = s.m ∧ st.k = s.k ∧ init = s.l)) ∧
    F.mul (st.m * c) st.p ∧
    Discovery.fsum F D (fun e y => Sum.elim (fun v => y = v) (fun e => ktermP F ueE ueP c st.p e y) e)
      (Sum.inl init :: A.map Sum.inr) st.l

/-- The kernel's loop over flagged blocks, in the order it visits them. -/
inductive KFoldP (F : Discovery.Rounding) (ueE ueP ueR c tau2 : ℝ) (D : ℕ) :
    List (List (ℝ × Bool)) → KState → Prop
  | first {A : List (ℝ × Bool)} {st : KState} : kfirstP F ueE ueP c D A st →
      KFoldP F ueE ueP ueR c tau2 D [A] st
  | step {Bs : List (List (ℝ × Bool))} {A : List (ℝ × Bool)} {s st : KState} :
      KFoldP F ueE ueP ueR c tau2 D Bs s → kstepP F ueE ueP ueR c tau2 D s A st →
        KFoldP F ueE ueP ueR c tau2 D (Bs ++ [A]) st

/-- The softmax mass on the flagged positions (the polynomial's). -/
noncomputable def pmass (c : ℝ) (X : List (ℝ × Bool)) : ℝ :=
  ((X.filter fun e => e.2).map fun e => Real.exp (e.1 * c * Real.log 2)).sum /
    (X.map fun e => Real.exp (e.1 * c * Real.log 2)).sum
"""
KERNEL_P = """  ∀ (F : Discovery.Rounding) (ueE ueP ueR c tau2 : ℝ) (D : ℕ) (Bs : List (List (ℝ × Bool)))
      (X : List (ℝ × Bool)),
    0 < c → 0 ≤ tau2 → 0 ≤ ueE → ueE ≤ 1 / 128 → 0 ≤ ueP → ueP ≤ 1 / 128 → 0 ≤ ueR → ueR ≤ 1 / 64 →
    Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X → small F →
    F.u * (tau2 + lvl c (X.map Prod.fst) + 1) ≤ 1 / 16 →
    (X.length : ℝ) * Real.exp (2 * tau2 + 1) * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) * (D + 2) + 2) * (F.u + ueR) ≤ 1 / 16 →
    ∀ (st : KState), KFoldP F ueE ueP ueR c tau2 D Bs st →
      |st.p * Real.log 2 + Real.log st.l
          - Real.log (((nat c (X.map Prod.fst)).map Real.exp).sum)| ≤
        (64 / 63) * (2 * F.u * gapG (nat c (X.map Prod.fst)) + 3 * F.u * (tau2 * Real.log 2)
          + 2 * F.u * lvlm c (Bs.map fun b => b.map Prod.fst) (X.map Prod.fst) +
          ((D : ℝ) * (Bs.length : ℝ) + 3 * (st.k : ℝ) + 2) * F.u +
          (st.k : ℝ) * ueR + (ueE + (ueP - ueE) * pmass c X))
        + (ueP - ueE) ^ 2 + 4 * (X.length : ℝ) * F.u ^ 2"""

# --------------------------------------------------------------------------- the combine (split-KV)

COMBINE_DEFS = """/-- The split-KV combine of `flash_fwd_combine.py` on the splits' finalized LSEs `Ls`
(natural log): `M = max Ls`; each weight `exp2(fl(L·c) − fl(M·c))` with `c` the float of log2 e
(the two products and the difference rounded, the `exp2` with relative error `ue`); the weights
added along a tree of depth at most `D`; then `fl(log(sum) + M)`, the log with relative error
`ul`. -/
def fcombine (F : Discovery.Rounding) (c : ℝ) (D : ℕ) (Ls : List ℝ) (out : ℝ) : Prop :=
  ∃ s g,
    Discovery.fsum F D
      (fun L y => ∃ a b t, F.mul (L * c) a ∧ F.mul (lmax Ls * c) b ∧ F.add (a - b) t ∧
        ∃ δ, |δ| ≤ F.ue ∧ y = Real.exp (t * Real.log 2) * (1 + δ)) Ls s ∧
    F.log s g ∧ F.add (g + lmax Ls) out
"""

COMBINE = """  ∀ (F : Discovery.Rounding) (c : ℝ) (D : ℕ) (Ls : List ℝ),
    Ls ≠ [] → Ls.length ≤ 2 ^ D → |c * Real.log 2 - 1| ≤ F.u →
    small F → ((D : ℝ) + 4) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    F.u * (lmax (Ls.map abs) + 1) ≤ 1 / 16 →
    ∀ out, fcombine F c D Ls out →
      |out - Real.log ((Ls.map Real.exp).sum)| ≤
        {B} + 4 * F.u * lmax (Ls.map abs) + 2 * F.u * (lmax Ls - lmin Ls) + 4 * F.η +
          (9 / 8) * ((2 * (D : ℝ) + 2) * F.u + F.ue + F.ul * Real.log (Ls.length : ℝ))"""


def _file(
    namespace: str, defs: str, template: str, small: str = fp_export._SMALL_DEF
) -> fp_export.FPFile:
    head = "".join(f"import {m}\n" for m in (*fp_export.IMPORTS, "Discovery.Blocked"))
    text = (
        f"{head}\n/-! T3 of the plan of 29 Nov 2026 (generated by `discovery/kfold.py`). -/\n\n"
        f"namespace Discovery.FP.{namespace}\n\nopen Discovery\n\n" + defs + small
    )
    return fp_export.FPFile(
        module=f"Discovery/FP/{namespace}.lean",
        namespace=f"Discovery.FP.{namespace}",
        program="",
        problem="policy",
        library="",
        definitions=text,
        statement_template=template,
    )


def statement(kind: str):
    """(FPFile, bound) for ``kind``."""
    if kind == "nd-k":
        fp = _file("FoldNDK", FOLD_NDK, NDK)
        return fp, fa4.FoldBound(bound.parse("u*G + n*u^2", "policy"))
    if kind == "fold-v5":
        fp = _file("FoldV5", fa4.FOLD_DEFS, FOLD_V5, SMALL5_DEF)
        return fp, fa4.FoldBound(bound.parse(B_FOLD_V5, "policy"))
    if kind == "sum-v5":
        fp = _file("FoldSumV5", fa4.FOLD_DEFS, SUM_V5, SMALL5_DEF)
        return fp, fa4.FoldBound(bound.parse("n", "policy"))
    if kind == "attention-v5":
        fp = gaprun.attention_file()
        old_small = fp_export._SMALL_DEF
        fp = dataclasses.replace(
            fp,
            definitions=fp.definitions.replace(old_small, SMALL5_DEF),
            statement_template=fp.statement_template.replace(fp_export.DEEP, gaprun.DEEP5),
        )
        # version 1 kept N6's constant 3 and was refuted (both attempts, 29 Nov): at the edge of
        # version 5's depth hypothesis the ratio (1 + u)^(2h+2)/(1 − u)^(2h) − 1 tends to e − 1
        # where 3·(2h + 2)·u is 3/2; version 2 has 4 (e − 1 < 4·1/2)
        return fp, bound.parse(B_ATT_V5, "attention")
    if kind == "kernel":
        defs = KERNEL_DEFS + "\n" + _gapg_def()
        fp = _file("FA4Kernel", defs, KERNEL)
        return fp, bound.parse("u", "policy")  # the whole bound is in the template
    if kind == "kernel-noE":
        defs = KERNEL_DEFS + "\n" + _gapg_def()
        fp = _file("FA4Kernel", defs, KERNEL_NOE)
        return fp, bound.parse("u", "policy")
    if kind == "kernel-tight":
        defs = KERNEL_DEFS + "\n" + _gapg_def()
        fp = _file("FA4Kernel", defs, KERNEL_TIGHT)
        return fp, bound.parse("u", "policy")
    if kind == "kernel-variant":
        defs = KERNEL_DEFS + "\n" + KERNEL_V_DEFS + "\n" + _gapg_def()
        fp = _file("FA4KernelV", defs, KERNEL_V)
        return fp, bound.parse("u", "policy")
    if kind == "kernel-variant-tight":
        defs = KERNEL_DEFS + "\n" + KERNEL_V_DEFS + "\n" + _gapg_def()
        fp = _file("FA4KernelV", defs, KERNEL_V_TIGHT)
        return fp, bound.parse("u", "policy")
    if kind == "kernel-tightm":
        defs = KERNEL_DEFS + LVLM_DEF + "\n" + _gapg_def()
        fp = _file("FA4Kernel", defs, KERNEL_TIGHTM)
        return fp, bound.parse("u", "policy")
    if kind == "kernel-variant-tightm":
        defs = KERNEL_DEFS + LVLM_DEF + "\n" + KERNEL_V_DEFS + "\n" + _gapg_def()
        fp = _file("FA4KernelV", defs, KERNEL_V_TIGHTM)
        return fp, bound.parse("u", "policy")
    if kind == "kernel-poly":
        defs = KERNEL_DEFS + LVLM_DEF + KERNEL_P_DEFS + "\n" + _gapg_def()
        fp = _file("FA4KernelP", defs, KERNEL_P)
        return fp, bound.parse("u", "policy")
    if kind == "combine":
        fp = _file("FA4Combine", COMBINE_DEFS, COMBINE)
        return fp, bound.parse("u", "policy")
    raise ValueError(kind)


def _gapg_def() -> str:
    from discovery import basis

    return basis.LEAN_DEFS["G"]


KINDS = (
    "nd-k",
    "fold-v5",
    "sum-v5",
    "attention-v5",
    "kernel",
    "kernel-noE",
    "kernel-tight",
    "kernel-variant",
    "kernel-variant-tight",
    "kernel-tightm",
    "kernel-variant-tightm",
    "kernel-poly",
    "combine",
)

# the context given to the provers: the plan's hypothesis for nd-k, verbatim (from outside)
NDK_CONTEXT = (
    "Contare i rescale (ipotesi del committente, data dall'esterno). Il bound di oggi addebita un "
    "rescale a ogni blocco. Con K rescale la stessa induzione dovrebbe dare circa "
    "u·G + 2u·τ + n·u² + ((17/16)(D + d) + 3K + 3)·u + (17/16)(K + 1)·ue, con K < (massimo − "
    "massimo del primo blocco)/τ."
)


def prove(kind: str, attempts: int, max_turns: int, timeout: float) -> dict:
    fp, b = statement(kind)
    ctx = NDK_CONTEXT if kind == "nd-k" else ""
    lib = kind == "attention-v5"
    return agentprove.prove_parallel(
        fp, b, f"T3-{kind}", OUT, MODEL, attempts, max_turns, timeout, lib, ctx
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=10800.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--formats-table", action="store_true")
    ap.add_argument("--threshold", action="store_true")
    args = ap.parse_args(argv)
    if args.threshold:
        rec = threshold_table()
        print(
            rec["formula"],
            "FA4 optimal at delta =",
            round(rec["delta_where_FA4_tau_is_optimal"], 2),
        )
        for r in rec["rows"]:
            print(
                r["delta"],
                r["d"],
                round(r["tau_star"], 2),
                round(r["part_at_tau_star_u"], 1),
                round(r["part_at_FA4_tau_u"], 1),
                round(r["part_at_tau_0_u"], 1),
            )
        return 0
    if args.formats_table:
        for r in formats_table()["rows"]:
            print(
                r["format"],
                r["n"],
                round(r["depth_hypothesis"], 3),
                r["inside"],
                round(r["tau_max"], 2),
                r["binding"],
                {k: round(v["B_u"], 1) for k, v in r.items() if k.startswith("at_")},
            )
        return 0
    if args.check:
        from discovery import fpbound
        from discovery import prove as prv

        for kind in KINDS:
            fp, b = statement(kind)
            work = prv.WORKDIR / "kfold-check" / kind
            work.mkdir(parents=True, exist_ok=True)
            src = work / f"{fpbound.STATEMENTS}.lean"
            src.write_text(fp.statements(b), encoding="utf-8")
            out, _ = prv.run_lean(src, olean=work / f"{fpbound.STATEMENTS}.olean")
            errs = [m for m in prv.parse_messages(out) if m.severity == "error"]
            print(kind, "ok" if not errs else f"line {errs[0].line}: {errs[0].text[:600]}")
        return 0
    rec = prove(args.kind, args.attempts, args.max_turns, args.timeout)
    print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    return 0


def formats_table() -> dict:
    """T3.6: per format and n, the largest τ inside the fold's version-5 hypotheses and with the
    running sum's bound 2·n·e^τ finite, and the bound certified there (G at its largest, ln n).
    The loop computes no log, so ul = 0; exp rounded to the format from float64 (ue = 2u) in
    bfloat16 and float16, numpy's (ue = 4u) in float32; blocks of 128 summed along a balanced tree
    (D = 7)."""
    import math

    formats = {
        "float32": {"u": 2.0**-24, "eta": 2.0**-150, "ue": 4 * 2.0**-24, "etae": 2.0**-148, "fmax": 3.4028234663852886e38},
        "bfloat16": {"u": 2.0**-8, "eta": 2.0**-134, "ue": 2 * 2.0**-8, "etae": 2.0**-134, "fmax": 3.3895313892515355e38},
        "float16": {"u": 2.0**-11, "eta": 2.0**-25, "ue": 2 * 2.0**-11, "etae": 2.0**-25, "fmax": 65504.0},
    }  # fmt: skip
    b = bound.parse(B_FOLD_V5, "policy")
    D, block = 7, 128
    rows = []
    for name, F in formats.items():
        for n in (256, 1024, 4096, 16384):
            nb = n // block
            deep = (nb + D) * (F["u"] + F["ue"])  # ul = 0
            limits = {
                "u_tau": 1 / (16 * F["u"]),
                "underflow": math.log(F["u"] / (n * (F["eta"] + F["etae"]))),
                "sum_finite": math.log(F["fmax"] / (2 * n)),
            }
            tmax = min(limits.values())
            row = {"format": name, "n": n, "blocks": nb, "D": D, "depth_hypothesis": deep,
                   "inside": deep <= 0.25 and tmax >= 0, "limits": limits, "tau_max": tmax,
                   "binding": min(limits, key=limits.get)}  # fmt: skip
            if row["inside"]:
                for label, tau in (("at_tau_max", tmax), ("at_FA4_tau", 8 * math.log(2.0))):
                    if tau <= tmax:
                        env = {"u": F["u"], "ue": F["ue"], "G": math.log(n), "n": n, "D": D,
                               "d": nb - 1, "tau": tau}  # fmt: skip
                        B = b.value(env)
                        row[label] = {"tau": tau, "B_abs": B, "B_u": B / F["u"]}
            rows.append(row)
    rec = {"B": B_FOLD_V5, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "formats-tau.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def threshold_table() -> dict:
    """T3.5: with the bound proved for K rescales (nd-k), the threshold's part of the bound is
    2u·τ + K·(3u + (17/16)·ue) with K ≤ min(d, Δ/τ), Δ = the row's maximum − the first block's
    (each forced rescale raises the reference by more than τ). Minimised over τ when K = Δ/τ:
    τ* = sqrt((3u + (17/16)·ue)·Δ / (2u)), the part then 2·sqrt(2u·(3u + (17/16)·ue)·Δ). Float32
    with numpy's exp (ue = 4u): τ* = sqrt(3.625·Δ) natural units. FlashAttention-4's τ = 8·ln 2 is
    the optimum at Δ = (8·ln 2)²/3.625. That the threshold costs 2u·τ is the bound's property,
    not the loop's."""
    import math

    u, ue = 2.0**-24, 4 * 2.0**-24
    c = 3 * u + (17 / 16) * ue
    fa4 = 8 * math.log(2.0)
    rows = []
    for delta in (1.0, 5.0, 8.0, 10.0, 30.0, 100.0, 1000.0):
        tstar = math.sqrt(c * delta / (2 * u))
        for d in (31, 127):  # blocks − 1 at n = 4096 and 16384, blocks of 128
            part = lambda tau, d=d, delta=delta: 2 * u * tau + c * min(d, delta / tau)  # noqa: E731
            rows.append(
                {
                    "delta": delta,
                    "d": d,
                    "tau_star": tstar,
                    "part_at_tau_star_u": part(tstar) / u,
                    "part_at_FA4_tau_u": part(fa4) / u,
                    "part_at_tau_0_u": c * d / u,  # every block rescales
                }
            )
    rec = {
        "formula": "tau* = sqrt((3u + (17/16)ue)·Δ/(2u)); float32 ue = 4u: sqrt(3.625·Δ)",
        "FA4_tau": fa4,
        "delta_where_FA4_tau_is_optimal": fa4**2 * 2 * u / c,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "threshold.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


if __name__ == "__main__":
    raise SystemExit(main())
