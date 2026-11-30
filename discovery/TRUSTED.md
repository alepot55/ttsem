# What one has to trust

The judge (`fpbound.judge`, `lean/Discovery/Checker.lean`) checks that a proof proves the
generated statement, with no axiom beyond propext, Classical.choice and Quot.sound, in a fresh
directory (`results/t0/rejudge-gap.json`, `results/t6/rejudge-plan29.json`). What it cannot check
is whether the statement says what the text claims. That rests on the definitions below, written
once by hand and read here, and on the hypotheses each statement carries.

## The definitions

| definition | file | what it says | what to check |
|---|---|---|---|
| `Rounding` | `lean/Discovery/Approx.lean` | the parameters: u (+ − × / √), η (absolute error of a subnormal product), ue and ηe (exp), ul (log); 0 ≤ u < 1, 0 ≤ ue < 1 | that the format and the library in use meet the values given (numpy float32: u = 2^-24, ue = 4u ≥ 3.57u measured, `results/m2/libm.json`) |
| `Rounding.add` | same | x(1 + δ), \|δ\| ≤ u, no absolute error | a subnormal sum is exact |
| `Rounding.mul` | same | x(1 + δ) + e, \|δ\| ≤ u, \|e\| ≤ η, and 0 ≤ x·v (the sign is kept) | round to nearest keeps the sign |
| `Rounding.exp` | same | e^x(1 + δ) + e, \|δ\| ≤ ue, \|e\| ≤ ηe, v ≥ 0 | an exp of uniform relative error; not Triton's `ex2.approx` of x·log2 e, whose error grows with \|x\| (`codegen_triton.py`) |
| `Rounding.log` | same | log x·(1 + δ), \|δ\| ≤ ul | — |
| `Tree`, `leaves`, `flat` | `lean/Discovery/Blocked.lean` | a merge tree whose leaves are the blocks, in order | `t.flat = X` ties the tree to the row |
| `Tree.depth` | `Approx.lean` | leaf 0, node max + 1 | d in the bounds |
| `Tree.FEval` | `Approx.lean` | the float evaluation as a relation: every result some admissible choice of errors produces | an evaluation is a relation, so a bound over it is a bound over every rounding the model allows |
| `fsum` | `Approx.lean` | a block's terms added along some binary tree of depth at most D with singleton leaves | D bounds the tree the machine uses (numpy's float32 sum: 18 at 128, 19 at 256, `fa4.numpy_sum_depth`, `tests/test_fp.py`; FA4's `fadd_reduce`: 19 at 128 for the carried sum, `results/t3/fa4-source.json`) |
| `lmax`, `lmin` | `Blocked.lean` | the largest and smallest element (0 on the empty list) | — |
| `gapG` | generated (`basis.py`) | Σ e^x (max − x) / Σ e^x | G of the conjecture |
| `wmom`, `umom`, `pw`, `amean`, `wmean`, `vmom`, `xmom`, `aout` | generated (`grammar.py`) | the grammar's moments, Σ p^a \|z − c\|^b and kin | T4's atoms |
| `fblock_a`, `fmerge_a`, `znorm` | generated (`fp_export.py`) from the IR program | one rounding per operation of the program; the normalizer the state encodes, 1/(e^(0 − m)/d) | that the program is the one measured (its digest is in the statements' header) |
| `LoopState`, `ffirst`, `fstep`, `FFold` | generated (`fa4.py`, `kfold.py`) | N3's fold: the reference, the running sum, a rescale when the block's maximum exceeds the reference by more than τ (or, in `nd-k`, whenever the loop chooses, and then counted) | not FA4's kernel: the logits exact, one subtraction rounded, a natural exp |
| `KState`, `kfirst`, `kstep`, `KFold`, `fex2`, `kterm`, `nat`, `lvl` | generated (`kfold.py`) | the kernel read from the source: p = fl(m·c), exponents fma(S, c, −p), exp2 with errors ueE (elements) and ueR (rescale), the rescale's exponent fl(fl(m_old − m_new)·c) and the threshold tested on it, the carried sum a leaf of the block's tree | `results/t3/fa4-source.json` (commit 6de69f35); the hardware's ex2.approx is modelled by its relative error, not bit for bit |
| `fcombine` | generated (`kfold.py`) | the split-KV combine: weights exp2(fl(fl(L·c) − fl(M·c))), c the float of log2 e, their sum along a tree, fl(log(sum) + M) | `flash_fwd_combine.py` at 6de69f35; the source then multiplies each weight by fl(1/sum) for the output O, which `fcombine` does not model: its quantity is the combined LSE |
| `bdev`, `idev` | generated (`welfordfo.py`, `DEV_DEFS`) | Σ over the blocks of n_b·\|mean_b − c\|; Σ over the merges of n_v·\|mean_v − c\|, v the elements below the merge | the level terms of Welford's closed-form bound (`results/o2/FO-welford-*`) |
| `vr`, `fout_var` | generated (`fp_export.py`) | the exact population variance of a row (1/n); the output q/n rounded once | T4's Welford statement: the variance with 1/n, not 1/(n − 1) |
| `AState`, `sblock`, `smerge`, `attnExact` | generated (`discover.py`) | the attention with one exp per key shared by the normalizer and the numerator | what a machine computes |
| `perfect`, `fexp0`, `fmul1`, `fblock_e`, `fmerge_e`, `wfirst` | generated (`lowerface.py`) | T2's perfect trees and the variant in which exp(0) = 1 and a product by 1 are exact | — |

## The hypotheses that restrict the domain

N2's and T2's lower faces carry none of these: they hold for every `Rounding`. A dagger (†) marks
a figure computed from the hypothesis and the format's parameters, with no file of its own.

| hypothesis | where | float32 | bfloat16 | float16 |
|---|---|---|---|---|
| `small F` (version 4): u ≤ 1/256, ue, ul ≤ 1/64, η, ηe ≤ 2^-100 | N1, N3, N6, T3 `nd-k`, `kernel`, `combine`, T4 (the softmax, Welford and attention bounds, the softmax bound's lower face) | yes | yes | no (η = 2^-25) |
| `small F` (version 5): u, ue, ul ≤ 1/16 | N4, T3 `fold-v5`, `sum-v5`, `attention-v5` | yes | yes | yes |
| depth: (d + D + 1)(u + ue + ul) ≤ 1/16 (version 4) | N1, N3, N6, T3 `nd-k` (with the blocks' count), T4 | d + D + 1 ≤ 104,857 (ue = 4u, ul = 5u, `fp_export.py`) | a few levels † | — |
| depth: (d + D + 1)(u + ue + ul) ≤ 1/4 (version 5); ul = 0 where the program computes no log | N4, T3 v5 | yes | d + D + 1 ≤ 21 with ul = 0 (`results/t3/formats-tau.json`) | d + D + 1 ≤ 102 with ue = ul = 2u (`results/n4/formats-check.json`) |
| n(η + ηe) ≤ u | the softmax and attention statements | n ≤ 2^123 (u/(η + ηe) = 2^126/5 with η = 2^-150, ηe = 2^-148, `fpbound.ENV32`) | yes | n ≤ 2^13 † |
| (hi − lo)·u ≤ 1/16, the scores' range | N6, T3 `attention-v5`, T4's attention | range ≤ 2^20 ≈ 10^6 † | range ≤ 16 † | range ≤ 128 † (`attention-v5` only) |
| n·e^τ(η + ηe) ≤ u, u·τ ≤ 1/16 | the folds (N3 v2, T3 `nd-k`, `fold-v5`, `sum-v5`) | τ ≤ 77 (n = 4096) | τ ≤ 16 | τ ≤ 0.69 at n = 4096 (`results/t3/formats-tau.json`) |
| u·(τ₂ + max\|logit\| + 1) ≤ 1/16; n·e^(2τ₂ + 1)(η + ηe) ≤ u; ueE, ueR ≤ 1/64; (blocks·(D + 2) + 2)(u + ueE + ueR) ≤ 1/16 | T3 `kernel` | logits up to ~10^6 †; with D = 19, ueR = 4u and ueE the polynomial's 1,471 u, at most 33 blocks of 128 (n ≤ 4,224) †; 5,547 blocks with the hardware's exp2 only (ueE = 4u) † | — | — |
| T ≤ 2^D splits; \|c·ln 2 − 1\| ≤ u; (D + 4)(u + ue + ul) ≤ 1/16; u·(max\|L\| + 1) ≤ 1/16 | T3 `combine` | \|LSE\| ≤ 2^20 − 1 † | — | — |
| n·u ≤ 1 | T4 Welford | n ≤ 2^24 † | n ≤ 256 † | — (T4 Welford carries version 4's `small F`) |
| perfect tree, blocks of exactly 2^D; for L4 also the block maxima strictly rising along the leaves | T2 L2–L4, the softmax bound's lower face (T4) | the lower faces' rows | | |
| overflow | every theorem | not modelled: a theorem speaks of the runs that stay finite | | |

## What the statements do not say

- They bound the error of the log of one row's normalizer, |log Ẑ − log Σ e^x| (or one output
  component), with exact inputs, the logits and their maximum exact: the logits' own rounding
  before the program (QKᵀ, the scale c = fl(s·fl(log2 e)), s the softmax scale,
  `fa4kernel.scale_log2`) is outside.
- The kernel's model takes the hardware's `ex2.approx` as an exp2 with a relative error; its
  exact results are not specified by NVIDIA and are not modelled bit for bit.
- The quantity of the softmax statements is the error of the log of the normalizer the final
  state encodes, read exactly; the kernel's own LSE store (lg2.approx, two roundings) adds a term
  about u·|LSE| (`fa4kernel.lse_store`).
