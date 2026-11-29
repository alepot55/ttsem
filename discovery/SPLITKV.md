# Conditional rescaling: the overflow rule in closed form (N5)

## 29 Nov: split-KV's combine as a theorem, and what changed (T3 of the plan of 29 Nov)

- **The combine is proved** (`results/t3/T3-combine-*`, `kfold.py --kind combine`). FlashAttention-4
  combines the splits' finalized LSEs L_s (`flash_fwd_combine.py`, commit 6de69f35): M = max L_s,
  weights exp2(fl(fl(L_s·c) − fl(M·c))) with c the float of log2 e (the two products and their
  difference rounded, the exp2 with relative error ue), their sum (sequential per lane, then a
  butterfly: a tree of depth ≤ D), out = fl(log(sum) + M). The source then multiplies each weight
  by fl(1/sum) for the combined output O, which the model does not cover: its quantity is the
  combined LSE. In the rounding model, for every T ≤ 2^D splits:
  |out − log Σ_s e^(L_s)| ≤ u + 4u·max|L_s| + 2u·(max L − min L) + 4η + (9/8)((2D + 2)·u + ue + ul·ln T),
  under `small F`, (D + 4)(u + ue + ul) ≤ 1/16, u(max|L| + 1) ≤ 1/16 and |c·ln 2 − 1| ≤ u. Since
  log Σ exp is 1-Lipschitz in the max norm, with each split's own error ε_s the whole LSE is within
  max_s ε_s plus this bound taken at the computed L_s: an argument, not a theorem in Lean. The level
  term 4u·max|L| is the combine's own (|L| is about the logits' level) and comes on top of the
  splits' own level term; the level term the review found in the kernel (`results/t3/kernel-review.json`:
  668 u at level 400, on a whole row with one rescale and no combine) belongs to the forward loop,
  2u·max|logit| in the kernel's theorem (`results/t3/T3-kernel-*`). A first version without η was
  refuted by both provers.
- **The loop below is a fold after FlashAttention-4's rule, not its kernel**: the logits exact, a
  natural exp of libm grade, the carried sum added once. The kernel's own order of summation, its
  base-2 exponents and its polynomial exp2 are modelled in `kfold.py` (`KFold`) and emulated in
  `fa4kernel.py`.
- **"The error stays at 10 to 12 u for every τ"** (below) was the level of that adversary, not the
  loop's: the constructive adversary reaches 43–46 u for τ from 1 to 16 (62 u at τ = 0) on rows
  with one heavy key and lag 0, still flat in τ; rows with the lag held near τ and its roundings
  tied on one side grow with τ, from 17.0 u at τ = 0 to 37.6 u at τ = 16, below those rows
  (`results/t1/fold-tau.json`). The old adversary's worst row at τ = 16 did lag, by 9.4
  (`results/n3/fa4-tau.json`).
- **The threshold's price, with the rescales counted** (`results/t3/T3-nd-k-*`): for every τ ≥ 0 and
  every schedule that may rescale at any block and must when the lag exceeds τ, the error of the
  log of the normalizer is at most u·G + n·u² + 2u·τ + ((17/16)(D + d) + 3K + 3)·u + (17/16)(K + 1)·ue,
  K the rescales, D the depth of a block's sum and d the number of blocks less one, under version
  4's `small F` (not float16), u·τ ≤ 1/16, n·e^τ(η + ηe) ≤ u and (blocks + D)(u + ue + ul) ≤ 1/16.
  Under FlashAttention-4's rule every rescale is forced, so K ≤ min(d, Δ/τ), Δ the row's maximum
  less the first block's. The threshold's part 2u·τ + K(3u + (17/16)·ue) is then smallest at
  τ* = sqrt((3u + (17/16)·ue)·Δ/(2u)), sqrt(3.625·Δ) in float32 with numpy's exp (ue = 4u), as long
  as 4u·τ* ≤ d(3u + (17/16)·ue) (Δ ≲ 0.9·d² in float32): FlashAttention-4's 5.545 is that optimum
  at Δ ≈ 8.5. Beyond, τ = 0 (K = d) is smaller: at Δ = 1000 and d = 31, τ* gives 240.8 u,
  FlashAttention-4's τ 235.8 u and τ = 0 224.75 u (`results/t3/threshold.json`). τ* is a property
  of the bound, not of the loop's measured error.

A page of formulas, no model: what threshold τ an accumulator can afford, per format and row
length n, under the overflow theorem proved in Lean. Numbers: `results/n5/splitkv.json`
(`splitkv.py`); τ is in natural units (the exponent of `exp`); FlashAttention-4's threshold is 8 in
base 2, 8·ln 2 ≈ 5.545.

## The rule

The tree-merge model of conditional rescaling (`policies.py`) keeps a reference that may lag the
maximum; its sum field is at most **n·e^(τρ)** over the reals, ρ the merge tree's right depth
(proved in Lean: `results/m6/m4/SoftmaxConditional-overflow-*`). FlashAttention-4's kernel is a
left fold, where ρ = 1: its exact sum is at most n·e^τ, and with the rounding the loop's running
sum is proved at most 2·n·e^τ (`results/n3/FA4Loop-sum-v2-*`, under version 4's `small F`, which
float16 does not meet, a depth hypothesis and u·τ ≤ 1/16). A merge that always rescales (to the
larger of the two references) adds no right step, and its lag is at most the larger of its
children's, so a split-KV design whose splits are left folds and whose combines always rescale
keeps every exact sum at most n·e^τ, as ρ = 1 would: an argument, not a theorem in Lean (the proved
theorem covers trees whose merges all use one τ). The exact sum fits a format whose largest finite
value is Fmax while

    ln n + τ·ρ ≤ ln Fmax,   τ_max(n, ρ) = (ln Fmax − ln n) / ρ.

The rule leaves the rounding out; with it, only the left fold is proved.

## The largest safe τ

| accumulator | n = 256 | 1,024 | 4,096 | 16,384 | 65,536 | 2²⁰ |
|---|---|---|---|---|---|---|
| float32, ρ = 1 (a left fold) | 83.2 | 81.8 | 80.4 | 79.0 | 77.6 | 74.9 |
| float32, ρ = 4 | 20.8 | 20.4 | 20.1 | 19.8 | 19.4 | 18.7 |
| bfloat16, ρ = 1 | 83.2 | 81.8 | 80.4 | 79.0 | 77.6 | 74.9 |
| float16, ρ = 1 | 5.54 | 4.16 | 2.77 | 1.39 | none | none |
| float16, ρ = 4 | 1.39 | 1.04 | 0.69 | 0.35 | none | none |

"None": n alone exceeds float16's 65,504. In float32 and bfloat16 FlashAttention-4's τ overflows
only from ρ = 15 on (14 from n = 65,536), and τ = 8 from ρ = 11 (10 from n = 16,384): trees
leaning right that no kernel uses. In a float16 accumulator the rule certifies FlashAttention-4's
τ at no n of the table, not even in a left fold (n·e^5.545 = 256·n ≥ 65,536). The loop itself can
overflow from n = 1,024 on (blocks of 128: the first block's terms are at most 1, the others' at
most e^τ, and 128 + 896·256 = 229,504† > 65,504); at n = 256 only the bound passes 65,504 (the
exact sum stays at most 128 + 128·256 = 32,896†). The kernel accumulates in float32.

## What the threshold costs in accuracy

The gap plan's conjecture: the data term of the error grows from u·G to u·(G + 2Λ), Λ the largest
lag of the reference behind the maximum (Λ ≤ τ in the left fold), so about 2u·τ. Measured on
the fold after FlashAttention-4's rule in float32 (29 Nov: not the kernel) (`results/n3/fa4-tau.json`, `fa4.py`): the worst error found
stays at 10 to 12 u for every τ from 0 to 16; rows built to make the reference lag (up to 15.8 at
τ = 16) have errors of 0.4 to 2.4 u before the climb; with no rescale at all (Λ = 34) the error
reaches 28.7 u. The fold's error bound is proved for every τ ≥ 0 and every blocking (29 Nov: not "every schedule"; `results/n3/FA4Loop-error-*`):
u·G + 2u·τ + n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue, d the number of blocks less one, under
version 4's `small F` (not float16), n·e^τ(η + ηe) ≤ u and the depth hypothesis, with no
hypothesis on u·τ (version 1; version 2 adds u·τ ≤ 1/16 and is proved too). The threshold's price
in the bound is 2u·τ: at FlashAttention-4's τ, about 11 u.
