# Conditional rescaling: the overflow rule in closed form (N5)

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
FlashAttention-4's loop in float32 (`results/n3/fa4-tau.json`, `fa4.py`): the worst error found
stays at 10 to 12 u for every τ from 0 to 16; rows built to make the reference lag (up to 15.8 at
τ = 16) have errors of 0.4 to 2.4 u before the climb; with no rescale at all (Λ = 34) the error
reaches 28.7 u. The loop's error bound is proved for every schedule (`results/n3/FA4Loop-error-*`):
u·G + 2u·τ + n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue, d the number of blocks less one, under
version 4's `small F` (not float16), n·e^τ(η + ηe) ≤ u and the depth hypothesis, with no
hypothesis on u·τ (version 1; version 2 adds u·τ ≤ 1/16 and is proved too). The threshold's price
in the bound is 2u·τ: at FlashAttention-4's τ, about 11 u.
