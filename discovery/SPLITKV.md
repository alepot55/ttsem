# Conditional rescaling: the overflow rule in closed form (N5)

A page of formulas, no model: what threshold τ an accumulator can afford, per format and row
length n, under the overflow theorem proved in Lean. Numbers: `results/n5/splitkv.json`
(`splitkv.py`); τ is in natural units (the exponent of `exp`); FlashAttention-4's threshold is 8 in
base 2, 8·ln 2 ≈ 5.545.

## The rule

The tree-merge model of conditional rescaling (`policies.py`) keeps a reference that may lag the
maximum; its sum field is at most **n·e^(τρ)**, ρ the merge tree's right depth (proved in Lean:
`results/m6/m4/SoftmaxConditional-overflow-*`). FlashAttention-4's kernel is a left fold, where
ρ = 1: its sum stays at most n·e^τ (proved for the loop with the rounding as 2·n·e^τ,
`results/n3/FA4Loop-sum-v2-*`). A merge that rescales to the larger maximum puts the merged state on the maximum
again, so a split-KV design whose splits are left folds and whose combines always rescale keeps
ρ = 1 everywhere. An accumulator of a format whose largest finite value is Fmax is safe while

    ln n + τ·ρ ≤ ln Fmax,   τ_max(n, ρ) = (ln Fmax − ln n) / ρ.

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
leaning right that no kernel uses. In a float16 accumulator FlashAttention-4's τ overflows already
in a left fold at every n of the table (n·e^5.545 = 256·n ≥ 65,536); the kernel accumulates in
float32.

## What the threshold costs in accuracy

The gap plan's conjecture: the data term of the error grows from u·G to u·(G + 2Λ), Λ the largest
lag of the reference behind the maximum (Λ ≤ τ in the left fold), so about 2u·τ. Measured on
FlashAttention-4's loop in float32 (`results/n3/fa4-tau.json`, `fa4.py`): the worst error found
stays at 10 to 12 u for every τ from 0 to 16, while rows built to make the reference lag reach
lags of about τ with an error below 1 u; with no rescale at all (Λ = 34) it reaches 28.7 u. The
loop's error bound is proved for every schedule (`results/n3/FA4Loop-error-*`): u·G + 2u·τ +
n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue, d the number of blocks less one, under
n·e^τ(η + ηe) ≤ u (the sum bound also needs u·τ ≤ 1/16). The threshold's price in the bound is 2u·τ: at FlashAttention-4's τ, about 11 u.
