# An honest evaluation

Three evaluations: the gap plan of the evening of 28 Nov 2026 (first), the floating-point session
of the branch `discovery-fp` it continues, and the prototype of PR 12 they build on (below,
unchanged).

## The gap plan (branch `discovery-fp`, 28 Nov 2026, evening)

### In one paragraph

*Corrected on 29 Nov (T5 of the plan of 29 Nov; what changed is marked "29 Nov").*

**The gap theorem holds.** The conjecture was given from outside (`conjecture.md`): the error of
the log of the normalizer (log Σ exp x_i, the logits and their maximum exact; 29 Nov: not "the
softmax's error") is weighted by the softmax itself, u·G with G = Σ p_i (max − x_i) ≤ H(p) ≤ ln n,
plus depth terms, with no logit range and no factor of the depth in front of the data term.
Instantiated as B_GAP = u·G + n·u² + (D + 2d + 1)·u + (17/16)(d + 1)·ue + 4n(d + 2)(η + ηe) (the
"(1 + small)" of the conjecture became the additive n·u², which a factor cannot replace for every
rounding the model allows), it is proved in Lean for every blocking and every merge tree, by the
model (Claude Fable 5.2, the first of three parallel attempts, 13.5 minutes, $5.53), and so is the
corollary with u·ln n. An admissible evaluation with error at least u·G is proved too (the lower
face): the error does reach the data term's size, so no bound below u·G holds. It does not show
that B_GAP's constant 1 cannot be lowered: that evaluation is one block of at most 2^D logits,
where u·G ≤ u·ln n < (D + 1)·u, a term B_GAP already has. Tightness on rows of n = 4,096 logits
spanning exactly R, the largest at 0: 14.1, 8.4, 15.4 and 12.8 at R = 4, 30, 100 and 1000, flat
where M3's bound went from 40 to 3,355; 5.4 under the long attack of F1; 3.6 to 11.9 over n = 256
to 16,384 after climbs from rows built to make G large. **What was already there:** TorchLean
proves the p-weighted form, by hand, for the online softmax as a left fold of blocks
(FlashAttention-2's schedule), and its guide gives a closed form with 2u·e^c·log N; Blanchard,
Higham and Higham have the weighted form in an intermediate step only. 29 Nov: further than that,
Yang (Zenodo, on paper) has for FlashAttention-2 the telescoping (Lemma 2, in its proof), the term
u|m_b| in the logits' level and, for the attention's output, a p-weighted term centred on the
output (Theorem 1); TorchLean's module doc describes the telescoping and its `onlineAverage_error`
holds for every IEEE format; the every-tree theorem is the corrected form of ELSA's Theorem 1
(arXiv 2604.23798), which lacks u·G ≤ u·ln n; and Tekriwal et al. (arXiv 2611.31033) is a precedent
for floating-point proofs written by a model (tree summation, from a human proof, after human
feedback). What this adds, then: every merge tree, machine-checked; the analysis of FlashAttention-4's
threshold; an exp with its own error; proofs written by a model unaided. Not "the low formats"
(29 Nov). On a fold with conditional rescaling after FlashAttention-4's rule, the logits exact and
an exp of libm grade (29 Nov: not FlashAttention-4's kernel, see the plan of 29 Nov), under
version 4's hypotheses (float32 meets them; 29 Nov: bfloat16 meets `small F` only, its depth
hypothesis on trees a few levels deep; float16 neither), the measured error did not grow with τ up
to 16 (29 Nov: an artifact, the worst rows had lag 0; with the lag held near τ it grows with τ,
inside 2u·τ); its running sum is proved at most 2·n·e^τ, after the prover refuted a first version
that lacked u·τ ≤ 1/16; and its error bound u·G + 2u·τ + n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue,
d the number of blocks less one, is proved for every τ ≥ 0 and every blocking (29 Nov: not "every
schedule") with no hypothesis on u·τ: the bound charges the threshold 2u·τ, additively, as the
conjecture says. The gap theorem also holds, with constants 9/8, under weaker hypotheses
(version 5) that float16 meets up to n = 8,192 and bfloat16 on rows of at most 2,048 logits; and
the attention's bound takes the same form, with V·u·G beside S·u·G (proved for every merge tree;
tightness 49.4 at R = 1000 where version 4's is 1,348).

### The milestones

| milestone | outcome | evidence |
|---|---|---|
| N0 literature | done: the p-weighted bound for the left fold is TorchLean's (Lean, by hand); every tree and a lagging reference are in no source read (the search asked about upper bounds, not a lower face). 29 Nov: the record cut Yang short; Yang has the telescoping (Lemma 2), the level term u·|m_b| and, for the attention's output, a p-weighted term centred on the output (Theorem 1), for FlashAttention-2, on paper; ELSA and Tekriwal et al. added | `results/n0/literature.json`, `results/t5/literature-check.json` |
| N1 the theorem, the corollary | done: B_GAP proved for every blocking and merge tree; G ≤ ln n proved; the corollary u·ln n + … assembled from the two and judged | `results/n1/` |
| N2 the lower face, tightness | done: an admissible evaluation with error ≥ u·G proved (the data term is reached; whether B_GAP's constant 1 can be lowered is open); float32 tightness by R (n = 4,096) and by n | `results/n2/`, `results/n1/gap-attack.json`, `results/n1/f1/` |
| N3 a fold with conditional rescaling after FlashAttention-4's rule (29 Nov: not the kernel) | measured: error flat in τ ≤ 16 (F4 not observed; 29 Nov: an artifact of the adversary); the loop's statements generated (`FFold`, not yet an IR construct); sum ≤ 2·n·e^τ proved (version 2, after a refutation); the error bound u·G + 2u·τ + … proved for every schedule; both under version 4's `small F` and depth hypothesis (not float16) | `results/n3/` |
| N4 the formats | done: version 5 (u, ue, ul ≤ 1/16 with no bound on η in `small F`, n(η + ηe) ≤ u kept, depth × rounding ≤ 1/4, constants 9/8) proved; with exp and log rounded to the format (ue = ul = 2u) its hypotheses hold for float16 up to n = 8,192 and d + D + 1 ≤ 102, for bfloat16 while d + D + 1 ≤ 12, so on rows of at most 2,048 logits; no bfloat16 or float16 run inside them exceeds it | `results/n4/` |
| N5 split-KV | done: the overflow rule in closed form per format, n and right depth | `SPLITKV.md`, `results/n5/splitkv.json` |
| N6 attention | done: the attention's bound in the gap form, 3(V·u·G + S·u·G + V·n·u² + S((d + 1)·ue + (2d + D + 2)·u)) + the version-4 underflow terms, proved for every merge tree; the data term is V·G as well as S·G, since Σ p_i·|v_i|·(max − s_i) ≤ V·G and no better in general | `results/n6/` |

### The bounds by logit range

Tightness (B over the worst error found) on rows of n = 4,096 logits spanning exactly R, the
method of `tightr.py` (`results/m6/tightness-by-R.json`, `results/n1/gap-attack.json`,
`results/n6/attention-attack.json`):

| bound | R = 4 | R = 30 | R = 100 | R = 1000 | proved |
|---|---|---|---|---|---|
| online softmax, M3's bound, 2(d + 1)R·u + … | 40.4 | 81.2 | 478 | 3,355 | yes |
| online softmax, M5's bound, 2uR + … | 19.6 | 43.1 | 112 | 494 | yes |
| online softmax, the gap theorem, u·G + … | 14.1 | 8.4 | 15.4 | 12.8 | yes (N1) |
| attention, version 4, 3S(R·u + …) + … | 429 | 35.8 | 245 | 1,348 | yes |
| attention, the gap form, 3(V·u·G + S·u·G + …) + … | 482 | 20.7 | 34.1 | 49.4 | yes (N6) |

### Against the plan's falsifiers

| test | outcome | evidence |
|---|---|---|
| F1: an input above the gap bound | none: the long attack (tightness 5.4), rows of range R (8.4 to 15.4), climbs from rows that make G large (3.6 to 11.9) | `results/n1/f1/`, `results/n1/gap-attack.json`, `results/n2/gap-table.json` |
| F2: tightness above 10 at every R from 4 to 1000 | no, at any n: at n = 4,096 it is 7.2 to 11.3 on rows that make G large, 8.4 at R = 30 on the range families | `results/n2/gap-table.json`, `results/n1/gap-attack.json` |
| F3: the theorem already published for every tree and a lagging reference | no; for the left fold, yes (TorchLean; 29 Nov: and Yang's telescoping, on paper, for FlashAttention-2); ELSA states an every-scan bound without u·G | `results/n0/literature.json` |
| F4: in FlashAttention-4's loop the error grows more than linearly in τ | not observed: 10 to 12 u for τ from 0 to 16; 28.7 u with no rescale (a lag of 34). 29 Nov: an artifact of that adversary, whose worst rows had lag 0; with the lag held near τ, see `results/t1/fold-tau.json` | `results/n3/fa4-tau.json` |

### Limits

- The instantiation is mine: n·u² for the conjecture's "(1 + small)", c = 1, (17/16) on ue; the
  underflow terms are those of M5's certificate. G is computed from the exact logits.
- The theorem is about the abstract rounding model of `Approx.lean` (exp and log with their own
  relative errors, underflow as absolute errors); numpy's float32 meets it (`results/m2/libm.json`).
- The bound's depth terms dominate it: at n = 4,096 in a left fold they are about 100 u while the
  data term is at most u·ln n ≈ 8.3 u; the tightness above comes from them, not from G.
- The prover saw the conjecture's text, including its "perché" (the telescoping argument): the
  proof is the model's, the idea is not.
- The lower face is one block whose subtractions alone reach u·G: it shows the data term is
  reached, not that the constant in front of it is the smallest valid one.
- FlashAttention-4's loop is modelled by a generated statement for this loop, not by a general
  construct of the IR, and its statements keep version 4's `small F` (not float16) and depth
  hypothesis.
- 29 Nov: the theorems are about an exp of uniform relative error (ue), as numpy's float32 exp is
  (3.57 u at most, `results/m2/libm.json`). The repository's Triton kernel computes exp as
  `ex2.approx.f32` of x·log2(e), whose error grows with |x| (up to 2 ulp for |x| < 1, 15 for
  |x| < 16, 64 at most; measured, `codegen_triton.py`): the theorems as stated do not cover it.

## The floating-point session (branch `discovery-fp`, 28 Nov 2026)

### In one paragraph

The brief's thesis, that numerical stability is an approximate homomorphism, held where it was
tested. One theorem proved once in Lean (the depth law) turns a block and a merge inequality into
a bound for every blocking and every merge tree; the agent's proofs used it only for the sums
inside a block (`fsum_bounds`) and did their own induction over the merge tree, to bounds linear
in the depth as the thesis predicts. The pipeline produced bounds valid for every blocking and
every merge tree with no proof written by hand: the model proposed B, a float32 adversary
attacked it, and the model, given Lean in a sandbox, proved it. Bounds are proved for the online softmax,
the one-field softmax, the single-query attention, the sum of squares and Welford's variance,
each the model's first proposal on a valid statement (Welford's in a second, longer run, after
M3's two one-hour attempts timed out). Every proved bound survived a long attack on numpy
float32 (F1). That attack's worst runs have logit ranges R of 0.7 to 27, and there the bounds sit
4.9 to 30.7 times above the worst error found (Welford's 336, and 9,352 for a second, looser
bound). At larger ranges the R·u terms grow and the error does not: on rows of range R = 1000
the online softmax's M3 bound is 3,355 times the worst error found and M5's 494 times, and the
one-field bounds are thousands of times above it at every range once the largest logit is 0
(their n·u and M·u terms; they are tight, 4.9, only at logits around 10⁴). With each program's tightest proved bound (for the two softmax
states, M5's certificates of the same programs under other names) the certified order matches the
measured one on the three pairs the brief names (F4): the one-field softmax state, an elite of
PR 12's archive, is certified 911 times less accurate than the online state at logits around 100
and 2,552 times at 10⁴ (measured: 102 and 12,370 times), Welford 1,017 times more accurate than
the sum of squares (measured: 4.1 million). With Welford's looser bound alone that last pair
reads the other way: a valid bound decides a ranking only if it is tight. On a tree-merge model of
conditional rescaling (a merge rescales only when the maximum grows by more than τ, after
FlashAttention-4's threshold) the model proved exactness for every merge tree and an overflow
bound n·e^(τρ) in the tree's right depth ρ, whose exponent a right comb attains to 98% (a lag of
14.69τ at ρ = 15). This is not FlashAttention-4's kernel: that is a left fold in which each new
block computes exp(x − r) against the current reference, with no rescaled summary, and a left fold
has ρ = 1, so its sum is at most n·e^τ. With n = 4,096, float32 overflows at τ = 8 only from ρ = 11
on, and at FlashAttention-4's τ (8 in base 2, 5.545 in natural units) only from ρ = 15: trees
leaning right that no kernel uses. The model's floating-point bound without subnormal results,
2(d+1)R·u + 2D·u + 4d·u + 2(d+1)·ue for every τ ≥ 0, says nothing about the threshold's cost: it
contains R, and the reference never lags the maximum by more than R. With subnormal results
allowed, the τ-parametric bound 3(uD + 2ud + ue + ue·d + 2uR + 2uτρ + 3u) is proved too, but by a
run whose prompts carried my sentence on the stale reference's lag, and only at its third
proposal; the clean run of that statement proved neither of its two.
The search under a certificate found nothing new. The adversarial review (M6) found four holes in
the judge (and a latent fifth) and three hints of mine in the prompts: no accepted proof had gone
through a hole (the corrected judge accepted all 11 again); two hints are gone, the variance's
atoms are still offered; and exactness, the overflow condition and the bound without subnormal
results were proved again without the hint, with the agent's file tools denied the projects, the
home directory and the earlier sandboxes, and a `lean` that refuses a file naming file IO.

### The milestones

| milestone | outcome | evidence |
|---|---|---|
| M0 base and sources | done: suite green†, the 11 stored proofs judged again and accepted†; TorchLean's rounding chapter and FloatLib reread; FloatLib compiled in 30.3 minutes†, past the brief's 30†, and takes `exp` as correctly rounded, which numpy's is not: own model | DIARY.md 09:35 and 10:00 UTC |
| M1 semantics and adversary | done: the brief's table reproduced in order and growth (the one-field state's errors about 1.5 to 3.4 times below the brief's figures† on random rows), the 11 programs' table | `results/m1/` |
| M2 rounding model, depth law | done, in Lean, by hand; numpy's float32 `exp` measured on every input of [−104, 89] with a finite result, `log` on every positive finite input | `lean/Discovery/Approx.lean`, `results/m2/libm.json` |
| M3 bounds per candidate | done: five programs with a proved bound and its tightness; the certified order matches the measured one on all three pairs with the tightest proved bounds (for the softmax states, M5's certificates of the same programs; with Welford's loose bound alone, the variance pair reverses) | `results/m3/summary.json`, `results/m3/agent/`, `results/m3/f1/`, `results/m6/m3-orig/` |
| M4 rescaling policies | in a tree-merge model of conditional rescaling, not FlashAttention-4's kernel (a left fold, ρ = 1): exactness, the overflow condition n·e^(τρ) and its exponent attained to 98% by a right comb, done (again without the hint); float32 overflows at τ = 8 only from ρ = 11 (n = 4,096); the bound in τ and the depth: proved without subnormal results (a weakened statement, named apart, whose B contains R and so says nothing about τ's cost), and in full by the run that carried the hint, at its third proposal; the clean run did not prove the full statement | `results/m6/m4/`, `results/m4/`, `results/m4/v4/`, `results/n5/splitkv.json` |
| M5 search under a certificate | done, negative: no new program, the online form recalled at proposal 1 of every run (the one-field form at proposals 4 to 6 of the cert and plain runs, never in the iid runs), a fitness as noisy as the certifier; every certified final elite proved (three programs; the plain runs' three-pass elite has no statement, plain seed 1's one-field elite no certificate) | `results/m5/report.json`, `results/m5/elite-proofs.json` |
| M6 review | done: four holes in the judge closed and a latent fifth refused; the 11 earlier proofs and the 6 later ones accepted again; two hints removed (the variance's atoms kept); M4's exactness, overflow and no-subnormal bound proved again in the closed sandbox (the full τ-parametric statement not); 77 findings on the numbers, 62 held and fixed; a last review of the new text, 74 findings, 60 held and fixed | `results/m6/rejudge.json`, `rejudge-after.json`, `audit.json`, `final-review.json` |

### Against the brief's falsification table

| test | outcome | evidence |
|---|---|---|
| F1: a proved bound broken by numpy float32 | never: every proved bound survived the long attack | `results/m3/f1/`, `results/m5/f1/`, `results/m4/nounderflow/`, `results/m4/v4/`, `results/m6/m4/`, `results/m6/m3-*/f1/` |
| F2: bound / worst error above 1,000 everywhere | no on the F1 attack's families (R 0.7 to 27): 4.9 to 30.7, Welford's 336, only Welford's second bound above (9,352). But by range: at R = 1000 the online softmax's M3 bound is 3,355 and the attention's 1,348; the one-field bounds are above 1,000 at every R once the largest logit is 0 | the F1 files, `results/m6/tightness-by-R.json` |
| F3: the one-shot prover closes 30%† of the surviving bounds | falsified as worded, 0 of the 11 with a record ($15.42; a twelfth, on a version-2 statement, left only its prompts); but all were on statements later shown false, and its runs on the valid ones left no record, so its rate on valid statements is unmeasured. The agentic prover closed 14 of the 18 obligations nobody showed false; the four it did not are the τ-parametric statement with subnormal results | `results/m3/SoftmaxOnline.json`, `SoftmaxLse.json`, `v2/`, `v3/`; the agents' records |
| F4: the certified order agrees with the measured one | on all three pairs with each program's tightest proved bound (M5's certificates for the two softmax states); falsified on the variance pair while only Welford's loose bound was proved | `results/m3/summary.json` |
| F5: proposal 1 is already the final elite | recall: proposal 1 of every run is the online softmax's algorithm, the published form; it is the final elite itself in 3 runs of 9 | `results/m5/*/summary.json` (known.online, same_at), `results/m5/report.json` |

### Tightness by logit range

The F1 attack's worst runs have R from 0.7 to 27, so its tightness says little about a bound
with an R·u term. `tightr.py` measures every proved bound with a logit range on rows of
n = 4,096 logits spanning exactly R, the largest at 0: five families, two seeds each, then a
climb on error / B that keeps the range; every blocking and merge order (and τ in {0, 2, 8} for
the policy). Tightness is B / error at the run where error / B is largest
(`results/m6/tightness-by-R.json`):

| bound | R = 4 | R = 30 | R = 100 | R = 1000 | error at that run, u |
|---|---|---|---|---|---|
| online softmax (M3) | 40.4 | 81.2 | 478 | 3,355 | 2.69 to 4.58 |
| one-field softmax (M3) | 8,295 | 7,575 | 9,465 | 11,674 | 8.80 to 11.88 |
| attention (version 4) | 429 | 35.8 | 245 | 1,348 | 0.24 to 2.98 |
| online softmax (M5 elite fbc0a917) | 19.6 | 43.1 | 112 | 494 | 2.27 to 5.03 |
| one-field elite 4fb63217 (M5) | 25,179 | 22,666 | 28,192 | 35,734 | 8.80 to 10.88 |
| one-field elite 4f04f566 (M5) | 6,221 | 5,681 | 7,098 | 8,755 | 8.80 to 11.88 |
| conditional, no subnormal result | 40.3 | 110 | outside | outside | 2.78 to 3.37 |
| conditional, no subnormal result (with the hint) | 18.6 | 27.2 | outside | outside | 2.78 to 9.11 |
| conditional, full (with the hint) | 50.7 | 74.1 | 139 | 550 | 2.78 to 14.41 |

The error does not grow with R; the bounds with an R·u term do, M3's online bound with the
factor (d + 1), M5's without it. The one-field bounds are dominated by their n·u and M·u terms:
with the largest logit at 0 they are thousands of times above the error at every range, and
tight (4.9, F1) only at logits around 10⁴. "Outside": exp(−R) is subnormal in float32 from
R = 87.3, where the bounds proved without subnormal results do not apply. The variances are
left out: their bounds carry the data's scale, not a logit range.

### What is not new

- The depth law for sums over every association order: FloatLib (Lean 4) has it, and
  `sum_tree_bound` is an instance of known mechanized work; Higham's bound by tree height is
  textbook.
- The shape of the bounds: the R·u term (the rounding inside exp(L.m − m)) and the M·u term (the
  logits' magnitude) are the effects TorchLean's per-key allowance u(M − s) and the log-sum-exp
  analysis of "Accurately computing the log-sum-exp and softmax functions" describe; the
  variance's u·Q is the textbook cancellation of the sum of squares (Chan, Golub, LeVeque).
- The programs: every program certified or found here is published.

### What is, at most, new (most sure first)

1. A depth law mechanized for arbitrary merges, not only sums: one theorem, any closeness
   relation. In Lean it is instantiated only for sums (`sum_tree_bound`, `fsum_bounds`): the
   agent's proofs for the softmax states, the attention and the variances did their own
   inductions over the tree instead of calling it. FloatLib's needs nodes that approximate an
   addition; TorchLean's online bound covers the sequential fold.
2. Bounds produced with no proof by hand, for every merge tree: the model's first proposal on
   each valid statement but one (on the τ-parametric statement with subnormal results, the hinted
   run's third), proved by the model with Lean in the loop (for the attention and the variances
   the model chose among atoms I had picked, see the limits). TorchLean proved its
   attention bound by hand, for its left fold; here the attention's bound holds for every tree,
   and M5's form of the online softmax's bound counts the rounding of the exponent shifts once
   (2u·R, not 2(d+1)R·u: they telescope), 494 times the error at R = 1000 against 3,355 for
   M3's.
3. In a tree-merge model of conditional rescaling, the overflow theorem in the right depth,
   n·e^(τρ), its exponent attained to 98% by a right comb; float32 overflows at τ = 8 only from
   ρ = 11 (n = 4,096), a tree no kernel uses; with subnormal results, a bound linear in τρ (found
   with my hint). FlashAttention-4's kernel, a left fold with ρ = 1, is not this model; it argues
   for its threshold informally.
4. A certified ranking of the elites of PR 12's archive, and a measured warning about it: a
   valid but loose bound reverses the ranking.
5. Measured: on every valid statement but one, the bound proved is the model's first proposal
   (on the τ-parametric statement with subnormal results the hinted run proved its third, the
   clean run neither of its two), and the prover refuted the statement's own form four times, each time with a hypothesis the float32
   adversary could not have tested (depth times rounding, absolute errors, the logit range, the
   stale sum times the absolute errors).

### Limits

- float32 only: `small F` excludes float16 (η = 2⁻²⁵ > 2⁻¹⁰⁰), and bfloat16 meets the depth
  hypothesis only for trees a few levels deep. In float32 the depth hypothesis holds while
  d + D + 1 ≤ 104,857 for the forms that call `log` (the one-field softmax and M5's one-field
  elites), about 2·10⁵ for the others that call `exp` (ul = 0) and about 10⁶ for the variances,
  which call neither (ue = ul = 0): a left fold over more blocks is outside the bounds.
- The hypotheses are restrictions: depth times rounding at most 1/16, n times the absolute errors
  at most u (n(η + ηe) ≤ u), a logit range below 1/(16u) for the attention, n·e^(τρ)(η + ηe) ≤ u for a policy, and no
  subnormal result for the policy's proved bound.
- **Hints of mine reached the prompts until the review (the variance's atoms still do).** The
  docstring of the attention's scale S called it "the scale of the output's error"; the
  variance's atoms Q (the mean of the squares) and S2 are my choice, and Q is the textbook scale
  of the cancellation; the docstring of the right depth said "a stale reference can lag the
  maximum by τ at each right step". They touch the attention's and both variances' proposals
  (Welford's proved bounds use S2), M4's first proofs and every τ-parametric B of the hinted run
  (the proved one included), and M5's certificates. M4 was done again without them (the full
  τ-parametric statement unproved); the attention, the variances and M5 were not.
- **The agents could read the disk until the review**: their file tools had no path rule and
  `lean` could run `#eval` with IO. No sandbox shows a trace of it, but the transcripts were not
  kept. Since the review the tools are denied the projects, the home directory and the earlier
  sandboxes, and `lean` refuses a file that names file or process IO (a check of the text,
  `agentprove.py`).
- The one-shot prover of PR 12 proved no floating-point bound (0 of the 11 with a record, F3);
  the agentic prover is slower and costlier: from a
  minute ($0.09) to 96 minutes ($14.83) per proof.
- The τ-parametric bound with subnormal results was proved only by the run that carried the hint,
  in the old sandbox (judged again by the corrected judge); the clean run did not prove it.
- The certificate is the first bound the model proposes, so the search's fitness is noisy: 149 to
  526 u for one program written four ways. A canonical certificate per program (the tightest bound
  a fixed procedure proves) is needed before a search under it can mean anything.
- M5 is small: softmax only, 3 seeds of 6 proposals per arm, no GPU time.
- Not done: the power-of-two and every-k policies of M4.
- Spend: $87.63 at list price as the CLI reports it, a lower bound (`results/m6/spend.json`:
  timed-out attempts report no cost, and neither the session's reviewing agents nor the one-shot
  runs that left no record are counted).

### The next step

A canonical certificate per program, then the search where recall cannot answer. M5's fitness
measured the certifier as much as the program (149 to 526 u for one program written four ways),
so the fitness should be the tightest B a fixed procedure proves (the model's proposal, the
adversary, the agentic proof, then rounds that ask for a smaller B until the adversary or the
prover refuses), computed once per canonical digest. With it, search the merge policies of
split-KV and tree reductions (when to rescale, the threshold, the shape of the combine tree)
under two certified objectives, the error bound and the overflow margin n·e^(τρ): a space where
the published answer is a rule of thumb, not a program the model can recall.

---

## The prototype of PR 12

Written on 28 Nov 2026, after the runs in [DIARY.md](DIARY.md) and a review of the whole
prototype (DIARY.md, "the review"), against the prior work in [RESEARCH.md](RESEARCH.md).

### In one paragraph

The pipeline works end to end on one laptop GPU: an LLM proposes a program, the checks keep the
correct ones and label their floating-point behaviour, the GPU times their kernels, and Lean
proves a kept form equal to its specification over every blocking when asked to (`--prove`).
Nothing it found is new. With no lemma in its prompt, the model writes the published
reformulation of each of the three control operators as its first proposal in 16 of 18 runs and
as its second in the other two, blind or not, with or without the archive, often byte for byte
as this repository writes it. The proofs are proofs of published facts, which TorchLean, tang
and others proved in Lean in 2026. What this prototype adds is a way of putting the three tiers
on one object (a program in an IR of blocked folds) and a proof judge rebuilt against the two
attacks its review found: a tool, not a result. The step most likely to give a strong paper is
not more search on known operators but **certified floating-point bounds produced
automatically**, used as the constraint of a search whose answers the model cannot recall.

### What was asked, and what was delivered

| asked | delivered | where |
|---|---|---|
| a short design doc | the three tiers, the IR, the checks, the proof judge, costs | DESIGN.md |
| a working tier-1 prototype | proposer (`claude -p` or any OpenAI-compatible model), exact tests over sampled blockings and merge trees, floating-point class, cost model, MAP-Elites archive, IID and enumerative baselines, Triton kernels checked and timed on the GPU as the fitness (`--gpu`); the 18-run control, run twice (the first run was contaminated) | `loop.py`, `experiments.py`, DIARY.md |
| a first Lean proof of tier 2 | the online softmax, proved by the model in one round and checked by Lean, and the end-to-end theorem for any merge tree, closed by the framework; also attention, two variance forms and the log-sum-exp softmax (5 forms); a wrong merge not proved; then, with `loop --gpu --prove`, every elite of three searches proved in one round, and six programs found by searches added to the library, 11 in all | `lean/Discovery/Library/` |
| exact versus floating-point equivalence | two labels: proved over ℝ (`E`) or tested only (`T`); a measured float32 class (`stable`, `inaccurate`, `nonfinite`) on adversarial inputs, the errors kept as numbers. Not a proved bound | `evaluate.py` |
| self-improvement | proved lemmas fed to the proposer (opt-in, since a lemma about a known form gives the form away), rejected candidates fed back with their counterexamples, accepted ones recorded; a program the library already holds is not proved again, its stored proof is judged again; no gain measured | `knowledge.py`, `prove.py` |
| a research pass first | 5 topic searches, 3 searches for prior work; 18 sources opened again to check them, 15 of them cited | RESEARCH.md |
| a diary with the negative results | the contaminated control, the judge that was fooled, the weaker tests, the timing errors, each with what changed | DIARY.md |

### What is not new

- **The forms**: online softmax (2018), its blocked combine (FlashAttention, 2022), the
  log-sum-exp state, FlashDecoding's normalised combine, Welford (1962) and its parallel merge.
- **Deriving them automatically**: Opera, Neptune, Flashlight, EquiForge, tang. The model's
  "rediscovery" is recall: with no lemma in its prompt, one of its first two proposals was the
  program written in this repository, byte for byte, in 10 of 18 runs.
- **Proving them in Lean**: TorchLean (with a floating-point bound), tang, VeriTile, TensorLean.
  Our proofs are cheap (one to three rounds, 4 to 35 cents each) because the facts are
  simple and the framework does the composition.
- **An LLM loop with proofs and GPU timing**: TAIC keeps a PTX candidate only if a verifier
  proves it equivalent; a VeriTile fork keeps a Triton variant only with a measured gain and a
  Lean proof; KernelHarness measures, applies a trick and proves it on a PTX model; Tessella
  proposes the proof and contract tiers for GPU kernels. (AutoAssumption, also an LLM search over
  Lean proofs, finds ML-systems algorithms, not kernels.)

### What is, at most, new

None of these is a paper on its own.

- One IR read three ways (numpy over any blocking, Lean, Triton), so one candidate carries its
  tests, its theorem and its kernel. Close in spirit to tang's monoid IR, but with a search on
  top and floating point measured rather than ignored.
- The end-to-end theorem (`blocked_eq_spec`: over every merge tree of nonempty blocks, the
  blocked computation equals the specification) closed automatically from two small
  obligations: the model does not have to prove the composition.
- A judge whose verdict does not depend on anything Lean prints while it elaborates the model's
  text: statements compiled apart, every declaration replayed in Lean's kernel, types and axioms
  read from the terms by a fixed checker. The first judge, which believed `#print axioms`, fell
  to two attacks its reviewers wrote; prover pipelines that trust Lean's messages have the same
  hole.
- Search, GPU and proof on the same object with no human step: in one run the search proposed
  the attention state that keeps the output normalised (the combine FlashDecoding uses), the GPU
  timed it, and the prover proved it equal to three-pass attention over every blocking. The form
  is published; the chain is the point.
- The pairing of a Lean proof with a measured floating-point class makes one point concrete: the
  one-pass sum of squares is proved exact like Welford and is off by a factor of 1,000-2,400 in
  float32 on shifted data, while Welford, proved by a theorem of the same shape, stays `stable`
  but is 3-140 times less accurate than two passes. Known to numerical analysts; rarely shown by
  a pipeline.

### What the numbers say

- **Search**, the clean control: 108 calls, $1.88. Proposal 1 is the published algorithm in 16
  of 18 runs and proposal 2 in the other two, both from the seed's prompt, before the archive
  can act; blind changes nothing. The archive's only effect is variety: the one-field
  log-sum-exp state in 3 of 4 archive or blind softmax runs, never under IID. No reply was wrong
  over the reals, and none was unusable in floating point, so the floating-point class had
  nothing to sort. On known operators the search tier has nothing to do.
- **Enumeration without an LLM** finds the template merges (online softmax, attention) in under
  6 s and does not find Welford's `q`: at the default size cap its 9-node subterm is never
  built. The one combine that is not a template is out of its reach and within the model's
  recall.
- **GPU** (RTX A1000, medians of three timings): on rows of 32,768 one pass fewer is the
  expected gain (softmax 1.29x, variance 1.92x over the seed), and the online softmax runs at
  the copy bandwidth; on rows of 4,096 it gains nothing, because the re-reads come from the
  cache. Attention: 2.2x over the seed. Against PyTorch: the online softmax wins by 1.30x on
  long rows and loses by 17% on short ones; Welford ties `torch.var_mean` on long rows and takes
  14% less time on short ones; the attention kernels are 2.6-3.1x slower than SDPA, because the
  code generator has no query tiling and no tensor cores.
- **Proofs**: 5 forms proved by hand-started runs, 1 to 2 rounds, $0.04-0.12 each; one false
  statement not proved. With `--gpu --prove`, every elite of three searches was proved in one
  round (4 of 4, $0.23); two more elites, from runs that hit a bug of the new judge, were proved
  after the fix, in 1 and 3 rounds. That bug (the judge gave Lean relative paths from another
  directory) made the first `--prove` run prove nothing while the model's replies were right.
- **Within a cell the GPU cannot rank**: every kernel of a cell took the same time within its
  range, so the elite is the smallest program among ties; the measured time separates cells.

### Limits that matter

- ttsem's own checks (out of bounds, races, undefined values) do not run on this Windows
  laptop; the kernels were checked against float64 on the GPU only.
- Floating point is measured, not proved. The class threshold hides real differences (Welford is
  3-140 times less accurate than two passes on shifted data and still `stable`).
- The exact tests sample blockings; only a proof covers them all, and the framework proves only
  merges that are homomorphisms. A correct program whose state is not canonical (keeping the
  first block's maximum, say) passes every test, cannot be proved this way and is not sent to
  the prover.
- The theorems are about Lean's reals, where x / 0 = 0: they say nothing about where `/`, `log`
  and `sqrt` are defined. The float64 tests catch a division by zero only on the inputs they try.
- The IR has no element-level temporaries, no conditional, no 2D tiling and no `tl.dot`: it
  cannot express FlashAttention-4's conditional rescaling or a competitive attention kernel.
  Half the replies it rejects in the clean control (6 of 13) wanted element-level temporaries.
- One model, two seeds, six proposals per run: enough for a control, not for statistics. One
  laptop GPU: the attention timings repeat within a few percent at 4,096 keys and only within
  about 15% at 16,384.
- The judge resists the attacks found so far, not every attack: its first step is a deny list
  of Lean's command keywords, which has to follow new versions of Lean and Mathlib. It has not
  been run against a model told to cheat.
- The library tells programs apart by their digest, which counts names. Of the six programs the
  searches added, one is a new cell (the two-field attention); the other five are algebraic
  variants of forms it had, and two of those are the same program up to a temporary's name. It
  grows; it does not yet merge what is the same algorithm.

### The next step

**Make the floating-point bound a theorem the pipeline produces automatically, then search
under it.** Concretely:

1. A rounding model in Lean (the standard model per operation with exp's error as a parameter,
   or FloatLib's) and, per candidate, a generated statement "the float32 kernel's output is
   within B(x) of the real one", with B proposed by the model and checked by Lean. Control: get
   TorchLean's online-softmax bound back with no hand proof; then Welford's bound, independent
   of the data's mean, against the sum of squares', which grows with mean²/variance (the
   classification above, made a theorem).
2. Extend the IR with a conditional and element-level temporaries, and target what has no
   floating-point theorem today: FlashAttention-4's conditional rescaling (rescale only when the
   maximum grows by more than τ) for a bound parametric in τ and the block size, and variants a
   model can propose but cannot recall the proof of (power-of-two shifts that make rescaling
   exact in floating point, rescaling every k blocks, accumulating in lower precision).
3. Search with "certified error at most ε" as the constraint and the time on the RTX 4070 as
   the fitness, on Linux so ttsem checks every kernel.

Why this one rather than more operators: it is the step the 2026 work left to hand proofs
(TorchLean says its bound was proved by hand because the automatic tactic did not find the
invariant); it turns the search from recall into discovery, since a certified bound for a new
policy is in no training set; the control shows that on anything published the model answers
from memory, so only a target with no published answer can show discovery; it needs a CPU for
Lean and the one GPU there is; and it builds on everything here. A first result in two to four
weeks of runs is plausible: the bounds of the five forms already proved exact, then the
τ-parametric theorem. The risk is that the model cannot write the inequality proofs; the
fallback is a decision procedure for the positive-sum case (Olver-style relative precision,
where budgets add), which makes most of the proof mechanical.

Considered and ranked lower: new operators of 2024-26 without a fused form (Selective
Attention, Multi-Token Attention) are the higher payoff but need 2D tiling first and may admit no
constant-state form at all (then the result is an impossibility proof); a benchmark of
certified liftings across 30-50 reductions is the safest publication but a weaker headline.

What it would cost at scale: a proposal costs about $0.017 at list price (216 calls over the two
controls, $3.68) and a proof $0.04-0.35, so a campaign of 5 problems x 10 seeds x 500 proposals
is about $425 of model calls, or several days of a local 8B model on the 4070; Lean and the GPU
take seconds per candidate and are not the bottleneck.
