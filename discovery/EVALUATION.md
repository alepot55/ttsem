# An honest evaluation

Five evaluations: the oracle plan of the evening of 29 Nov (first), the plan of 29 Nov 2026, the gap
plan of the evening of 28 Nov (corrected where the plan of 29 Nov showed it wrong), the floating-
point session of the branch `discovery-fp` they continue, and the prototype of PR 12 they build on
(below, unchanged).

## The oracle plan (29 Nov 2026, evening)

A second plan of the same evening, given from outside: the two checks of the afternoon do not show
that the loop finds from the data (answer 5 of the next section, corrected); replace the float32
adversary by the exact first-order oracle, so that the discovery has an exact target. Its numbers
and its closed form for the softmax came from scripts outside this repository and were measured
again here first. The prover's model could not run. The cause first written here ("the account's
usage credits ran out") was incomplete (corrected on the night of 29–30 Nov): the account is not the
one the desktop app uses. The CLI that runs the provers is logged in to another account (†, the
session's logs), and from about 12:55 UTC the API refuses `claude-fable-5-2` to it (HTTP 429,
`model_requires_usage_credits`: its window `seven_day_overage_included` at 101%, rejected, and its
overage without usage credits, `out_of_credits`; it resets on 3 Dec at 19:00 UTC; a probe at 19:50
UTC said the same and cost nothing, †, the session's console). The repo has no spend cap
(`results/m6/spend.json` is a ledger). So T0 and the model's side of T3 wait; no prover ran. The
parts that need no model were done by hand that night (the log is `NOTTE.md`): T2's proofs of the
softmax, Welford's closed-form first-order bound (proved), T2.2's statements, T2.3a and T2.3b's
theorems (T2.3c stated), T3's data and baselines for the kernel and the split-KV
combine, and the answers below marked so. Results under `results/o0`–`results/o4`. On 30 Nov the
CLI was logged in again, to an account with usage credits and without Fable 5.2: the model is now
`claude-opus-5-5`, a parameter (`DISCOVERY_MODEL`) written in every record beside its cost; T0 ran
(answer 1) and the statements the night left went to the provers (the log is `GIORNO.md`).

1. **Without a table, does the proposer write G and the centred form?** Yes, for the model it ran
   with: on 30 Nov, `claude-opus-5-5` (the runs of 29 Nov with Fable 5.2 are not the comparison;
   the reference is this model's `base` arm, and the conclusions hold for this model only, as every
   record says). 24 runs, three per condition, $4.35 (`results/o0/`). The softmax: `base` and
   `shuffled` write G (`W11top`) in their first `check` in 3 runs of 3 (`W11top*u + (D + 2*d)*u +
   (d+1)*ue` and close variants); `notable` (no table, no `check`) writes it in 11 of its 12
   candidates; `blind` (the atoms' names hidden) never in its first `check` (`D*u + ue + d*(3*u +
   ue) + Ltop*u`, `(D + 3*d)*u + (d+1)*ue`, `D*u + ue + 2*d*u + d*ue`) but in 9 of its 12 candidates,
   after the table. The attention: the centred form (`X1top1out` with `V11out`) is in the first
   `check` of `base` in 3 runs of 3 and of `shuffled` in 2 of 3; `notable` writes it without data in
   11 of 12 candidates; `blind` never (0 of 12 candidates; first checks `(D + d + 2)*u*Lout + (d +
   1)*ue*Lout`, `(D + d + 2)*u*W22wav + 2*ue*W22wav`, `(D + 2*d + 3)*u*V12zero`). So, for this model,
   G and the centred form come from what the model knows, not from the table; with the names
   hidden it finds the softmax's G from the data, never the attention's centred form. The ablation
   (`ablate.py`: the syntax example replaced by placeholders; no table and no `check`; the atoms'
   values shuffled across rows; blind atoms A01–A23 and A01–A52) first makes one minimal call and
   stops at once if the CLI refuses (a window paid from usage credits is not a refusal; a run
   refused midway is recorded, so that its cost reaches the ledger).
2. **Does the oracle equal the direct evaluation, and to what error?** Yes, to second order. In the
   rounding model, for a fixed input, blocking and tree, a fixed order inside the blocks and, for
   the kernel, a fixed rescale schedule, the error is linear in the δ at first order, so its largest
   value is Σ_k |s_k|·unit_k, the s_k by reverse mode (`oracle.py`); the model's largest is the
   maximum over those choices (over merge trees an interval dynamic program takes it). On 43 cases
   (the 11 programs of the library and the three hand models: N3's fold; the kernel with
   `fadd_reduce`'s order, the polynomial's positions and the last block visited first, on four rows,
   two of them rescaling, one with the carried sum in lane 0 and one with it added outside; and the
   attention with one shared exp) an mpmath run with δ_k = unit_k·sign(s_k) reaches it to
   |direct/oracle − 1| ≤ 5·10⁻⁷ (softmax), 3·10⁻⁶ (attention), 6·10⁻⁸ (fold), 9·10⁻⁸ (kernel),
   8·10⁻⁵ (the variance at level 1,000) at u = 2⁻²⁴, and ≤ 7·10⁻¹¹ at u = 2⁻⁴⁴: the gap shrinks as
   u, so it is the second order (`results/o1/validation.json`). The plan's own test, 10⁻⁶ at u =
   2⁻²⁴, is missed by 16 of the 43 cases (7 of the 12 attention cases and the 9 of Welford's three
   programs), whose second-order terms are larger there; the check was made in the limit instead.
   The night of 29–30 Nov measured why (`results/o1/misses.json`): in all 36 tree cases the gap
   falls exactly as u from 2⁻²⁴ to 2⁻⁴⁴ (slope 1.000), so it is the second order and nothing else;
   the test asks a second-order coefficient of at most 16.8 relative to the first order. The 7
   attention cases that miss exceed it because their second order is larger (16.8–44.9 times their
   first order against 8.6–13.0 for the 5 that pass, the division's cross terms; their first order,
   8.5–42 u, is no smaller than the passes', 5.9–33 u); Welford's 9 because their first order is
   small next to the level's second order (21–23 at level 5, 255–552 at 100, 1,122–1,198 at 1,000);
   the unstable sum of squares passes (2.3–2.8) because its first order is huge. The threshold is wrong, not the check or the oracle; the right test is
   the limit (the slope), or a threshold proportional to u. **Changed after seeing the data**
   (decided on 30 Nov, declared here and in `results/o1/slope.json`): T1's test is now the slope-1
   test, the least-squares slope of log₂|direct/oracle − 1| against log₂ u over u = 2⁻²⁴, 2⁻²⁹,
   2⁻³⁴, 2⁻³⁹ and 2⁻⁴⁴ within 0.05 of 1 (a wrong first order leaves a gap that does not vanish,
   slope 0); the reason is the one above, the gap is the second order; the change, the tolerance
   and the units were fixed after the 16 misses. All 43 cases pass (slopes 0.9999–1.0014; the
   gaps at 2⁻²⁴ and 2⁻⁴⁴ equal the validation file's on every case); the 16 that miss the old
   threshold stay listed with both verdicts (`t1slope.py`).
   The plan's closed form for the online softmax, u·G + u·Σ p_i(a_i + 2d_i) + ue·(1 + Σ p_i·d_i),
   and mine for Welford and for the attention with one shared exp equal the oracle to 7·10⁻¹⁶; on
   perfect trees the oracle is T2's face (4·10⁻¹⁶); the interval dynamic program's tree reaches the
   largest oracle among all trees on 6 and 7 blocks. The kernel's oracle is at least the float32
   emulator's error on the review's rows (611.5 against 607.0 u, 1,068 against 668 u, 1,786 against
   1,459 u; †).
3. **Is the softmax's exact first order for every tree proved, above and below?** Yes, by hand on
   the night of 29–30 Nov, no model: both statements proved and judged by the repo's judge (axioms
   propext, Classical.choice, Quot.sound; `results/o2/FO-softmax-{lower,upper}-proof.lean`, 353 and
   1,675 lines; the lower face through the run that rounds everything up, every element's factor
   with its block's depth; the upper bound from below by an invariant for every constant c, from
   above with a weight built by `Tree.eval`). Before that night: the statements
   are generated and compile (`results/o2/FO-softmax-{upper,lower}-statements.lean`): above,
   |log Ẑ − log Z| ≤ u·G + u·D + (2u + ue)·PW + ue + a second-order rest and the subnormal term
   4n(d + 2)(η + ηe), PW = Σ p_i·d_i, for every merge tree under version 4's hypotheses; below, on
   blocks of exactly 2^D, an admissible run reaching u·G + (D + 2·PW)(u − u²) + (1 + PW)(ue − ue²),
   for every merge tree. On 162 checked runs the upper bound holds (1.0000–1.0001 times the oracle at
   u = 2⁻²⁴, 1.39–4.29 at u = 2⁻⁸, ue = u in the check) and the lower face is reached
   (`results/o2/check.json`); a check on chosen runs, not a proof, until the proofs above.
4. **With blind atoms and exact data, does the loop find the closed forms of the softmax and the
   attention? Does the mechanical baseline get there alone?** The loop was not run (the CLI is
   refused the model, above). The
   mechanical baseline, with no model (`odisc.py`, 360 rows per target with block sizes that are not
   powers of two and a sequential in-block tree, so that Σ p_i a_i differs from D): for the softmax
   a sparse least-squares fit on the atoms of grammar version 2 returns S_u = G + Σ p_i a_i + 2·Σ
   p_i d_i and S_ue = 1 + Σ p_i d_i exactly (residual 2·10⁻¹⁵ on every row). That checks the plan's
   form on the grid; it is not a discovery: grammar version 2 was written after the form was known
   and holds each of its terms as an atom (G among them), the very fault answer 5 below finds in the
   afternoon's grammar. For the attention (the hand model with one shared exp) the exact first order
   is not in the span (residual 7.1): it has signed partial sums over subtrees, which the grammar
   does not generate; the path-weighted centred form, its bound by the triangle inequality, is
   1.00–3.87 times it on u (median 1.003) and 1.00–8.00 on ue (median 2.22, on the 268 rows where
   the ue part does not vanish). The tightest covering combination of the grammar's atoms on the
   same rows, a linear program whose optimum its dual certifies (min t with S ≤ A·x ≤ t·S, x ≥ 0:
   the plan's fitness), is 1.68 times the oracle at worst on u (median 1.01) and 1.95 on ue (median
   1.59). For Welford it is not in the span either (residual 3.2); the tightest covering combination
   is 1.60 times the oracle at worst (median 1.13; a nonnegative least-squares fit scaled to cover
   the rows, 1.74). These covers hold on the grid's rows only, not for every input
   (`results/o3/*-baseline.json`). So the baseline does not reach the attention's or Welford's
   closed form: the grammar does not generate their terms, and its best combination stays 1.60–1.95
   times above the exact first order somewhere on the grid. What it lacks, measured on the night of
   29–30 Nov (`results/o3/extra-atoms.json`, `odisc_kc.py`): the closed forms' terms that version 2
   does not have, offered one at a time to the same linear program, each time the one that lowers
   its certified optimum most. The attention's u: the signed partial sums of p·v at the in-block
   nodes (1.676 → 1.134), over the merges' sides (1.083), the distance to each block's own maximum
   (1.055), the sides' subtractions |Σc|·(m_v − m_side) (1.000); its ue: one atom, |Σ_side p(v − o)|
   (1.950 → 1.000). Welford's u: the block's sum of x weighted by |mean_b − mean| (1.598 → 1.112),
   |Δ_v|·n_R·|mean_v − mean| (1.079), the division by n_b (1.042), the merges' q_v (1.015), the
   in-block sum of squares (1.010). The common thread is what a proponent must invent: sums with
   their sign over subtrees (the attention) and the blocks' own means instead of the row's
   (Welford). T3's other targets, the same night: the kernel (384 rows) and the split-KV combine
   (252 rows), their closed forms equal to the oracle (4·10⁻¹⁴, 1.3·10⁻⁹); on version 2's atoms the
   certified optimum is 34.2 (the kernel's u) and 3,001 (the combine's u), because every version 2
   atom is invariant under a shift of the logits while p = fl(m·c), L·c and the final sum see their
   level; with the closed forms' atoms (the level through the running maxima, the distance to the
   running maximum, the rescales, the masses by position; |top|, E|z|, |lse|, lse − top) the fits
   are exact (the kernel's ueP aside: the sparse fit leaves 9·10⁻⁷ there, the two masses by position
   adding to 1) and the optimum 1.000.
5. **Welford and the kernel: closed form found and proved, and its tightness against the oracle?**
   Welford's first order is found in closed form, by a derivation (each node's adjoint is
   2(n_v/n)(mean_v − mean) for its mean and 1/n for its sum of squares, as the merge is exact and
   associative), equal to the oracle to 7·10⁻¹⁶; not found by a loop, and not proved as an equality (an upper bound of
   its shape is proved, below). On the night of
   29–30 Nov (`results/o2/FO-welford-*`): the loop's bound B₁ is exactly 6(D + 2)/(D + 4) times the
   oracle on one block (4.50 at D = 4, 4.91 at D = 7; neither has a level part there), and at depth
   ≥ 1 its variance part stays 3.7–10.5 times the oracle's while its level term
   2d(2d + 1)(D + d + 2)·u·Rng·Labs makes the jump: the exact first order sees the level only
   through |mean_v − mean| of each block and subtree (the 17,088 is a row whose two blocks have the
   same mean, so the exact level part is 0). A bound in the closed form's shape,
   u·[(max(D, 2) + 2d + 4)·Var + (2(D + 1)·Labs·MDb + (2·Labs + 6·Rng)·MDi)/n] plus the proved
   statement's rests (MDb, MDi the blocks' and merges' n_v·|mean_v − mean|), is, at first order (without its rests), 1.000–1.244 times
   the oracle on the 44 rows with a first order and at least 1 on 300 random blockings and trees;
   stated in Lean and **proved by hand on the night of 29–30 Nov, judge ok** (`results/o2/FO-welford-proof.lean`,
   `FO-welford-judge.json`: 2824 lines, axioms propext, Classical.choice, Quot.sound): an invariant for every centre c, as for the
   softmax (the exact identities, the merge and block steps and their rounding bounds), the mean's
   error along the tree (2(D + 1 + 8k)·u·V + 12(k + 1)·η·(1 + V) at depth k), the sum of squares in
   closed form on a block and on a merge with its second order fitted, per element, into a rest
   R2(k) = (16(D + 3)² + 1500k(D + k + 2))·u²V² + (4 + 20k + 30k²)·η·(1 + V²) along the tree, and
   the last step within the statement's rests. On the way the route had a hole: `wq_local`'s
   hypothesis 0 ≤ qL + qR, which the model does not give (a computed q can be −η), mended by
   `wq_local_abs`. The kernel's first order, the same night, in
   closed form, derived from the model and equal to the oracle to 1.5·10⁻¹² on the 216 sheet rows
   and 4.4·10⁻¹⁴ on 40 random ones (`results/o2/T5-kernel-closed.json`): the level through
   p = fl(m·c) at the running maxima, the exponents' distance to the running maximum, the
   additions' masses (the carried sum's N/8 + 3 per block in lane 0, one in the variant), the
   rescales; not proved in this form. Against the
   oracle, the bounds proved so far: the kernel's theorem is 1.25–1.36 times it on the level-0 sink
   rows at τ₂ = 0 (1.25–1.39 at τ₂ = 8), n = 4,096 to 131,072, hardware exp2, and 1.15–1.24 at level
   400 or with the polynomial where its hypotheses hold (`results/o4/fa4-sheet.json`), and its
   version tightened by hand on the night of 29–30 Nov 1.02–1.05 times it on every sink row where
   its hypotheses hold (answer 6; `results/o2/T23-kernel-check.json`); the loop's
   Welford bound is 4.50–4.91 times the model's largest first-order error on one block, 7.5–17,088
   times at depth 1 and up to 2,289 at depth 5 (`results/t4/welford-model-ratio.json`).
6. **FlashAttention-4's sheet** (`fa4sheet.py`, `results/o4/fa4-sheet.json`; first order, on three
   built rows, which are a lower end of the worst case over inputs, not the worst case): at level 0
   the sink row (one key carrying the mass in the block visited first) reaches 611, 1,219, 2,435,
   4,867, 9,731 and 19,459 u at n = 4,096, 8,192, …, 131,072 with every exp2 on the hardware, about
   19 u per block of 128, the carried sum's additions in `fadd_reduce`; at level 400 the logits'
   level adds about 800 u (1,411 to 20,259 u). The kernel's theorem certifies 829 to 24,265 u on the
   level-0 rows at τ₂ = 0 (848 to 24,284 u at τ₂ = 8; its hypotheses hold at every n with the
   hardware's exp2 and only at n = 4,096 with the polynomial): the oracle reaches 0.72–0.84 of it.
   Tightened by hand on the night of 29–30 Nov, each step proved and judged (`results/o2/T23-*`,
   `T7-*`): ueE out of the depth hypothesis (T2.3a; the polynomial's rows at every n), 64/63 in
   place of 9/8 and the rescales' 3k in place of 2·blocks (the proof's slack had no other use), and
   the logits' level through the running maxima only (`lvlm`, the larger of |m·c·ln 2| for the
   first block's maximum and the row's, in place of the largest |logit|): on the 48 sink rows where
   its hypotheses hold it certifies 624 to 22,091 u, and the oracle reaches 0.954–0.984 of it (on the
   same rows the bound of T2.3a, the kernel's theorem without ueE in its depth hypothesis: 829 to
   26,767 u, 0.72–0.87; the kernel's theorem itself holds on 28 of them, 829 to 25,116 u); on the level-0 rows at τ₂ = 0
   with the hardware's exp2, 624 to 19,771 u against 829 to 24,265 u, the oracle 0.980–0.984 of it
   instead of 0.74–0.80. Off the sink row these theorems stay loose:
   2.0–4.3 times the oracle on the `equal` rows (the variant's 1.75–7.3) and 38–1,765 times on the
   `rising` rows, whose mass arrives with the last block visited (the variant's 19–958). The bound
   charges every block at full weight where the exact first order weights each block by the mass
   it brings to the end. Split into its terms (`results/o2/T7-kernel-terms.json`), on the `rising`
   rows the carried sum's D·blocks·u is 23–55% of the bound (the variant's blocks·u, 1.5–6%), the
   level 2u·lvlm 14–33% (the variant's 17–68%: the block visited first has its maximum
   (blocks − 1)·8.5·ln 2 below the row's), the rescales 3k·u + k·ueR up to 18.5% (35%), the
   polynomial's unweighted ueE up to 57% (73%); with the carried term taken out the bound is still
   17–910 times the oracle (the variant's 18–913). On the `equal` rows the upper ends come from the
   polynomial's unweighted ueE (71% of the bound, the variant's 97%, at n = 4,096), which T2.3c
   weights by the mass on its positions: 1.64–2.01 times the oracle on the lane's `equal` rows
   (T2.3c is stated for the lane kernel only; the variant has no weighted statement). The
   next step for the `rising` rows is a theorem that weights the carried sum, the level, the
   rescales and ueE by each block's final mass (the carried mass alone would leave them 17–913
   times the oracle); not attempted (it needs per-element exponents in the kernel's invariant, as
   T2.2's proof needed for the attention).
   **The best variant: the carried sum added once after the block's reduction**, 53 to 1,045 u at
   level 0 with the hardware's exp2, 11.5 to 18.6 times less; with the kernel's default polynomial
   (frequency 16) 1,516 to 2,508 u against 2,074 to 20,922 u, 1.4 to 8.3 times less. Its cost: the
   same operations (4,095 additions at 32 blocks either way), only the carried sum's chain changes,
   one dependent addition per block instead of N/8 + 3 = 19; first order. Proved by hand the same
   night (T2.3b; its depth hypothesis is written with D + 3, which at FA4's shape, depth 18 for the
   variant's block tree against 19 for the kernel's with the carried sum, is the kernel's own;
   accepted on 30 Nov as a declared hypothesis and tested where it is not the kernel's: blocks of 96
   added pairwise, both trees of depth 7, 10 per block against 9, so the variant's theorem reaches
   20,971 blocks at u = 2⁻²⁴ against the kernel's 23,301; at u = 2⁻¹⁶, rows of 81 to 91 blocks, the
   run that reaches the first-order oracle stays under the variant's proved bound on all 24 variant
   rows, the 18 outside its hypothesis included, so on these runs D + 3 costs reach only, as a
   proof's budget would; one run per row, not the worst case: `vdepth.py`,
   `results/o2/T23-variant-depth.json`) and
   tightened the same way: it certifies 56 to 1,081 u on the level-0 sink rows with the hardware's
   exp2, of which the oracle reaches 0.95–0.98 at τ₂ = 0 and down to 0.73 at τ₂ = 8 and n = 4,096,
   where the threshold's term 3u·τ₂·ln 2 weighs on a small first order (0.73–0.98 over its 48
   sink rows). The polynomial adds its 1,471 u when
   the key sits on one of its positions; the threshold barely matters to these rows (the sink and
   equal rows never rescale; rows rising past it stay under 80 u at any τ).

| step | outcome | evidence |
|---|---|---|
| T0 the ablation | run on 30 Nov with `claude-opus-5-5` (the CLI's account has no Fable 5.2; the model is a parameter in every record, the reference this model's base arm): 24 runs, 3 per condition, $4.35. G and the centred form come from what the model knows: `notable` writes them without data (11 of 12 candidates each), `blind` finds the softmax's G after the table (9 of 12 candidates, never in its first `check`) and never the attention's centred form | `ablate.py`, `results/o0/`, `tests/test_night.py` |
| T1 the oracle | reverse mode over the IR and the hand models; validated in the limit on 43 cases; the plan's 10⁻⁶ at u = 2⁻²⁴ missed by 16, all pure second order (slope 1.000 to 2⁻⁴⁴), replaced on 30 Nov, after seeing the data, by the slope-1 test (\|slope − 1\| ≤ 0.05 over five units): 43 of 43 pass (slopes 0.9999–1.0014), the 16 kept with both verdicts; closed forms, the kernel's too (exact to 1.5·10⁻¹²); the max over trees by an interval DP | `oracle.py`, `kclosed.py`, `misses.py`, `t1slope.py`, `results/o1/`, `results/o2/T5-kernel-closed.json` |
| T2 the first order in Lean | by hand on the night of 29–30 Nov, each proof judged ok: T2.1, the softmax's first order for every tree, above and below, proved; T2.3a (the kernel without ueE in its depth hypothesis) and T2.3b (the carried-sum variant, depth hypothesis with D + 3) proved, and both tightened (64/63, 3k, the level of the running maxima) and proved; T2.2 (the attention's path-weighted centred form) stated, compiling, checked on 162 runs, not proved: its proof by hand reached the per-element invariant (proved), the statement's functionals rewritten as sums over the keys, and the pieces of the last step (proved); what is left is `final2B`, the assembly of the bound from the per-element invariant, first and second order together, with the functionals rewritten relative to the row's max (`results/o2/FO-attention-partial.lean`); T2.3c (ueE weighted by the polynomial's mass) stated over a model with a flag per score, compiling, checked against the sheet's oracle (it holds on every row where its hypotheses do; on the `equal` rows with the polynomial 1.64–2.01 times the oracle instead of 2.14–4.32), not proved; Welford's closed-form bound proved by hand, judge ok (`FO-welford-proof.lean`) | `firstorder.py`, `firstorder_att.py`, `kfold.py`, `welfordfo.py`, `results/o2/` |
| T3 the discovery | the oracle's data (360 rows each for the softmax, the attention and Welford; 384 for the kernel and 252 for the split-KV combine, night of 29–30 Nov), grammar version 2 (written after the softmax's form was known), the mechanical baseline with the tightest covering combination (a linear program with its dual certificate): version 2 lacks the logits' level for the kernel and the combine (34.2, 3,001; exact with their closed forms' atoms); the atoms that bring the attention to 1.000 (4 for u, 1 for ue) and Welford to 1.010 (5); the loop not run | `odisc.py`, `odisc_kc.py`, `results/o3/` |
| T4 the sheet | 216 configurations, first order, three built rows; certified where the kernels' theorems apply: the sink row to 0.954–0.984 of the tightened bound, the carried-sum variant (proved) to 0.95–0.98 at level 0 and τ₂ = 0 (0.73–0.98 over its sink rows); the variant costs the same operations | `fa4sheet.py`, `kcheck.py`, `results/o4/`, `results/o2/T23-kernel-check.json` |
| T5 the texts | answer 5 of the next section corrected, the falsifier stated first on Welford, the kernel theorem's limit in n; on the night of 29–30 Nov the cause of T0's block corrected here and in the diary, and every answer brought to the night's results | this file, `DIARY.md`, `NOTTE.md` |

Limits: the oracle is first order (the second order is measured, not bounded, except where a theorem
covers it); it ignores the absolute errors η, ηe of subnormal results; it fixes the order inside the
blocks and the kernel's schedule; the kernel's model takes the hardware's exp2 as one relative error
(not bit for bit) and keeps the polynomial's error apart, a finer model than KFold's single ueE; the
sheet's rows are built, not searched for; the covers of T3 hold on the rows they were fitted on
(360; 268 for the attention's ue), not for every input.

## The plan of 29 Nov 2026 (branch `discovery-fp`)

An outside check of the branch at `3a4f372` (five readings†, each attacked by a second reader)
found the gap theorem sound and four things to fix: "FlashAttention-4's loop" is not the public
kernel; the adversary was weak; the literature is further on than N0 said; the sandboxes were
open to each other. Its plan: T0 the judge, T1 a constructive adversary and every table again, T2
the complete lower face, T3 the kernel's own model, T4 the machine finds the functional, T5 the
texts, T6 shared lemmas and a replay. Every number below is in a file under `results/t0`–`results/t6`
or in the code, or carries a dagger (†); the plan's own numbers came from emulations outside this
repository and were measured again here first, except the tightness of the review's hand-built
rows (†).

### The answers the plan asked for

1. **Does a bound hold for the kernel's order of summation?** N3's does not: a row built against it
   reaches 607 u where N3's bound is 292 u (the carried sum meets 19 additions per block of 128, not
   one). The kernel's own model, read from the source, has a proved bound that does, with the order
   of summation as D·(blocks)·u: on that row 1,248 u with every exp2 on the hardware (ueE = 4u;
   tightness 2.06) and 2,898 u (4.77) with the kernel's default polynomial positions (frequency 16,
   ueE = 1,471 u), under `small F`, u(τ₂ + max|logit| + 1) ≤ 1/16, (blocks·(D + 2) + 2)(u + ueE +
   ueR) ≤ 1/16 and n·e^(2τ₂ + 1)(η + ηe) ≤ u. With the polynomial's ueE = 1,471 u and D = 19 the
   last hypothesis admits at most 33 blocks of 128 (n ≤ 4,224†): beyond that the theorem says
   nothing (the oracle plan's T2.3 is to take ueE out of it).
2. **Is the logits' level term proved?** Yes: (9/8)·2u·max|logit| in the kernel's theorem (the
   residuals of fl(m·c) of two references); 668 u at level 400 against 1,710 u (2.56, every exp2 on
   the hardware), where N3's bound stays at 297 u at every level.
3. **Does the bound with K hold?** Yes, as the plan wrote it, for the open schedule (may rescale at
   any block, must past τ): the error of the log of the normalizer (the logits and their maximum
   exact) is at most u·G + n·u² + 2u·τ + ((17/16)(D + d) + 3K + 3)·u + (17/16)(K + 1)·ue, under
   `small F` (float32 and bfloat16, not float16), u·τ ≤ 1/16, n·e^τ(η + ηe) ≤ u and (blocks + D)(u +
   ue + ul) ≤ 1/16. Under FlashAttention-4's rule K ≤ min(d, Δ/τ), Δ the row's maximum less the
   first block's; the threshold's part 2u·τ + K(3u + (17/16)·ue) is then smallest at τ* = sqrt((3u +
   (17/16)·ue)·Δ/(2u)) (sqrt(3.625·Δ) in float32 with numpy's exp, ue = 4u) while Δ ≲ 0.9·d²†, and
   at τ = 0 beyond (at Δ = 1000 and d = 31: 224.75 u, against 240.8 u at τ* and 235.8 u at 8·ln 2).
   FlashAttention-4's 8·ln 2 is τ* at Δ ≈ 8.5.
4. **Is the lower face closed?** Yes: every tree reaches u·G; perfect trees with blocks of exactly
   2^D reach u·G + (D + 2d)·u + (d + 1)·ue less second-order terms (a = b = 1), so the ratio of the
   proved bound (B_GAP) to the proved face is 1.05–1.13 in the model (float32, ue = 4u, D = 6–8, d =
   0–6). In the variant where exp(0) = 1 and a product by 1 are exact, rows whose block maxima rise
   reach u·G + (D + d)·u + w·(ue + d·(u + ue)), the same face as w → 1 (w the first block's share of
   terms below its maximum); on every row the variant guarantees only u·G + (D + d)·u (ratio
   1.39–4.06).
5. **Did the loop find G, and Yang's form?** It wrote both, and Lean proved both, but the two checks
   do not show that the loop finds them from the data (corrected the evening of 29 Nov, after the
   oracle plan's §1, measured again here): the proposer's first `check` call, right after it read
   its four files, already held W11top·u in every softmax run and X1top1out and V11out in the three
   attention runs of `loop2` (`results/t4/transcripts/*proposer*`); the softmax table cannot tell G
   apart (with the depth terms alone, (D + 2d)·u + d·ue + 3n·u² at ue = 4u, no row exceeds the
   bound: B/error 1.23–13.14 over its 216 rows, `results/t4/softmax-table.csv`); and the grammar
   held the answers as atoms (W11top is G; X1top1out and V11out are the centred form, which the plan
   of 29 Nov named). The checks cannot tell what the model already knew (the weighted form is in an
   intermediate step of Blanchard, Higham and Higham; the centred one is Yang's) from what the
   method found. The ablation that would tell (the proposer with no table, with the table's atoms
   shuffled across rows, with blind atoms) waits for the prover's model (refused to the CLI's
   account; the cause corrected on the night of 29–30 Nov, first section). What happened: the
   isolated proposer put W11top·u (W11top = Σ p_i|x_i − max| = G, one unnamed atom among 23 of a
   grammar fixed beforehand) in every candidate of its first round. Against the plan's rule of no
   example, its prompt held one example of syntax, `(D + 2*d)*u + d*ue + 3*n*u^2`, with counts and
   rounding units and no data atom; its first candidates reuse those depth terms. Lean proved that
   the error of the log of the normalizer (the logits and their maximum exact) is at most 1.01·(D +
   2d)·u + 1.01·(d + 1)·ue + 1.01·u·G + 2u²·Σ p_i(max − x_i)² + 2n(d + 1)·ηe + 4n·η for every merge
   tree of non-empty blocks, under `small F` (float32 and bfloat16, not float16), n(η + ηe) ≤ u and
   (d + D + 1)(u + ue + ul) ≤ 1/16: tighter than the conjecture as instantiated by hand (B_GAP)
   wherever D + 2d + G < 100, every cell of the loop's grid. On perfect trees with blocks of exactly
   2^D (under `small F`) a run reaches half of its first-order part less (D + 2d)·u² + (d + 1)·ue² +
   n(η + ηe) (proved). On the loop's full attack grid (n = 256, 1,024 and 4,096; R = 4, 30 and 1000;
   both orders; blocks of 256) its worst tightness is 2.26 (2.06, 2.04 and 2.14 at R = 4, 30 and
   1000), B_GAP's 2.38: the plan's test of success (under 10 at every R, a lower face) is met, on a
   target whose answer was written. Yang's form, yes: the proposer wrote it in six of its eight
   attention candidates (the exp's and the subtraction's errors centred on the output, Σ p|v − o|
   and Σ p(m − s)|v − o|, the additions' errors not); the provers refuted the four of round 1 and
   three of round 2 (no η or ηe; no u² for the final division; no ue², as the shared exp's error
   moves the normalizer too; a constant 1 where |v − o| approaches 2V), and both proved round 2's
   second: (D + 2d + 1)·u·(Σ p|v| + |o|) + 2u·Σ p(m − s)|v − o| + 2(d + 1)·ue·Σ p|v − o| + 64n(D +
   2d + 2)·u²·max|v| + 8n·η(1 + max|v|) + 8n(d + 1)·ηe·max|v|, for every merge tree, with one exp
   per key shared by the normalizer and the numerator, scores in a range R with R·u ≤ 1/16, under
   `small F`, n(η + ηe) ≤ u and (d + D + 1)(u + ue + ul) ≤ 1/16 (70 and 71 minutes, $38.95 for
   both). On the loop's full grid its worst tightness is 1.93 (1.79, 1.69 and 1.74 at R = 4, 30 and
   1000; 1.93, 1.69 and 1.80 at n = 256, 1,024 and 4,096), where N6's bound, written by hand, has
   6.06 on the same grid (4.97, 4.83 and 4.89 by R). No lower face was asked: the loop has a
   lower-face template for the softmax only.
6. **The targets with no written answer.** The falsifier fires: on Welford, the only one run, the
   loop did not beat the bound written before it. Welford's variance, for every merge tree, under
   `small F` (float32 and bfloat16, not float16), n(η + ηe) ≤ u, n·u ≤ 1 and (d + D + 1)(u + ue +
   ul) ≤ 1/16: proved in the second round, 6(D + d + 2)·u·Var + 2d(2d + 1)(D + d + 2)·u·Rng·Labs +
   144(d + 1)³(D + d + 2)²·u²·Labs² + 8(n + d)²·η·(1 + Labs²) (Var the variance, Rng the range, Labs
   the largest |x|, d the tree's depth). It is not the first such bound: M3's of 28 Nov (a model's
   proposal, with the variance's atoms offered in its prompt) holds for every merge tree too, and is
   tighter: on the loop's full grid its worst tightness is 123 (5.88 at n = 256, 59.2 at 1,024, 123
   at 4,096) against the loop's 818 (12.6, 235, 818: the level term grows as d³ where M3's grows as
   d²); M6's (also a model's) gives 2,377. In the model the loop's first-order part is 4.50–4.91
   times what any run reaches on one block (rows of non-zero variance) and 7.5–17,088 times on
   perfect trees of depth 1 to 5 (`results/t4/welford-model-ratio.json`), so no lower face at half
   exists. The plan's success (tightness under 10 at every R and a lower face) is not met. The
   kernel's three terms were not given to the loop (they were written by hand before the loop and
   proved by Fable 5.2 in T3); the 2-norm and the streaming LSE were not run.
7. **Tightness with the constructive adversary, by R** (n = 4,096; G at R = 30 beside):

   | program and bound | order, block | R = 4 | R = 30 | R = 100 | R = 1000 | G | file |
   |---|---|---|---|---|---|---|---|
   | online softmax, B_GAP | left, 256 | 3.53 | 2.55 | 2.65 | 2.72 | 0.66 | `results/t1/softmax.json` |
   | online softmax, B_GAP | balanced, 256 | 3.35 | 2.53 | 2.45 | 2.33 | 0.66 | `results/t1/softmax.json` |
   | N3's fold, B_FA4, τ = 0 | left, 128 | 5.55 | 4.62 | 4.62 | 4.62 | 0.54 | `results/t1/fold.json` |
   | N3's fold, B_FA4, τ = 8 ln 2 | left, 128 | 12.74 | 6.47 | 6.29 | 6.34 | 0.005 | `results/t1/rescored.json`, `fold-fa4tau.json` |
   | attention, N6's bound | left, 256 | 9.87 | 7.06 | 7.10 | 6.79 | 0.66 | `results/t1/attention.json` |
   | attention, N6's bound | balanced, 256 | 7.10 | 5.95 | 5.94 | 5.68 | 0.66 | `results/t1/rescored.json`, `attention-balanced.json` |
   | Welford, M6's bound (a model's, 28 Nov) | left, 256 | 8,497 | 9,930 | 11,207 | 5,289 | — | `results/t1/welford.json` |
   | Welford, M6's bound (a model's, 28 Nov) | balanced, 256 | 2,890 | 3,354 | 4,632 | 2,207 | — | `results/t1/welford.json` |

   The softmax's worst rows have G ≈ 0.66 (0.70 balanced and 1.87 left at R = 4): the depth terms
   make them, not G. On N3's fold with the lag held near τ and every τ-scaled rounding on one side,
   the error goes from 17.0 u at τ = 0 and 24.1 u at τ = 1 to 37.6 u at τ = 16, 0.9–1.3 u per unit
   of τ (the review's 1–1.4 u†), inside the bound's 2u·τ; the worst rows at τ > 0 remain one heavy
   key with lag 0, 43–46 u (`results/t1/fold-tau.json`). At τ = 8 ln 2 the worst rows rescale at no
   R (rescales 0 in both runs), so B_FA4's rescale terms go unused throughout; at R = 4, the range
   below τ, the worst row (rising block maxima, G = 2.17) reaches 23.1 u against 294.3 u (12.74),
   and from R = 30 one heavy key with lag 0 reaches 45.1–46.4 u against 292.1 u (6.3–6.5). These two
   rows are the smaller of two runs of the adversary: the main tables' (ten sweeps; the fold's rows
   measured again, `rescored.json`, as its run stopped on a MemoryError before writing them) and one
   apart with three sweeps† (12.77, 6.66, 6.52, 6.52 and 7.12, 5.95, 6.27, 5.68).

### T0–T6

| step | outcome | evidence |
|---|---|---|
| T0 the judge | the ten proofs of N1–N6 judged again: 10/10, statements regenerated byte for byte, sha256 of statement and proof recorded; the sandbox closed (a random folder per attempt, every other one denied by name, both earlier roots denied, no shell: Lean through one MCP tool that refuses IO, `#eval`, `include_str`, elaborator code; transcripts kept and audited). Testing the closure found two holes before any prover ran: Claude Code's file rules read no negated class and match as path prefixes, and a bare `Write` let an agent write outside | `results/t0/` |
| T1 the adversary | constructed starts (the mass on the deepest paths, block maxima rising, the reference lagging near τ with its roundings tied on one side, G large) and every element's candidates tried at once (an ulp ladder up to 2^12 ulps, the arguments where numpy's exp errs most on the wanted side); the softmax's tightness from 8–15 to 2.3–3.5 | `results/t1/` |
| T2 the lower face | four lower faces proved (every tree; perfect trees with the depth terms; the exp(0) = 1 variant for every row and on rising rows); model ratio 1.05–1.13 | `results/t2/` |
| T3 the kernel | read from the source (`results/t3/fa4-source.json`) and emulated (`fa4kernel.py`): the review's numbers measured again (607 u, 93/344/668 u at levels 50/250/400, 1,459 u for a lagging heavy key, the polynomial's 1,471 u); the kernel's model proved with its three terms; N3's fold with an open schedule and K proved; the fold and its sum under version 5's hypotheses proved; the split-KV combine of finalized LSEs proved (after a refutation: the products' η); the attention under version 5's hypotheses proved with constant 5 (version 1's 3 refuted, version 2's 4 not proved; 88 minutes, 75 turns, $23.18; the other attempt stopped on an API error after 62 minutes) | `results/t3/` |
| T4 the loop | a grammar of moments fixed before any run (`grammar.py` version 1: 23 atoms for the softmax, 52 for the attention, 12 for the variance); a proposer given the program, the grammar, a data table and the history of its earlier candidates (and, against the plan's rule, one example of syntax with depth terms and no data atom), in a closed sandbox (its reads audited: none outside); a light attack, provers in parallel, then the full attack on what is proved and, for the softmax only, a lower face. First and second checks passed as defined (G, round 1; Yang's centred form, round 2), but neither shows discovery from the data: the functional was in the first `check` call, the table could not tell it apart, the base held it as an atom (answer 5); Welford proved for every tree, looser than M3's bound of 28 Nov; the CLI was refused the prover's model from about 12:55 UTC (the cause, corrected on the night of 29–30 Nov: the CLI's account is refused `claude-fable-5-2`, window `seven_day_overage_included` at 101%, reset 3 Dec 19:00 UTC), which stopped the softmax loop's round 2 | `results/t4/` |
| T5 the texts | the quantity named (the log of the normalizer, logits and maximum exact); N3 renamed and its "every schedule" corrected; domain hypotheses beside the claims; bfloat16 meets `small F` only; "the low formats" removed from the additions; the telescoping attributed to Yang (Lemma 2, in its proof) and TorchLean's module doc; ELSA and Tekriwal et al. cited; `ex2.approx` stated as not covered; tightness per R with G beside | this file, `README.md`, `SPLITKV.md`, `results/t5/` |
| T6 the replay | `replay.sh` (the Lean build and the five rejudge sets: review, after, gap, plan29, night) and `TRUSTED.md` (the definitions and hypotheses a reader must trust) written; the shared lemmas not extracted | `replay.sh`, `TRUSTED.md` |

New in T3, not in the review: the polynomial errs just below 0 (p(1)/2 − 1 = −8.5·10⁻⁵): a heavy
key whose exponent is the residual of fl(m·c), negative, on a polynomial position errs by 1,321 u
with the threshold at 0, rescaled and "at its reference". The threshold is not the only way a key
at the maximum loses its exact weight.

### The loop (T4)

The proposer (Claude Fable 5.2, like the provers), with a `check` tool that scores a candidate on
the data table, saw the program's text, the grammar, the table and the history of its earlier candidates; no
bound and no data functional, but, against the plan's rule of no example, one example of syntax,
`(D + 2*d)*u + d*ue + 3*n*u^2` (counts and rounding units only), whose depth terms its first
softmax candidates reuse; what the author expected went into the diary at 09:35 UTC, before the
loop was built, and into no prompt. It wrote up to four candidates per round (three in Welford's
round 2); each was parsed in the grammar, attacked on a light grid, sent to
two provers (Claude Fable 5.2, at most 3 hours each), and, once proved, attacked on the full grid (n
= 256, 1,024, 4,096; R = 4, 30, 1000; both orders; every template; both signs) and, for the softmax
only, given a lower face on perfect trees. What the provers said of a refuted candidate went back to the next round, in
their words.

| target | round | candidates | outcome | record |
|---|---|---|---|---|
| online softmax | 1 | 4 | one proved (24 minutes, $7.27), three refuted (no ue², no u²); lower face of the first-order part proved ($3.42; of the whole bound refuted, $0.63) | `results/t4/softmax-loop2.json`, `Disc-softmax-softmax-loop2-r1c2-lower-agent.json`, `Disc-softmax-softmax-loop2-r1c2-lower-whole-agent.json` |
| online softmax | 2 | 4 | none proved: all eight attempts stopped after about 20 minutes when the CLI was refused the model ($42.47); round 3's proposer could not run | `results/t4/softmax-loop2.json` |
| attention, one exp shared | 1 | 4 | all refuted (no η, ηe; no u² for the final division) | `results/t4/attention-loop2.json` |
| attention | 2 | 4 | one proved by both provers (70 and 71 minutes, $38.95), three refuted (no ue²; \|v − o\| approaches 2V); the loop stops | |
| Welford | 1 | 4 | all refuted (no η; u² at D = 0) | `results/t4/welford-loop2.json` |
| Welford | 2 | 3 | one proved (35 minutes, $11.53); one refuted (a cross term (D + 1)·u·Rng·Labs it lacks); one stopped when the CLI was refused the model; the loop stops | |

Against the falsifier ("the loop does not beat the hand-written bounds"), each bound on the loop's
full grid (blocks of 256; the tightness at each R is the best over n, at each n the best over R;
the fitness is the worst of these):

| bound | fitness | R = 4 | R = 30 | R = 1000 | n = 256 | n = 1,024 | n = 4,096 | record |
|---|---|---|---|---|---|---|---|---|
| online softmax, the loop's | 2.26 | 2.06 | 2.04 | 2.14 | 2.04 | 2.24 | 2.26 | `results/t4/softmax-loop2.json` |
| online softmax, B_GAP (by hand) | 2.38 | 2.24 | 2.22 | 2.34 | 2.22 | 2.37 | 2.38 | `results/t4/softmax-bgap-attack.json` |
| attention, the loop's | 1.93 | 1.79 | 1.69 | 1.74 | 1.93 | 1.69 | 1.80 | `results/t4/attention-loop2.json` |
| attention, N6's (by hand) | 6.06 | 4.97 | 4.83 | 4.89 | 4.83 | 5.04 | 6.06 | `results/t4/attention-n6-attack.json` |
| Welford, the loop's | 818 | 13.1 | 12.6 | 13.5 | 12.6 | 235 | 818 | `results/t4/welford-loop2-r2c1-attack.json` |
| Welford, M3's (a model's, 28 Nov) | 123 | 6.10 | 5.88 | 6.28 | 5.88 | 59.2 | 123 | `results/t4/welford-m3-attack.json` |
| Welford, M6's (a model's, 28 Nov) | 2,377 | 754 | 1,016 | 668 | 668 | 1,462 | 2,377 | `results/t4/welford-m6-attack.json` |

The falsifier does not fire on the softmax (2.26 against B_GAP's 2.38 on the same grid) nor on the
attention (1.93 against N6's 6.06 on the same grid). On Welford no bound was written by hand before the loop (the night of 29–30 Nov's closed-form bound
was, and is proved: answer 5): against
the bounds a model proposed on 28 Nov, the loop's is better than M6's and worse than M3's.

### Limits of the plan of 29 Nov

- The fold's IR construct (a block that reads the state) was not built: the fold statements are
  generated by `fa4.py` and `kfold.py`, not by `fp_export` from a program.
- The kernel's model takes the hardware's `ex2.approx` as an exp2 with a relative error; its level
  term uses the largest |logit| of any key, masked ones included; ueE is charged to every element.
- The theorems assume an exp of uniform relative error (numpy's); the repository's Triton kernel's
  `ex2.approx` of x·log2 e errs by up to 64 ulp, growing with |x|: it is not covered.
- The loop's lower face is asked on perfect trees of blocks of 2^D and of the first-order part only,
  and the loop has a template for the softmax only: none was asked of the attention's bound; for
  the variance the model's first-order worst case is computed instead (`welfordmodel.py`).
- From about 12:55 UTC the CLI was refused the prover's model (the cause, corrected on the night of 29–30 Nov: the CLI's account is refused `claude-fable-5-2`, window `seven_day_overage_included` at 101%, reset 3 Dec 19:00 UTC): the softmax loop's
  round 2 (eight attempts, $42.47) and Welford's round-2 candidate 2 stopped mid-proof, and the
  softmax loop's round-3 proposer could not run. No prover or proposer runs until that changes.
- T1's main run of the attention finished (`results/t1/attention.json`, 14 cells: 9.46 left and
  7.02 balanced at n = 16,384, R = 30); the fold's stopped at 14:33 UTC on a MemoryError, with the
  machine loaded by the parallel attacks, before writing its table (written in order): the cells it
  finished are measured again from their saved rows (`results/t1/rescored.json`; at n = 16,384
  with blocks of 256, 4.50), and the fold at τ = 8 ln 2 and the balanced attention by R also ran
  apart with three sweeps†.
- T6's shared lemmas were not extracted.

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
to 16,384 after climbs from rows built to make G large (29 Nov: those rows came from random moves;
with the constructive adversary of the plan of 29 Nov, 3.53, 2.55, 2.65 and 2.72
on the left fold and 3.35, 2.53, 2.45 and 2.33 on the balanced tree, blocks of 256, G = 0.66 at
R ≥ 30, and 2.10 to 3.34 over n = 256 to 16,384 at R = 30: `results/t1/softmax.json`). **What was already there:** TorchLean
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
threshold; an exp with its own error in a machine-checked proof of the max-shifted, blocked log-sum-exp
(TorchLean's proof, for the online softmax, has a correctly rounded exp; the Why3 proof of Bonnot
et al., FMCAD 2024, has an exp with its own error, but for the unshifted sequential log-sum-exp,
`results/n0/literature.json`; Yang's κ_e·u and ELSA's κu are on paper); proofs written by a model
with no human proof or feedback (the conjecture's text, its telescoping argument included, was in
the prompt of every N1–N6 prover; those ran in sandboxes open to each other and kept no
transcript, so whether a prover read another sandbox's file cannot be checked; from T0 on, a
closed sandbox with audited transcripts). Not "the low formats"
(29 Nov). On a fold with conditional rescaling after FlashAttention-4's rule, the logits exact and
an exp of libm grade (29 Nov: not FlashAttention-4's kernel, see the plan of 29 Nov), under
version 4's hypotheses (float32 meets them; 29 Nov: bfloat16 meets `small F` only, its depth
hypothesis on trees a few levels deep; float16 fails `small F` (η = 2⁻²⁵ > 2⁻¹⁰⁰)), the measured error did not grow with τ up
to 16 (29 Nov: the level of that adversary, whose worst rows had lag 0 up to τ = 8 and 9.4 at
τ = 16 with no τ-scaled rounding tied on one side; the constructive adversary's worst rows, one
heavy key with lag 0, stay flat at 43–46 u, and rows with the lag held near τ grow 0.9–1.3 u per
unit of τ, inside 2u·τ); its running sum is proved at most 2·n·e^τ, after the prover refuted a first version
that lacked u·τ ≤ 1/16; and its error bound u·G + 2u·τ + n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue,
d the number of blocks less one, is proved for every τ ≥ 0 and every blocking (29 Nov: not "every
schedule") with no hypothesis on u·τ: the bound charges the threshold 2u·τ, additively, as the
conjecture says. The gap theorem also holds, with constants 9/8, under weaker hypotheses
(version 5) that float16 meets up to n = 8,192 and bfloat16 on rows of at most 2,048 logits; and
the attention's bound takes the same form, with V·u·G beside S·u·G (proved for every merge tree;
tightness 49.4 at R = 1000 where version 4's is 1,348; 29 Nov: with the constructive adversary, 9.87,
7.06, 7.10 and 6.79 on the left fold and 7.10, 5.95, 5.94 and 5.68 on the balanced tree, where
49.4 was measured, at R = 4, 30, 100 and 1000: `results/t1/attention.json`, `rescored.json`,
`attention-balanced.json`).

### The milestones

| milestone | outcome | evidence |
|---|---|---|
| N0 literature | done: the p-weighted bound for the left fold is TorchLean's (Lean, by hand); every tree and a lagging reference are in no source read (the search asked about upper bounds, not a lower face). 29 Nov: the record cut Yang short; Yang has the telescoping (Lemma 2, in its proof), the level term u·|m_b| and, for the attention's output, a p-weighted term centred on the output (Theorem 1), for FlashAttention-2, on paper; ELSA and Tekriwal et al. added | `results/n0/literature.json`, `results/t5/literature-check.json` |
| N1 the theorem, the corollary | done: B_GAP proved for every blocking and merge tree; G ≤ ln n proved; the corollary u·ln n + … assembled from the two and judged | `results/n1/` |
| N2 the lower face, tightness | done: an admissible evaluation with error ≥ u·G proved (the data term is reached; whether B_GAP's constant 1 can be lowered is open); float32 tightness by R (n = 4,096) and by n | `results/n2/`, `results/n1/gap-attack.json`, `results/n1/f1/` |
| N3 a fold with conditional rescaling after FlashAttention-4's rule (29 Nov: not the kernel) | measured: error flat in τ ≤ 16 (F4 not observed; 29 Nov: an artifact of the adversary); the loop's statements generated (`FFold`, not yet an IR construct); sum ≤ 2·n·e^τ proved (version 2, after a refutation); the error bound u·G + 2u·τ + … proved for every τ ≥ 0 and every blocking (29 Nov: not "every schedule"; the open schedule is T3's `nd-k`); both under version 4's `small F` and depth hypothesis (not float16) | `results/n3/` |
| N4 the formats | done: version 5 (u, ue, ul ≤ 1/16 with no bound on η in `small F`, n(η + ηe) ≤ u kept, depth × rounding ≤ 1/4, constants 9/8) proved; with exp and log rounded to the format (ue = ul = 2u) its hypotheses hold for float16 up to n = 8,192 and d + D + 1 ≤ 102, for bfloat16 while d + D + 1 ≤ 12, so on rows of at most 2,048 logits; no bfloat16 or float16 run inside them exceeds it. 29 Nov: where the program computes no log, as N3's fold, ul = 0 and bfloat16 meets it while d + D + 1 ≤ 21 (1,024 logits in blocks of 128 inside, 4,096 outside) | `results/n4/`, `results/t3/formats-tau.json` |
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
| F2: tightness above 10 at every R from 4 to 1000 | no, at any n: at n = 4,096 it is 7.2 to 11.3 on rows that make G large, 8.4 at R = 30 on the range families. 29 Nov: 2.33 to 3.53 with the constructive adversary (`results/t1/softmax.json`) | `results/n2/gap-table.json`, `results/n1/gap-attack.json` |
| F3: the theorem already published for every tree and a lagging reference | no; for the left fold, yes (TorchLean; 29 Nov: and Yang's telescoping, on paper, for FlashAttention-2); ELSA states an every-scan bound without u·G | `results/n0/literature.json` |
| F4: in N3's fold (a fold with conditional rescaling after FlashAttention-4's rule, the logits exact, an exp of libm grade; 29 Nov: not the kernel) the error grows more than linearly in τ | not observed: 10 to 12 u for τ from 0 to 16; 28.7 u with no rescale (a lag of 34). 29 Nov: the level of that adversary, whose worst rows had lag 0 up to τ = 8 and 9.4 at τ = 16; with the lag held near τ and the τ-scaled roundings on one side, 17.0 u at τ = 0 to 37.6 u at τ = 16, 0.9–1.3 u per unit of τ, inside B_FA4's 2u·τ; at every τ > 0 the worst rows stay the one-heavy-key rows with lag 0 (43–46 u; at τ = 0, rising block maxima, 62.4 u), so no growth beyond linear (`results/t1/fold-tau.json`) | `results/n3/fa4-tau.json` |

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
- N3's fold (29 Nov: a fold after FlashAttention-4's rule, not its kernel) is modelled by a
  generated statement for this loop, not by a general construct of the IR, and its statements keep version 4's `small F` (not float16) and depth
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
