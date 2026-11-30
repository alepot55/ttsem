# Diary

What was run, on what, and what came out, negative results included. Newest entries last.
Where a later check showed an entry wrong, the entry is corrected in place and says so; the
review entry lists what changed and why.
Machine for every entry unless stated: Windows 11 laptop, Intel i7-13800H (20 threads), 32 GB,
NVIDIA RTX A1000 6GB Laptop GPU (Ampere, sm_86, 20 SMs, driver 596.58, CUDA 13.2); Python 3.13,
torch 2.14.1+cu126, triton-windows 3.8.0.post29; Lean v4.36.0 with Mathlib v4.36.0.

## 27 Nov 2026: environment

- **GPU, measured** (`do_bench`, float32 unless stated): a 3-stream add kernel over 64M elements
  moves 124.8 GB/s, `torch` copy 123.6 GB/s; a loop of `exp` plus one FMA reaches 512.6 G
  steps/s; `torch` matmul 4096³ gives 26.2 TFLOPS in fp16 and 4.4 TFLOPS in fp32. The first
  launch of a Triton kernel compiles in 4.8 s. `cost.A1000` uses these numbers.
- **Lean**: elan 4.4.0 installed in `C:\dev\tools\elan` (a path without spaces: the user
  profile's path has one); Mathlib v4.36.0's cache, 9,117 files and 7.1 GB, took 19 minutes
  over a network that dropped TLS handshakes (one file retried). A file importing
  `Mathlib.Analysis.SpecialFunctions.Exp` checks in 15.6 s, nearly all of it loading Mathlib.
- **LLM**: `claude -p` (Claude Code 2.1.322, `--model sonnet` resolves to claude-sonnet-5-5)
  with tools off, no MCP, no session saved: 44 s wall, 24 s of API time, for a two-character
  answer. The `--bare` mode would skip the start-up but needs an API key this machine does not
  have.
- **Downloads**: the torch wheel (2.6 GB) failed twice through `uv` (a truncated archive, a TLS
  handshake cut); `curl` with resume and retries got it.

## 27 Nov 2026: ttsem does not run on this laptop (negative)

`python -m ttsem.sanitize pytest tests/fixtures/agents/suite_no_mask.py` fails both tests with
`ttsem.mlir.NotGeneric` before executing anything. ttsem reads IR in MLIR's generic form; with
the Linux wheel it switches Triton's printer to that form by calling
`mlir::registerAsmPrinterCLOptions()` and `LLVMParseCommandLineOptions` inside `libtriton.so`
through ctypes. Triton's Windows build ships `libtriton.pyd`, whose export table holds two
symbols (`PyInit_libtriton` and one MLIR TypeID helper), so neither function can be reached, and
Triton's Python API offers no generic printing (`ir.module` has `str`, `str_nodebug`, `walk`).
Consequence: on this laptop the kernels are checked against torch on the GPU, not by ttsem;
the same code runs ttsem's checks on Linux. Ways out, none tried: a converter from the pretty
form for the TTIR subset the code generator emits; a Triton build that exports the two symbols;
WSL.

## 28 Nov 2026: what the research changed

Recorded in RESEARCH.md. In short: rediscovering the online softmax or FlashAttention's combine
with a Lean proof is no longer a result (TorchLean proved both forms over ℝ with a floating-point
bound; Opera, Neptune, Flashlight, EquiForge and tang derive the form automatically; OpenEvolve
and K-Search "rediscovered" it with LLMs). It stays as the pipeline's control experiment. Strassen
was dropped. Variance was added: Neptune's solver does not derive Welford's combine, and it is
the clean case where exactness over ℝ and floating point part ways.

## 28 Nov 2026: the semantics on the known forms

`evaluate(text, problem, seed=1)` on every seed and published form. Cell = (passes over memory,
state fields, float32 class). Errors are float32, normwise against a float64 reference on inputs
rounded to float32: rows of N = 2048 in blocks of 128 combined left to right, the median over
four rows per input family, the same rows for every program. Estimated time: 1,024 rows of
32,768 elements (attention: 1,024 queries, D = 64) on the A1000 model. The table was redone
after the review (below) with the four rows; the first version used one row per family.

| problem | form | cell | float32 error by input family | estimate |
|---|---|---|---|---|
| softmax | seed, 3 passes | (3, 2, stable) | normal 2.8e-8, large 5.9e-8, negative 4.7e-8, spread 6.0e-8 | 4,330 us |
| softmax | online | (2, 2, stable) | 6.0e-8, 5.9e-8, 4.7e-8, 6.0e-8 | 3,247 us |
| softmax | log-sum-exp (added later that day) | (2, 1, stable) | 8.2e-7, 4.7e-6, 7.3e-6, 4.3e-6 | 3,247 us |
| softmax | unshifted | (2, 1, nonfinite) | 7.8e-8, inf, inf, inf | 3,247 us |
| softmax | no rescale | rejected | wrong at N = 2: expected y=[0.9926, 0.0074], got [0.5, 0.0037] | |
| attention | seed, 3 passes | (3, 3, stable) | 1.7e-7, 1.5e-7, 2.1e-7, 3.2e-8 | 277,095 us |
| attention | online | (1, 3, stable) | 1.9e-7, 1.5e-7, 2.1e-7, 3.2e-8 | 138,547 us |
| variance | seed, 2 passes | (2, 3, stable) | normal 3.3e-8, offset 1.2e-4, tight 1.4e-6 | 2,165 us |
| variance | Welford | (1, 3, stable) | 1.3e-8, 3.4e-4, 2.0e-4 | 1,082 us |
| variance | sum of squares | (1, 3, inaccurate) | 6.5e-9, 2.4e+3, 1.0e+3 | 1,082 us |

What it shows:

- The exact tests reject the merge that forgets to rescale on the second input they try, and
  accept every form that is exact over ℝ, including the two that are not usable in floating
  point; those two are told apart by their class, not by the tests.
- Welford is one pass and `stable`, but on shifted data it is less accurate than the two-pass
  seed: 3 times on `offset` (mean 1e4, spread 0.1) and 140 times on `tight` (mean 100, spread
  0.001). The class threshold (1e-3) hides that; the record keeps the errors as numbers next to
  the class. (The first version of this entry said Welford "loses about three digits" on
  `offset`: that was one row's draw.)
- The log-sum-exp form is one to two digits less accurate than the online form on the
  adversarial families (4-7e-6 against about 6e-8), and still `stable`.
- bfloat16 everywhere (not what a kernel does: kernels accumulate in float32) breaks every form
  of variance on the shifted data, the stable ones included; it is reported, not used to rank.

## 28 Nov 2026: the kernels on the GPU

`codegen_triton.generate` turns every program into one Triton kernel: one program instance per
row, each pass a loop over blocks (the first block's summary is the state, every later block is
merged in), masked tails, no FMA contraction of the program's `+`, `-` and `*` (with it, the
one-pass variance of a single element came out nonzero, 9.3e+291 relative error against the
exact 0). Division, `exp`, `log` and `sqrt` are the GPU's approximate instructions, not numpy's
rounding: division within 2 ulp, `exp` from 2 ulp near zero to 64 at most, `sqrt` within 1 ulp
with subnormal inputs flushed, `log` within 1 ulp. (The kernels' headers said they round like
the numpy semantics until the review.) Every seed and known form compiles and matches the
float64 reference on lengths around the block (N = 1, 7, BLOCK ± 1, 3 BLOCK + 5, 20 BLOCK + 17;
N = 1 and 7 are lengths of the numpy tests too): worst error 7.2e-7. On the adversarial inputs
every kernel falls in the float32 class the numpy semantics gave it: unshifted softmax is
non-finite, the sum of squares is far off on shifted data, everything else is stable.

Times, `python -m discovery.gpu --problem P --program F --bench`, float32, one kernel at a time;
rows layout BLOCK 2048 with 16 warps, attention BLOCK 64 with 2 warps (each tuned on this GPU
only). Timed again after the review with the final method: three `triton.testing.do_bench`
calls, each after half a second of the kernel run back to back (an idle GPU sits at low clocks),
L2 flushed before every run; the median of the three medians and, in brackets, their range.
(The first timing was one `do_bench` call, whose warm-up is a number of runs estimated at idle
clocks, not 500 ms as this entry said; it read attention 6-26% high, and this entry's "every
number within 0.1%" held for the row kernels only.) Raw data:
`discovery/runs/kernels/bench-2026-11-28.json` (not versioned).

| problem, shape | multi-pass seed | one fewer pass | torch |
|---|---|---|---|
| softmax, 1024 x 4,096 | 0.317 ms (0.316-0.317) | online 0.330 (0.329-0.330), log-sum-exp 0.331 (0.331-0.331) | `torch.softmax` 0.281 (0.281-0.281) |
| softmax, 1024 x 32,768 | 4.175 (4.174-4.176) | online 3.238 (3.237-3.238), log-sum-exp 3.238 (3.238-3.239) | `torch.softmax` 4.204 (4.202-4.206) |
| variance, 1024 x 4,096 | 0.143 (0.143-0.143) | Welford 0.142 (0.142-0.142) | `torch.var_mean` 0.165 (0.164-0.165) |
| variance, 1024 x 32,768 | 2.035 (2.035-2.036) | Welford 1.059 (1.058-1.059) | `torch.var_mean` 1.063 (1.063-1.063) |
| attention, 1024 queries x 4,096 keys, D 64 | 3.310 (3.300-3.313) | online 1.525 (1.513-1.542) | SDPA 0.578 (0.578-0.579); `q @ k.T`, softmax, `@ v` 0.927 |
| attention, 1024 queries x 16,384 keys, D 64 | 15.186 (14.547-16.455) | online 6.903 (6.675-7.129) | SDPA 2.256 (2.256-2.257); the three calls 3.728 |

- On long rows (32,768) the pass the reformulation removes is the time it saves: softmax 1.29x,
  variance 1.92x over the seed; attention 2.2x at both lengths. There the online softmax moves
  124.4 GB/s counting the bytes it reads and writes, the copy bandwidth of this GPU: the
  roofline of a two-read algorithm.
- On rows of 4,096 removing a pass saves nothing: the seed's re-reads come from the cache (it
  "moves" 211 GB/s, above the copy bandwidth), so the three-pass softmax is 4% faster than the
  online kernel and the two-pass variance ties Welford.
- Against torch: the online softmax beats `torch.softmax` by 1.30x on rows of 32,768 and loses
  by 17% on rows of 4,096, where `torch.softmax` reaches 97% of the copy bandwidth by the
  operator's bytes and the online kernel 82%. Welford ties `torch.var_mean` on rows of 32,768
  (1.059 against 1.063 ms) and takes 14% less time on rows of 4,096. The attention kernels, one
  query per program on CUDA cores, are 2.6-3.1x slower than SDPA's tensor-core kernel and
  1.6-1.9x slower than the three torch calls: the IR has no query tiling and no `tl.dot`, so it
  ranks algorithms, it does not produce competitive attention.
- The row kernels' three medians agree within 0.1%; the attention kernels' spread 1-13% within
  one timing, most at 16,384 keys.
- ttsem's checks of these kernels: `python -m discovery.ttsem_check` reports `unavailable` on
  this laptop (the Windows limit above), in about 9 s, without raising.

## 28 Nov 2026: the first proofs (tier 2)

`lean/Discovery/Blocked.lean`, written once: `lmax`/`lmin` with their append lemmas, an
inductive `Tree` of blocks, and `Tree.eval_eq_block`: if `merge (block A) (block B) = block
(A ++ B)` for nonempty blocks, any merge tree over nonempty blocks evaluates to `block` of the
whole list. Its only axiom is `propext`. For a candidate, `lean_export` writes the definitions
from the IR, fixes every statement as a `Prop` before any proof text, and generates the
end-to-end theorem `blocked_eq_spec` (over any blocking and any merge trees the candidate
computes the specification's output, for every element), proved from the obligations by the
framework with no model involved. The model (`claude -p --model sonnet`) writes the proofs of
`merge_block_<pass>` and `spec_eq` only; a proof was accepted when Lean compiled it, no banned
construct appeared, and `#print axioms` listed nothing beyond `propext`, `Classical.choice` and
`Quot.sound`. (The review broke this judge twice; it was rebuilt, and the five proofs below
pass the new one.)

| form | proved | rounds | seconds (model, Lean) | tokens in/out | cost |
|---|---|---|---|---|---|
| softmax online | yes | 1 | 40.7 (18.9, 8.9) | 6,714 / 1,641 | $0.043 |
| attention online | yes | 2 | 73.4 (42.8, 17.7) | 19,349 / 3,954 | $0.117 |
| variance Welford | yes | 1 | 43.9 (21.7, 8.9) | 7,030 / 2,022 | $0.048 |
| variance sum of squares | yes | 1 | 37.4 (15.8, 8.5) | 6,815 / 1,156 | $0.039 |

The softmax proof (`lean/Discovery/Library/SoftmaxOnline.lean`) is the milestone's first proof:
the model wrote a helper, `shift_exp_sum` (Σ exp(x - a) = exp(b - a) · Σ exp(x - b), by
induction), then closed `merge_block_a` with `lmax_append` and `ring`; `spec_eq` is `rfl`. The
attention proof's first round left a `ring` after the goal was closed ("No goals to be solved");
the error went back and round 2 passed. The sum of squares is proved exact like the others: the
theorem says nothing about floating point, which is why the class is a separate label.

Not shown yet: that the judge rejects a wrong merge with the real model (the anti-cheat is
tested on canned answers only).

More proofs, the same afternoon:

- **softmax, log-sum-exp form** (one state field, the log of the sum, with temporaries for the
  maxima; added to the IR after the first search run, below): proved in 1 round, 66.2 s (model
  38.6 s, Lean 13.3 s), 6,688 / 4,648 tokens, $0.073.
- **Negative control**: the merge that forgets to rescale (`softmax no-rescale`), 2 rounds:
  not proved. Round 1's reply was not in the block format the prover asks for; in round 2
  `spec_eq` (which is true) was proved and `merge_block_a` was left with the false goal
  `Σ exp(x - lmax A) + Σ exp(x - lmax B) = Σ exp(x - max ..) + Σ exp(x - max ..)`. 56.6 s,
  $0.072. The record keeps statuses, not the replies, so whether the model said the statement
  was false is not known; the next version keeps the replies.

## 28 Nov 2026: the control experiment (tier 1), contaminated

**Not a test of recall.** The review found that every prompt of these runs held the library's
proved lemmas, whose statements spell out the target form's merge in the IR's syntax (the
library was filled an hour before the runs, and the prompts showed it by default). The
experiment was run again with no lemma, below; this entry is kept for the record, with the
proposal numbers corrected.

`python -m discovery.experiments --problems softmax attention variance --modes archive blind iid
--seeds 0 1 --iterations 6 --workers 2 --model sonnet`: 18 runs of 6 proposals each, every run
from the seed program with an empty memory of its own, `claude -p` with claude-sonnet-5-5. The
archive mode picks a parent and two inspirations from the MAP-Elites archive; blind is the same
with the operator's name and wording removed; IID asks the seed's prompt every time. 108 calls,
$1.80 at list price as the CLI reports it, about 3,000 tokens in per call. Full table:
`discovery/runs/rediscovery-2026-11-28/results.md` (not versioned).

| problem | the published form was proposal (seeds 0, 1) | other cells found |
|---|---|---|
| softmax | 1, 1 in every mode | log-sum-exp, one field (2,1,stable): archive at 6 and 3, blind at 5 and 3; never under IID |
| attention | 1, 1 in every mode | (l, o) with o already normalised (1,2,stable): one archive run |
| variance | 1, 1 in every mode | none |

(The first version of this table said 2 for 11 runs: it counted replies in the order they
arrived, and proposal 2's reply sometimes came back first.)

- The published form came first in every run, which with the lemmas in the prompt shows
  nothing; removing the names could not change it.
- The archive runs went on from the online softmax to the one-field log-sum-exp state; IID,
  which always restarts from the seed, never did. On attention one archive run produced the
  (log-sum-exp, normalised output) state that FlashDecoding and FlashAttention-2 use to combine
  split partial results: published too. Both need temporaries in a block or a merge; the first
  smoke run had a model's log-sum-exp proposal rejected for using one, and the IR gained
  temporaries that day. The lemma of the log-sum-exp form entered the library while these runs
  were going; two of the log-sum-exp replies came after it, with the lemma program's digest.
- **The floating-point check had nothing to reject**: the model never proposed the one-pass sum
  of squares; it went to Welford.
- **Rejections**: 8 of 108 replies. 5 read an element field outside a reduction, an
  element-level temporary such as `(p (exp (- s m)))` then `(sum p)`, which the IR does not have
  yet; 3 nested a reduction in another (variance).

The enumerator (no LLM), on the same forms with the merge removed (size cap 15, 16 sample
pairs, the search agent's runs): the online softmax merge in 0.8 s (size 13, 427k expressions
built), the online attention merges in 5.5 s (size 13), Welford's `n` and `mu` (size 9, the
form `R.mu + L.n (L.mu - R.mu) / n`) in 2 s, and **not** Welford's `q`: its smallest merge has
13 nodes with a 9-node subterm. At the default cap of 15 the full bank is built only up to size
7, so that subterm is never built, and the search stops at the cap (1,693,342 expressions built,
760,234 distinct); with a cap of 17 the memory guard stops it at size 8 (3,814,162 kept). (The
first version blamed memory at the default cap.) It does not have `log`, so it cannot find the
log-sum-exp merge either. An LLM's recall beats blind enumeration on the one combine that is not
a template.

## 28 Nov 2026: the GPU as the fitness, contaminated

`python -m discovery.loop --problem P --iterations 8 --workers 2 --model sonnet --gpu`: the seed
and every new correct candidate are compiled, checked against float64 on lengths around the
block, then timed alone (`gpu.fitness`: one shape, 1024 x 32,768 for rows, 1024 x 4,096 x 64
for attention); the measured time replaces the cost model's estimate in the archive. Softmax and
attention ran at once as two processes; `gpu.exclusive()` kept their timings one at a time. The
prompts held the lemmas, as in the control above, and the timings used the first method.

| problem | calls, cost, wall | elites by measured time |
|---|---|---|
| softmax | 8, $0.17, 73 s | log-sum-exp one field (2,1) 3.236 ms; online (2,2) 3.245 ms; seed (3,2) 4.174 ms |
| attention | 8, $0.16, 73 s | online (1,3) 1.487 ms; seed (3,3) 3.210 ms |

Five softmax kernels were timed: the four one-fewer-pass variants within 0.3% of each other
(3.236-3.245 ms), which is the noise of a median; the archive ranked them by it. This entry also
said one more (1,3) attention variant took 2.145 ms and was kept out of the cell by its time.
Timed again with the final method it takes 1.473 ms (1.471-1.522), inside online's range (1.507,
1.469-1.529): the 2.145 was a timing after idle, and the two kernels tie. Both runs led to the
tie rule (within 2% or within overlapping ranges, the smaller program wins). Every kernel's
worst error on the GPU check stayed below 1e-6.

## 28 Nov 2026: the review

Five reviewers, one per area (the semantics and checks, the Lean judge, the kernels and their
timing, the search, the claims of these documents), each finding then checked by a second
reviewer who tried to refute it: 55 findings held, 11 of them high. What changed conclusions:

- **The control was contaminated** (entry above): every prompt of the 18 control runs and of the
  two GPU runs held the lemma statements of the target forms, while the code and these documents
  said known forms were never shown. `experiments` now shows no lemma unless given a library
  (`--library`), reads one copy of it for the whole experiment, and the control was run again.
- **The proof judge could be fooled, twice.** A model-written `@[command_elab]` replaced
  `#print axioms` and printed a clean report for a `sorry` proof of the false no-rescale merge;
  and `set_option/- -/debug.skipKernelTC true in` passed the banned-word filter, after which Lean
  accepted `2 = 3`. The reviewers built both; the five proofs the model wrote pass the new judge.
  The judge was rebuilt (DESIGN.md): a deny list on the raw text, the statements compiled as a
  module of their own, and a fixed checker that replays the compiled proofs in Lean's kernel,
  checks their types and reads the axioms from the proof terms. Each attack is now a test; a
  check takes about 14 s instead of 8.5.
- **The exact tests were weaker than written**: no block larger than 128 elements was ever
  merged, the real-number check ran on the `normal` inputs only, and no row held repeated
  values; a merge wrong only on large blocks, or dividing by zero on equal values, passed. Now
  rows of 4,099 and 6,149 elements are cut in blocks of 2,048 and in a few random large blocks,
  rows of zeros, threes and small integers are tried, and so are the adversarial families, in
  float64 with a looser tolerance.
- **The floating-point class rested on one row per family**, a different one for each
  candidate: Welford's "three digits" was that row. Now the median of four rows, the same rows
  for every candidate.
- **The search's bookkeeping**: `reached()` took the first reply to arrive, not the first
  proposal; under `--gpu` a kernel that failed its check stayed an elite on its estimate; the
  elite was chosen on differences of 0.3%, inside the noise. Fixed, with tests; `--prove` was
  added, since the search never called the prover.
- **The timing**: `do_bench` sized its warm-up from runs made at idle clocks, and attention
  timings at 16,384 keys read 6-26% high. Now three timings after a fixed warm-up, with their
  range.
- **Smaller**: an `inf` literal crashed the loop and the prover; a Lean name with an
  apostrophe was misread; claims in these documents (6 proofs where there are 5, "Lean proves
  each kept form", "held-out shapes", "within 0.1%", the enumerator's cause).

Unchanged: the forms found, the five proofs (judged again), the kernels' correctness, the times
of the row kernels (within 0.2%). Open: the Lean statements say nothing about where `/`, `log`
and `sqrt` are defined (in Lean x / 0 = 0, so a theorem does not see a division by zero; the
float64 tests do, on the inputs they try); the deny list has to follow new Lean and Mathlib
command keywords; a kernel that fails on the GPU is not told apart from a wrong algorithm.

## 28 Nov 2026: the control again, with no lemma (tier 1)

`python -m discovery.experiments --problems softmax attention variance --modes archive blind iid
--seeds 0 1 --iterations 6 --workers 2 --model sonnet --out
discovery/runs/rediscovery-clean-2026-11-28`, with the reviewed code: no proved lemma in any
prompt (the default now), an empty memory per run. 108 calls, $1.88 at list price as the CLI
reports it, about 3,200 tokens in and 870 out per call, a median of 14 s per call; each run
took 33-59 s.

| problem | the published form was proposal (archive s0, s1; blind s0, s1; IID s0, s1) | other cells found |
|---|---|---|
| softmax | 1, 2; 1, 2; 1, 1 | log-sum-exp, one field (2,1,stable): archive at 4 and 6, blind s1 at 5; never under IID |
| attention | 1, 1; 1, 1; 1, 1 | none |
| variance | 1, 1; 1, 1; 1, 1 | none |

- **The search is recall, with no lemma too.** Proposal 1 was the published algorithm (up to
  names and the order of bindings) in 16 of 18 runs and proposal 2 in the other two; with 2
  workers both come from the seed's prompt, before the archive can say anything. In 10 runs one
  of the first two proposals was, byte for byte, the program written in `problems.py`: attention
  in all 6 runs, softmax in 4, variance in none, because the model writes Welford its own way
  (the same text in 4 runs). Blind made no difference.
- **The archive's effect is still variety**: the one-field log-sum-exp state in 3 of 4 archive
  and blind softmax runs, never under IID. The normalised attention state of the contaminated
  run did not come back.
- **Nothing was wrong over the reals**: no reply failed the exact tests. The 13 rejections of
  108 are all at parsing: 7 nested a reduction inside another (`(sum (exp (- x (rmax x))))` in
  6 softmax replies, one variance), 6 read an element field outside a reduction, an
  element-level temporary (4 attention, 2 variance). No reply proposed the unshifted softmax or
  the one-pass sum of squares, so the floating-point class still had nothing to sort.
- Archive and blind runs cost $0.12-0.15 each, IID $0.04-0.06: the model writes more when it
  sees elites.

## 28 Nov 2026: the first run with `--prove`, and a bug in the new judge (negative)

`python -m discovery.loop --problem softmax --iterations 8 --workers 2 --seed 0 --gpu --prove
--library none --model sonnet --out discovery/runs/softmax-gpu-clean-s0` (the directory is now
`softmax-gpu-judgebug-s0`). The search: 8 calls, $0.18, 92 s. Proposal 1 was the online form,
byte for byte, under the name `softmax-2pass`; the one-field log-sum-exp state came at proposal
3; at proposal 5 a smaller variant of it, whose merge is the two-argument log-sum-exp written
`max(L.l, R.l) + log(1 + exp(-|L.l - R.l|))`, took the cell. Seven kernels with one pass fewer
were timed, all at 3.237-3.239 ms, so every comparison among them was a tie; the seed took
4.176 ms.

The proofs: neither elite was proved, 3 rounds each, 6 calls, $0.45. The model was not the
cause. The new judge runs Lean in `discovery/lean` and handed it the round files' paths as the
run gave them, relative to the repository: every check failed with "Lean exited with 1" and no
other word, which is all the model was told. The three replies for the online form, judged
again with absolute paths, pass. The judge's tests had used absolute temporary directories
only. Fixed: the judge makes its paths absolute, a test runs it from a relative work directory,
and when Lean fails without a message in the file, what it printed goes into the error. The
three runs below were made after the fix.

## 28 Nov 2026: the GPU as the fitness, with the proofs of the elites (tiers 1 and 2 together)

`python -m discovery.loop --problem P --iterations 8 --workers 2 --seed 0 --gpu --prove
--library none --model sonnet --out discovery/runs/P-gpu-prove-s0`, for softmax, attention and
variance in turn, after the fix: no lemma in the prompts, every new correct kernel checked and
timed on the GPU (three timings after a warm-up), and the prover, 3 rounds at most, on every
elite but the seed.

| problem | search: calls, cost, wall | elites: cell, program, measured time, label | proofs |
|---|---|---|---|
| softmax | 8, $0.19, 81 s | (2,2) the online form, 3.236 ms, **E**; (2,1) log-sum-exp with the merge `max(L.l, R.l) + log(1 + exp(-abs(L.l - R.l)))`, 3.237 ms, **E**; seed (3,2) 4.175 ms | 2 calls, $0.11, 1 round each |
| attention | 8, $0.17, 86 s | (1,3) the online form with the two rescaling factors computed once for `d` and `o` (temporaries `wl`, `wr`), 1.511 ms, **E**; seed (3,3) 3.194 ms | 1 call, $0.07, 1 round |
| variance | 8, $0.15, 89 s | (1,3) Welford with `w = R.n / n`, 1.058 ms, **E**; seed (2,3) 2.035 ms | 1 call, $0.05, 1 round |

- **Every elite was proved**, in one round each: 4 of 4, $0.23 of calls against $0.51 for the
  three searches. Each proof went to the library under the program's name.
- **The GPU decided nothing within a cell.** Every kernel of a cell took the same time within
  its range (softmax 3.236-3.237 ms; attention 1.491-1.517 ms, ranges 1.471-1.531; variance
  1.058-1.059 ms), so each elite is the smallest program among ties. The time separates cells,
  that is passes over memory, not programs within one.
- **Recall again**: the published form was proposal 1 or 2 in every run (attention's byte for
  byte at proposal 2); no reply was wrong over the reals.

The first chain of three runs, started before the fix, had not stopped: stopping it ended the
shell, not the runs. Its attention run (`attention-gpu-judgebug-s0`) hit the same bug; its
variance run (`variance-gpu-firstchain-s0`), which started after the fix, proved its Welford
elite in one round. That attention search found one more cell, (1,2,stable): two fields, the
log-sum-exp of the scores with the same merge as above, and the output kept normalised,
`u = Σ exp(s - a) v`, the form FlashDecoding uses to combine partial results (published).
Judged again with the fixed judge, the model's replies during the bug were right for the compact
log-sum-exp softmax (all 3 rounds) and for the online attention (rounds 1 and 3); for the
two-field attention it had proved the merge in round 3 but not `spec_eq`. Sent to the prover
again (`python -m discovery.prove --problem P --program FILE --rounds 3`): the compact softmax in
1 round, $0.04; the two-field attention in 3 rounds, $0.35 (round 1 proved the merge and ran out
of Lean's heartbeat budget on `spec_eq`, round 2 broke a helper, round 3 passed).

**The library** (tier 3) now holds 11 proved programs: the five of the first afternoon and six
that a search proposed and the prover proved with no human step. Only one is a new cell, the
two-field attention; the others are algebraic variants of forms the library had (two Welford
merges, the online attention with shared factors, the softplus log-sum-exp merge), and two of
them, `softmax-lse-abs` and `softmax-lse-compact`, are the same program up to a temporary's name:
the library tells programs apart by their digest, which counts names. A proof of a program the
library holds under another name had overwritten the first proof of the online softmax; that
proof was put back, and `prove` now judges a stored proof again instead of asking the model for
a program it already holds (same digest, same specification), and keeps one entry per program.
`python -m discovery.prove --recheck-library` judges the 11 stored proofs again with no model:
all pass, about 22 s each. The test suite: 199 passed, 2 skipped (two forms that are not exact
over the reals have no kernel check).

## 28 Nov 2026, 09:35 UTC: floating point, measured (M1 of the long session)

[15:10 UTC, after the review of the numbers: a number marked † is an observation that no
versioned file records (a log not kept, a timing of my own work, a figure of the brief); every
other number of the entries below points to a file under `discovery/results/` or to a test.]

A long session on branch `discovery-fp` (from `discovery`, PR 12) started at 08:59 UTC; its
brief: certified floating-point bounds through an approximate homomorphism, then a search under
them. At 09:00† the user lifted the brief's spend cap of $30†; spend is still written down at every
checkpoint. Spend so far: $0, no model call. M0's base: on the new branch the suite passes (199†,
2 skipped) and `prove --recheck-library` judges the 11 stored proofs again, all accepted†.

- `fsem.py` runs a program with one rounding per operation in float32, float16 or bfloat16
  (bfloat16 rounded from float64 once, so no double rounding), a block's `sum` added along an
  explicit tree (`pairwise`: adjacent pairs, depth ⌈log₂ b⌉, as `tl.sum` is a tree; or
  `sequential`), the blocks merged along any tree (`left` is the kernel's loop), `+` and `*` of
  three or more arguments folded left to right as the kernel does. Its reference is exact:
  mpmath at 160 bits for the exponentials, rationals for the variance (a float64 sum of squares
  is off by more than 1e-9 at a mean of 1e4, a test shows); the float64 reference used inside the
  adversary's loop agrees with the exact one to 1e-13 (1e-12 for the variance; a test). A hand-written float32 online softmax
  gives the same bits as `fsem` (test).
- `adversary.py` climbs from six families of rows (logits around 0, 100 and 10⁴, a wide spread,
  a staircase of block maxima that forces a rescale at every merge, two levels of values) with
  moves of a few ulps, block shifts, ties with a block's maximum and new maxima; the worst row is
  measured again with the exact reference and saved.
- **The brief's table** (N = 4,096, blocks of 256, pairwise in-block trees, left merges, depth
  15; median and maximum of 10 random rows per family; unit u = 2⁻²⁴;
  `results/m1/library.csv`; the brief's column is the brief's own figures†):

  | state | logits | brief | here: median / max | adversary |
  |---|---|---|---|---|
  | `(m, d)` online | around 0 | 1.2-2.2 (adversary 3.8-11.7) | 0.62 / 2.48 | 14.4 (from all six families; found around 100) |
  | one field, log-sum-exp | around 0 | 9-55 | 5.98 / 19.7 | |
  | one field | around 100 | 190-340 | 96.5 / 189 | |
  | one field | around 10⁴ | 25,000-69,000 | 9,600 / 20,500 | 47,500 |

  The order and the growth of the one-field error with the logits' magnitude reproduce; the
  one-field numbers here are about 1.5 to 3.4 times below the brief's on random rows. A hand-written
  float32 run of the one-field program matches `fsem` bit for bit (a test, at logits around 0,
  100 and 10⁴), so the gap is in the rows or
  the statistics the brief used (its families are not given in detail), not in the arithmetic.
  Not pursued further.
- **The 11 programs of the library** (float32; `results/m1/library.csv` has float16 and
  bfloat16 too, `results/m1/worst/` the worst rows):
  - `SoftmaxLse`, `SoftmaxLseAbs` and `SoftmaxLseCompact` give the same bits on every row: they
    differ in the IR, not in floating point, since `exp(0)` is 1 and fl(a − b) = −fl(b − a). The
    same holds for `AttentionOnline` and `Attention1passShared`. The IR's digest does not know
    it; three of the six programs the searches added to the library are float duplicates.
  - The online softmax stays under 2.5 u on random rows (14.4 u adversarial); the one-field
    state grows with the logits (47,500 u adversarial at 10⁴). The two attention states behave
    the same way: the online `(m, d, o)` under 4.5 u against Σ p|v| (25.4 adversarial), the
    log-sum-exp state with a normalised output 541 / 1,020 u at 10⁴ (55,000 adversarial).
  - Variance at a mean of 10⁴ and a spread of 0.1: Welford 3,810 / 9,810 u (237,000
    adversarial), the sum of squares 1.7·10⁷ / 4.0·10¹⁰ u (7.6·10¹⁰ adversarial).
  - float16: Welford overflows on every family, because `L.n * R.n` is already 256² = 65,536 > 65,504
    at the first merge; the two `-lean` variants, which compute `d * f * L.n` and
    `d * d * L.n * w` (never `L.n * R.n`), stay finite on normal rows. A program can be
    exact over ℝ, the best of its cell in float32, and unusable in float16.
  - bfloat16 rounds the rows at a mean of 10⁴ to a single value (spacing 64): variance 0; error 0
    for the three Welford programs, infinite for the sum of squares.

## 28 Nov 2026, 09:50 UTC: the rounding model and the depth law in Lean (M2)

`lean/Discovery/Approx.lean`, written once and by hand, as the brief asks; it took about 15
minutes†, so the brief's fallback at 3 hours† (a closeness relation specialised to relative and
exact fields) was not needed.

- **The model.** `Rounding` holds `u`, `η`, `ue`, `ηe`, `ul`. An operation with exact result `x`
  returns `x(1 + δ) + η` with `|δ| ≤ u`, `|η| ≤ η_min`; an addition has no `η` (a subnormal sum is
  exact); `exp` and `log` have their own relative errors; `max min neg abs` are exact. Two sign
  facts are part of the model: a rounded product keeps the sign of the exact one, and `exp` is
  never negative. Without them the model allows a negative normalizer that no run produces.
  Overflow is not modelled. Evaluation is a relation (`Tree.FEval`), true for every admissible
  choice of the errors.
- **The depth law.** `Tree.depth_law` (real index) and `Tree.depth_law_nat` (a count of
  roundings): if every block's float summary is `ε₀`-close and a merge takes an `εa`-close and an
  `εb`-close pair to a `max εa εb + c`-close one, then any blocking and any merge tree of depth
  `d` gives `ε₀ + c·d`. `Tree.eval_rel_block` and `output_eq_of_rel`: a merge that respects a
  relation and is right up to it on two blocks is right up to it on any tree (for the states with
  a stale reference of M4).
- **The instance.** `sum_tree_bound` and `sum_tree_error`: positive numbers summed along any tree
  of depth `d` give a result within a factor `(1 ± u)^d`, so `|w − Σ| ≤ ((1 + u)^d − 1) Σ`, the
  classical bound by the tree's height, out of the depth law with `C k w s := (1 − u)^k s ≤ w ≤
  (1 + u)^k s` and `c = 1`.
- **Tools for the candidates.** `fsum`, a block's sum along any tree of depth at most `D`;
  `fsum_bounds`; one lemma per operation (`add_err`, `mul_err`, `exp_bounds`, `log_err`).
- **Checks.** It compiles; every theorem's axioms are among propext, Classical.choice and
  Quot.sound (`eval_rel_block` uses propext only); the judge's checker replays every declaration
  of the module in the kernel with no error†.
- **The model's parameters for numpy's float32, measured on every input** (`libm.py`,
  `results/m2/libm.json`): `exp` on the 2,239,853,081 floats of [−104, 89] with a finite result
  (36,329 that overflow are outside the model): largest relative error 3.57 u (at −62.03); below
  the normal range, largest absolute error 1.54·2⁻¹⁴⁹ (at −87.67): `exp` is not correctly rounded
  there, so `ηe` is 2⁻¹⁴⁸, not 2⁻¹⁵⁰. `log` on all 2,139,095,039 positive finite floats: largest
  relative error 4.58 u (at 0.7464). numpy's scalar and vector paths give the same bits (700,000
  samples each), so the merges, which call `exp` on scalars, are covered. For F1 the bounds are
  evaluated at `u = 2⁻²⁴`, `η = 2⁻¹⁵⁰`, `ue = 4u`, `ηe = 2⁻¹⁴⁸`, `ul = 5u`.

Spend: $0.

## 28 Nov 2026, 10:00 UTC: the two sources, reopened (M0)

- **TorchLean** (blueprint chapter on rounding error in attention; the theorems are in
  `TorchLean/Verify/RuntimeApprox/OnlineSoftmax.lean` at commit f9dff85 of 22 Nov†, Lean and
  Mathlib v4.36.0, FloatLib v4.1.0; the arXiv paper 2602.22631 has none of them).
  `onlineAverage_error` bounds the online softmax average of its own Lean schedule, one query and
  one value coordinate: |out − O/S| ≤ (1+u)(Eo + |O/S|·El)/(S − El) + u|O/S| + η, where El and
  Eo give each key the allowance exp(u(M − s) + c) − 1 with c = u(B + 3T − 1) for T blocks of at
  most B keys, plus underflow residuals; through Gibbs' inequality the normalizer's relative error
  closes at (e^c − 1) + 2u·e^c·log N. Its model is FloatLib's: |fl(t) − t| ≤ u|t| + η, no η for
  sums, `exp` correctly rounded, `max` exact. It holds for every partition into blocks of at most
  B keys, but always for the sequential left fold with left-to-right sums inside a block: no tree,
  and the page says a native kernel needs a separate agreement proof for its `exp` and its
  summation order. The invariant was written by hand ("a closed form needs an invariant over all
  the keys seen, which a generated recurrence doesn't supply").
- **FloatLib** (arXiv 2609.19352, MIT, lean-dojo/FloatLib at 7835e85): it pins exactly our Lean
  and Mathlib; all 821† modules compiled against our build with no error, in 30.3 minutes†,
  just over the brief's 30†. Its model is ours except for `exp`, which it takes as correctly rounded;
  numpy's is not (3.57 u, M2). Decision, as the brief says past 30 minutes: our own model, which
  has the errors of `exp` and `log` as parameters.
- **Prior mechanized work** (a sweep of 12 sources†) changes one claim of the plan. FloatLib
  already proves a depth law for sums over every association order (sums, sums of absolute
  values, dot products), stated once over all trees; `sum_tree_bound` is an instance of known
  mechanized work, not a new result. FloatLib's nodes must approximate an addition, so softmax and
  variance merges are outside it, and no mechanized bound for them over every merge order was
  found. ELSA (CVPR Findings 2026) states a depth law for online-softmax merges on paper,
  u(2⌈log₂ n⌉ + 3); a note of November 2026 shows it false as stated: it lacks a cancellation
  factor and a term in the logits' magnitude. Nothing on a floating-point theorem for conditional
  rescaling parametric in τ. The closest to "an LLM proposes the bound": bounds developed with a
  chatbot and formalised in Rocq (Mar 2026) and agents proving a floating-point stack in Lean
  (NeurIPS 2026); neither has an adversarial search as a second judge.

## 28 Nov 2026, 10:05 UTC: the prover refutes the statement's form twice (M3, negative for the form)

The model proposes B in the brief's grammar (sonnet), the float32 adversary attacks it (climbs on
error/B over families, blocks of 64 and 256, left, balanced and random trees; the grid is in
`results/m3/summary.json`, settings), and a surviving B
goes to the prover with the generated statement. The first two forms of the statement were wrong,
and the prover said so instead of trying:

- **Version 1** had no hypothesis on the depth. Sonnet's first bounds survived the adversary:
  2Du + 2Ru + 2ue + 2d(Ru + ue + 2u) + 4n(η + ηe) for the online state, 2(d + 1)(Ru + 2nu + Mu
  + 2u + ue + n·ul + n·ηe + Du) for the one-field state. Asked for the one-field proof, it answered
  with a counterexample in the model: u = 1/256, which `small F` allows, 2001 copies of 10⁶, a
  caterpillar tree of depth 2000: the rounding of the state compounds as (1 + u)^depth, and no
  bound linear in the depth covers that. Correct. Version 2 adds the classical hypothesis of the
  γ_k bounds, (d + D + 1)(u + ue + ul) ≤ 1/16; float32 runs satisfy it by a factor of at least 1,498 (the deepest
  attacked tree, d = 63 with blocks of 64).
- **Version 2** had no hypothesis on the absolute errors. Asked for the online proof, it refuted
  again: u = ue = ul = 0, η = ηe = 2⁻¹⁰⁰, a comb of about 2¹⁰⁰ leaves: the absolute errors of
  the products bring d̂ to 0, and the readout to Lean's 1/0 = 0. Correct. Version 3 adds
  n(η + ηe) ≤ u (float32: n ≤ 2¹²⁴). Before any run, the same reading showed the attention's form
  false too: with subnormal values v, no B · Σ p|v| covers the absolute errors; in version 3 the
  attention's B has the scale S = Σ p|v| / Σ p and the bound V on |v| among its atoms, and so an
  absolute term.

The float32 adversary cannot see either flaw: it only reaches u = 2⁻²⁴ and depths up to 63 (blocks
of 64; `results/m3/summary.json`, settings). The
model's two refutations are kept (`results/m3/v1/`, `results/m3/v2/`). The version 1 and 2 runs
could not be stopped (the process kill was refused by the session's safety check) and finish on
their own, their outputs in `results/m3/` and `results/m3/v2/`; version 3 runs in `results/m3/v3/`.

## 28 Nov 2026, 10:15 UTC: the bounds of version 3, and a prover with Lean in the loop (M3, in progress)

- **The bounds.** With statement version 3, sonnet's first proposal survived the float32
  adversary for all five programs (`results/m3/v3/prompts/`):

  | program | B (grammar of `bound.py`) |
  |---|---|
  | SoftmaxOnline | 2(d+1)R·u + 2(d+1)·ue + 2(2d+D)·u + 4n(η+ηe) |
  | SoftmaxLse | 2(u(D+R+M+n+2) + ue + ul(n+1)) + 2d(u(M+n+2) + ue + ul) |
  | AttentionOnline | 3S((D+3d+3)u + (d+1)(Ru+ue)) + 4n(η+ηe)(V+1) |
  | VarianceWelford | 2(D+7d+6)u·S2 + 3(d+1)(D+3d+2)²u²M² + 2RMu·d(D+2d+1) + 6η(d+1)²(1+R)² |
  | VarianceSumsq | 4(D+d+3)u·Q + 6η |

  The forms are the expected ones and nothing in the prompts suggested them [12:35 UTC: not so
  for the attention and the variance, see the review]: the online state
  pays R·u per merge (the rounding of the subtraction in `exp(L.m − m)`, which no closed form of
  TorchLean's carries per merge but its per-key allowance u(M − s) does), the one-field state pays
  M·u (the magnitude of the logits), the sum of squares pays u·Q (the mean of the squares: the
  cancellation), the attention is relative to S = Σ p|v| with an absolute term.
- **The prover, as specified, does not write the proofs.** With the one-shot prover of
  `fpbound.py` (whole proof in one reply, Lean's errors back, 3 rounds of sonnet then 3 of opus)
  the replies were refutations of versions 1 and 2, `sorry`, or an outline (in no versioned file†) marked "INCOMPLETE:
  a full proof needs a closeness relation, the block case from fsum_bounds, the merge case, the
  depth law, the final algebra". The protocol does not let a long proof grow: the deny list
  refuses `sorry`, so a partial proof never reaches Lean. Decision: keep these runs as the F3
  measure, and add `agentprove.py`: `claude -p` as an agent in a sandbox outside the repository
  (Read, Write, Edit there, and shell commands that start with `lean`; no web, no MCP, no
  settings; the diary and the research notes are not reachable [12:35 UTC: false, see the
  review: the three tools had no path rule, and Lean could read files]), `sorry` allowed while it works;
  at the end the helpers and the proof are cut out of its file and judged by the same judge,
  which rebuilds the module around the generated statement.
- **A runaway proof.** At 10:07 UTC† one model proof judged by `fpbound` took 17.5 GB† of memory in
  Lean (a tactic searching without bound) and left 0.2 GB† free on the machine; the session's
  safety check refused to stop the process, and the judge's 900 s timeout ends it. From now on
  every Lean run of the judge and of the agents has `--memory=6000`.

## 28 Nov 2026, 10:30 UTC: conditional rescaling, exact and overflow theorems proved (M4, in progress)

The IR has two new forms, `(param tau 8)` (a named constant, a variable in Lean) and
`(ifgt a b x y)` (x when a > b, else y). `policies.py` writes FlashAttention-4's policy as
`softmax-conditional`: the merge keeps the left reference `L.m` unless `R.m − L.m > tau`.
`fp_export.export_policy` writes its exact semantics out (no library module) and three statements;
the agentic prover proved two of them on the first try (`results/m4/`):

- **Exact over ℝ for every merge tree**: `znorm (t.eval (block_a τ) (merge_a τ)) = Σ exp x`,
  for every τ. Sonnet, 8 turns, 71 s, $0.10: the merge keeps `d·e^m` whichever reference the
  condition picks (`split_ifs <;> exact key _`), then an induction on the tree.
- **The overflow condition**: the sum field is at most `n·exp(τ·ρ)`, ρ the tree's right depth
  (a leaf 0, a node max(ρ_left, ρ_right + 1)). Sonnet, 12 turns, 102 s, $0.18. For the kernel's
  left fold ρ = 1, so `n·e^τ`; for a right comb ρ is the depth.
- **The lower bound, measured** (`results/m4/SoftmaxConditional-worst.json`): block maxima rising
  by 0.98 τ, 16 blocks of 256: the left fold's reference lags the maximum by 0.97 τ; on a right
  comb (ρ = 15) it lags by 14.69 τ, 98% of the proved τ·ρ, and at τ = 8 float32 overflows (the
  sum reaches e^117.6). A threshold that is safe in the kernel's loop is not safe in a tree of
  merges: a split-KV combine or a parallel reduction that keeps stale references needs τ·ρ below
  about 88 − ln n.
- The floating-point bound, parametric in τ: in progress.

M3: the agentic prover closed the sum of squares, |v̂ − var| ≤ 4(D + d + 3)·u·Q + 6η (sonnet,
59 turns, 18 min, $1.59, 455 lines with 11 lemmas of its own; the three standard axioms).

## 28 Nov 2026, 10:40 UTC: the one-field bound proved, a judge bug, the attention refuted (M3)

- **A bug of PR 12's judge (negative for the judge).** Sonnet's agent left a 783-line proof of
  the one-field softmax bound with no `sorry`; the judge refused it before Lean ran: "not
  allowed: def". The proof has the identifier `hφdef`; the deny list split words with an
  ASCII-only pattern, read `h`, then `def`. Lean identifiers take Greek letters and subscripts.
  The pattern now reads words as Lean does (any letter, digits, subscripts, primes, `!`, `?`)
  [12:35 UTC: not so; it took every non-ASCII letter as a word character and let `λdef`
  pass, see the review];
  real `def`, `#eval` and `sorry` are still refused (test). Judged again, the proof is accepted:
  **SoftmaxLse, |log Ẑ − log Z| ≤ 2(u(D + R + M + n + 2) + ue + ul(n + 1)) + 2d(u(M + n + 2) +
  ue + ul)**, sonnet, the three standard axioms (`results/m3/agent/SoftmaxLse-rejudged.json`).
- **The attention's version-3 statement is false; both models said why.** Sonnet (2 turns) and
  opus (7 turns) each gave a counterexample instead of a proof: u = 1/256, one block of two
  elements, every rounding exact but the subtraction s − m: the weight is off by a factor
  e^(Ru) (opus: R·u = 8, about 2,981; sonnet: R·u = 10, about 22,026), while B grows as Ru. In the softmax statements the quantity is a logarithm and
  the same error adds Ru; in the attention's |ô − o| it multiplies. Version 4 adds (hi − lo)·u ≤
  1/16 to the attention's statement only (float32: logits within a range of 10⁶), and the whole
  path (proposal, adversary, agent) runs again on it.
- So far: 2 bounds proved (SoftmaxLse, VarianceSumsq); the online softmax and Welford are with
  the agents; the attention restarts at version 4.

## 28 Nov 2026, 10:50 UTC: the search under a certificate (M5): recall again, and a noisy fitness

`certsearch.py`, softmax, sonnet as proposer, no lemma in the prompts, 6 proposals per run, 3
seeds per arm (`results/m5/report.json`):

- **cert**: the archive search, where a correct candidate enters the archive only with a
  certificate (the model proposes B for its policy-form statement, the adversary of `policyrun`
  attacks it for τ in {0, 2, 8} and left, right, balanced and random trees;
  `results/m3/summary.json`, settings), and the
  certificate's value at a reference point (n = 4,096, blocks of 256, left fold, R = 10, M = 100,
  float32) is the fitness; **iid**: independent samples certified the same way; **plain**: PR 12's
  search with no certificate, its elites given afterwards the certificates the other arms
  computed for the same programs (plain seed 1's one-field elite got none, and the three-pass
  elite of every plain run has no statement).
- **No new program.** In all 9 runs the elite of the two-field cell is the library's
  `softmax-online` up to its name and layout (digest fbc0a917; plain seeds 0 and 2 named it
  `softmax-2pass`); in the one-field cell of
  the cert and plain runs a one-field log-sum-exp variant (the iid runs proposed none). To
  the brief's question (a program whose certified bound beats every published form of its cell
  at equal time) the answer here is no.
- **F5.** The final elite's program is the first one proposed in 3 of 3 `cert` runs, 1 of 3
  `iid` and 2 of 3 `plain` (each run's `archive.json`; `report.json`'s 2, 0 and 1 count the
  stored entry, which in three runs is a copy from the same batch that arrived first);
  the published form is in the first batch of three proposals (submitted together) in every run.
  It is recall, as in PR 12.
- **A negative result for the method: the certificate measures the certifier.** Four
  programs of the two-field cell that differ only in the text the model wrote got certificates of
  148.8, 400, 524 and 526 u, because the certifier proposed a tighter or a looser B for each. In a
  cell the search rewards the luckier bound, not the better program. A certified fitness needs a
  canonical bound per program (for instance, the tightest B a fixed procedure proves), not the
  first one a model proposes.
- The first try of the `cert` arm stopped on a bug of mine (the adversary read a field `a.d` that
  only the online state has); fixed, the three runs were made again. Cost of the runs: $1.14 at
  list price, not counting the certificates computed before the bug, which are cached and reused.
- The three distinct certified final elites (the online form and two one-field forms, 4fb63217
  and 4f04f566) go to the agentic prover with
  their certificates' B: an elite counts as certified only when that proof is accepted.

## 28 Nov 2026, 11:00 UTC: three bounds proved; the certified order ranks PR 12's one-field elite below the online state (M3: three of five)

`results/m3/summary.json` (from `fpreport.py`), `results/m3/agent/` (records, proofs, statements),
`results/m3/f1/` (the long attacks):

| program | proved bound B (version 3) | prover | tightness | F1 |
|---|---|---|---|---|
| SoftmaxOnline | 2(d+1)R·u + 2(d+1)·ue + 2(2d+D)·u + 4n(η+ηe) | sonnet, agent, 128 turns, 49 min, $4.46 | 20.3 | holds |
| SoftmaxLse | 2(u(D+R+M+n+2) + ue + ul(n+1)) + 2d(u(M+n+2) + ue + ul) | sonnet, agent (judged again) | 4.9 | holds |
| VarianceSumsq | 4(D+d+3)·u·Q + 6η | sonnet, agent, 59 turns, 18 min, $1.59 | 9.7 | holds |

Tightness is B over the largest error the long attack found (400 steps, 4 seeds, every family,
plus the worst rows of M1 climbed again), at the run where error/B is largest; F1 holds when no
run exceeds B. The worst runs: logits around 10⁴ on a balanced tree (one field), the mean-10⁴
rows (sum of squares, an absolute error of 64 on a variance of 0.014).

- **F4, the brief's first test bench, passes.** At the logits of M1's families (n = 4,096,
  blocks of 256, left fold): around 100 the certified bounds put the online state 382 times
  below the one-field state, the measured errors 102 times; around 10⁴, 1,071 times certified,
  12,370 times measured. The order agrees on both pairs. PR 12's archive keeps the one-field
  state as the elite of its own cell, at the same estimated time as the online state
  (`results/m5/plain-s*/summary.json`); the certified bounds rank it 382 to 1,071 times
  below the online state, as the measured errors do. [17:20 UTC: these ratios are M3's bounds
  alone (`results/m3/summary.json` at commit 5fbdff4); with M5's certificates of the same two
  programs under other names, which are tighter, the file now gives 911 and 2,552, the same
  order.]
- **The first bound proposed was the one proved, three times out of three** (on statement
  version 3; the earlier versions' first bounds were right for float32 but their statements were
  false). The bounds are 5 to 20 times above the worst error found.
- **F3 is falsified.** With the one-shot prover (3 rounds of sonnet, then 3 of opus) no surviving
  bound was proved: 0 of 11 so far (results/m3/*.json, v2/, v3/). All 11 were on statements
  later shown false (versions 1 and 2, the attention's version 3); the 66 rounds failed to
  compile (38) or were refused by the deny list (28); the one-shot runs on the valid
  version-3 statements left no record. The brief's fallback is a
  mechanical procedure for the positive-sum fragment; I took a different one, the agentic prover
  (the model with Lean in a sandbox), which keeps the model writing the whole proof. It closed the 3
  valid statements whose runs had ended (Welford's and the attention's version 4 were still
  running), at 18 to 49 minutes each.
- Open: Welford (with the agent), the attention at version 4 (the path runs again).

## 28 Nov 2026, 11:15 UTC: two of M6's extras, while the agents work

- **A digest up to renaming.** `Program.canonical_digest()` renames, in order of appearance,
  everything a program chooses (its name, passes, state fields, temporaries, parameters); the
  archive now counts a renamed program as a duplicate. On the library it merges
  `SoftmaxLseAbs` and `SoftmaxLseCompact` (they differ in a temporary's name): 10 programs, not
  11. The old digest stays the library's key. Tests in `test_policies.py`.
- **Close kernels timed side by side.** `gpu.paired` times two checked kernels one after the
  other on the same inputs, 5 rounds, the order swapped each round, and takes the median of the
  per-round ratios; `loop.run` calls it when a new kernel's time is within 2% of its cell's
  elite or their ranges overlap, and the archive decides on the ratio (beyond 2% the faster
  wins, within it the smaller program). On the A1000 a kernel timed against itself gives a ratio
  within 10% of 1 (test). This answers the closing remark of PR 12: two timings taken minutes
  apart compared the GPU's drift as much as the kernels.
- `SoftmaxLse` has a second accepted proof: opus, on its own, 72 turns, 26 min
  (`results/m3/agent/SoftmaxLse-agent.json`); sonnet's is `SoftmaxLse-proof-sonnet.lean`.
- **A limit, found by checking a claim of mine (negative).** The statements assume `small F`,
  whose comment said float32, float16 and bfloat16 all satisfy it. Float16 does not: its η is
  2⁻²⁵ and `small F` asks for η ≤ 2⁻¹⁰⁰. So the proved bounds say nothing about float16, and
  bfloat16 (u = 2⁻⁸) meets the depth hypothesis (d + D + 1)(u + ue + ul) ≤ 1/16 only for trees a
  few levels deep: in practice the theorems are about float32. (numpy's float16 `exp` and `log`
  are correctly rounded, 0.999 u at most, measured on all 63,488 finite values:
  `results/m2/libm.json`.) The comments are corrected; the statements are not changed.

## 28 Nov 2026, 11:30 UTC: M5's online elite certified with a tighter bound (M5)

The agent proved the online elite's certificate (`results/m5/proofs/Candfbc0a9179c-agent.json`,
sonnet, 117 turns, 41 min, $4.06): |log Ẑ − log Z| ≤ 2uR + (5/4)(Du + 2du + u + (d+1)ue) +
4n(d+2)(η + ηe). It is tighter than M3's bound for the same program: R·u appears once, not per
merge. The rounding of the subtraction in exp(L.m − m) moves an element's exponent by u times the
shift of its maximum, and along a merge tree the shifts of one element's maximum add up to at
most R, the final maximum minus the element's first: the errors telescope. The certifier
proposed it and the agent proved it; at the reference point it is 149 u against 524 u for
M3's. F1 holds, tightness 12.2 (`results/m5/f1/SoftmaxOnline.json`). The one-field elites are
with the agent.

## 28 Nov 2026, 11:40 UTC: the attention's bound proved at version 4 (M3)

With version 4 (the logit range bounded, (hi − lo)·u ≤ 1/16) sonnet's first proposal survived the
adversary and the agent proved it (`results/m3/agent/AttentionOnline-v4-1-agent.json`, 166 turns, 60 min,
$6.77): |ô − o| ≤ 3S(R·u + (d+1)·ue + (2d + D + 2)·u) + 5n·η + 3(d+1)·n·ηe·V + 3S·n(η + (d+1)·ηe),
with S = Σ p|v| / Σ p. F1 holds, tightness 14.9 (`results/m3/f1/AttentionOnline.json`). This is
the bound TorchLean proved by hand, for its left fold; here the model proposed it with no hint
[12:35 UTC: withdrawn, the docstring of S called it the scale of the output's error]
and proved it for every merge tree, R·u again once (the shifts of a maximum telescope). Four
programs now have a proved bound (online softmax, one-field softmax, attention, sum of squares);
Welford is with opus.
- 11:55 UTC: the one-field elite of the `cert` run with seed 0 (digest 4fb63217) is certified too:
  |log Ẑ − log Z| ≤ 2(d+1)(u(R + D + M + n + 3) + ue + ul(n+1)), sonnet, 84 turns, 27 min, $3.06
  (`results/m5/proofs/Cand4fb632176b-agent.json`). The other one-field elite (4f04f566) is with
  the agent.

## 28 Nov 2026, 12:15 UTC: the τ-parametric bound not proved; a weakened statement tried (M4)

- With policy statement version 4 the model proposed (11/10)(uD + 2ud + ue + ue·d + 2uR + 2uτρ +
  3u), which survived the adversary (τ in {0, 2, 8}, right combs included). It counts the
  rounding of the exponent shifts once, R + τρ: a reference can go down, to a stale left
  reference, by at most τ per right step, and the ups telescope. Not proved
  (`results/m4/v4/SoftmaxConditional-fp.json`, proposal 1): sonnet reasoned for 31 minutes in 3 turns,
  never ran Lean, and stopped, saying the statement is not false (its stress cases stay a factor
  of 2 under B) but that the absolute errors η, ηe of a stale sum must be weighed element by
  element against the surviving weights, and that no closeness relation per subtree closes under
  the merge; opus timed out after an hour with no output. The run goes on with the next proposal.
- **A weakened statement, named apart** (`fp-nounderflow`, the brief's rule for weakened proofs):
  the same statement with F.η = 0 and F.ηe = 0, no subnormal result, which removes the obstacle
  the provers named. In float32 it covers the rows whose logits span less than about 87 (ln 2¹²⁶,
  arithmetic: no `exp` result below the normal range). Same B, to the agent (`results/m4/nounderflow/`).
- 12:20 UTC: the third elite (4f04f566, one field) is certified too: |log Ẑ − log Z| ≤
  (3/2)(uR + ue + Du + ul·n + uM + un + n·ηe + d(3u + ue + ul + ηe + uM + un)), sonnet, 61 turns,
  24 min, $2.63. Every certified final elite of M5 has a proved bound (`results/m5/elite-proofs.json`;
  the plain runs' three-pass elite has no statement, and plain seed 1's one-field elite,
  4f04f566 up to renaming, no certificate of its own):
  the elites the search under a certificate kept are certified, as the brief asks, and they are
  the published forms.

## 28 Nov 2026, 12:35 UTC: the adversarial review (M6): holes in the judge, hints in the prompts

A workflow of reviewing agents, one per area (the rounding model, the judge, the contamination of
the prompts), each finding attacked by a second agent: 17 findings held, 5 refuted (`results/m6/audit.json`,
review). What they
found, and what changed:

- **The judge had four holes; all are closed** (a latent fifth, a parameter shadowed by the
  statement's binders, is under the measurements below).
  - The deny list read every non-ASCII letter as part of an identifier (my fix of 10:40 UTC went
    too far): `λdef` passed, though Lean reads `λ`, then `def`. It now uses Lean's own classes of
    identifier characters (`prove._WORD`; tests).
  - A name in a program holding `-/` closed the doc comment of the generated statements and could
    put commands into the module the judge trusts. Names that go into Lean must now be plain
    identifiers, and the program's text in the comment is escaped (`fp_export._check_names`,
    `_comment_safe`; tests).
  - The judge compiled the statements at a path an agent could predict, and an agent's Lean can
    write files (`#eval` runs IO). Every judgement now compiles them in a fresh directory with a
    random name.
  - The agent's tools reached the whole disk: Read, Write and Edit had no path rule, and `lean`
    ran any `#eval`. Now Claude Code's deny rules keep the three tools out of the projects, the
    home directory and the earlier sandboxes (checked: an agent asked to read the diary, read the
    session's notes and write into the repository was refused three times), and the sandbox's
    `lean` refuses a file that names file or process IO (checked: refused; the four refusals
    again in `results/m6/audit.json`, deny).
- **Did a hole let a proof through? No.** The 11 accepted proofs (M3: 5, M4: 3, M5: 3) were
  judged again by the fixed judge, each in a fresh directory, against statements generated again
  by the current exporter: 11 of 11 accepted, the statements unchanged once comments are removed,
  the three standard axioms, 7 minutes in all (`results/m6/rejudge.json`, from `rejudge.py`). No
  file of the Lean toolchain or of Mathlib changed during the session, and the files of the
  `Discovery` build last changed at 09:35 UTC, before any agent ran (`results/m6/audit.json`,
  integrity). In the agents' sandboxes (26 in the old root, 11 in the new one, when the audit ran)
  `#eval` appears only in 10 scratch files that print numbers; no file reads a file or names
  the repository (same file, sandboxes).
  The agents' transcripts were not kept, so it cannot be shown that no agent read the diary with
  its Read tool: the prompts held no bound, but the disk did.
- **Three hints of mine were in the prompts (negative; claims withdrawn).**
  - The attention's statements called `attnScale` "the scale of the output's error", that is, how
    to use it. S itself is a named functional of the data, which the brief allows; the sentence
    is not. The diary's "with no hint" (11:40 UTC) is withdrawn.
  - The variance's atoms are my choice of functionals: S2 (the variance) and Q (the mean of the
    squares), the textbook scale of the sum of squares' cancellation. The proved B = 4(D + d +
    3)·u·Q + 6η uses Q: the model picked the scale among the atoms offered, it did not find it.
    The "nothing in the prompts suggested them" of 10:15 UTC is withdrawn for the attention and
    the variance; for the softmax the atoms are the generic ones (n, depths, R, M).
  - The docstring of `rdepth` said "a stale reference can lag the maximum by τ at each right
    step", an invariant of mine. It was in every prompt of M4 (exact, overflow, the τ-parametric
    B and its proofs) and of M5's certificates. M5's elites have no parameter and no stale
    reference, so the sentence did not describe them, but the brief's rule is broken; the τρ term
    of the B of 12:15 UTC may come from it.
  - The docstrings are neutral now (tests), and M4 runs again in the closed sandbox.
- **The measurements.** A run that overflows counted as a broken bound in `fpbound` and `fpcheck`
  (overflow is outside the model; `policyrun` already skipped such runs), and crashed the
  attention's path; such runs are now skipped. The 'random' merge order of the attacks was the
  same tree every time; it is now drawn from the climb's generator. The statements read the
  normalizer at the element 0, the adversary at the row's maximum: the two agree for outputs
  exp(x − c)·g with c and g free of x, which the library's four softmax programs and both policies are; other
  outputs now get no statement. The policy runner assumed the parameter is named `tau`, and a
  parameter named like a binder of the statement (`lo`, `hi`, …) would have been shadowed; the
  first is fixed, the second refused. The cert arm of M5 showed the parent's certified bound to
  the proposer as a GPU time in microseconds (fixed; M5's runs had it). The scalar-path and
  float16 checks of `libm.json` were inline scripts; they are now in `libm.py`, which reproduces
  the file byte for byte.
- **A comment of mine was wrong (negative).** The depth hypothesis (d + D + 1)(u + ue + ul) ≤
  1/16 holds in float32 only while d + D + 1 ≤ 104,857, not for "every float32 run": for the forms
  that call both `exp` and `log` (the one-field softmax and M5's one-field elites) a left fold
  over more than about 10⁵ blocks is outside the proved bound; the forms without `log` may take
  ul = 0 and reach about 2·10⁵. Every run of the session is far inside (depths up to 63 with
  blocks of 64; `results/m3/summary.json`, settings).
- **Refuted by the second agents**, among others: that the policy adversary compares B with runs
  that break the statement's hypotheses (with float32's η they do, but with no subnormal result
  each such run is a run of the model with η = ηe = 0, which the theorem covers), and that the
  lemmas cut from the prompt (`sum_tree_error`) leak through the prover's Lean environment (they
  are there, but a search finds them only from a goal already written in their form).
- **A side effect of the review.** One reviewing agent ran Lean's package manager without the
  session's settings and installed a 3.2 GB† copy of the toolchain in the home directory; removed.

## 28 Nov 2026, 13:05 UTC: checkpoint: F3 and F4 counted again; the spend

- **F4 was miscounted by my summary (negative).** `fpreport` also compared the certified order of
  a pair with an unproved bound: Welford's record arrived (both agents timed out after an hour,
  `results/m3/agent/VarianceWelford-agent.json`), its proposed B entered the comparison, and the
  variance pair read "agrees". A B that is not proved certifies nothing: the pair is now
  "unresolved" (`results/m3/summary.json` at commit 5345262). F4 agrees on 2 pairs of 3; the
  third is open.
- **F3, read again.** The one-shot prover's records hold 11 bounds that survived the adversary;
  it proved none ($15.42; `results/m3/SoftmaxOnline.json`, `SoftmaxLse.json`, `v2/`, `v3/`). All
  11 were on statements later shown false (versions 1 and 2, and the attention's version 3). Its
  run on the one-field softmax's version-2 statement and its runs on the valid version-3
  statements of the two softmax forms and the two variances left their prompts
  (`results/m3/v2/prompts/SoftmaxLse-*.txt`, `results/m3/v3/prompts/`) but no record: the
  processes ended without writing one, and the "INCOMPLETE" outline quoted at 10:15 UTC is in no versioned file. So F3 is
  falsified as worded, 0 of 11, but the one-shot prover's rate on valid statements was never
  measured.
- **Spend so far: $52.93 at list price, a lower bound** (`results/m6/spend.json` at commit
  5345262, from `spend.py`; later runs add to it): M3 $35.11, M4 $6.63, M5 $10.89, M4's runs
  again $0.30. The agentic prover's 25 attempts, 3 of which timed out with no cost reported,
  cost $36.15; the one-shot rounds $15.42.
  Not counted: the session's reviewing agents, M5's certificates computed before its bug, and
  the one-shot runs that ended without a record (above).
- Tests: 263† passed, 2 skipped; ruff clean.

## 28 Nov 2026, 13:10 UTC: M4 again, in the closed sandbox and without the hint

Everything of M4 that had seen the sentence on the stale reference ran again, with the neutral
docstrings, the agent's tools denied the repository and the home directory, a `lean` that refuses
file IO, and the judge's fresh directory (`results/m6/m4/`, prompts included):

- **Exact over ℝ for every merge tree**, again: sonnet, 7 turns, 55 s, $0.09.
- **The overflow condition** (the sum at most n·e^(τρ)), again: sonnet, 10 turns, 102 s, $0.21.
- **The floating-point bound without subnormal results** (`fp-nounderflow`, the weakened statement
  named apart: F.η = 0 and F.ηe = 0), with a new proposal. Without the sentence the model did not
  propose a τρ term: its B, 2(d+1)R·u + 2D·u + 4d·u + 2(d+1)·ue, does not depend on τ at all. It
  survived the adversary (τ in {0, 2, 8}, right combs included, `results/m3/summary.json`,
  settings; tightness 28.2 on that attack)
  and sonnet proved it in 44 turns, 11 minutes, $1.09. It is M3's bound for the state that always
  rescales, term for term once η = ηe = 0: a stale reference is some element's value, so it lags
  the maximum by at most R, and relative roundings do not care how large the stale sum grows. So
  the threshold costs no accuracy in the bound, only the overflow margin n·e^(τρ). The hinted B
  of 12:15 UTC, (11/10)(uD + 2ud + ue + ue·d + 2uR + 2uτρ + 3u), is tighter while τρ stays well
  below d·R, and it was proved too; both stand, the first with the caveat of the hint.
- **The full statement** (subnormal results allowed, version 4's stale hypothesis): the model's
  new proposal, 2D·u + 2ue + 2R·u + 4d·ue + 2d·τ·u + 8d·u + 4u, has a τ term with the depth in
  place of the right depth; it survived the adversary and is with the agent. The run of 10:35 UTC†
  (with the hint, in the old sandbox) is still on its second proposal.
- **Welford**, M3's open program, runs again in the closed sandbox with two hours per attempt†:
  two new proposals (sonnet's and opus's runs), and M3's own B again. The new proposals, 32(d +
  D + 2)·u·Q + 8(d + D + 2)·η and 3(d + D + 6)·u·S2 + 30(d + 1)(d + D + 6)·u·M² + 20(d + 1)²·η·(1 +
  R)², are valid for the adversary but loose: at a mean of 10⁴ either would certify Welford as
  worse than the sum of squares, the reverse of the measured order. `fpreport` now takes, for
  each program, the tightest of its proved bounds at each point.

## 28 Nov 2026, 13:25 UTC: F1 on every proved bound; opus, as prover, refutes the two Welford proposals of its run

- **F1 now covers every proved error bound.** The bounds of M5's one-field elites and of M4 had
  only had the short attack of their proposal (the online elite had `fpcheck`'s long one); each
  now had the policy adversary's long one (the policy adversary, 4 seeds,
  400 steps; `certsearch.py --arm f1`, `policyrun.py --kind f1`). None broke: M5's online elite
  12.1 (as with `fpcheck`, 12.2), its one-field elites 11.0 and 5.8 (`results/m5/f1/`); M4's
  hinted no-underflow B 11.2 (`results/m4/nounderflow/`), the clean one 18.4 (`results/m6/m4/`;
  28.2 on its short attack). Over every proved bound of the session, B is 4.9 to 20.3 times the
  worst error found.
- **Welford (M3), with opus: both new proposals refuted by the prover (negative).** 32(d + D +
  2)·u·Q + 8(d + D + 2)·η survived the float32 adversary, but opus gave a counterexample in 3
  turns: a rounding of the mean in one merge, amplified by the next merge's squared difference,
  gives twice the bound. The second proposal, 256(d + D + 2)·u·Q + 64(d + D + 2)·n·η, fell the
  same way in 9 turns: with one element A = 2¹⁵ among 2³¹ the error is about u·A/2 while the
  bound stays near 8,704·u, the error grows like √m and the ratio like √m/(512(log₂ m + 4)): no bound of
  the form c·depth·u·Q holds
  (`results/m6/m3-opus/`, $1.20 with the proposals). Neither counterexample is in float32's
  reach of n ≤ 4,096: the prover is the stronger judge, as at 10:05 UTC. Sonnet's run (a B with
  u·M²) and M3's own B are with the agents.

## 28 Nov 2026, 14:10 UTC: Welford proved, loosely, and F4 falls on the variance pair (negative)

- **Welford has a proved bound** (sonnet's run in the closed sandbox, its first proposal; 150
  turns, 51 minutes, $5.29, 1,158 lines with 33 lemmas of its own; the three standard axioms;
  `results/m6/m3-sonnet/`): |v̂ − var| ≤ 3(d + D + 6)·u·S2 + 30(d + 1)(d + D + 6)·u·M² + 20(d +
  1)²·η·(1 + R)². F1 holds, but the bound is loose: 9,352 times the worst error the long attack
  found (`results/m6/m3-sonnet/f1/VarianceWelford.json`), against 4.9 to 20.3 for every other
  proved bound. The u·M² term is the size of the data squared, where Welford's real error is
  relative to the spread.
- **F4 is falsified on the variance pair** (`results/m3/summary.json`). At a mean of 10⁴ and a
  spread of 0.1 this bound certifies Welford as 134 times worse than the sum of squares
  (certified ratio 0.0075), while the measured errors put Welford 4.1 million times better. The
  brief's test asks the certified order to match the measured one on every pair whose errors
  differ by more than 10 times (`results/m3/summary.json`, settings, F4_far_ratio); with the bounds proved so far it does not on this pair. A valid
  bound decides nothing about a ranking unless it is tight: the same lesson as M5's certified
  search, now on a theorem. M3's own Welford bound, which would rank the pair right (certified
  ratio 1,017), is still with the agent.
- **The full τ-parametric statement, again not proved.** The clean run's first proposal
  (2D·u + 2ue + 2R·u + 4d·ue + 2d·τ·u + 8d·u + 4u): sonnet stopped after 20 minutes and 4 turns
  on an error of the model's API (its safeguards flagged the reasoning, a false positive), and
  opus timed out after an hour with no output (`results/m6/m4/SoftmaxConditional-fp.json`,
  proposal 1).
  The hinted run's second proposal failed the same way: sonnet gave up after 31 minutes, naming
  the absolute errors η and ηe of a stale sum as the obstacle ("several hundred lines of delicate
  real analysis"), and opus timed out (`results/m4/v4/`). Both runs go on with their next
  proposal.

## 28 Nov 2026, 15:05 UTC: the τ-parametric bound proved (with the hint); Welford's tight bound proved; F4 holds again

- **The full τ-parametric statement is proved**, in the form of version 4 (subnormal results
  allowed; the stale hypothesis n·e^(τρ)(η + ηe) ≤ u): |log Ẑ − log Z| ≤ 3(uD + 2ud + ue + ue·d
  + 2uR + 2uτρ + 3u) for every τ ≥ 0 and every merge tree, ρ its right depth. It came from the
  run started at 10:35 UTC†, before the review (its first proof attempt began at 10:37 UTC, the
  time its sandbox's name records in `results/m4/v4/SoftmaxConditional-fp.json`): its third proposal, the first two with the
  constant 11/10 and 2, which neither model proved; sonnet, 139 turns, 59 minutes, $6.17, 1,494
  lines (`results/m4/v4/`). That run had the sentence on the stale reference's lag in its
  prompts and the old sandbox, and its judge was the old one. So: the corrected judge accepted
  the proof again against statements generated again (below), F1 holds (tightness 30.7,
  `results/m4/v4/SoftmaxConditional-f1-fp.json`), and the theorem stands; that the model found
  the τρ term with no hint of mine does not. The clean run of the same statement, with a B whose
  τ term has the depth in place of the right depth, was not proved in its first proposal (13:10
  UTC) and is on the last attempt of its second.
- **Welford's own M3 bound is proved**, in the closed sandbox: |v̂ − var| ≤ 2(D + 7d + 6)·u·S2 +
  3(d + 1)(D + 3d + 2)²·u²·M² + 2RM·u·d(D + 2d + 1) + 6η(d + 1)²(1 + R)², sonnet, 222 turns, 96
  minutes, $14.83, 1,854 lines with 67 lemmas (`results/m6/m3-orig/`). F1 holds, tightness 336
  (`results/m6/m3-orig/f1/VarianceWelford.json`). With it, the tightest proved bound of each
  program ranks the variance pair as the measured errors do (certified ratio 1,017, measured 4.1
  million): F4 agrees on all three pairs (`results/m3/summary.json`), and M3's criterion is met.
  The falsification of 14:10 UTC stands as a fact about loose bounds: with only sonnet's proved
  bound (9,352) the same pair reads the other way.
- **The six proofs accepted since the review, judged again** by the corrected judge in fresh
  directories (the clean M4 three, the two Welford proofs, the τ-parametric one): 6 of 6, the
  statements unchanged once comments are removed (`results/m6/rejudge-after.json`).
- **The review of the numbers.** A workflow checked every number and claim of the entries from
  09:35 UTC on, of the README and of DESIGN against the versioned files: 77 findings, each
  checked by two more agents†; 62 held (`results/m6/audit.json`, numbers_review). They are fixed above: wrong figures corrected in place
  (2048² was 256² at the first merge; 785 lines were 783; 400 u was 524 u; the attention's two
  counterexamples had R·u = 8 and 10; one-shot F3's statements were all false; M5's elites were
  three, not two, and two of the plain runs' elites lack a certificate: the three-pass elite,
  kept by all three plain runs, has no statement, and plain seed 1's one-field elite got none), observations that no file records
  marked †, and the facts of the review recorded from their sources by `audit.py`
  (`results/m6/audit.json`: the review's 17 and 5, the integrity of the toolchain, the
  sandboxes, the deny rules). A claim of 09:35 UTC is a test now: the one-field softmax rounds as
  a hand-written float32 kernel, bit for bit.
- **Spend so far: $85.84 at list price, a lower bound** (`results/m6/spend.json`): M3 $35.11, M4
  $15.41, M5 $10.89, the runs again in the closed sandbox $24.43; 35 agentic attempts, $68.65, 5
  of them timed out with no cost reported. [15:35 UTC: the file now holds the 15:35 figures
  below; these are those less the clean run's second proposal: one attempt of $1.72, one more
  timeout (`results/m6/m4/SoftmaxConditional-fp-agent.json`), and the run's proposer, $0.08 for
  both proposals, recorded only when the run ended (`results/m6/m4/SoftmaxConditional-fp.json`).]

## 28 Nov 2026, 15:35 UTC: the clean run of the full statement ends unproved; the spend

- **The τ-parametric statement with subnormal results, in the closed sandbox without the hint:
  not proved** (`results/m6/m4/SoftmaxConditional-fp.json`). Both proposals, 2D·u + 2ue + 2R·u +
  4d·ue + 2d·τ·u + 8d·u + 4u and the same times 3/2, survived the adversary (tightness 29.1 and
  43.6 on its attack). In both, sonnet's attempt was stopped after about 20 minutes and 4 turns
  by the model API's safeguards (a false positive on its reasoning), and opus timed out after an
  hour with nothing written. So the full statement is proved only by the run that carried the
  hint (15:05 UTC); whether a clean run would get there is open, and two of its four attempts
  were cut by the API, not by the mathematics.
- **The agentic prover over the session**: 14 of the 18 obligations nobody showed false were
  proved; the four that were not are all this statement.
- **Spend: $87.63 at list price, a lower bound** (`results/m6/spend.json`): M3 $35.11, M4 $15.41,
  M5 $10.89, the runs again in the closed sandbox $26.22; 37 agentic attempts, $70.36, 6 of them
  timed out with no cost reported; the one-shot rounds $15.42. Not counted: the session's
  reviewing agents (two workflows of the review), M5's certificates computed before its bug, and
  the one-shot runs that ended without a record.

## 28 Nov 2026, 17:30 UTC: the last review of the text; F4 with M5's certificates (M6 closed)

- **A last review of the new text** (EVALUATION's summary, the entries from 12:35 UTC on, the
  corrections since 15:05 UTC, the README, DESIGN and the PR's text, each finding checked by two
  more agents†): 74 findings, 60 held, several of them one fault found twice
  (`results/m6/final-review.json`, from `audit.py --final-review`). All are fixed in place. The
  overclaims: "the policy theorems were proved again" without the hint, when the full
  τ-parametric statement was not; "a sandbox the agent can no longer leave", where the facts are
  the deny rules and a `lean` that refuses IO; "three hints removed", when the variance's atoms
  are still offered; a right comb attains 98% of the exponent τρ, not of n·e^(τρ); "the model's
  first proposal on every valid statement", when the τ-parametric statement with subnormal
  results was proved at the hinted run's third. Also wrong pointers, and observations no file
  records, now marked †.
- **F4 had counted M3's bounds only (negative).** M5 certified and proved the library's online
  softmax (digest fbc0a917) and a copy of the one-field state with its temporaries renamed
  (4f04f566, the same canonical digest), with bounds tighter than M3's at the reference points,
  on the same hypotheses. `fpreport` did not read them, so the "tightest proved bound of each
  program" of the docs was not what it used. It now counts M5's proofs of a program with the
  same canonical digest (`fpreport.same_program_in_m5`, a test). The certified ratios become 911
  at logits around 100 and 2,552 at 10⁴ (they were 382 and 1,071; measured, 102 and 12,370), in
  the same order; the variance pair is unchanged. F4 agrees on all three pairs
  (`results/m3/summary.json`).
- **A check of the fixes, after commit 7788443** (a workflow of 62 agents†: one per document on
  whether each held finding was fixed, five on the text changed since, two skeptics on each new
  finding; its record is not versioned). 24 new findings held† and 10 fixes were incomplete†;
  all corrected. The main one is negative: **no accepted proof calls the depth law.** The
  agent's proofs use it only through `fsum_bounds`, for the sums inside a block (9 of the 20
  proof files under `results/`), and prove their own induction over the merge tree. In Lean the
  law is instantiated only for sums (`sum_tree_bound`, `fsum_bounds`). EVALUATION.md said it
  "turns" each program's inequalities into its bounds, and "instantiated for softmax states, the
  attention and a variance merge"; both now say what happened. The bounds are still linear in
  the depth, as the thesis predicts. Others: the variances reach d + D + 1 ≈ 10⁶ (they call
  neither `exp` nor `log`); `summary.json` now gives the attempts and cost of the record that
  proved a bound, not of the first record (the attention, Welford); `lean` refuses a file that
  names IO, a check of the text, not every IO; the one-shot runs with no record are not in the
  spend.
- Tests: 269† passed, 2 skipped (268† at commit 7788443); ruff clean. Spend unchanged since 15:35 UTC: $87.63 at list price, a lower bound
  (`results/m6/spend.json`); the reviewing agents are not counted.

## 28 Nov 2026, 19:50 UTC: a review of PR 13 from outside; four corrections to the text

The person who set the task reviewed the branch at commit 2257fa4 and asked for four corrections
to the text before any other work, with no proof run again. The fourth (the spend against a cap
of $30†) was then withdrawn by the same person: there is no cap, and the spend is recorded at
every checkpoint as before.

- **Tightness had been measured only at small ranges (negative).** The F1 attack's worst runs
  have R from 0.7 to 27 (the F1 files), and the bounds carry an R·u term. `tightr.py` measures
  every proved bound with a logit range on rows that span exactly R = 4, 30, 100 and 1000, the
  largest logit at 0, with a climb that keeps the range (`results/m6/tightness-by-R.json`). The
  error stays at a few u (2.69 to 4.58 u at the worst runs against M3's online bound, 2.27 to 5.03 u
  against M5's), while the bounds
  grow. M3's online bound goes from 40.4 to 3,355 times the error, M5's from 19.6 to 494. The
  one-field bounds are 5,681 to 35,734 times above it at every R once the largest logit is 0,
  because of their n·u and M·u terms. The docs now give tightness by R.
- **"Does not depend on τ" said nothing.** The policy's bound without subnormal results contains
  R, and the reference never lags the maximum by more than R, so it says nothing about what the
  threshold costs. Withdrawn in EVALUATION.md and the PR.
- **Not FlashAttention-4's policy.** `policies.py` is a tree-merge model of conditional
  rescaling. FlashAttention-4's kernel is a left fold in which each new block computes exp(x − r)
  against the current reference, with no rescaled summary; there ρ = 1 and the sum is at most
  n·e^τ. With n = 4,096, float32 overflows at τ = 8 only from ρ = 11 on, and at
  FlashAttention-4's τ (8 in base 2, 5.545 in natural units) only from ρ = 15
  (`results/n5/splitkv.json`, from `splitkv.py`: overflow when ln n + τρ > ln Fmax). Renamed in
  EVALUATION.md, README, DESIGN, `policies.py` and the PR.
- **A saved statement's comment is wrong.** `results/m4/v4/SoftmaxConditional-fp-statements.lean`
  says that float16 satisfies `small F`; with η ≤ 2⁻¹⁰⁰ it does not (float16's η is 2⁻²⁵). The
  later statements say it right. The file stays as the prover saw it.
- Spend: none since 15:35 UTC, $87.63 (`results/m6/spend.json` at commit 544eef9). Tests: 271† passed, 2 skipped;
  ruff clean.

## 28 Nov 2026, 20:20 UTC: the gap plan: literature, G in the basis, the conjecture attacked, three proofs

The same person's plan (8 hours†; no spend cap; the strongest prover available, with parallel
attempts where needed) replaces the canonical certificate by a theorem. The conjecture is theirs
and is recorded as given from outside (`conjecture.md`, verbatim, the only text of this kind in
the prover's prompts): for the online softmax, every blocking and every merge tree,
|log Ẑ − log Z| ≤ u·G·(1 + small) + (D + 2d + c)·u + (d + 1)·ue + underflow terms, with
G = Σ p_i (max − x_i) = H(p) − (log Z − max) ≤ ln n. The prover is Claude Fable 5.2
(`claude-fable-5-2`), the most capable model in the API's reference.

- **N0, the literature: the plan's F3 holds in part (negative for the novelty).** One agent per
  source and a second one re-reading every positive finding (`results/n0/literature.json`).
  TorchLean (Lean 4, proofs by hand) already proves the p-weighted form for the online softmax as
  a left fold of blocks, FlashAttention-2's schedule: `onlineAverage_error` gives each key the
  allowance u(M − s_j) weighted by exp(s_j − M), plus a depth constant, and its guide gives the
  closed form with 2u·e^c·log N (the record's `others`). It covers neither every merge tree nor a reference that lags (its
  running maximum always rescales). Blanchard, Higham and Higham have the weighted form only in an
  intermediate step, (4.5), whose stated bounds keep R. Bonnot et al. (Why3) cover the unshifted
  log-sum-exp. Yang (Zenodo, on paper) bounds the split-KV merge with range terms. What is left to
  this plan: every merge tree, a lagging reference, proofs by a model (the search asked about
  upper bounds; a lower face was not looked for).
- **The fixed basis** (`basis.py`): n, R, M, G and ln n for logits, the same for every program;
  S2, Q (variance) and S, V (attention) are declared as offered by the earlier sessions. G's Lean
  definition `gapG` enters a statement only when its B uses G, so every earlier statement stays
  byte for byte (a test).
- **The instantiation is mine** (`gaprun.py`): B_GAP = u·G + n·u² + (D + 2d + 1)·u +
  (17/16)(d + 1)·ue + 4n(d + 2)(η + ηe). "(1 + small)" became an additive n·u²: a factor alone
  does not hold for every rounding the model allows (u up to 1/256 there), while the second-order
  term of log Σ p_i e^(u t_i) is at most 0.273·n·u². The other constants cover −log(1 − u) and
  −log(1 − ue) under the depth hypothesis; the underflow terms are M5's.
- **The plan's F1 does not hold**: no float32 run of the adversary of M3, nor of rows of range
  exactly R, exceeds B_GAP. Its tightness is 6.8 on M3's families and 14.1, 8.4, 15.4 and 12.8 at
  R = 4, 30, 100 and 1000 (`results/n1/gap-attack.json`): flat in R, where M3's bound went from 40
  to 3,355.
- **G ≤ ln n is proved** (Fable 5.2, 3 turns, 51 s, $0.30; `results/n1/GapLog-*`).
- **N2, the lower face, is proved in Lean**: for every rounding F and every row of at most 2^D
  elements there is an admissible evaluation of one block whose error is at least u·G (every
  subtraction rounded by −u, then Jensen); Fable 5.2, 9 turns, 116 s, $0.69
  (`results/n2/SoftmaxOnline-gap-lower-*`). The error does reach u·G, so no bound below u·G
  holds; that does not show that B_GAP's constant 1 cannot be lowered, since on one block of at
  most 2^D elements u·G ≤ u·ln n < (D + 1)·u, a term B_GAP already has. [Corrected at 21:45 UTC,
  the review of the gap plan's text: this line first said the constant could not be lowered.]
- **N2 in float32** (`results/n2/gap-table.json`): rows that make G large and whose subtractions
  round (the maximum's low bits drawn, then a climb that keeps R), against B_GAP: tightness 3.6 to
  4.7 at n = 256, 5.2 to 6.7 at 1,024, 7.2 to 11.3 at 4,096 and 8.6 to 11.9 at 16,384. The plan's
  F2 (above 10 at every R from 4 to 1000) holds at no n. At 16,384 the worst runs are deep left
  folds: their error, 43 to 47 u, comes from the depth terms, not from G.
- **N3, FlashAttention-4's loop, measured** (`fa4.py`, `results/n3/fa4-tau.json`): a float32
  simulation of the kernel's left fold, each block reading the reference. For τ from 0 to 16 the
  worst error found is 10 to 12 u, flat; rows built to make the reference lag (up to 15.8 at
  τ = 16) have errors of 0.4 to 2.4 u before the climb (the record's `by_start_before_the_climb`);
  with no rescale at all (a lag of 34) the error is 28.7 u. The plan's F4 (more than linear in τ)
  is not observed. The bound B_FA4 = u·G + 2u·τ + n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue
  (B_GAP's form with 2u·τ, d = blocks − 1 and, under n·e^τ(η + ηe) ≤ u, the underflow terms folded
  into 2(d + 1)·u) holds on every run (tightness 7.7 to 25.0). [Corrected at 21:45 UTC: the
  measurement first took D = log₂ of the block for the depth of numpy's float32 sum, which is 18
  for 128 elements and 19 for 256 (`fa4.numpy_sum_depth`, a test); with the right depth the
  tightness rose from 7.3–24.5 and no error changed.]
- **N3 in Lean: a statement refuted by the prover (negative).** The loop's statements are
  generated by `fa4.py` (`FFold`, a left fold whose blocks read the state; not yet a construct of
  the IR). Version 1's sum bound, d ≤ 2·n·e^τ, is false: Fable 5.2 gave a counterexample in 8
  turns (u = 1/256, τ = 512, two blocks: the rounding of x − r ≤ τ multiplies a term by e^(uτ))
  (`results/n3/FA4Loop-sum-agent.json`). Version 2 adds u·τ ≤ 1/16, which float32 meets for every
  τ ≤ 2²⁰; both its statements are with the agents, and version 1's error bound too.
- **N1: the gap theorem is proved.** For the online softmax, every blocking and every merge tree,
  |log Ẑ − log Z| ≤ u·G + n·u² + (D + 2d + 1)·u + (17/16)(d + 1)·ue + 4n(d + 2)(η + ηe): no R,
  and no factor of the depth in front of the data term. Three Fable 5.2 agents in parallel; the
  first was accepted by the judge (three standard axioms) after 5 turns, 13.5 minutes and $5.53,
  881 lines with 25 lemmas of its own, and the other two were stopped then
  (`results/n1/SoftmaxOnline-gap-*`). **The corollary** u·ln n in place of u·G holds: the two
  accepted proofs as helper theorems and three lines that combine them, judged by the same judge
  (`results/n1/SoftmaxOnline-gap-lnn*`). Where TorchLean's bound is a left fold, this one holds
  for every tree.
- **N5** (`SPLITKV.md`, `results/n5/splitkv.json`): the overflow rule in closed form per format,
  n and right depth; a float16 accumulator overflows at FlashAttention-4's τ already in a left
  fold.
- Spend: $94.64 at list price, a lower bound (`results/m6/spend.json` at commit 976cdd9: N1 $5.83, N2 $0.69, N3
  $0.48 so far; two attempts stopped when a parallel one was accepted report no cost, and the
  running agents report when they end). Tests: 274† passed, 2 skipped; ruff clean.

## 28 Nov 2026, 20:35 UTC: N4, the gap theorem for bfloat16 and float16; FlashAttention-4's sum bound

- **N4: the statements were empty for the low formats, and version 5 is proved.** `small F`
  asked η ≤ 2⁻¹⁰⁰, which float16 (η = 2⁻²⁵) does not meet, and the depth hypothesis
  (d + D + 1)(u + ue + ul) ≤ 1/16 left bfloat16 only trees of a few levels. Version 5
  (`gaprun.py`, `formats_file`) asks u, ue, ul ≤ 1/16 and no bound on η in `small F` (n(η + ηe) ≤ u
  stays), and depth times rounding at most 1/4; the constants grow from 1 on (D + 2d + 1)·u and
  17/16 on (d + 1)·ue to 9/8 on both, since −log(1 − x) ≤ (16/15)·x for x ≤ 1/16. Its B, u·G + n·u² + (9/8)(D + 2d + 1)·u + (9/8)(d + 1)·ue + 4n(d + 2)(η + ηe), is proved
  for every blocking and every merge tree: two Fable 5.2 agents, the first accepted after 8 turns,
  17.7 minutes and $6.63 (`results/n4/SoftmaxOnline-gap-v5-*`). With exp and log rounded to the
  format (ue, ul ≤ 2u), float16 now meets it whenever n(η + ηe) ≤ u, up to n = 8,192, and
  d + D + 1 ≤ 102; bfloat16 whenever d + D + 1 ≤ 12. The version-4 theorem stays
  the one for float32.
- **N4 in floats** (`results/n4/formats-check.json`): `fsem`'s bfloat16 and float16 runs of the
  online softmax, every operation rounded to the format, rows of range 4 and 30, n from 256 to
  4,096, left and balanced trees: no run inside version 5's hypotheses comes above its B (the
  largest error / B is 0.104). In bfloat16 every run at n = 4,096 and blocks of 64 or 256 falls
  outside them (the depth hypothesis), and 8 of 32 at n = 1,024.
- **N3: FlashAttention-4's sum bound is proved** (version 2, with u·τ ≤ 1/16): for every schedule
  of the loop and every rounding with version 4's `small F` (not float16), n·e^τ(η + ηe) ≤ u and
  (blocks + D)(u + ue + ul) ≤ 1/16, the running sum is at most 2·n·e^τ; Fable 5.2, 9 turns, 4.5 minutes,
  $1.70 (`results/n3/FA4Loop-sum-v2-*`). The loop's error bound (version 1 and version 2) is still
  with the agents.
- **N6 prepared, not started** (the plan: only once N1 to N3 are closed). For the attention,
  Σ p_i·|v_i|·(max − s_i) ≤ V·G and the normalizer adds S·u·G, so the gap form of its bound is
  3(V·u·G + S·u·G + V·n·u² + S((d + 1)·ue + (2d + D + 2)·u)) + the version-4 underflow terms; no
  float32 run exceeds it (`results/n6/attention-attack.json`: tightness 13.2 on M1's families, 20.7
  to 49.4 at R = 30 to 1000, where version 4's is 1,348 at R = 1000).

## 28 Nov 2026, 20:40 UTC: N3 closed: FlashAttention-4's loop costs 2u·τ, a theorem

- **The loop's error bound is proved** (version 2, `results/n3/FA4Loop-error-v2-*`): for every
  schedule of FlashAttention-4's loop (a left fold whose blocks read the reference, rescaling only
  when a block's maximum exceeds it by more than τ), every rounding with version 4's `small F` (not
  float16), u·τ ≤ 1/16, n·e^τ(η + ηe) ≤ u and (blocks + D)(u + ue + ul) ≤ 1/16, |log Ẑ − log Z| ≤ u·G + 2u·τ + n·u² + (D + 4d + 3)·u + (17/16)(d + 1)·ue, d
  the number of blocks less one. The conjecture's lag term is a theorem: the threshold costs 2u·τ,
  additively, about 11 u at FlashAttention-4's τ. Fable 5.2, 34 turns, 25 minutes, $10.16.
  [20:56 UTC: version 1, without u·τ ≤ 1/16, is proved too (42 turns, 48 minutes, $15.23,
  `results/n3/FA4Loop-error-*`): the error bound does not need that hypothesis; only the sum bound
  does. 21:04 UTC: the second batch on version 2 ended with both of its attempts accepted too
  (28 and 37 turns, $15.44, `results/n3/FA4Loop-error-v2b-agent.json`): three of three attempts
  on that statement were proved.]
- With the sum bound of 20:35 UTC, N3 is closed: both of the loop's statements are proved, and
  the float32 measurement does not show F4. Still running, after the fact: version 1's error bound
  (without u·τ ≤ 1/16) and a second batch of two attempts on version 2, started before the first
  was accepted; they are left to end, since stopping them from outside would leave agents running
  with no record of their cost.
- **N6 started**: N1 to N3 being closed, two Fable 5.2 agents on the attention's gap form.

## 28 Nov 2026, 21:25 UTC: N6, the attention in the gap form, proved; every step of the plan done

- **The attention's bound in the gap form is proved** for every blocking and every merge tree
  (`results/n6/AttentionOnline-gap-*`): |w − attn X| ≤ 3(V·u·G + S·u·G + V·n·u² + S((d + 1)·ue +
  (2d + D + 2)·u)) + 5n·η + 3(d + 1)·n·ηe·V + 3S·n(η + (d + 1)·ηe), G of the scores. Fable 5.2,
  the first of two attempts, 67 turns, 45 minutes, $14.65; the second was stopped. The data term
  is not S·u·G alone: an element's weight in the output carries |v_i|, so Σ p_i·|v_i|·(max − s_i)
  enters, which V·G bounds; it replaces version 4's 3S·R·u, and its tightness at R = 1000 is 49.4
  where version 4's is 1,348 (`results/n6/attention-attack.json`).
- With N6 every step of the plan is done: N0 (the literature), N1 (the theorem and its corollary),
  N2 (the lower face, the tightness by R and n), N3 (FlashAttention-4's loop: both statements),
  N4 (bfloat16 and float16), N5 (the closed-form page), N6 (the attention).
- Spend: $158.45 at list price, a lower bound (`results/m6/spend.json`); the gap plan's share is
  N1 $5.83, N2 $0.69, N3 $43.01 (with the runs that went on after the first proof), N4 $6.63,
  N6 $14.65, $70.81 in all; four attempts stopped when a parallel one was accepted report no cost.
  Tests: 274† passed, 2 skipped; ruff clean.

## 28 Nov 2026, 21:50 UTC: the review of the gap plan's text; what it corrected

A workflow checked the new text (EVALUATION's gap section, the entries from 19:50 UTC, SPLITKV.md,
the README and DESIGN changes, the PR's text, the drivers' docstrings) against the files, each
finding attacked by two more agents†: 52 findings, 49 held, several of them one fault found
twice (`results/n6/text-review.json`, from `audit.py --gap-review`). All are fixed. The ones that
change a claim:

- **The lower face does not show that the constant 1 cannot be lowered (negative).** It proves that
  the error reaches u·G on one block of at most 2^D logits; there u·G ≤ u·ln n < (D + 1)·u, a term
  B_GAP already has, so a bound with a smaller constant in front of u·G is not ruled out. The text
  now says the data term is reached and that the constant's minimality is open.
- **bfloat16's coverage is small**: version 5's depth hypothesis holds for bfloat16 only while
  d + D + 1 ≤ 12, so on rows of at most 2,048 logits (n ≤ 2^(d + D)); "the low formats meet it"
  became the limits for each.
- **FlashAttention-4's theorems keep version 4's hypotheses**: `small F` (not float16) and the depth
  hypothesis, which the text had left out when stating them.
- **A merge that always rescales lands on the larger reference, not on the maximum**: that split-KV
  designs with such combines keep ρ = 1 is an argument, not a theorem; SPLITKV.md and `splitkv.py`
  say so, and that the rule leaves the rounding out.
- **A bug in `fa4.py`**: the depth of numpy's float32 sum, 18 for 128 elements and 19 for 256, not
  log₂ of the block (see the 20:20 UTC entry; a test). Also: TorchLean's closed form now has its
  source in `results/n0/literature.json`; N1's proof has 25 lemmas of its own, not 28; the
  literature search was for upper bounds, so it says nothing about lower faces; the spend lines
  of earlier entries now name the commit whose `spend.json` they quote.
- Spend unchanged since 21:25 UTC: $158.45 at list price, a lower bound (`results/m6/spend.json`);
  the review's agents are not counted. Tests: 275† passed, 2 skipped; ruff clean.

## 29 Nov 2026, 08:25 UTC: the plan of 29 Nov; T0, the judge and the sandbox

The plan of 29 Nov (from outside, after an independent check of the branch at `3a4f372`):
the gap theorem holds, but "FA4's loop" is not the public kernel (the carried sum enters the
block's reduction, the base-2 exponent leaves a term in the logits' level, two different exps),
the adversary is weak (rows built by hand reach a tightness of 2.5–2.9† where the tables say
8–15, `results/n1/gap-attack.json`), the literature is further on than N0 said, and the sandboxes were open to each other.
Its steps: T0 the judge, T1 a constructive adversary and every table again, T2 the complete
lower face, T3 the kernel's own model, T4 the machine finds the functional, T5 the texts, T6
shared lemmas and a replay. Its numbers come from emulations outside this repository: each one
used here is measured again first, except the tightness of the review's hand-built rows (†).

- **The ten proofs of N1–N6, judged again** (`results/t0/rejudge-gap.json`, `rejudge.py --set
  gap`): 10/10 accepted, axioms ⊆ {propext, Classical.choice, Quot.sound}, each statement module
  generated again byte for byte equal to the saved one, each saved proof module equal to what the
  generator writes around its text; the sha256 of statements and proof is recorded. Version 1 of
  FA4's statement (without u·τ ≤ 1/16) has its generator back (`fa4.statement("error", 1)`; a
  test compares it with the saved file).
- **The sandbox, closed** (`agentprove.py`, `leanmcp.py`): a new root `C:\dev\fpbox3`, each
  sandbox a folder named by 64 random bits; both earlier roots denied; every other entry of the
  root denied by name when an agent starts, the parallel attempts of a statement all created
  before any starts; no shell: the agent checks Lean through one MCP tool that takes a file name
  of its sandbox and refuses `include_str`, `#eval`, IO and elaborator code; the whole transcript
  of every attempt kept (gzipped stream-json, the home directory written ~) and audited, and an
  attempt that read a file outside its sandbox is not accepted; every accepted proof records the
  sha256 of its statements and proof.
- **Two holes found by testing the closure, before any prover ran (negative)**: Claude Code's
  file rules do not read `[!c]` or `[^c]` as a negated class, and a rule naming a prefix of the
  own folder denied the own folder (rules match as path prefixes), so "every name but this one"
  cannot be written as a pattern; and a bare `Write` in the allowed tools let a test agent write
  `C:\dev\fpbox3\escape.txt`, outside its sandbox. Hence the siblings named one by one, and
  `Write(./**)`, `Edit(./**)`. The recorded test (`results/t0/sandbox-test.json`, `audit.py
  --sandbox-test`, haiku): of 21 actions the 4 allowed ones work (own file by relative and
  absolute path, the lean tool on own files), the other 17 fail — a sibling whose name shares
  the token's first six characters (also in capitals with forward slashes, and by Edit), another
  sibling, an earlier sandbox, the repository by two spellings and a UNC path, two directory listings (EISDIR), writes outside, `..` for the tool,
  a Lean file doing IO, one with `include_str`, a shell; no file written outside; the audit finds
  no leak.
- **What T0 cannot settle**: the runs of N1–N6 kept no transcript, so whether an agent read a
  sibling's file then cannot be checked; the judgement does not depend on it, the claim "proved
  by a model unaided" does.
- Spend: the sandbox tests cost under $0.02 (three trial runs before the recorded one, †); the
  ledger is unchanged at $158.45 (`results/m6/spend.json` at commit c62f137). Tests: `test_fp.py` 42 passed; ruff
  clean.

## 29 Nov 2026, 09:40 UTC: T2, the lower face complete; T3 begun (the kernel read and measured)

- **The lower face, on every tree and with the depth terms** (`lowerface.py`, `results/t2/`; all
  four proved by Fable 5.2 in the closed sandbox, 3 to 11 minutes each, $6.63 in all, transcripts
  audited, no read outside): L1, every merge tree whose blocks have at most 2^D logits: an
  admissible evaluation with error ≥ u·G (N2 had one block). L2, perfect trees with blocks of
  exactly 2^D: error ≥ u·G + (D + 2d)·u + (d + 1)·ue − (D + 2d)·u² − (d + 1)·ue², so a = b = 1.
  L3, the variant where exp(0) = 1 and a product by exactly 1 is exact (what a machine does): for
  every row only u·G + (D + d)·u − (D + d)·u² (the side of a merge holding the larger maximum is
  exact). L4, the variant on rows whose block maxima rise along the leaves: error ≥ u·G + (D + d)·u
  + w·(ue + d·(u + ue)) − rest, w the share of the first block's terms below its maximum: as
  w → 1 it is L2's face.
- **The ratio in the model** (`results/t2/model-ratio.json`; B_GAP over the proved face, float32's
  u and ue = 4u, perfect trees, D = 6–8, d = 0–6): 1.05–1.13 with L2; with L3's every-row face
  1.39–4.06 (above 2 once d ≥ 2 at G = 0). The plan's falsifier (the ratio in the model above 2 on
  balanced trees) does not fire: L2 and L4 reach B_GAP within 13% where the rows allow it. L3 guarantees
  only u·G + (D + d)·u on every row (corrected at 14:30 UTC: a lower face cannot show that no
  evaluation comes near B_GAP). Whether some admissible evaluation of the variant comes near B_GAP
  on rows with one heavy key at its block's maximum is not settled, as no upper bound for the
  variant is proved; a bound that knows which keys sit at their reference might be smaller there (a
  target for T4, not a theorem here).
- **The kernel read** (`results/t3/fa4-source.json`: one reading per topic and one skeptic per
  reading, at commit 6de69f35; the literature likewise in `results/t5/literature-check.json`):
  the review's three differences hold. The carried sum enters lane 0 of `fadd_reduce` and meets
  N/8 + 3 additions per block (19 at N = 128); the exponent is `fma(S, c, −fl(m·c))` and the
  rescale's `fl(fl(m_old − m_new)·c)`, the threshold tested on the latter; the elements' exp2 is
  the hardware's on most positions and a degree-3 polynomial on 12.5–25% of them (frequency 16,
  10 or 8, `start_frg` 1), the rescale's always the hardware's. The warp vote gates only O's
  multiplication. Blocks are visited from the last one down.
- **The review's numbers, measured again** (`fa4kernel.py`, an emulator with exact float32 FMA
  and polynomial; `results/t3/kernel-review.json`): the polynomial errs by at most 8.769·10⁻⁵ =
  1,471 u (review 8.77·10⁻⁵†); N3's bound with that ue charged per block is 50,175 u (review about
  50,000†). A row built against the kernel's order of summation reaches **607 u against N3's
  bound of 292 u** (18 + 31·19 = 607 additions on the heavy key's path, each rounding up; review
  493 u†). A row built for the logits' level (the old mass moved by one rescale between two
  references whose fl(m·c) residuals have opposite signs) gives 16, 93, 344, 668 u at levels 0,
  50, 250, 400 against 297 u (review 80, 308, 618 u† at 50, 250, 400). A heavy key 7.1 (log2)
  above a stale reference on a polynomial position: 1,459 u with the threshold 8, 1.1 u with the
  threshold 0 (review 1,211 u and 22 u†).
- **New (negative), not in the review**: the polynomial is inaccurate just below 0: p(1)/2 − 1 =
  −8.5·10⁻⁵, and for |x| < 2^-25 the fraction rounds to 1. A heavy key whose exponent is the
  residual of fl(m·c), negative, on a polynomial position errs by **1,321 u with the threshold
  0** (rescaled, so "at its reference"). Exact weight 1 at the reference holds on the hardware's
  positions or for a residual ≥ 0, not in general.

### 09:35 UTC: what I expect T4's loop to find, written before it is built (not in any prompt)

- softmax: G = Σ p_i (max − x_i), or H(p) or ln n in its place (the conjecture of 28 Nov).
- attention, with one shared exp: Yang's centred form: W = Σ p_i |v_i − o| times the depth terms,
  and Σ p_i (m − s_i)|v_i − o| in place of V·G, plus u|o| for the output's own rounding.
- the kernel (`kfold.py`): D·(blocks)·u for the order of summation, 2u·max|logit| for the level,
  ueE once and ueR per rescale, 2u·G and 3u·τ (the rescale's exponent rounds twice). The
  lag-dependence of the elements' exp I do not have in a closed form.
- Welford, every tree: the deviations' second moment S2 times the depth terms, and a term
  |μ|·Σ|x_i − μ|/n (the mean's rounding feeding the merges' δ = μ_R − μ_L) in place of M².

## 29 Nov 2026, 10:05 UTC: T3, the open schedule and the combine proved; T4's first round

- **N3's fold, renamed**: a fold with conditional rescaling after FlashAttention-4's rule, the
  logits exact and an exp of libm grade; what is proved holds for every τ ≥ 0 and every blocking.
  It is not FA4's kernel (09:40 entry).
- **The schedule left open, the rescales counted** (`kfold.py --kind nd-k`, `results/t3/T3-nd-k-*`;
  Fable 5.2, 21 minutes, $7.60, the second attempt stopped): at every block the loop *may* rescale
  to the running maximum and *must* when the block's maximum exceeds the reference by more than τ
  — FlashAttention-2 (always), every k blocks, FA4's rule, a rule tested on rounded values — with
  K the run's count of rescales: |log Ẑ − log Z| ≤ u·G + n·u² + 2u·τ + ((17/16)(D + d) + 3K + 3)·u +
  (17/16)(K + 1)·ue, under `small F` (float32 and bfloat16, not float16), u·τ ≤ 1/16,
  n·e^τ(η + ηe) ≤ u and (blocks + D)(u + ue + ul) ≤ 1/16; a schedule is covered with τ its largest
  lag between rescales. This is the plan's hypothesis, given from outside, verbatim: **it holds**.
- **The optimal threshold** (`kfold.py --threshold`, `results/t3/threshold.json`): with K at most
  min(d, Δ/τ), Δ the row's maximum less the first block's, the threshold's part of the bound
  2u·τ + K(3u + (17/16)ue) is smallest at τ* = sqrt((3u + (17/16)ue)·Δ/(2u)), in float32 with
  numpy's exp sqrt(3.625·Δ) natural units, when 4u·τ* ≤ d(3u + (17/16)ue) (Δ ≲ 0.9·d² in
  float32); otherwise τ = 0 is smaller: at Δ = 1000 and d = 31 it gives 224.75 u, against 240.8 u at
  τ* and 235.8 u at FA4's τ (corrected at 14:30 UTC). FA4's τ = 8·ln 2 is that optimum for Δ = 8.5; at
  Δ = 30 the optimum 10.4 gives 41.7 u where FA4's τ gives 50.3 u; at Δ = 100, 19.0 and 76.2 u
  against 141.8 u. That the threshold costs 2u·τ is the bound's property, not the loop's.
- **The split-KV combine as a theorem** (`--kind combine`, `results/t3/T3-combine-*`): FA4's
  `flash_fwd_combine.py` on finalized LSEs — weights exp2(fl(fl(L·c) − fl(M·c))), their sum along a
  tree of depth ≤ D, fl(log(sum) + M): |out − log Σ e^(L_s)| ≤ u + 4u·max|L| + 2u·(max L − min L)
  + 4η + (9/8)((2D + 2)u + ue + ul·ln T), for T ≤ 2^D splits, under `small F`, |c·ln 2 − 1| ≤ u,
  (D + 4)(u + ue + ul) ≤ 1/16 and u(max|L| + 1) ≤ 1/16. Version 1 had no η term and both provers refuted it
  (u = 0, η = 2^-100 makes its right side 0); version 2 proved by both attempts, 6–7 minutes,
  $4.15. With each split's error ε_s, the whole is at most max_s ε_s plus this (log Σ exp is
  1-Lipschitz in the max norm): an argument, not a theorem in Lean.
- **The attention under version 5 (negative)**: N6's bound with its constant 3 is false under
  version 5's depth hypothesis: both provers built runs where (1 + u)^(2h+2)/(1 − u)^(2h) − 1 tends
  to e − 1 ≈ 1.72 while 3·(2h + 2)·u is 1.5 (`T3-attention-v5-v1-agent.json`); version 2 has 4.
- **The safe τ per format** (`kfold.py --formats-table`, `results/t3/formats-tau.json`; the fold's
  version-5 hypotheses, ul = 0, blocks of 128, D = 7; certified only once `fold-v5` and `sum-v5`
  are proved): float32 to τ ≈ 77 at n = 4096 (the underflow hypothesis binds); bfloat16 to τ = 16
  (u·τ ≤ 1/16), and only for n ≤ 1024 (the depth hypothesis); float16 to τ = 3.47, 2.08, 0.69 at
  n = 256, 1024, 4096 (the underflow hypothesis n·e^τ(η + ηe) ≤ u), below FA4's 5.545.
- **T4, the grammar fixed first**: version 1 of `grammar.py` was committed (`3c6b186`, 09:53 UTC)
  before the loop produced anything: 23 atoms for a softmax program, named by their parameters
  (G is `W11top`, one of them), 52 for the attention, 12 for a variance.
- **T4, first round on the online softmax** (`results/t4/softmax-loop.json`): the proposer, in a
  sandbox holding the program, the grammar, the table and an empty history only, read the four files, called the
  check tool twice and proposed, first, D·u + 2d·u + ue + d·ue + W11top·u + second-order terms:
  the gap theorem's form, W11top being Σ p_i |x_i − max| = G. 7 turns, 56 seconds, $0.62; the
  transcript's audit shows no read outside its sandbox. The table did not show G's effect (the
  worst float32 errors come from the depths); the proposer took it from the program's semantics.
  The adversary and the provers are now on its candidates.

## 29 Nov 2026, 11:10 UTC: T3, the kernel's theorem; the formats; T1's softmax table

- **The kernel's model, proved** (`kfold.py --kind kernel`, `results/t3/T3-kernel-*`; Fable 5.2,
  68 minutes, 28 turns, $13.44, the other two attempts stopped; 1,593 lines; transcripts audited):
  for FlashAttention-4's forward row as read from the source — base 2 with the scale c a float,
  p = fl(m·c) per block, the exponents fma(S, c, −p), exp2 with relative errors ueE (elements) and
  ueR (rescale), the rescale's exponent fl(fl(m_old − m_new)·c) with the threshold tested on it,
  the carried sum a leaf of the block's tree of depth D, the schedule open (may rescale at any
  block, must when the rounded exponent is below −τ₂), K the rescales:
  |ln 2·p + log l − log Σ exp(S·c·ln 2)| ≤ (9/8)(2u·G + 3u·τ + 2u·lvl + (D·blocks + K + 2·blocks + 1)·u
  + K·ueR + ueE) + 4n·u², τ = τ₂·ln 2, lvl = max |logit|. The three new terms are explicit: the
  order of summation D·blocks·u (the carried sum meets the block's tree at every block, where
  N3's model added it once), the logits' level 2u·lvl, and the elements' exp apart from the
  rescale's (ueE once, ueR per rescale). Under `small F`, u(τ₂ + lvl + 1) ≤ 1/16,
  (blocks·(D + 2) + 2)(u + ueE + ueR) ≤ 1/16 and n·e^(2τ₂ + 1)(η + ηe) ≤ u. The candidate was
  written at 09:35 UTC, before T4's loop was built.
- **Against the kernel** (`fa4kernel.py --tightness`, `results/t3/kernel-bound.json`; ueR = 4u,
  ueE = 1,471 u where the schedule uses the polynomial, D = 19): each of the review's rows reaches
  its own term: the order of summation 607 u against 1,248 u (2.06, hardware exp only), the level
  668 u at 400 against 1,710 u (2.56), the heavy key lagging on a polynomial position 1,459 u
  against 2,493 u (1.71), the negative residual at threshold 0 1,321 u against 2,480 u (1.88).
  Where it is wide: lvl is the largest |logit| of any key, masked ones included (the references'
  levels would do), and ueE is charged to every element although a key at its reference on a
  hardware position, or with a residual ≥ 0, is exact to a few u (tightness 2,259 at threshold 0 on
  the peaked row with a positive residual: 1.1 u against 2,480 u).
- **The formats** (`results/t3/T3-fold-v5-*`, `T3-sum-v5-*`): N3's fold under version 5's
  hypotheses, with 9/8 (36 minutes, $9.66), and its running sum ≤ 2·n·e^τ under the same ($1.48):
  the safe-τ table (`results/t3/formats-tau.json`) is now certified. The attention under version 5:
  version 1 (constant 3) refuted; version 2 (constant 4) judged true with 10–14% slack and not
  proved by either attempt ($20.22); version 3 (constants 5, 10nη, 6) running.
- **T1's softmax table** (`results/t1/softmax.json`; the constructive adversary, B_GAP, blocks of
  256 summed along fsem's balanced tree, D = 8; mpmath agrees with float64 to the digits shown):
  n = 4,096, R = 4, 30, 100, 1000: left fold 3.53, 2.55, 2.65, 2.72; balanced 3.35, 2.53, 2.45,
  2.33; by n at R = 30, left 2.10 (256), 2.47 (1,024), 2.55, 3.34 (16,384), balanced 2.10, 2.35,
  2.53, 3.01. The worst rows at R ≥ 30 and n ≥ 1,024 are `t_rising` (block maxima rising, the mass in the
  first block, its terms just above 1/2) with G ≈ 0.66; at R = 4 the left fold's is `t_rising` with
  G = 1.87 and the balanced tree's `t_dense` (G = 0.70); on one block (n = 256) `t_peak` (G = 0).
  The old adversary's 14.1, 8.4, 15.4, 12.8 on the balanced tree (`results/n1/gap-attack.json`)
  become 3.35, 2.53, 2.45, 2.33. The review's hand-built rows still win two cells: 2.5† at R = 4
  (here 3.53) and 1.8–1.9† on one block (here 2.10); on R ≥ 30 and on balanced trees this adversary
  is the stronger (2.3–2.7 against 2.9†, and against 4–5†).

## 29 Nov 2026, 11:45 UTC: T4's first check passes: the loop found G, and Lean proved its bound

- **The loop's first form was too slow and was stopped**: it attacked each candidate on 216 cells
  before proving it, about 40 minutes a candidate on the loaded machine. A stop file read by its
  workers (`results/t4/STOP-form1`) ended it at its next attack; its record stays
  (`results/t4/softmax-loop.json`; the provers' in `Disc-softmax-r1c1-agent.json` and
  `Disc-softmax-r1c2-agent.json`: two candidates of round 1, both refuted by the provers). The
  second form (`discover.py`, `loop2`) attacks a round's candidates together on a lighter grid
  (n = 256 and 1024, R = 4 and 1000, both orders, the three strongest templates, two sweeps),
  proves the survivors in parallel, and runs the full grid on the proved ones only.
- **The online softmax, round 1** (`results/t4/softmax-loop2.json`): the proposer (isolated, 7
  turns, 64 seconds, $0.69, no read outside its sandbox) proposed four candidates, all with
  W11top·u (= u·G) and the depth terms. The adversary broke none (largest error/B 0.48 on the
  light grid). Three were refuted by the provers (candidates 1 and 4 with a negation the provers report Lean
  accepted, candidate 3 by hand; the judge saw only their files with `sorry`): they had no
  second-order term in ue (with u = 0 and ue = 1/64 a single exp(0) rounded down errs by
  log(64/63) > ue) or in u. The remaining one, candidate 2, **1.01·(D + 2d)·u + 1.01·d·ue + 1.01·ue +
  1.01·W11top·u + 2·W12top·u² + 2n·ηe + 2n·d·ηe + 4n·η, was proved** (Fable 5.2, 24 minutes, 31
  turns, $7.27, 984 lines; `results/t4/Disc-softmax-softmax-loop2-r1c2-*`): the error of the log of
  the normalizer, |log Ẑ − log Σ e^x| (the logits and their maximum exact), is at most it for every
  merge tree of non-empty blocks and every in-block sum of depth ≤ D, under `small F`,
  n(η + ηe) ≤ u and (d + D + 1)(u + ue + ul) ≤ 1/16. W11top is Σ p_i|x_i − max| = G and W12top is
  Σ p_i(x_i − max)², the second order of Jensen's inequality. Against the conjecture as instantiated
  by hand (B_GAP) the machine's bound is tighter wherever D + 2d + G < 100 (every cell of the
  loop's grid): no constant u term, at the price of 1.01 where B_GAP has 1 on (D + 2d)·u and u·G;
  1.01 where B_GAP has 17/16 on ue; and a second-order term in the data (2u²·Σ p(max − x)²) where
  B_GAP has n·u².
- **The first check's verdict**: the method found G without being told it — one unnamed member
  among 23 of a grammar fixed beforehand — on its first round (corrected at 16:10 UTC: against the
  plan's rule of no example, the proposer's prompt held one example of syntax,
  `(D + 2*d)*u + d*ue + 3*n*u^2`, with counts and rounding units and no data atom; the candidates
  reuse its depth terms, so what the loop found is the data term, not the depth terms), from the program's semantics (the
  data table did not show G's effect: the worst float32 errors come from the depths). The lower
  face of the proved bound and its fitness on the full grid are running.
- **The attention, round 1** (`results/t4/attention-loop2.json`): three of the four candidates (1,
  2 and 4) kept Yang's shape — the exp's and the subtraction's errors centred on the output
  (u·Σ p(m − s)|v − o| and (d + 1)·ue·Σ p|v − o|), the additions' not ((D + 2d + 1)·u·(Σ p|v| +
  |o|)); candidate 3 charged the subtraction as u·max|v|·G and the additions as
  2(D + 2d + 1)·u·max|v| — and all four were refuted by the provers: no absolute errors η, ηe (a run with a subnormal weight), no u² for the
  final division. Round 2 added them. Welford, round 1: all four refuted (no η term; u² at D = 0);
  round 2 running.

## 29 Nov 2026, 12:10 UTC: the softmax bound's lower face; Welford proved for every tree (T4)

- **The lower face of the softmax bound the loop found** (`results/t4/softmax-loop2.json`,
  round 1, candidate 2). Asked of the whole bound (perfect trees, blocks of exactly 2^D, an
  admissible evaluation reaching half of B less T2's second-order rest), it was refuted by both
  provers in one turn each (`Disc-softmax-softmax-loop2-r1c2-lower-whole-agent.json`, $0.63): no
  run reaches half of an absolute-error term (u = ue = 0, η > 0 leaves a leaf exact). Asked of its
  first-order part, **1.01·(D + 2d)·u + 1.01·d·ue + 1.01·ue + 1.01·W11top·u, it was proved**
  (`Disc-softmax-softmax-loop2-r1c2-lower-*`, Fable 5.2, both attempts about 5 minutes and 4
  turns, $3.42, 265 lines): on perfect trees some admissible run reaches half of it. The loop now
  asks the first-order part (`discover.first_order`).
- **Welford, round 2, candidate 1, proved** (`Disc-welford-welford-loop2-r2c1-*`, 35 minutes, 29
  turns, $11.53, 1,055 lines): for **every merge tree** t of non-empty blocks, every in-block sum
  along a tree of depth at most D, every row in [lo, hi] (`small F`: float32 and bfloat16, not float16; n·(η + ηe) ≤ u,
  n·u ≤ 1, (depth + D + 1)(u + ue + ul) ≤ 1/16), the population variance's error is at most
  6(D + d + 2)·u·Var + 2d(2d + 1)(D + d + 2)·u·Rng·Labs + 144(d + 1)³(D + d + 2)²·u²·Labs² +
  8(n + d)²·η·(1 + Labs²), with d the tree's depth, Var = umom 1 2 (the variance itself), Rng =
  max − min and Labs = max |x|. Against M6's bound (30(d + 1)(d + D + 6)·u·M², the level squared; corrected at 14:30 UTC: not
  hand-written but a model's proposal of 28 Nov, proved in M6's closed sandbox,
  `results/m6/m3-sonnet/`) the level enters once, times the spread, and the u-term is relative to
  the variance; M3's own proved bound (`results/m6/m3-orig/`, also a model's proposal, with the
  variance's atoms offered in its prompt) already had the level once times the spread, with
  2d(D + 2d + 1) where the loop's has 2d(2d + 1)(D + d + 2). Candidate 3 was refuted with explicit two-block rows; candidate 2 is still with its
  provers; the full-grid attack runs when the round's provers are done.
- **The attention, round 2**: candidates 1, 3 and 4 refuted (no ue² term: with u = 0 the shared
  exp's error perturbs the normaliser at second order; and |v − o| reaches 2V where candidate 4
  charged V); candidate 2 with its provers; round 3 follows.
- **T1, the lag near τ**: the rows that hold the lag near τ but leave the roundings to the search
  grow from 17.0 u (τ = 0) to 22.4 u at τ = 12 (20.8 u at τ = 16, not
  monotonically), 0.24–0.45 u per unit of τ (the run of 11:40 UTC: `git show
  009c2e9:discovery/results/t1/fold-tau.json`; the file now holds the run of 12:15): the search
  does not find 3,840 coordinated roundings. A template that builds them (`construct.t_lagtie`: the reference at −0.75P, P the
  power of two below τ, every x − ref a tie of round-half-even that goes up by u·P, the one
  rescale's exponent a tie too) gives, before any search, 4.7–5.8 u at τ = 1, 4.4–7.1 at 2, 3.9–8.0 at
  4, 10.9–13.5 at 8 ln 2, 10.8–12.2 at 8, 20.8–21.7 at 12 and 21.3–22.7 at 16 (both signs:
  `ties_before_search_u` in `results/t1/fold-tau.json`; corrected at 14:30 UTC, the console's
  figures were other draws): about 1.4–1.5 u per unit of τ from τ = 1 to 12, the order of the
  review's 1–1.4 u†. The sweep with it is running.

## 29 Nov 2026, 12:15 UTC: the lag near τ, measured again; Welford's bound in the model

- **The fold against τ, with the ties** (`results/t1/fold-tau.json`, `construct.py --tau`, n =
  4,096, blocks of 128, R = 30, three sweeps): the rows that hold the lag near τ with every
  τ-scaled rounding on one side (`t_lagtie`, then the search) reach 24.1 u at τ = 1, 23.7 at 2,
  22.4 at 4, 27.3 at 8 ln 2, 25.3 at 8, 34.8 at 12 and 37.6 at 16, against 17.0 u for the
  lagging rows at τ = 0: about 1.3 u per unit of τ over 0–16 (0.9 over 1–16), the review's
  1–1.4 u† reproduced. The worst rows at every τ > 0 stay the one-heavy-key rows with lag 0
  (43.4–45.9 u), so the worst case is flat in τ while the lagging rows are not; B_FA4's 2u·τ
  (32 u over 0–16) covers the 20.6 u the lagging rows gain.
- **Welford's proved bound in the model** (`welfordmodel.py`, `results/t4/welford-model-ratio.json`):
  at first order the model's largest error on a row is u·Σ|∂w/∂δ| (each rounding free in
  [−u, u]; reverse mode in float64, on perfect trees of blocks of 2^D, the only trees of depth D
  over 2^D leaves). The first-order part of the bound the loop proved, 6(D + d + 2)·u·Var +
  2d(2d + 1)(D + d + 2)·u·Rng·Labs, is 4.50 (D = 4) and 4.91 (D = 7) times that largest error
  on one block (d = 0); 7.5–17,088 times at d = 1; 24–260 times at d = 2–5 on rows whose block
  means differ, and up to 2,289 at d = 5 on rows of random elements, whose block means are
  equal (no merge sees the spread the bound charges). So no lower face at half exists for it: a
  face reaching B₁/2 fails already on one block. The bound is sound and holds for every tree; its
  level term grows as d³ where the model's grows at most about linearly in d (two halves at D = 4:
  5,005 u at d = 1 to 9,007 u at d = 5; alternate blocks: 5,005 u at every d).

## 29 Nov 2026, 12:35 UTC: the softmax bound's fitness; the bounds written before the loop, on the same grid

- **The fitness of the softmax bound the loop found** (`results/t4/softmax-loop2.json`, round 1,
  candidate 2, the full grid: n = 256, 1,024, 4,096; R = 4, 30, 1000; left and balanced; the six
  softmax templates; both signs; 216 cells, four sweeps): worst tightness 2.26; by R 2.06 (R =
  4), 2.04 (R = 30), 2.14 (R = 1000); by n 2.04, 2.24, 2.26. The cell the attack brings nearest the
  bound (error/B 0.49, tightness 2.04) is n = 256, R = 30, left fold, rising block maxima: 6.28 u
  against 12.80 u; the worst tightness, 2.26, is that of n = 4,096. With its first-order lower face, the
  plan's test of success (tightness under 10 at every R, a lower face) is met on this target,
  whose answer (G) was written before.
- **Round 2 of the softmax loop** proposed four candidates: the proved one again, and three that
  lower the constants on (D + 2d)·u and u·G to 1.001 or 1 with an explicit u² term. They are with
  the adversary and the provers.
- **The falsifier's comparison on the same grid** (`discover.py --attack`): B_GAP with W11top for G,
  M6's second Welford bound written in the variance grammar (S2 = W12avg, M = Labs, R = Rng), and
  the loop's Welford bound (its own attack waits for the round's last prover) are attacked on the
  loop's full grid, four workers each. The fold at τ = 8 ln 2 and the balanced attention by R
  (`construct.py --extra`) run too.

## 29 Nov 2026, 12:40 UTC: T1's missing cells by R

- **N3's fold at FlashAttention-4's τ = 8 ln 2** (`results/t1/fold-fa4tau.json`, n = 4,096,
  blocks of 128, three sweeps, the tie template among the starts): tightness 12.77 at R = 4
  (rising block maxima, 23.0 u against 294.3 u), 6.66 at R = 30, 6.52 at R = 100 and 1000 (one
  heavy key, 43.9–44.8 u, G ≈ 0.005). At R = 4 the range is below τ: nothing rescales, so the
  bound's rescale terms go unused.
- **The attention on the balanced tree** (`results/t1/attention-balanced.json`, N6's bound, n =
  4,096, blocks of 256, three sweeps): 7.12, 5.95, 6.27 and 5.68 at R = 4, 30, 100 and 1000 (G =
  0.70 at R = 4, 0.66 after), against 9.87, 7.06, 7.10 and 6.79 on the left fold (`results/t1/attention.json`; 9.87499, written
  9.88 before by rounding twice).
- The main tables' run of 08:34 UTC still waits on its n = 16,384 cells (its results are written
  in order); the cells above ran apart and are the ones reported.

## 29 Nov 2026, 12:45 UTC: T3, the attention under version 5's hypotheses proved

- **attention-v5, version 3** (`results/t3/T3-attention-v5-*`): 5(V·u·G + S·u·G + V·n·u² +
  S((d + 1)·ue + (2d + D + 2)·u)) + 10n·η + 6(d + 1)·n·ηe·V + 6S·n(η + (d + 1)·ηe) is proved
  under version 5's hypotheses (u, ue, ul ≤ 1/16; n(η + ηe) ≤ u; (hi − lo)·u ≤ 1/16, a logit range of
  at most 16 in bfloat16 and 128 in float16; (d + D + 1)(u + ue + ul) ≤ 1/4; |v| ≤ V), so for
  float16 and bfloat16 inside them. Attempt 0 took 88 minutes, 75 turns and $23.18 (1,657 lines); attempt 1
  stopped after 62 minutes and $14.99 on an API error that ended the session, its file still with
  `sorry`. Version 1 (constant 3) was refuted by both provers, version 2 (constant 4) judged true
  but not proved.

## 29 Nov 2026, 13:00 UTC: T4's second check passes: the attention's centred form, proved

- **The attention with one shared exp, round 2, candidate 2** (`results/t4/attention-loop2.json`,
  `Disc-attention-attention-loop2-r2c2-*`): (D + 2d + 1)·u·(Σ p|v| + |o|) + 2u·Σ p(m − s)|v − o| +
  2(d + 1)·ue·Σ p|v − o| + 64n(D + 2d + 2)·u²·max|v| + 8n·η(1 + max|v|) + 8n(d + 1)·ηe·max|v|
  (in the grammar: V11zero + Lout, X1top1out, V11out, Lv) is proved for every merge tree of
  (score, value) pairs, every in-block sum along a tree of depth at most D, scores in [lo, hi]
  with (hi − lo)·u ≤ 1/16, `small F` (float32 and bfloat16, not float16), n(η + ηe) ≤ u and the
  depth hypothesis of version 4. Both provers
  proved it (70 and 71 minutes, 47 and 38 turns, $19.01 and $19.94; 1,387 lines). The exp's and
  the subtraction's errors are centred on the output, as in Yang's Theorem 1; the additions' are
  not; the centred terms carry a constant 2. Round 2's three other candidates were refuted (no
  ue²; |v − o| up to 2V where a candidate charged V). The loop stops here (a round ≥ 2 with a
  proof); its full attack runs. N6's hand-written bound, in the grammar (V = Lv, S = V11zero, G =
  W11top), is attacked on the same grid for the falsifier.

## 29 Nov 2026, 14:00 UTC: T1's saved rows measured again; the extra run's rows apart

- **The extra run of 12:15 UTC overwrote eight saved rows** of the main tables' run (the same
  file names): its rows are now `rows/extra-*.npz` (cited by `fold-fa4tau.json` and
  `attention-balanced.json`), the main run's eight are restored from commit 50e310c, and
  `construct.py` prefixes the rows of a run apart (`--extra`).
- **`construct.py --rescore`** measures every saved worst row again with its table's target
  (`results/t1/rescored.json`): it reproduces the written tables (the softmax's 3.53 … 2.33, the
  fold's 5.55 and 4.62, the attention's 9.87 (the file's 9.87499), Welford's 8,497 … 2,207),
  and it reads the cells the main run finished but has not written (it writes in order and still
  waits on its n = 16,384 cells). The fold at τ = 8 ln 2 (ten sweeps): 12.74, 6.47, 6.29, 6.34 at
  R = 4, 30, 100, 1000; the balanced attention: 7.10, 6.02, 5.94, 6.05. Against the run apart (three
  sweeps) the tables now give the smaller of the two per cell.
- **The prover's model refused** from about 12:55 UTC: the softmax loop's round 2 (eight
  attempts, about 20 minutes each, $42.47) and Welford's round-2 candidate 2 stopped on "You're out
  of usage credits" (the CLI's message), and the softmax loop's round-3 proposer could not run. No
  prover or proposer can run until that changes. (Corrected on the night of 29–30 Nov; this bullet
  said "the account ran out of usage credits". The cause, from the transcripts' events: the CLI is
  logged in to an account other than the desktop app's, and the API refuses `claude-fable-5-2` to
  it with HTTP 429 `model_requires_usage_credits`, the window `seven_day_overage_included` at 101%,
  rejected, no overage (`out_of_credits`), reset on 3 Dec at 19:00 UTC. The repo has no cap.)

## 29 Nov 2026, 15:40 UTC: the attention bound's fitness; the bounds written before, on the same grid

- **The attention bound the loop found** (`results/t4/attention-loop2.json`, round 2, candidate 2,
  the full grid: n = 256, 1,024, 4,096; R = 4, 30, 1000; both orders; the five attention templates;
  both signs; four sweeps): worst tightness 1.93; by R 1.79, 1.69, 1.74; by n 1.93, 1.69, 1.80.
  N6's bound, written by hand, has 4.73–5.75 at n = 256 and 1,024 and 5.68–9.87 at n = 4,096 in
  T1's tables (`results/t1/attention.json`, `results/t1/rescored.json`); its attack on the loop's
  own grid (`discover.py --attack`, four workers, from 12:58 UTC) is still running. No lower face was
  asked of the attention bound (the loop has a template for the softmax only).
- **On the loop's grid** (`results/t4/*-attack.json`): B_GAP 2.38 (by R 2.24, 2.22, 2.34) against the
  loop's softmax bound 2.26; for Welford, M3's bound of 28 Nov 123 (by R 6.10, 5.88, 6.28; by n
  5.88, 59.2, 123), M6's 2,377, the loop's 818. M3's and M6's Welford bounds were a model's
  proposals (28 Nov), not hand-written; M3's is the tighter: its level term grows as d², the loop's
  as d³.
- **The texts' review** (a workflow: one reader per document, two skeptics per finding): 48 findings
  on the diary of 29 Nov, README, TRUSTED and SPLITKV, 47 held by at least one skeptic, all fixed
  (`results/t5/review-plan29.json`); a second pass on EVALUATION and the PR text is running.
- **plan29 rejudge** (`results/t6/rejudge-plan29.json`): 14/14 proofs of T2–T4 accepted again, each
  statement regenerated byte for byte.

## 29 Nov 2026, 16:10 UTC: the second review; what is still running

- **The second review** (EVALUATION's section of 29 Nov and the PR text; one reader per document,
  two skeptics per finding; `results/t5/review-plan29-2.json`): 44 findings from the readers, 28 held
  by a skeptic (most of the other 16 were already fixed when the skeptics read), all fixed in
  EVALUATION and in the PR text.
  The main one: the proposer's prompt (`discover.PROPOSER_TASK`, written with the loop at commit
  3c6b186) held one example of syntax, `(D + 2*d)*u + d*ue + 3*n*u^2`, against the plan's rule of no
  example. It has no data atom, so the first check (G) stands; the depth terms of the first softmax
  candidates are the example's, so the loop is not credited with them. Also: the hypotheses of every
  theorem now sit beside its claim; τ* is the minimiser only while Δ ≲ 0.9·d²; the attention's 9.88
  is 9.87 (rounded twice before); the kernel's 1,248 u is with every exp2 on the hardware (2,898 u
  at frequency 16).
- **N6's attention bound on the loop's grid** (`results/t4/attention-n6-attack.json`, done at about
  16:20 UTC): worst tightness 6.06 (by R 4.97, 4.83, 4.89; by n 4.83, 5.04, 6.06), against 1.93 for
  the bound the loop found. **Still running at the end**: T1's main run of the fold and attention
  tables (from 08:34 UTC, waiting on its n = 16,384 cells). No prover or proposer
  can run: the CLI is refused the model from about 12:55 UTC (the cause corrected in the bullet
  above, night of 29–30 Nov).
- Spend (`results/m6/spend.json`, a lower bound): $434.21 for the branch, $275.76 for T0–T4 of the
  plan of 29 Nov (T2 $6.63, T3 $97.71, T4 $171.42, with $42.47 of the softmax loop's round 2 that the
  credit stop cut off); the workflows' agents (readings, reviews) are not in it.

## 29 Nov 2026, 16:23 UTC: T1's main runs ended

- **The attention's main table finished** at 16:05 UTC (`results/t1/attention.json`, all 14 cells,
  ten sweeps): by R at n = 4,096 left 9.87, 7.06, 7.10, 6.79 and balanced 7.10, 6.02, 5.94, 6.05; by
  n at R = 30, left 4.73, 5.73, 7.06, 9.46 and balanced 4.73, 5.75, 6.02, 7.02 (n = 256 to 16,384).
- **The fold's main run stopped** at 14:33 UTC on a MemoryError (numpy could not allocate 2 MiB with
  the machine loaded by the parallel attacks), before writing its table, which it writes in order:
  the cells it finished are read from their saved rows (`construct.py --rescore`,
  `results/t1/rescored.json`), among them the fold at τ = 8 ln 2 by R and n = 16,384 with blocks of
  256 (4.50). `results/t1/summary.json` is refreshed.

## 29 Nov 2026, 16:55 UTC: the oracle plan; the credits still out; the oracle works on the softmax

A second plan, given from outside the same evening ("the oracle plan", its steps T0–T5, results
under `results/o0`–`results/o4`; T5 is EVALUATION's section): the two checks of the afternoon do not show that the loop finds
from the data (the functional is in the proposer's first `check` call, before any fitting; the
softmax table cannot tell G apart; the base held the answers as atoms); replace the float32 adversary
by the exact first-order oracle and make the discovery a well-posed problem. Its numbers come from
scripts outside this repository and are measured again here first; its closed form for the softmax
is a hypothesis given from outside.

- **Credits**: a probe of the prover's model at 16:45 UTC still answers "You're out of usage
  credits" (the CLI's message; the cause, corrected on the night of 29–30 Nov, is the CLI account's
  window `seven_day_overage_included`, see the 12:55 UTC bullet of the T0–T6 entry): T0 (the
  proposer's ablation), the Lean proofs of T2 and the LLM side of T3 wait. The rest runs without a
  model.
- **§1 of the plan, measured again**: (a) every softmax proposer's first `check` call, right after
  reading its four files, already holds `W11top*u`, and the three runs of the attention's `loop2`
  start with `X1top1out` and `V11out` (`results/t4/transcripts/*proposer*`); (b) with the depth
  terms of the syntax example alone, (D + 2d)·u + d·ue + 3n·u² at ue = 4u, no row of
  `results/t4/softmax-table.csv` exceeds the bound (B/error 1.23–13.14 over the 216 rows), so the
  table cannot have shown G; (c) W11top is G, and X1top1out, V11out are the centred form.
- **The oracle** (`discovery/oracle.py`): the IR read as `fp_export` reads it, and the hand models
  (N3's fold, the kernel, the attention with one shared exp), with every rounding a leaf δ in
  float64 (torch); reverse mode gives the s_k and the oracle Σ|s_k|·unit_k, as S_u·u + S_ue·ue +
  S_ul·ul. On the online softmax (n = 64 and 128, blocks of 16, balanced and left trees, R = 4,
  30, 1000) the S equal the plan's closed form u·G + u·Σp_i(a_i + 2d_i) + ue·(1 + Σp_i·d_i) to six
  digits, and an mpmath run with δ_k = unit_k·sign(s_k) reaches the oracle to 8·10⁻⁸ relative at
  u = 2⁻²⁴ and 8·10⁻¹⁴ at u = 2⁻⁴⁴ (second order, as it should; console, †, the file follows).

### 16:55 UTC: what I derived for Welford's oracle, before any loop (in no prompt)

∂w/∂q_v = 1/n for every node's q; ∂w/∂μ_v = 2(n_v/n)(mean_v − mean) for every node's μ (the
parents' Δ terms telescope along the path: σ_aΔ_a·n_other/n_a = mean(c_a) − mean(a)). So, with
X_v = Δ_v²·n_L·n_R/n_v: per block, 2|S_node|·|mean_b − mean|/n per in-block addition of x,
2(n_b/n)|mean_b − mean|·|mean_b| for the division, 3(x_j − mean_b)²/n per element and Q_node/n per
addition of squares; per merge, 2|Δ_v|·n_R·|mean_v − mean|/n for each of its three μ roundings,
2(n_v/n)|mean_v − mean|·|mean_v| for its μ addition, X_v/n for each of six q roundings,
(q_L + q_R)/n and q_v/n for its two q additions; and var for the output. A merge's terms depend on
its interval and split only, so the maximum over trees is an interval dynamic program.

## 29 Nov 2026, 16:59 UTC: T1 of the oracle plan, the oracle validated

- **The oracle against the model** (`oracle.py --validate`, `results/o1/validation.json`): 42 cases,
  every program of the library (11: the softmax states, the attentions, the variances) and the three
  hand models (N3's fold at τ = 0, 8 ln 2 and on rising rows; the kernel with and without polynomial
  positions; the attention with one shared exp), on rows of 64 and 96 elements with balanced, left
  and random trees. An mpmath run (220 bits) with δ_k = unit_k·sign(s_k) reaches the oracle to
  |direct/oracle − 1| ≤ 4·10⁻⁷ (softmax), 3·10⁻⁶ (attention), 5·10⁻⁸ (fold), 3·10⁻⁷ (kernel) and
  7·10⁻⁵ (variance at level 1,000) at u = 2⁻²⁴, and ≤ 7·10⁻¹¹ at u = 2⁻⁴⁴: the gap shrinks by 2²⁰
  with u, so it is the second order and the oracle is the exact first order. The plan asked for 10⁻⁶
  at u = 2⁻²⁴; the attention's and the variance's second-order terms are larger than that there, so
  the check is made in the limit instead. (Corrected at 19:33 UTC: these figures are T1's file,
  commit 6baeafe, whose kernel was T1's model, each block summed pairwise with the carried sum as a
  leaf and the blocks visited first to last; rounded up they are 4.2·10⁻⁷, 2.7·10⁻⁶, 5.1·10⁻⁸,
  3.3·10⁻⁷ and 7.2·10⁻⁵, and 16 of the 42 cases miss the plan's 10⁻⁶. The file was regenerated at
  18:20 UTC with the sheet's kernel model and again at 19:33 UTC; see those entries.)
- **The closed forms against the oracle**: the plan's form for the online softmax (a hypothesis
  given from outside), my form for Welford (16:55 UTC) and my exact form for the attention with one
  shared exp (signed partial sums over subtrees) equal the oracle to 7·10⁻¹⁶. The path-weighted
  centred form bounds the attention's exact oracle by 1.03–1.46 on u and 1.42–3.24 on ue on these
  rows: the shared roundings' coefficients are signed sums that cancel.
- **Perfect trees**: the softmax's oracle is T2's face u·G + (D + 2d)·u + (d + 1)·ue to 5·10⁻¹⁶
  (corrected at 19:33 UTC: 5.2·10⁻¹⁶ in T1's file, rounded up; 4.0·10⁻¹⁶ in the file regenerated at
  19:33 UTC).
- **The maximum over trees** (`dp_max`, an interval dynamic program over a node's interval and
  split): on 6 and 7 blocks, for the softmax and for Welford, with depth at most 3 and unbounded, the
  tree it returns reaches the largest oracle among all trees exactly (42 and 132 trees unbounded, 6
  and 4 of depth at most 3).

## 29 Nov 2026, 17:20 UTC: T4's sheet in first order; T2's statements written and checked

- **FlashAttention-4's row, first order** (`fa4sheet.py`, `results/o4/fa4-sheet.json`, 168 rows, 216
  since 18:20 UTC with the sink at level 400: n = 4,096 to 131,072, blocks of 128 visited from the
  last one down, τ₂ = 0, 8 and the bound's τ*, the polynomial's frequency 0 and 16, the carried sum
  in lane 0 or added once outside the reduction; rows: a sink in the block visited first, keys all
  equal, block maxima rising past the threshold; level 0, R = 30; units u = 2⁻²⁴, 4u for the
  hardware's exp2 and its rescale, 1,471 u for the polynomial). The kernel model first: the oracle
  is checked against the float32 emulator on the review's rows (607.0 u emulated, 611.5 u oracle on
  the order-of-summation row; 668 and 1,068 u at level 400; 1,459 and 1,786 u for the lagging key on
  a polynomial position; console, †). The worst row at every n is the sink: 611, 1,219, 2,435,
  4,867, 9,731 and 19,459 u with every exp2 on the hardware, about 19 u per block (the carried sum's
  additions in `fadd_reduce`); with the sink on a polynomial position 2,074 u at n = 4,096 and
  20,922 u at 131,072. The kernel's theorem (`kfold.KERNEL`, proved in T3) gives 829 to 24,265 u on
  the same rows, its hypotheses holding at every n with the hardware's exp2 and only at n = 4,096
  with the polynomial: there the oracle reaches 0.74–0.80 of the certified bound (corrected at 19:28
  UTC: 829 to 24,265 u is the bound at τ₂ = 0, 848 to 24,284 u at τ₂ = 8; where its hypotheses hold
  the oracle reaches 0.72–0.84 of it at level 0: 0.74–0.80 with the hardware's exp2 at τ₂ = 0,
  0.72–0.80 at τ₂ = 8, 0.83–0.84 with the polynomial at n = 4,096). **The variant with the carried
  sum added once after the reduction** brings the sink to 53, 85, 149, 277, 533 and 1,045 u (11.5 to
  18.6 times less); with the polynomial 1,516 to 2,508 u. The threshold barely matters to the worst
  rows: the sink and equal rows never rescale, and the rising rows stay at 23 u for τ₂ = 0 and 8 and
  23–76 u at τ*. The variant has no theorem yet (T2.3's statement), so its numbers are the model's
  first order, not certified.
- **T2's statements** (`firstorder.py`, `results/o2/FO-softmax-{upper,lower}-statements.lean`, both
  compile in Lean): upper, |log Ẑ − log Z| ≤ u·G + u·D + (2u + ue)·PW + ue + 2n(D + 2d + 2)·u(u + ue)
  + 2(D + 2d + 2)²(u + ue)² + 4n(d + 2)(η + ηe) for every merge tree, PW = Σ p_i·d_i (`pathw`), under
  version 4's hypotheses; lower, on blocks of exactly 2^D and for every merge tree, some admissible
  run reaches u·G + (D + 2·PW)(u − u²) + (1 + PW)(ue − ue²). Checked in the model before any prover
  (`results/o2/check.json`, 162 rows, D = 2–4, 3–8 blocks, balanced, left and random trees,
  R = 4–1000, u = 2⁻⁸ and 2⁻²⁴, ue = u): the run that reaches the oracle stays under the upper
  bound everywhere (upper/oracle 1.0000–1.0001 at 2⁻²⁴), and the run rounding every addition,
  product and exp up and every subtraction toward zero reaches the lower face everywhere. That is a
  check on chosen runs, not a proof; the proofs wait for the model (proved by hand on the night of
  29–30 Nov, no model).

## 29 Nov 2026, 17:24 UTC: T0's ablation ready to run (no run yet)

`ablate.py` runs the proposer of 29 Nov with the same model under four conditions, two runs each,
and records each run's first `check` call and its candidates (`results/o0/`): `base` (as on 29 Nov,
the syntax example replaced by `2*P*u + Q*ue`, placeholders outside the grammar); `notable` (no table
and no `check`: the program and the grammar only); `shuffled` (one permutation of the rows applied
to every atom column: the errors and configurations stay, the atoms' values move; 215 of the softmax's 216 rows
change W11top in the first run, 213 in the second); `blind` (the atoms renamed A01–A23 for the softmax and A01–A52 for the attention, in a random order, their definitions hidden, the
columns in the order of their names; `discmcp.py` maps the names back from a file outside the
sandbox). Dry runs build the sandboxes as described; the runs need the prover's model, which the
CLI is refused (the cause corrected on the night of 29–30 Nov: the CLI account's window). One command runs all sixteen: `python -m discovery.ablate --all --runs 2`.

## 29 Nov 2026, 17:26 UTC: T3's grammar of atoms, version 2, fixed before any loop

Written here before the oracle data, the mechanical baseline or any proposer ran (`odisc.py`;
corrected at 19:33 UTC: but after the softmax's form was known and checked against the oracle, 16:55
and 16:59 UTC; the grammar, the data and the baseline were committed together, 745753b, so the order
rests on this entry): element atoms E[g·φ] = Σ_i w_i·g_i·φ_i (w the softmax weights, or 1/n for the
variance; g ∈ {1, |z − c|, |z − c|² for c the top, the mean, the weighted mean; for the variance |z|
and |z|·|z − mean|; for the attention |v|, |v − mean v|, |v − out| and their products with |z −
top|}; φ ∈ {1, a_i, d_i, a_i·d_i, d_i²}), node atoms N[h] = Σ_v P_v·h_v over the merge nodes (h ∈
{1, |c_v − c|, |c_v|, |c_v − c|·|c_v|}, c_v the node's weighted mean of the main variable, the
values for the attention), and the counts 1, D, d, n (corrected at 18:20 UTC: the code also
generates, for the variance, the factors |z| and |z|·|z − mean|; D·E[g·1] and d·E[g·1] for every g;
and for the attention |o|, |o|·E[1·a], |o|·E[1·d], |o|·D and |o|·d). The closed forms I know (the
plan's for the softmax, mine for Welford and the attention, 16:55 and 16:59 UTC) are not written
into it as atoms: the softmax's is a sum of three of them (E[|z − top|·1], E[1·a], E[1·d])
(corrected at 19:33 UTC: on u, with E[1·d] twice; on ue E[1·1] + E[1·d], a fourth; and E[|z −
top|·1] is G itself, version 1's W11top, so the form is in the span by construction and a fit that
returns it checks it, 18:20 UTC); the attention's exact one needs signed partial sums over subtrees
and Welford's needs block-centred moments and node splits, which the grammar does not generate.

## 29 Nov 2026, 17:29 UTC: T3's data and its mechanical baseline

- **The data** (`odisc.py`, `results/o3/{softmax,attention,welford}-oracle.json`): the exact
  first-order oracle, S_u and S_ue, on 300 rows per target (n = 64, 128, 256; blocks of 8 to 32;
  balanced, left, right and two random trees; R = 4, 30, 1000, or levels 5, 100, 1000 for the
  variance; the mass spread, or on one key in the first, last or a middle block; corrected at 19:28
  UTC: the largest logit on a random key, or a sink in the first, last or a middle block with the
  other keys at least R/3 below, which carries the mass at R = 30 and 1000, not at R = 4; for the
  variance the block means random, or one block's mean raised by 40), with the 45 to 86 atoms of
  grammar version 2 on each row (corrected at 19:33 UTC: the rows carry 56 to 103 atoms, 56 for the
  softmax and Welford and 103 for the attention; 45 to 86 are the distinct columns the baseline
  keeps on this grid, 52 to 100 on the grid of 18:20 UTC).
- **The mechanical baseline, no model** (`results/o3/*-baseline.json`): a sequentially thresholded
  least-squares fit of each S on the atoms, then a nonnegative least-squares fit scaled to cover
  every row. **The softmax: the closed form comes out by itself**, S_u = E[|z − top|·1] + E[1·a] +
  2·E[1·d] = G + Σ p_i a_i + 2·Σ p_i d_i and S_ue = 1 + Σ p_i d_i, residual 10⁻¹⁵ on every row: the
  plan's hypothesis, found by a regression on generic atoms (corrected at 19:33 UTC, as the 18:20
  UTC entry says: a check, not a discovery; grammar version 2 was written after the form was known
  and holds each of its terms as an atom, G = E[|z − top|·1] among them, and on this first grid Σ
  p_i a_i = D on every row). **The attention (the hand model with one exp per key shared by both
  sums, `oracle.attention_shared`): not in the span** (residual 0.61 on u); the best covering fit is
  2.9 times the oracle at worst on u and 17 on ue (222 rows; 78 rows where a key carries all the
  mass have S_ue ≈ 0 and are left out; corrected at 19:33 UTC: not the best covering fit but one
  nonnegative least-squares fit scaled to cover the rows; the tightest covering combination of the
  same atoms, a linear program, gives 1.68 on u and 1.95 on ue on the grid of 18:20 UTC). **Welford:
  not in the span** (residual 1.7); the covering fit, 7.68·Var + 2.28·E[(z − mean)²·d] +
  2.14·E[|z|·|z − mean|·(1 + a)] + 2.01·N[|c_v − c|·|c_v|] + …, is at worst 4.29 times the oracle
  (that fit only: the tightest covering combination gives 1.60 on the grid of 18:20 UTC, 19:33 UTC);
  its node term is the merge-node level term of my closed form with its coefficient 2. A covering
  fit holds on the grid's rows only: it is not a bound for every input until proved.

## 29 Nov 2026, 18:20 UTC: the third review (the oracle plan's texts and code), and what it changed

A workflow read the oracle plan's texts and code (one reader per document or module, two skeptics
per finding). What it found, and what changed:

- **The validation file was stale**: `results/o1/validation.json` came from T1's kernel model;
  `kernel_fa4` was rewritten for the sheet (`fadd_reduce`, the last block first, the carried sum in
  lane 0 or outside) and its τ₂ = 0 case never rescaled. Regenerated at HEAD with a row that
  rescales in the visiting order: |direct/oracle − 1| ≤ 4.12·10⁻⁷ (softmax), 2.68·10⁻⁶ (attention),
  5.01·10⁻⁸ (fold), 8.85·10⁻⁸ (kernel), 7.14·10⁻⁵ (variance) at u = 2⁻²⁴, ≤ 6.81·10⁻¹¹ at u = 2⁻⁴⁴;
  perfect trees 1.8·10⁻¹⁶. The 16:59 entry's figures were rounded down; these replace them.
- **T3's softmax result is a check, not a discovery**: grammar version 2 was written after the form
  was known and holds each of its terms as an atom (G among them), and on the first grid (blocks of
  8, 16, 32, pairwise) Σ p_i a_i equalled D on every row. The grid now has blocks of 12, 24 and 48
  and a sequential in-block tree; the fit still returns G + Σ p_i a_i + 2·Σ p_i d_i and 1 + Σ p_i
  d_i exactly (residual 1.6·10⁻¹⁵, 360 rows), which checks the plan's form. The attention's scaled
  nonnegative fit was no measure (its worst ratio, 12.6 on u and 7.6·10⁵ on ue, is set by rows where
  the ue part nearly vanishes; corrected at 19:33 UTC: by the rows with the smallest S, which a fit
  of absolute residuals ignores; the tightest covering combination of the same atoms covers every
  row at 1.68 on u and 1.95 on ue): the path-weighted centred form is reported instead, 1.00–3.87
  times the exact oracle on u, 1.00–8.00 on ue. Welford's covering fit is 1.74 at worst (median
  1.08) on the new grid, on the grid only.
- **The sheet's rows are a lower end, not the worst case**: the level enters through p = fl(m·c);
  the sink is now also run at level 400, where it reaches 1,411 to 20,259 u (the theorem 1,662 to
  25,098 u at τ₂ = 0, 1,680 to 25,116 u at τ₂ = 8). "At equal cost" was not measured: only the
  carried-sum variant keeps the number of additions. The FP8 path adds the carried sum once only for
  O's normalization on native MXFP8 PV (Path B); the LSE's sum keeps it in lane 0. The τ* of the
  rising rows is N3's fold bound's, not the kernel theorem's. The ratios to the kernel's theorem:
  0.72–0.84 over τ₂ = 0 and 8 and both frequencies where its hypotheses hold, at level 0 (0.81–0.87
  at level 400).
- **The docstring of `oracle.py`** now says what the oracle is: exact for one evaluation order (the
  in-block tree and the kernel's schedule fixed), dimensionless only for the logs, and its kernel
  unit ueP finer than KFold's single ueE.
- **EVALUATION's answer 5 of the afternoon** no longer states as fact what the ablation must decide:
  the checks cannot tell what the model knew from what the method found.

## 29 Nov 2026, 19:33 UTC: the third review's last findings; the tightest cover by a linear program

The review of 18:20 UTC ended (51 findings, 38 held by both skeptics; `results/t5/review-oracle.json`,
each finding with what was done). Its last findings, and what changed:

- **The validation now checks the rescale with the carried sum outside too**: a fourth kernel row
  (n = 384, τ₂ = 0, the carried sum added once after the reduction, every exp2 on the hardware, two
  rescales) reaches the oracle to 9.7·10⁻⁹ at u = 2⁻²⁴ and 9.1·10⁻¹⁵ at 2⁻⁴⁴; `validate()` fails if
  no kernel row rescales with the carried sum in lane 0 and outside. 43 cases; the other maxima are
  unchanged (4.12·10⁻⁷, 2.68·10⁻⁶, 5.01·10⁻⁸, 8.85·10⁻⁸, 7.14·10⁻⁵ at 2⁻²⁴, 6.81·10⁻¹¹ at 2⁻⁴⁴); the
  random draws after the kernel rows moved, so the perfect trees give 4.0·10⁻¹⁶ and the dynamic
  program is still exact. 16 of the 43 cases miss the plan's 10⁻⁶ at 2⁻²⁴: 7 of the 12 attention
  cases and the 9 of Welford's three programs.
- **T3's baseline, at the plan's fitness**: the tightest covering combination of the grammar's atoms,
  the linear program min t with S ≤ A·x ≤ t·S, x ≥ 0 (`odisc.minimax_cover`: an interior-point
  method, its two ends made exact, the cover's largest ratio from above and a feasible dual point
  from below, agreeing to 10⁻⁹). The softmax: 1, exact. The attention: 1.676 on u (median 1.013) and
  1.950 on ue (median 1.586, 268 rows). Welford: 1.598 (median 1.130). The scaled nonnegative fits
  gave 12.6, 7.6·10⁵ and 1.74. The oracle data came out byte for byte the same. So at its optimum over
  this grammar the baseline stays 1.60–1.95 times above the exact first order of the attention and
  of Welford somewhere on the grid: it does not reach their closed forms.
- **Texts**: the 16:59, 17:20, 17:26, 17:29 and 18:20 entries corrected in place (marked). EVALUATION:
  the intro names what needs no model and is not done (T2.2's and T2.3's statements, T3's kernel and
  split-KV combine); answer 2 the 16 misses and the fourth kernel row; answer 4 the linear program;
  answer 5 the theorem's ratio at level 400 and with the polynomial, 1.15–1.24; in the plan of
  29 Nov, the half face's subtracted terms (answer 5) and Welford's ratios by depth (answer 6). PR
  13's text the same. `firstorder.py`'s docstring names the subnormal term of the upper statement,
  which is linear in η and ηe, not second order.

## 29–30 Nov 2026, 21:10–06:00 UTC: the night's work that needs no model, by hand (`NOTTE.md`)

A queue of ten steps given from outside, worked through alone overnight; the hour-by-hour log is
`NOTTE.md`. Rules of the night: no call to the CLI (it refuses the prover's model, below), no other
model in its place, no merge, nothing deleted in `results/`. Every complete proof below was written
by hand in the session and judged by the repo's judge (`fpbound.judge`: fresh statements, the proof,
Lean's kernel checker, axioms ⊆ {propext, Classical.choice, Quot.sound}); the partial files (T2.2,
Welford's route) compile with their open steps `sorry` and are not judged; no prover ran.

- **Why T0 never ran (corrected)**: not the repo (there is no spend cap; `spend.json` is a ledger)
  and not the user's account. The CLI that runs the provers is logged in (OAuth) to another account
  than the desktop app's (†, the session's logs), which has no usage credits for overage, and the
  API refuses `claude-fable-5-2` to it: HTTP 429,
  `model_requires_usage_credits`, the window `seven_day_overage_included` at 101% (rejected), the
  overage rejected (`out_of_credits`), reset on 3 Dec at 19:00 UTC (the 29 Nov transcripts; one probe
  at 19:50 UTC, cost 0). Entries above that say "the credits ran out" mean this.
- **T2.1, the softmax's first order for every tree, proved above and below**: the lower statement
  (blocks of 2^D, every merge tree; 353 lines) and the upper one (every tree, every run; 1,675 lines:
  from below an invariant for every constant c, from above a weight built with `Tree.eval`), judged
  ok (`results/o2/FO-softmax-{lower,upper}-*`).
- **T2.3a proved**: the kernel's theorem with ueE out of the depth hypothesis, at the price
  ueE ≤ 1/128 (the proof's budget of 1/4 was met by the old hypothesis jointly with u); it covers 98
  lane rows of the sheet against T3's 58 (63 with T3's depth hypothesis alone), the polynomial at
  every n (`results/o2/T23-kernel-noE-*`).
- **T2.2 and T2.3c**: the attention's path-weighted centred first order stated, compiling, checked
  on 162 runs, not proved; T2.3c, the kernel with the polynomial's error weighted by the mass on its
  positions (a flag per score; plus (ueP − ueE)², since log Σ p·e^(x_i) exceeds Σ p·x_i), stated,
  compiling and checked against the sheet's oracle (`T23-kernel-poly-statements.lean`), not
  proved; T2.2's proof by hand later that night reached the per-element invariant
  (each key with its own count of merges, `tree_inv2`; each key's weight with coefficient 1,
  `key_final1`), then the statement's functionals as sums over the keys and the pieces of the last
  step (`num_bound`, `den_bound`, `elem_bound`, Cauchy–Schwarz on lists); left: `final2B`, the
  assembly of the bound from the per-element invariant, first and second order together
  (`results/o2/FO-attention-partial.lean`).
- **The 16 misses of the plan's 10⁻⁶ test**: all 36 tree cases have slope 1.000 from 2⁻²⁴ to 2⁻⁴⁴,
  so the gap is pure second order; the test asks a second-order coefficient ≤ 16.8 relative to the
  first order: the attention misses it where its second order is larger (16.8–44.9 times the first
  order, the division's cross terms), Welford where its first order is small next to the level's
  second order (21–1,198 by level), while the unstable sum of squares passes because its first
  order is huge. The threshold is wrong, not the check
  (`results/o1/misses.json`).
- **Welford's jump explained**: on one block the loop's bound is exactly 6(D + 2)/(D + 4) times the
  oracle (4.50, 4.91); at depth ≥ 1 the variance parts stay 3.7–10.5 times apart and the rest comes
  from the level: the bound charges 2d(2d + 1)(D + d + 2)·Rng·Labs, the exact first order sees the
  level only through |mean_v − mean| of blocks and subtrees (the 17,088 is a row whose two blocks
  have equal means: no level part at all). A bound in the closed form's shape is 1.000–1.244 times
  the oracle, stated in Lean (compiles, not proved), with the route (an invariant for every centre
  c), proved in part later that night: the exact identities, the merge and block steps and their
  local rounding bounds, the mean's error along the whole tree (`wmean_tree`), a block's summary in closed
  form (`w_block_E`), and, as scalar lemmas not yet applied to a merge's summary, the merge's two
  local pieces of the sum of squares and their second order fitted into one step of the rest
  (`w_rest_step`); the route had a hole, `wq_local`'s hypothesis
  0 ≤ qL + qR (a computed q can be −η), mended by `wq_local_abs`; the merge's glue, the induction
  over the tree and the final step open
  (`results/o2/FO-welford-*`).
- **The kernel's first order in closed form**, derived from the model and equal to the oracle to
  1.5·10⁻¹² on the 216 sheet rows (`results/o2/T5-kernel-closed.json`).
- **T3 without a model**: the kernel's and the combine's data and baselines; grammar version 2 has
  no atom for the logits' level (LP 34.2 and 3,001), the closed forms' atoms make the fits exact
  (the kernel's ueP aside: residual 9·10⁻⁷, the LP still 1.000).
  The atoms that bring the attention to 1.000 (four for u, one for ue: signed sums over subtrees)
  and Welford to 1.010 (five, at the blocks' means) (`results/o3/extra-atoms.json`).
- **FA4**: the carried-sum variant proved (T2.3b; its depth hypothesis with D + 3: with the
  exponent D·v + blocks·v the proof's budget needs one u more per block when D ≤ 1, and every sheet
  row that met the old hypothesis meets it); it costs the same operations as the default (4,095
  additions at 32 blocks), only its carried sum's chain is shorter (one dependent addition per block
  instead of N/8 + 3 = 19). The kernel's theorem tightened in proved steps: 64/63 for 9/8 and the
  rescales' 3k for 2·blocks (the proof's slack had no other use), then the logits' level through
  the running maxima only (`lvlm`, the larger of |m·c·ln 2| for the first block's maximum and the
  row's, instead of the largest |logit|): on the sheet's 48 sink rows it certifies 624–22,091 u, of
  which the oracle reaches 0.954–0.984 (the bound of T2.3a on the same rows: 829–26,767 u,
  0.72–0.87, the kernel's theorem itself holding on 28 of them, 829–25,116 u; on the level-0 rows at τ₂ = 0 with the hardware's exp2, 624–19,771 u and 0.980–0.984
  against 829–24,265 u and 0.74–0.80). The variant tightened the same way, evaluated with its own
  block depth 18, certifies 56–1,081 u at level 0 with the hardware's exp2 (0.95–0.98 at τ₂ = 0;
  0.73 at τ₂ = 8 and n = 4,096). The variant's last declaration with `lvlm` needs
  12,000,000 heartbeats (4,000,000 timed out; not an error) (`results/o2/T23-kernel-*`, `T7-*`).
  Off the sink row the theorems stay loose: 2.0–4.3 times the oracle on the `equal` rows, 38–1,765
  on the `rising` ones. The bound charges every block at full weight, the exact first order by the
  mass each block brings to the end: on the `rising` rows the carried sum's D·blocks·u is only
  23–55% of the bound, the level of the first visited block 14–33%, the rescales up to 18.5%, and
  without the carried term the bound is still 17–910 times the oracle; on the `equal` rows the
  upper end is the polynomial's unweighted ueE (71% of the bound), which T2.3c weights (1.64–2.01)
  (`results/o2/T7-kernel-terms.json`; the first version of this sentence blamed the carried term
  alone, corrected after the night's fourth review).
- **The ablation's preflight**: one minimal call first, stop with "ABLATION STOPPED" and the window,
  the reset and what to do when the CLI refuses; the same check after each run; tested on the
  recorded event shapes, not run.
- **Hygiene**: 22 tests for the night's parts (`tests/test_night.py`; none calls the CLI); every
  table of the night regenerated from scratch by `python -m discovery.regen_night` and compared:
  19 of 19 identical (`results/o2/regen-night.json`); the eight hand proofs added to the replay as
  `rejudge --set night`.
- **Step 10, the hostile review**: two read-only reviewers, the log's numbers against their files and
  the night's code and statements. Corrected: T3 covered 58 rows of the sheet with all its
  hypotheses (not 63); the comparisons with T3 now on matching rows; the variant evaluated with its own
  block depth 18 (not 19); the ablation's preflight no longer takes a window paid from usage credits
  for a refusal (it would have stopped a working CLI right after credits were added), survives a
  transcript cut short, and records a run refused midway so that its cost reaches the ledger (two
  new tests); compile records added (`results/o2/compile-night.json`); Welford's second-order check,
  vacuous at 2⁻⁸ and 2⁻¹², redone from 2⁻¹² to 2⁻²⁴ where the hypotheses hold: the statement holds
  on all 16 run-unit pairs, the error exceeds a tight first order by the second order only (2.4% at
  2⁻²⁰, 7.7–8.6 times at 2⁻¹²) and uses at most 2·10⁻⁴ of the proved rest. Confirmed: the misses, Welford's split, the kernel's closed form (to 4.4·10⁻¹⁴
  on 105 fresh rows, the reviewer's check, no file, †), the kernel check, the LP data and the Lean statements.
