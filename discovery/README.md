# discovery

A research prototype on top of ttsem: an LLM proposes reformulations of GPU operators, the
checks keep the correct ones, the GPU (or a cost model) ranks them, and Lean 4 proves a kept one
equivalent to the operator it replaces when asked to (`prove.py`, or `loop --prove` on a run's
elites). It lives in this repository, outside the `ttsem` package (the wheel does not ship it).

- [DESIGN.md](DESIGN.md): the three tiers, the IR, the checks, the proof tier, what it costs.
- [RESEARCH.md](RESEARCH.md): what already exists (most of the first milestone does) and the
  decisions it drove.
- [DIARY.md](DIARY.md): every run, with its numbers, negative results included.
- [EVALUATION.md](EVALUATION.md): what is new, what is not, and the next step.

## What a candidate looks like

```lisp
(program softmax-online
  (input x)
  (pass a
    (state m d)
    (block (m (rmax x)) (d (sum (exp (- x m)))))
    (merge (m (max L.m R.m))
           (d (+ (* L.d (exp (- L.m m))) (* R.d (exp (- R.m m)))))))
  (output elementwise (/ (exp (- x a.m)) a.d)))
```

A sequence of passes over the elements of a row; each pass is a fold with a state, a summary of
one block and a merge of two adjacent summaries. The same text is run by numpy over any blocking
(`semantics.py`), compiled to a Triton kernel (`codegen_triton.py`) and stated in Lean
(`lean_export.py`). The grammar is in `ir.py`'s docstring.

## Setup

Python 3.10 or later, from the repository root:

```console
$ python -m venv .venv && .venv/bin/pip install -e . pytest      # ttsem and numpy
$ .venv/bin/pip install torch triton      # Linux; on Windows: the CUDA torch wheel and triton-windows
```

Lean (for the proof tier): install elan, then fetch Mathlib's cache once (about 7 GB):

```console
$ cd discovery/lean && lake exe cache get && lake build
```

On Windows put elan in a path without spaces and set `ELAN_HOME` (this prototype used
`C:\dev\tools\elan`); `prove.py` finds `lake` there when it is not on `PATH`.

The model: `claude -p` (Claude Code, logged in) by default, or any OpenAI-compatible endpoint,
such as a local model on the GPU machine: `--model openai:MODEL@http://localhost:8080/v1`, which
`loop`, `experiments` and `prove` all accept.

## Running it

```console
$ python -m pytest discovery/tests -q                          # about 4 minutes; GPU and Lean tests skip without them
$ python -m discovery.loop --problem softmax --iterations 12 --model sonnet          # tier 1: the search
$ python -m discovery.loop --problem softmax --iterations 8 --gpu --prove            # timed on the GPU, elites proved
$ python -m discovery.experiments --seeds 0 1 --iterations 6   # the control: archive, blind, IID, no lemma shown
$ python -m discovery.enumerate --problem attention --form online                     # the no-LLM baseline
$ python -m discovery.gpu --problem softmax --program online --bench                  # the kernel, timed
$ python -m discovery.prove --problem softmax --program known:online --model sonnet   # tier 2: the proof
$ python -m discovery.prove --recheck-library                                         # judge the stored proofs again
$ python -m discovery.ttsem_check --problem softmax --program online                  # ttsem's checks (Linux)
```

Floating point (the branch `discovery-fp`):

```console
$ python -m discovery.fptable --out discovery/results/m1                 # every library program's error in u, measured
$ python -m discovery.adversary --problem softmax --program known:online # the worst rows a climb finds
$ python -m discovery.libm --out discovery/results/m2/libm.json           # numpy's float32 exp on [-104, 89], log on every positive finite input
$ python -m discovery.fpbound --program SoftmaxOnline                     # B proposed, attacked, sent to one-shot proof rounds (none proved)
$ python -m discovery.agentprove --program SoftmaxLse                     # the same with the agentic prover (Lean in a sandbox)
$ python -m discovery.fpcheck --program SoftmaxLse --bound "..."          # F1: a long attack on a proved bound
$ python -m discovery.fpreport                                            # proved bounds, tightness, the certified order (F4)
$ python -m discovery.policyrun --policy conditional --kind exact         # rescaling policies: exact, overflow, fp, worst
$ python -m discovery.certsearch --arm cert --seed 0                      # the search under a certificate, and its baselines
$ python -m discovery.rejudge                                            # the 11 proofs accepted before M6's fix judged again (--set after: the 6 since)
$ python -m discovery.policyrun --kind f1 --bound "..."                    # F1 on a policy's proved bound
$ python -m discovery.certsearch --arm f1                                 # F1 on the certified elites
$ python -m discovery.spend                                              # the session's recorded spend, a lower bound
$ python -m discovery.tightr                                             # tightness by logit range R = 4, 30, 100, 1000
$ python -m discovery.splitkv                                            # the largest safe τ per format, n and right depth
$ python -m discovery.gaprun --kind attack                               # the gap plan: B_GAP against float32 (also prove, lnn, corollary, lower, table, formats, attention)
$ python -m discovery.fa4                                                # N3's fold (FA4's rule, exact logits, an exp of libm grade; not the kernel) against τ (--prove error|sum: its statements)
$ python -m discovery.audit --sandbox-test                               # T0: an agent tries the ways out of a sandbox (results/t0/)
$ python -m discovery.rejudge --set gap                                  # T0: N1–N6's ten proofs judged again, with digests (--set plan29: T2–T4's)
$ python -m discovery.construct --table softmax                          # T1: the constructive adversary, tightness by R and n (fold, attention, welford; --tau)
$ python -m discovery.construct --extra fold-fa4tau --sweeps 3           # T1: the fold at τ = 8 ln 2 by R (or attention-balanced), its own file and rows (extra-*)
$ python -m discovery.construct --rescore                               # T1: every saved worst row measured again (results/t1/rescored.json)
$ python -m discovery.lowerface --kind perfect                           # T2: the lower faces (every-tree, perfect, exp0, exp0-rising; --ratio)
$ python -m discovery.fa4kernel --reproduce                              # T3: FA4's kernel emulated (ex2.approx taken as correctly rounded, not bit for bit), the review's numbers measured again
$ python -m discovery.kfold --kind kernel                                # T3: the kernel's model, the open schedule (nd-k), formats, the combine
$ python -m discovery.discover --target softmax --table --loop --fast --name softmax-loop2  # T4: the data table, then the loop's second form
$ python -m discovery.welfordmodel                                       # T4: the first-order part of the proved Welford bound against the model's first-order worst case, on perfect trees
```

Run output of `loop` and `experiments` goes under `discovery/runs/` (not versioned); the
floating-point commands, except `adversary` (which prints its rows), write their records under
`discovery/results/` (versioned, except the `candidates.jsonl` logs of `certsearch`'s runs,
which the root `.gitignore` leaves out); proved forms go to
`lean/Discovery/Library/` with an index the search shows the model when given `--library`
(tier 3). `loop` shows it by default; `experiments` shows no lemma unless given one, since a
lemma about a known form would put that form in every prompt.

## Modules

| module | what it does |
|---|---|
| `ir.py` | the IR: reader, AST, scoping and types, printer |
| `semantics.py` | numpy runs over any blocking and merge tree, in float64, float32, float16 or emulated bfloat16 |
| `problems.py` | softmax, single-query attention, mean and variance: seed (the specification), reference, inputs |
| `evaluate.py` | the checks in order: parse, exact tests, floating-point class, cost |
| `cost.py` | a roofline estimate from bytes and exps per element |
| `codegen_triton.py`, `gpu.py` | the Triton kernel of a program; its check on lengths around the block and its timing next to torch |
| `ttsem_check.py` | the kernel under `ttsem.sanitize` (out-of-bounds, races, undefined values) |
| `lean_export.py`, `prove.py` | the Lean statements of a candidate; the proof loop with the model and its judge |
| `lean/Discovery/Blocked.lean` | the framework: any merge tree over nonempty blocks evaluates to the summary of the whole |
| `lean/Discovery/Checker.lean` | the judge's last step: replays the compiled proofs in Lean's kernel, checks their types and axioms |
| `archive.py`, `propose.py`, `loop.py` | MAP-Elites archive, the proposer's prompt, the search loop |
| `enumerate.py` | bottom-up synthesis of a merge with observational equivalence, no LLM |
| `knowledge.py` | tier 3's memory: rejected candidates, accepted ones, proved lemmas |
| `llm.py` | `claude -p`, OpenAI-compatible endpoints, scripted answers for the tests |
| `experiments.py` | the rediscovery control experiment |
| `fsem.py` | floating-point semantics: one rounding per operation, a block's sum along a tree, merges along any tree, an exact reference |
| `adversary.py`, `fptable.py` | inputs that maximise the error; the library's errors in units of u |
| `libm.py` | the errors of numpy's float32 `exp` on every input of [-104, 89] with a finite result (the 36,329 that overflow are counted, not measured) and `log` on every positive finite input (`results/m2/libm.json`): the rounding model's parameters |
| `lean/Discovery/Approx.lean` | the rounding model, floating-point evaluation of a merge tree, the depth law, the framework up to a relation |
| `fp_export.py`, `bound.py` | the floating-point statement of a program with its bound left open; the grammar of the bound |
| `fpbound.py` | the proposal of a bound, the adversary on error/bound, the judge, one-shot proof rounds |
| `agentprove.py` | the agentic prover: the model with Lean in a sandbox outside the repository, its tools denied the repository, the home directory and every sandbox that exists when it starts (one made later has a random name it cannot list, and the transcript audit would show a read of it), Lean through `leanmcp.py` (no shell), its whole transcript kept and audited; its proof judged as above |
| `rejudge.py` | the accepted proofs judged again, against statements generated again |
| `audit.py` | the review's facts from their sources: findings, the toolchain's files, the sandboxes, the deny rules (`results/m6/audit.json`); with `--final-review`, the last review of the docs (`results/m6/final-review.json`) |
| `spend.py` | the spend of every model call recorded under `results/`, each call once |
| `fpcheck.py`, `fpreport.py` | F1 (a long attack on a proved bound) and F2 (tightness); the summary and the certified order (F4) |
| `policies.py`, `policyrun.py` | rescaling policies (a tree-merge model of conditional rescaling, after FlashAttention-4's threshold; not its kernel's left fold): exactness, overflow, bound, worst cases |
| `tightr.py` | every proved bound with a logit range, measured at R = 4, 30, 100, 1000 (`results/m6/tightness-by-R.json`) |
| `splitkv.py` | the overflow rule n·e^(τρ) in closed form: the largest safe τ per accumulator format, n and right depth (`results/n5/splitkv.json`) |
| `basis.py` | the fixed basis of data functionals, the same for every program (n, R, M, G and ln n for logits; S2, Q, S, V kept): G and ln n of a row, G's Lean definition |
| `gaprun.py` | the gap plan (`conjecture.md`): B_GAP attacked and proved, G ≤ ln n and the corollary (`results/n1/`); the lower face and the float32 table by n and R (`results/n2/`); version 5 for bfloat16 and float16, proved and checked (`results/n4/`); the attention's gap form (`results/n6/`) |
| `fa4.py` | a fold with conditional rescaling after FlashAttention-4's rule, the logits exact, an exp of libm grade (not the kernel, see `fa4kernel.py`): measured in float32 against τ (`results/n3/fa4-tau.json`); its statements, a left fold whose blocks read the state, generated and proved (`results/n3/`) |
| `leanmcp.py` | the prover's only way to run Lean since T0: an MCP tool that checks one `.lean` file of the sandbox and refuses IO, `#eval`, `include_str` and elaborator code |
| `construct.py` | T1's constructive adversary: structured starts, then every element's candidates (an ulp ladder, the arguments where numpy's exp errs most) tried at once and the worst kept; the tables by R and n (`results/t1/`) |
| `lowerface.py` | T2: the lower faces on every tree and on perfect trees, and the exp(0) = 1 variant (`results/t2/`) |
| `fa4kernel.py` | T3: FlashAttention-4's forward row on sm100 (16-bit V) in the kernel's order of operations (commit 6de69f35): exact FMA, the degree-3 polynomial, `fadd_reduce`'s lanes, the threshold on the rounded exponent; the hardware's `ex2.approx` (and the LSE's `lg2.approx`) taken as correctly rounded, not bit for bit (a push of up to 2 ulp is in the code, unused in `results/t3/kernel-review.json`) |
| `kfold.py` | T3: the kernel's Lean model; N3's fold with an open schedule and counted rescales; version 5 for the formats; the split-KV combine; the threshold that minimises the `nd-k` bound's τ-part (a property of the bound, not of the loop; `results/t3/threshold.json`) and the largest τ inside version 5's hypotheses per format and n, where one exists (`results/t3/formats-tau.json`) |
| `grammar.py` | T4: the basis of data functionals generated by a grammar (version 1), with Python and Lean definitions |
| `discover.py`, `discmcp.py` | T4: the loop that finds the functional (data table, an isolated proposer with one check tool, the adversary, the provers, the lower face) (`results/t4/`) |
| `welfordmodel.py` | T4: the variance program's largest first-order error in the rounding model, by reverse mode on perfect trees, against the first-order part of the bound the loop proved (`results/t4/welford-model-ratio.json`) |
| `certsearch.py` | the search with a certified bound as the fitness, and its two baselines |
