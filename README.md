# ttsem

[![CI](https://github.com/alepot55/ttsem/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/alepot55/ttsem/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ttsem)](https://pypi.org/project/ttsem/)
[![Python](https://img.shields.io/pypi/pyversions/ttsem)](https://pypi.org/project/ttsem/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)][license]

Run the tests of your Triton kernels on a machine with no GPU and get the faults a GPU run hides:
a write past the end of a tensor, two program instances that touch the same element with at least
one of them writing it, an operation with an undefined result. Each one fails its test at the line
of your kernel. Memory nobody wrote is filled with NaN instead, so a read of it shows up in the
values. ttsem compiles every launch with Triton's own frontend and executes the IR it produces on
the CPU.

```console
$ pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
      'ttsem[triton]'
$ python -m ttsem.sanitize pytest tests/ -q        # your suite, written for device="cuda"
```

The first command installs ttsem from PyPI with Triton 3.8.0 and the CPU build of torch 2.14.0
(Linux, Python 3.10 to 3.13); `pip install ttsem` alone, numpy its only dependency, runs
`python -m ttsem demo`. The second runs a pytest suite written for `device="cuda"`, unchanged. On
[suite_no_mask.py][nomask], a test file whose kernel forgets the mask on its store, the size that is a multiple of the block
passes and the other one fails at line 15 (from a clone; the last lines of the output):

```console
$ python -m ttsem.sanitize pytest tests/fixtures/agents/suite_no_mask.py -q
...
E   KernelFault: kernel `add_kernel`, launch 1: `suite_no_mask.py:15: tl.store(out_ptr + offs, x + y)` writes 24 element(s) past the end of the tensor passed as `out_ptr`. A GPU run usually hides this (allocations are rounded up). Check the mask of this access against the tensor's real size, for every program id and for sizes that are not a multiple of the block.
...
FAILED tests/fixtures/agents/suite_no_mask.py::test_add[1000] - KernelFault: ...
1 failed, 1 passed in 5.58s
```

`python -m ttsem.sanitize script.py` does the same for a script. In CI, the action runs your suite
this way on a CPU runner:

```yaml
- uses: alepot55/ttsem@v0.2.3
  with:
    install: pip install -e .        # your project
    args: tests/kernels -q           # pytest arguments
```

## Name the pass that broke a kernel

When ttsem runs the module every compiler pass receives, it names the first pass that changes what
a kernel computes. The demo replays the per-pass verdicts recorded on a real GPU launch of
triton#11519 (Triton `main` at `e1f944a7a`); the recording keeps the verdicts, so nothing is
executed. The end of its output:

```console
$ python -m ttsem demo
  launch 0 (kernel), 88 stages
  stages    1-23  mismatch     n_diff=320   inline .. tritongpu-fuse-nested-loops
  stages      24  unsupported  n_diff=-     canonicalize  (arith.ceildivsi)
  stages   25-57  match        n_diff=0     triton-licm .. triton-nvidia-gpu-remove-tmem-tokens
  stages      58  unsupported  n_diff=-     canonicalize  (type: !ttg.async.token)
  stages   59-87  match        n_diff=0     triton-loop-aware-cse .. convert-triton-gpu-to-llvm
  stages      88  unsupported  n_diff=-     initialize-ws-cluster-barriers  (<llvm dialect>)

first pass that changes the meaning: tritongpu-fuse-nested-loops (triton#11519, fixed upstream in #11521)
```

`python -m ttsem demo --live` does it again with the Triton 3.8.0 wheel, which still has the bug, and
names the same pass; how to read the stages is in [docs/OVERVIEW.md][overview]. For `torch.compile`,
`python -m ttsem demo --torch` runs Inductor's Triton code for two PyTorch bugs and, on torch 2.14,
stops at the race in each ([docs/INDUCTOR.md][inductor]).

## Limits

- **Linux only**, with Triton 3.8.0 and torch 2.14.0, the versions the `triton` extra pins. Kernels
  are compiled for NVIDIA; there is no AMD back end.
- **An interpreter, not a GPU**: no timing, and large launches are slow. A vector add over 16.8
  million elements takes about 20 s on a 4-core VM.
- **A verdict holds for the inputs that ran.** Test sizes that are not a multiple of the block, and
  sizes several blocks long: a race needs two program instances.
- **Past 4,000,000 element accesses in one launch**, races are checked by address range only, and a
  launch the ranges cannot clear is reported as not checked.
- **TTIR and TTGIR only.** LLVM, ptxas and the driver are not executed. Inline PTX and the few ops
  listed in [docs/OVERVIEW.md][overview] stop as `unsupported`, by name, rather than with a guess.

[docs/EVIDENCE.md][evidence] has them in full.

## How far to trust it

- **Against a GPU**: on the 14,235 launches of Triton's own `test_core.py`, 12,548 are bit-exact with
  the device, 1,484 are within a written float policy, 173 mismatch, 29 are unsupported and 1 is
  undefined. That suite was also where the semantics was developed, so it is not a held-out test, and
  the device recordings are not in this repository.
- **On model-written kernels**: of the 763 published TritonBench answers that run and can be judged,
  245 (32%) return wrong values or are unsafe. In a control run on an RTX 4070, 636 of the 637 right
  or wrong decisions made on both sides agree. The commands that redo the audit are in
  [audits/tritonbench][audit-tb].
- **Against the other checks**: `TRITON_INTERPRET=1` needs no GPU either, and names neither an access
  out of bounds nor a race. GSan, Triton's race sanitizer, needs a GPU, and follows the order of
  atomics, which ttsem does not model. [docs/COMPARISON.md][comparison] has the table.

[docs/EVIDENCE.md][evidence] has the rest: `torch.compile`, a reward's accepted kernels, a negative
result on repair, false alarms and the questions a skeptic asks.

## Upstream bugs from this project

[LEDGER.md][ledger] has every defect with its dates, its state and a link to the report that holds
its reproducer. On 24 December 2026:

- **PyTorch**, since 20 September: 24 defects reported, 9 fixed on `main`, 7 of them by 6 PRs of
  ours: [#198010](https://github.com/pytorch/pytorch/pull/198010),
  [#198325](https://github.com/pytorch/pytorch/pull/198325),
  [#198549](https://github.com/pytorch/pytorch/pull/198549),
  [#198598](https://github.com/pytorch/pytorch/pull/198598),
  [#198601](https://github.com/pytorch/pytorch/pull/198601) and
  [#198622](https://github.com/pytorch/pytorch/pull/198622). Most are `torch.compile` programs that
  return wrong values without an error.
- **Triton**: 4 bug-fix PRs of ours merged:
  [#11738](https://github.com/triton-lang/triton/pull/11738),
  [#11751](https://github.com/triton-lang/triton/pull/11751),
  [#11752](https://github.com/triton-lang/triton/pull/11752) and
  [#11862](https://github.com/triton-lang/triton/pull/11862).

ttsem itself found 6 of the ledger's 59 upstream rows. The others came from companion tools that are
not in this package, from Triton's own suites or by hand; [docs/EVIDENCE.md][evidence] has the count.

## Judging model-written kernels

`python -m ttsem judge task.py answer.py` judges a [KernelBench][kb] answer written with Triton, on a
CPU, by KernelBench's own rule; with `--tritonbench` it judges a [TritonBench][tb] answer by value.
The verdict is `verified`, `wrong`, `unsafe` (at the answer's line), `no_kernel`, `error`, `too_slow`
or `not_judged`. Each answer runs in its own `bwrap` sandbox and the verdict is computed outside it.

`wrong` versus `verified` holds against an adversarial answer. `unsafe` and `no_kernel` rest on two
stop-gaps that block every attack in the test suite but are not a proof, because the answer and the
checker share a process. Use the judge as an auditor and an evaluation tool, and as an RL reward
against adversarial optimisation only with that caveat. The rules, the batch mode, the sandbox and
what each verdict guarantees are in [docs/JUDGE.md][judge].

## Reward

A prototype: `ttsem.reward` turns the judge's verdict into a reward for training models that write
Triton kernels, with no GPU in the reward loop. In gate mode a reward you already have is kept for a
verified answer and lowered for a rejected one, never raised; in score mode the score is the reward.

```python
from ttsem.reward import Judge, extract_answer

judge = Judge(cache_dir=cache, python=judge_venv_python, mode="gate")
verdict = judge.score(reference_src, extract_answer(completion))
reward = judge.gate(gpu_reward, verdict)
```

It carries the judge's caveat, prices no speed, and abstains where it cannot say whose fault an
outcome is. The verl and OpenEnv adapters are tested against a fake worker, not yet against a verl
release or in a training run. The API and what it does not catch are in [docs/REWARD.md][reward].

## Status

0.2.3 is the current release, and [CHANGELOG.md][changelog] says what changed in each. ttsem is in
maintenance: bug reports are welcome in the [issues](https://github.com/alepot55/ttsem/issues), and
no new feature is scheduled.

## How it was built

Built by Alessandro Potenza with Claude Code (Anthropic's coding agent) as the engineering agent
throughout; the author set the direction and the constraints and reviewed the results. Every
PyTorch patch was A/B tested on PyTorch's own suites before it was sent (a first draft of the
#198033 fix failed 200 optimizer tests there). On 23 Sep a lerp fix passed its A/B, then the fuzzer
under dynamic shapes corrupted the heap through it: the cause was a bug in stock PyTorch,
[#198332](https://github.com/pytorch/pytorch/issues/198332).

## Documentation

| file | what is in it |
|---|---|
| [docs/AGENTS.md][agents] | for coding agents that write Triton kernels; the skill is [skills/triton-verify][skill] |
| [docs/INDUCTOR.md][inductor] | the Triton code of `torch.compile` under ttsem |
| [docs/JUDGE.md][judge], [docs/REWARD.md][reward] | the judge of model-written kernels, and the judge as an RL reward |
| [docs/EVIDENCE.md][evidence], [docs/COMPARISON.md][comparison] | what was measured, the limits in full, the related work; the other checks |
| [docs/OVERVIEW.md][overview] | the longer introduction: calibration, the three levels, the limits of each |
| [docs/SEMANTICS.md][semantics], [docs/DESIGN.md][design] | what each op means, the float policy, the device deviations; the interfaces |
| [docs/RESULTS.md][results] | the dated record of the corpora and the counts |
| [LEDGER.md][ledger] | every upstream defect, and the defects of our own tools |
| [audits/](https://github.com/alepot55/ttsem/tree/main/audits) | the commands that redo the TritonBench, KernelBench and GFT audits from a clone, and the run on the reports of gpu-kernel-fuzz |
| [docs/posts/ttsem-0.2.md][post] | the launch post of 0.2 |
| [CONTRIBUTING.md][contributing] | how a new op, a new check or a new witness gets in |

## Citing

A report on the semantics, the validator and what they found is in preparation; until then, cite
this repository with the metadata in `CITATION.cff` and the commit you used. MIT licence, see
`LICENSE`.

[nomask]: https://github.com/alepot55/ttsem/blob/main/tests/fixtures/agents/suite_no_mask.py
[inductor]: https://github.com/alepot55/ttsem/blob/main/docs/INDUCTOR.md
[agents]: https://github.com/alepot55/ttsem/blob/main/docs/AGENTS.md
[skill]: https://github.com/alepot55/ttsem/blob/main/skills/triton-verify/SKILL.md
[judge]: https://github.com/alepot55/ttsem/blob/main/docs/JUDGE.md
[reward]: https://github.com/alepot55/ttsem/blob/main/docs/REWARD.md
[ledger]: https://github.com/alepot55/ttsem/blob/main/LEDGER.md
[overview]: https://github.com/alepot55/ttsem/blob/main/docs/OVERVIEW.md
[semantics]: https://github.com/alepot55/ttsem/blob/main/docs/SEMANTICS.md
[design]: https://github.com/alepot55/ttsem/blob/main/docs/DESIGN.md
[results]: https://github.com/alepot55/ttsem/blob/main/docs/RESULTS.md
[contributing]: https://github.com/alepot55/ttsem/blob/main/CONTRIBUTING.md
[audit-tb]: https://github.com/alepot55/ttsem/blob/main/audits/tritonbench/README.md
[post]: https://github.com/alepot55/ttsem/blob/main/docs/posts/ttsem-0.2.md
[kb]: https://github.com/ScalingIntelligence/KernelBench
[tb]: https://github.com/thunlp/TritonBench
[evidence]: https://github.com/alepot55/ttsem/blob/main/docs/EVIDENCE.md
[comparison]: https://github.com/alepot55/ttsem/blob/main/docs/COMPARISON.md
[changelog]: https://github.com/alepot55/ttsem/blob/main/CHANGELOG.md
[license]: https://github.com/alepot55/ttsem/blob/main/LICENSE
