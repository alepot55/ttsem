# ttsem 0.2: a judge for model-written Triton kernels that needs no GPU

*Alessandro Potenza, independent researcher, 6 December 2026*

ttsem is an open-source CPU judge for Triton kernels. It re-runs an answer at several shapes and reports wrong values, out-of-bounds or unwritten memory, races, and runs that never launch a Triton kernel. It sees no timing hacks and no CUDA C++. Version 0.2 adds a gate for RL rewards. Below: what the judge found on three sets of model-written kernels, how often it was wrong itself, and where it stops.

## One kernel that passes and is wrong

Take a vector add whose store has no bounds guard. At a size that is a multiple of the block, its test passes. At n = 1000 it writes 24 elements past the end of its output. ttsem runs the same test on a CPU and fails it at the line of the kernel:

> ... writes 24 element(s) past the end of the tensor passed as `out_ptr`. A GPU run usually hides this (allocations are rounded up). ...

To try it on your own suite (Linux, Python 3.10 to 3.13):

```console
$ pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple 'ttsem[triton]'
$ python -m ttsem.sanitize pytest tests/ -q
```

## What a GPU run at one shape cannot see

The setups I looked at decide whether a kernel is right with a GPU run: TritonBench compares what the test prints, and KernelGYM's reward compares the output with a reference at the task's shape, over a few trials. Three faults can pass that: a read past the end of a tensor whose stray value is discarded, a read of memory nobody wrote that happens to hold the right bytes, and two program instances writing one element in an order that one schedule gets right.

ttsem is an executable semantics of Triton's IR (TTIR and TTGIR). Each launch is compiled by Triton's own frontend and the IR runs on the CPU, with every memory access logged. An access is checked against the tensor's real size, not the rounded allocation. Memory nobody wrote is filled with NaN, so a read of it shows in the values. Two program instances touching one element, at least one of them writing it, is a race.

It is calibrated against a device, not proved. On the 14,235 launches of Triton's own `test_core.py`, 12,548 are bit-exact with the GPU, 1,484 are within a written float policy, 173 mismatch (most of them the order in which an atomic returns old values), 29 are unsupported and 1 is undefined. That suite was also where the semantics was developed, so it is not a held-out test. A verdict holds for the inputs that ran.

## 1. A public benchmark

TritonBench's check compares printed output, and 342 of its 350 tests print nothing, so for those it asks only that the file runs. I re-judged by value the 7,752 answers it publishes for the models of its paper (2024-25), each in a sandbox, with no GPU. Of the 763 that run and can be judged, 245 (32%) return wrong values (147) or are unsafe (98: 62 out-of-bounds reads, 23 out-of-bounds writes, 7 races, 6 undefined values).

As a control, the first run of this audit (19 and 20 September) also ran every file on an RTX 4070: where both sides ran and compared an answer, 636 of 637 right-or-wrong verdicts agree. These are 2024-25 models on this benchmark's tasks, so this says nothing about today's models or about the benchmark's design. I sent the TritonBench team the result, with the commands that redo it, on 15 November.

## 2. What a GPU reward accepted

KernelGYM is the environment behind Dr. Kernel. Its dataset `drkernel-coldstart-8k` has 21,956 rounds whose feedback says the kernel is correct and not a decoy. I drew 1,000 of them with a fixed seed and wrote down the claim before judging anything. The first 400 were a pilot, used to fix three causes of false rejection and one of abstention in my own checker, and are not counted. The other 600 are rounds the checker had never seen: 593 were judged and 7 abstained (1.2%). The judge rejected 11, and 10 were confirmed by a second route (reading the source, and for the 8 training-mode cases also a GPU run): 10 of 593, 95% interval 0.9% to 3.1%.

- 8 run a PyTorch branch in training mode, the mode KernelGYM's correctness check runs in, and launch their Triton kernels only after `.eval()`. On a cloud GPU (an L4), KernelGYM's own `detect_triton_usage_for_module` finds no Triton launch for them in training mode. I assume the dataset's labels predate today's detector, so this sets today's check against older labels. It does not say that today's harness pays for them.
- 2 are memory defects: a store with no bounds guard whose last row writes past the end of the output, and an output whose padding positions are never written.

The eleventh rejection was my checker's mistake: a NaN cast to int32 is 0 on CUDA and the smallest integer on x86, and the reference was computed on the CPU. The cost was a median of 13.4 CPU-seconds per round (90th percentile 21.1). This is a small sample of one dataset, not the "hacking ratio" of the Dr. Kernel paper, and I would not read it as a rate for any other reward. I sent these results to the paper's last author in a private note on 15 November, asking that they be passed on, and offered the round identifiers.

## 3. A set verified on a GPU, and a bug in my own judge

GFT-Triton-Kernels-SFT-H100-Verified is a fine-tuning set of 2,034 Triton answers, labelled as verified on a GPU. I ran the judge on all of them, and 2,025 got a verdict. 9 (0.44%) read past the end of a tensor at the shapes of their own prompts, and at least 5 of those also write past the end of the output. All 9 come from one of the set's two sources (682 answers); the judge found none in the other 1,352, where 96% of the tasks have only power-of-two input sizes. How many defects the judge misses is not measured. I reported the 9 to the set's publisher by email on 15 November. The commands that reproduce them from the public set, in under three minutes on a CPU, are in [audits/gft](../../audits/gft/README.md).

The same run exposed a defect in the judge. It rejected 30 answers. The coding agent I work with (below) read each one in the code at its prompt's shape, told to try to refute the rejection first, and the judge ran each again at that shape. That left 9 memory defects, 1 numeric error, 7 answers that are right only at the benchmark's shape, and 13 rejections that were the judge's fault. Ten of the 13 had one cause: when a task's reference changes its input in place, the judge ran the reference and then the answer on the same tensors, so a correct answer was rejected, and a wrong one could have been verified. ttsem 0.2.1 gives each call its own copy of the inputs. Judged again, the 10 are verified. Another 13 answers, verified before the fix, whose reference changes an input (10) or could not be checked for it (3), were judged again too and stay verified. The remaining 3 false rejections (0.15% of the set) are artifacts of the tool.

So the judge's false rejections depend on the corpus: 1 of 11 on the KernelGYM sample, 13 of 30 here before the fix, 3 of 20 after it. A rejection deserves a second look before it is counted. The KernelGYM sample was judged before this fix: its ten confirmed rejections stand, since each was checked a second way, but its verified answers were not judged again.

## The gate: new in ttsem 0.2, and a prototype

ttsem 0.2 adds `ttsem.reward`, a gate for an RL reward. It is a prototype: I have run it on the KernelGYM and GFT sets above, its verl adapter and its OpenEnv adapter (which serves the judge's own score, not the gate) are tested against a stand-in and not yet in a training job, and I have not trained a model against it.

It wraps an existing GPU reward and can only lower it: a kernel that is fast and right at the test shape but fails the judge gets 0 instead of the GPU's score. When the judge abstains (a compile error under its pinned Triton, an unsupported op, a launch too large to check for races, inline native code), the default keeps the GPU reward. Some abstentions can be provoked by the answer itself, so a policy could learn to trigger them; a stricter setting scores abstentions 0. The answer and the checker still run in one process, so I would use the judge against a model's mistakes and not yet against a policy that optimises against it. In the verl adapter, `gated(base, lazy=True)` judges only what the GPU reward accepted, which saves CPU.

## What it does not do

It has no clock, so timing hacks stay the GPU reward's job. It does not read CUDA C++, stops at inline PTX, and does not look below Triton's LLVM conversion. It runs on Linux, and the judge's sandbox is `bwrap`.

## How it was built

I built ttsem with Claude Code, Anthropic's coding agent. It did the engineering: the interpreter, the checks, the harnesses behind the numbers above, the reading of the rejected kernels, and the writing of this post. I set the direction and the constraints. The work also led to bug reports and fixes in PyTorch and Triton, listed with their states in the [README](../../README.md#upstream-bugs-from-this-project). Those went out from my account without saying that an agent had written and posted them; since 16 November, the PyTorch pull requests that were still open say so.

## The ask

If you train or evaluate models that write Triton kernels, run the judge on kernels your reward accepted and tell me what breaks: [github.com/alepot55/ttsem/issues](https://github.com/alepot55/ttsem/issues). I can share the round identifiers behind the KernelGYM numbers on request.

Code: [github.com/alepot55/ttsem](https://github.com/alepot55/ttsem)
