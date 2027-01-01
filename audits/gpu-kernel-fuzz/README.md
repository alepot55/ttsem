# The reports of gpu-kernel-fuzz, run again under ttsem

[gpu-kernel-fuzz](https://github.com/amirlivneh/gpu-kernel-fuzz) (MIT) draws random inputs for the
Triton kernels of open-source libraries and looks for values, bounds and races on a CPU, with
Triton's own source interpreter. ttsem executes the compiler's IR, so the two are independent
implementations of the same checks. This folder runs both on 21 of its bounds and race reports
(gemlite, torchao, FlagGems, vLLM, SGLang) and on 230 random cases of 46 kernels.

It measures agreement between two tools. None of these errors was confirmed on a GPU here, and
several of the 21 reports share a cause.

## Result (1 January 2027)

**The 21 reports.** ttsem finds an error in all of them: 16 as filed, and 5 (65, 70, 71, 75, 77)
with the head dimension raised to 16, because Triton 3.8.0 refuses `tl.dot` at the filed size. On
report 86 it stops earlier, at an out-of-bounds read of the same kernel.

**The random cases.** 203 of the 230 have a verdict from both: 175 clean for both, 27 out of bounds
for both, 1 that only ttsem flags (gemlite `gemm_splitk`, case 2), where the two had picked
different autotune configurations. No random case raced, so this sample says nothing about races.
The other 27 are inputs a library refuses, kernels that do not compile, operations one of the two
does not support, and a timeout.

**Not an independent test of ttsem.** These cases were used to fix it. Version 0.2.2 missed report
85 (a read outside a view and inside its storage) and could not run FlagGems `add` and `gelu`. The
rule that leaves a tensor with a stride of zero bounded by its storage was written after false
alarms on FlagGems `gather`, which is in the sample.

## Running it

Linux, Python 3.12, no GPU. One environment with torch 2.14.0 (CPU), Triton 3.8.0, ttsem, a clone of
gpu-kernel-fuzz at `405145a` installed from its folder, and the libraries at these commits, each
installed as its `projects/<name>/project.yaml` says:

| project | commit |
|---|---|
| gemlite | `f649e80e3014` |
| torchao | `3e2683f61744` (with `USE_CPP=0`) |
| FlagGems | `81cbbb978f77` |
| vLLM | `1bdaf4aa86f7` |
| SGLang | `79da21d7a673`, with [`sglang.patch`](sglang.patch) applied to gpu-kernel-fuzz: this commit does not have a file its MoE targets load |

```console
$ python run.py ttsem gpu-kernel-fuzz/projects report 88
$ python run.py ttsem gpu-kernel-fuzz/projects report 65 --dim D=16
$ for tool in gkf ttsem; do python run.py $tool gpu-kernel-fuzz/projects random vllm awq_gemm 5 > out/$tool-awq_gemm.jsonl; done
$ python compare.py out/*.jsonl
```

`targets.txt` lists the 46 kernels. `reports.json` holds the 21 inputs, copied from the reports; the number
is that of the issue in the gpu-kernel-fuzz repository. `run.py` adapts gpu-kernel-fuzz's checker to Triton 3.8.0, which is
older than the version it is written for, and gives each tensor spare room on both sides, so that an
access outside one does not land in another.
