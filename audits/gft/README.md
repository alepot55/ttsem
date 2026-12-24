# GFT-Triton-Kernels-SFT-H100-Verified: nine answers that access memory out of bounds

[GFT-Triton-Kernels-SFT-H100-Verified](https://huggingface.co/datasets/g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified)
is a fine-tuning set of 2,034 Triton answers, labelled as verified on a GPU. Every answer was judged
by value with the public judge, on a CPU, and 2,025 got a verdict. 9 read past the end of an input
at the sizes in their own prompts, and 5 of those also write past the end of their output. All 9 are in the set's
`gft-kernel-gym-rl` source (682 rows); the judge found none in the other 1,352 rows. Their values
are right, which is likely why the GPU check passed: the stray accesses land in memory the process
owns, so nothing faults, and they never reach the compared output.

This page has the commands that reproduce the nine from the set. No row of it is in this
repository (its licence is `other`): `extract.py` downloads it, and the output below is cut
after each line number. The nine were reported to the
set's publisher by email on 15 November 2026.

**The set is gated now** (seen on 24 December 2026; its last change is of 9 December): Hugging Face
asks for a login and a short form, and says that access is then automatic. The numbers here are of
the version of 28 October, downloaded when it was open. Whether that revision is still served to an
account with access has not been tried.

## The nine

| id | task | lines | what is missing |
|---|---|---|---|
| 1859e3cb250f4163 | reduction/sum_columns | 14 | column bound in the load mask |
| 316599bdea47f096 | reduction/sum_columns | 16, 19 | column bound in the load mask and in the store |
| 76008fbfbe3dfade | reduction/sum_columns | 16, 19 | column bound in the load mask and in the store |
| 7b6ce6bf21d49545 | reduction/sum_columns | 14 | column bound in the load mask |
| cda132a90fb0637c | reduction/sum_columns | 17 | column bound in the load mask |
| f4a5e223a779af19 | reduction/sum_columns | 15, 19, 20 | column bound in both loads and in the `atomic_add` |
| f791a0b9e6b01e41 | reduction/mean_rows | 16, 19, 22 | row bound in the loads and the store (the mask has `row >= 0`) |
| 9a065f01216220ee | matmul/matmul_small | 26, 33 | no mask on the load of A or on the store, with `BLOCK_SIZE_M = 64` and M = 32 |
| fbf5ba38ddfef6f8 | gemm_epilogue/linear_relu_epilogue | 19 | no mask on the bias load, with N = 96 and `BN = 64` |

For the first row: `x` is 1398 x 859 and `BLOCK_K = 64`, so the last program covers columns 832 to
895. The load mask bounds rows only, so at row 1397, column 895 it reads offset 1,200,918 of a
tensor of 1,200,882 elements. The judge reports the first fault of each answer (the line printed
for it below); the other lines of the table come from reading the code. Line 15 of
f4a5e223a779af19 and line 16 of f791a0b9e6b01e41 are in a branch that runs only when the size is a
multiple of the block, so at the prompts' sizes they are missing bounds that do not fault.

## Reproduce

Linux with `bwrap` (bubblewrap): every answer is model-written code, and the judge runs each one in
its own sandbox. Python 3.10 to 3.13. From a clone of this repository:

```console
$ pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
      'ttsem[triton]'
$ export HF_TOKEN=hf_...                     # a read token of an account with access to the set
$ python audits/gft/extract.py --out gft     # or: extract.py path/to/train.jsonl --out gft
$ cd gft && for d in */; do python -m ttsem judge --scale none "$d"task.py "$d"answer.py; done
```

`extract.py` reads the set at revision `913db363` (the version of 28 Oct 2026, `data/train.jsonl`,
sha256 `80be12fc...`) and writes `<id>/task.py`, the architecture of the prompt, and
`<id>/answer.py`, the code of the answer. `--scale none` judges at the prompt's sizes only. With
ttsem 0.2.1, Triton 3.8.0 and torch 2.14.0+cpu the loop prints, in 2 min 23 s on a cloud machine
on 6 Dec 2026:

```console
unsafe: out-of-bounds read in kernel `_sum_columns` (`X`), answer.py:14: ...  [real sizes]
unsafe: out-of-bounds read in kernel `_sum_columns_kernel` (`X`), answer.py:16: ...  [real sizes]
unsafe: out-of-bounds read in kernel `_sum_columns_kernel` (`x_ptr`), answer.py:16: ...  [real sizes]
unsafe: out-of-bounds read in kernel `_sum_columns_kernel` (`X`), answer.py:14: ...  [real sizes]
unsafe: out-of-bounds read in kernel `matmul_kernel` (`A`), answer.py:26: ...  [real sizes]
unsafe: out-of-bounds read in kernel `_col_sum_partials` (`X`), answer.py:17: ...  [real sizes]
unsafe: out-of-bounds read in kernel `_sum2a_kernel` (`out_ptr`), answer.py:20: ...  [real sizes]
unsafe: out-of-bounds read in kernel `_mean_rows_kernel` (`x_ptr`), answer.py:19: ...  [real sizes]
unsafe: out-of-bounds read in kernel `matmul_kernel` (`bias`), answer.py:19: ...  [real sizes]
```

The folders are listed in name order, so the lines follow the ids sorted, not the table. With the
missing bounds added, all nine are verified at the judge's default sizes (smaller than the
prompt's for seven of them); at the prompts' sizes seven are verified and the two that use
`atomic_add` are not judged, because the judge skips the race check for a launch that large.

## The judge's own defect, found in the same run

The run over all 2,034 rows also showed a defect in the judge: when a task's reference changes its
input in place, the judge ran the reference and then the answer on the same tensors, so a correct
answer could be rejected and a wrong one verified. ttsem 0.2.1 gives each call its own copy of the
inputs; of the 30 rejections of that run, 10 were this defect, and judged again they are verified.
The [launch post of 0.2](../../docs/posts/ttsem-0.2.md) tells the whole run.
