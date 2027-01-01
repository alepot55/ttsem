# How ttsem compares with the other checks

Each cell is either measured here (the last column says so) or taken from what the tool's authors
published (documentation, source code, a talk), linked there. A blank cell is one we could not
check.

| | needs a GPU | access out of bounds | race between program instances | read of memory nobody wrote | source |
|---|---|---|---|---|---|
| ttsem | no | fails at the kernel's line, counted against the tensor's real size | fails at the kernel's line; past 4,000,000 element accesses in one launch, checked by the address range of each access, and a launch where two instances' ranges meet, or that leaves more than 2,000,000 ranges, is counted as not checked | `torch.empty` and its kin are filled with NaN (integers with a pattern), so the read shows in the values | measured here |
| `TRITON_INTERPRET=1` | no | not reported: on a copy of `suite_no_mask.py` with CPU tensors, the n = 1000 case corrupts the heap and the process dies of an abort (40 runs of 40 on 9 Oct, each after the n = 1024 case had passed); no run names the cause | not reported as a race: it runs the program instances one after the other | not reported: on a copy of `accumulate_into_empty.py` with CPU tensors, the read returns what the CPU allocator left there (wrong values in 3 runs of 3) | measured here; [Triton docs][interp] |
| gpu-kernel-fuzz, a fuzzer with targets for the kernels of several libraries | no: it runs on Triton's interpreter | reported, with the kernel's line | reported | | [README][gkf]; [both tools on the same cases](../audits/gpu-kernel-fuzz/README.md) |
| compute-sanitizer memcheck | yes | reported; an overflow into the next allocation only with `--padding`, and PyTorch's docs ask to turn its caching allocator off for memory checkers (`PYTORCH_NO_CUDA_MEMORY_CACHING=1`) | | | [NVIDIA][cs], [PyTorch][ptcuda] |
| compute-sanitizer racecheck | yes | | shared memory only, not global memory | | [NVIDIA][cs] |
| compute-sanitizer initcheck | yes | | | reported, in device global memory by default | [NVIDIA][cs] |
| GSan, Triton's own race sanitizer, experimental, in the wheel since 3.8.0: `python -m triton.tools.gsan script.py` | yes | not checked | reported in global memory, between program instances and between GPUs, by an assertion on the device with file and line; it follows the acquire and release order of atomics. It can miss a race, its README says, because it keeps a random sample of the reads of each location | not checked | [README][gsan], [source][gsan-src]; tried here on a T4 with a write race, an access out of bounds and a read of `torch.empty`: the race stops, the other two pass |
| Triton-Sanitizer (ASPLOS '26), part of TileLens | not for its basic workflows, which its README runs through Triton's interpreter | reported: each load and store, pointer and mask, checked symbolically with the Z3 solver | its README names a `tile-race` command without saying what it reports | | [README][tilelens], [source][tsan-src]; [paper][tsan-paper] |
| Triton-San | no: the kernel is lowered to CPU code through triton-shared | AddressSanitizer | ThreadSanitizer, one OpenMP thread per program instance | named among its targets | [LLVM Dev Meeting 2025][tritonsan] |
| GPU output compared with a reference | yes | seen only when values change or the run crashes: in the [TritonBench control](EVIDENCE.md#evidence), 86 of the 95 answers ttsem stops for a fault of any kind (out of bounds, race, undefined value) | seen only when the values of that run change | seen only when values change | measured here |

What ttsem executes is the IR Triton's compiler produces: TTIR for a test run, and under the
validator the module every pass receives, down to the LLVM conversion, so the run that checks a
kernel can also name the pass that broke it. Triton's interpreter simulates the kernel's Python
with numpy instead of compiling it, and Triton-San lowers it through triton-shared, a different
pipeline that the program has to select in its code.

With a GPU at hand, run GSan too: it checks the kernel as it runs on the device, and it follows the
acquire and release order of atomics, which ttsem does not model. ttsem needs no GPU and also
reports out-of-bounds accesses.

[interp]: https://triton-lang.org/main/programming-guide/chapter-3/debugging.html
[cs]: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
[gkf]: https://github.com/amirlivneh/gpu-kernel-fuzz
[ptcuda]: https://docs.pytorch.org/docs/2.14/notes/cuda.html
[tsan-paper]: https://doi.org/10.1145/3779212.3790241
[tilelens]: https://github.com/Deep-Learning-Profiling-Tools/tilelens
[tsan-src]: https://github.com/Deep-Learning-Profiling-Tools/tilelens/blob/main/tilelens/clients/sanitizer/sanitizer.py
[gsan]: https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/experimental/gsan/README.md
[gsan-src]: https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/experimental/gsan/src/GSanLibrary.cu
[tritonsan]: https://llvm.org/devmtg/2025-10/slides/technical_talks/lu.pdf
