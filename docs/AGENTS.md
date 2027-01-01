# For coding agents: check a Triton kernel without a GPU

You are writing or changing a Triton kernel and the machine you run on has no GPU. You can still
run it, and it reports faults that a GPU run does not.

```
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
    'ttsem[triton]'
python -m ttsem.sanitize pytest tests/ -q        # a test suite, as it is written for a GPU
python -m ttsem.sanitize script.py               # any script that launches kernels
```

Nothing in your code changes: `device="cuda"`, `.cuda()` and `.to("cuda")` get the CPU, every
kernel is compiled by Triton's real frontend and executed by ttsem's semantics of the IR, and the
result is written back into your tensors, so your own assertions run on what the kernel computed.
Benchmarks are skipped; an autotuned kernel has **every** configuration executed once.

A launch stops with a `KernelFault`, the failure of the test that launched it, when the kernel

| verdict | what it means | why a GPU run does not tell you |
|---|---|---|
| `oob_write`, `oob_read` | an access outside the tensors it was given: which line, which argument, how many elements past the end | the allocator rounds sizes up, the access lands in padding, every test passes |
| `race` | two program instances touch the same element and the result depends on which runs first | instances run in any order and at the same time: one order may give the right values and another not, so an output comparison may not see it |
| `poison` | a value the IR leaves undefined reaches a store | it is whatever the hardware happens to do |
| a wrong result full of NaN | the kernel read memory nobody wrote: `torch.empty` and its kin are poisoned here | fresh pages are zero more often than not, so accumulating into `torch.empty` passes until the allocator reuses memory |
| compile errors | code that `TRITON_INTERPRET=1` accepts and the compiler rejects (`triton.cdiv` on a runtime value inside `@triton.jit`, ...) | the interpreter is Python; this runs the real frontend |

The message names the line of **your** source:

```
KernelFault: kernel `add_kernel`, launch 1: `kernel.py:15: tl.store(out_ptr + offs, x + y)` writes
24 element(s) past the end of the tensor passed as `out_ptr`. A GPU run usually hides this
(allocations are rounded up). Check the mask of this access against the tensor's real size, for
every program id and for sizes that are not a multiple of the block.
```

Each tensor's storage has an address range of its own, so an index far enough outside one tensor to
land in another argument is a fault too. A tensor that is a view (a slice, a padded allocation) is
bounded by the view, from its first element to its last, and not by the buffer behind it. Not
caught: an access to the gaps between the elements of a strided view; one that leaves a view and
lands in another view of the same storage given to the same launch; one that leaves the tensor a
`TensorDescriptor` is over, or an expanded one (a stride of 0), and stays in its storage. A launch that receives an address as an integer
argument keeps the allocator's addresses and the storages as bounds.

What to test once it runs: sizes that are **not** a multiple of the block (a test on n = 1024
cannot see a missing mask; n = 1000 can), n = 0 and n = 1, non-contiguous inputs, and more than
one program instance writing to the same output.

Limits: it is an interpreter (on a 4-core VM a vector add over 16.8 million elements takes 16 s);
past 4,000,000 element accesses in one launch, races are checked only by the address range of each
access, and a launch where the ranges of two program instances meet is reported as not checked for
races; a block that covers a whole small tensor leaves one program instance and nothing to race; a
launch that uses an op the semantics does not model stops with `unsupported` rather than a guess;
timing and performance are out of scope; the semantics is calibrated against real devices on
Triton's own test suite (see `docs/RESULTS.md`), not proved. [EVIDENCE.md](EVIDENCE.md#limits)
has the rest.
