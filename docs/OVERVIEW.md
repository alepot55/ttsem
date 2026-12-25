# ttsem, the longer introduction

What the README leaves out: how the semantics is calibrated against the device, how the three
levels work, and where it stops.

`ttsem` is an executable semantics of Triton's tile IR. It parses TTIR and TTGIR in generic MLIR
form, runs a kernel on the CPU **from its IR** rather than from the Python source, and compares the
result with what the GPU actually produced. Because the semantics runs on IR, it can run the module
every compiler pass receives, on the same inputs, and name the first pass whose output stops
agreeing. Triton has a large test suite and no written definition of what a pass must preserve;
this package writes one down as an interpreter. The values of a tile IR are distributed tensors:
here layouts are erased (level 1), then modelled (level 2), then the warps are made concurrent and
shared-memory races are reported (level 3). All three levels ship in this package.

## Calibration

The numbers below come from runs against the upstream test suite and a GPU. The recordings behind
them are not in this repository, so they are reported, not reproducible from a clone. `examples/`
holds 13 files (reproducers, minimised witnesses, two drivers of `torch.compile` models, a test
for the CI action) and one recording among them, the per-pass verdicts the demo replays. The
methods are in `docs/RESULTS.md`, and each class of device deviation is described in
`docs/SEMANTICS.md`.

The calibration corpus is Triton's own language test suite, run under the pytest plugin, which
validates every launch the suite makes.

- **The whole upstream `test_core.py`, 14,235 launches**, validated at the final TTGIR:
  **12,548 `match`** (bit for bit against the device), **1,484 `approx`** (inside the float policy
  written down in `SEMANTICS.md`: reassociated reductions, divisions within 2 ulp, NaN payloads),
  **173 `mismatch`**, **29 `unsupported`** (28 of them inline PTX), **1 `poison`** (`MIN % -1`).
  No launch errors, and **no unexplained mismatch**: every one of the 173 falls in a class of
  device deviation described at the end of `SEMANTICS.md`, most of them the permutation of old
  values a `tt.atomic_rmw` returns, which depends on the order lanes arrive in.
- **Down to the last LLVM stage**, through a companion lock-step LLVM interpreter, not shipped in
  this package, that takes over at the first `llvm.func`. That check compiles every launch once more
  with the IR dump on, so it is a separate run of the suite, and its run recorded 14,234 launches,
  one fewer than the run above. **13,396 of them are decided and agree with the device, bit for bit
  or inside the float policy, at the last LLVM stage, and at the final TTGIR whenever the tile level
  runs them** (the sixth pass in `docs/RESULTS.md`): 11,872 `match` at both levels, 1,027 `approx`
  at both, 466 `match` at one level and `approx` at the other, 28 the tile level leaves
  `unsupported` and the LLVM level decides, and 3 of the 5 in that table's last row. No launch
  mismatches under a green TTGIR. The 152 that mismatch at both levels are the same device
  deviations, read the same way by two semantics written from the two ends of the pipeline.
- **Per-pass validation over the fuzzer corpus: 74,451 stage evaluations, 72,955 decided,
  0 mismatches.** On the programs of three fuzzer families, no pass changed any result with respect
  to the device.
- **Level 2 (layouts): 28,483 ops checked over the corpus, 0 violations, 0 coverage gaps**, plus 57
  cases of Triton's own C++ unit tests for `LinearLayoutConversions.cpp` reproduced exactly.
- **Level 3 (races): of the 9,372 distinct modules of the test suite that ran, none races with
  Membar's barriers in place and 1,435 race with every barrier stripped.** So about one module in
  seven (15%) needs at least one of Membar's barriers.

## How it works

**Level 1: TTIR and TTGIR with layouts erased.** Tensors are numpy arrays in logical index order,
pointers are int64 addresses into a flat byte-addressed memory, control flow is executed, async
copies are sequentialised in program order. `ttsem/mlir.py` parses the generic form, which is
regular enough that one parser covers every dialect; `ttsem/ops.py` gives each of 185 op names in 11
dialects a meaning (160 distinct handlers, a few shared across names); `ttsem/interp.py` runs a
region, a function, or a whole grid, and raises `Unsupported` by name on anything it does not model,
so coverage is measurable instead of silent. `ttsem/harness.py` records real launches, copies the
arguments to the host at their device addresses, runs the grid, and compares every output buffer:
bitwise, always, for the verdict `match`, and under a documented float policy for `approx`.
`ttsem/validate.py` splits an `MLIR_ENABLE_DUMP=1` trace into the module each pass receives, runs
each on the same inputs, and names the first pass after which the answer changes;
`ttsem/minimize.py` then shrinks that module while the pass still changes its meaning, with no GPU
and no `triton-opt` involved, because the property is a disagreement between two interpretations of
the same input.

**Level 2: distributed values.** Level 1 answers "does this kernel compute the right array". Level 2
answers "and does each thread hold the right part of it". `ttsem/linear_layout.py` is a port of
Triton's GF(2) linear layout algebra and `ttsem/layouts.py` a port of its encoding-to-layout map, so
a distributed value is a pair of the same logical array and a layout saying that register `r` of
lane `l` in warp `w` holds `array[layout.apply(...)]`. Every op implementation is untouched: level 2
adds an assertion about the layout, not a different value. `ttsem/layout_checks.py` states the
properties a lowering must keep, `ttg.convert_layout` being a bijection on the non-broadcast part, a
shared store-then-load under swizzling being the identity, a gather being warp local exactly when
its layout says so, a reduction's result carrying the slice of its operand's layout. These are the
classes level 1 is blind to, because the element still reaches memory once through some other lane,
or because a plain buffer makes two disagreeing swizzles cancel.

**Level 3: concurrency, shared memory and races.** The warps of a CTA are concurrent and shared
memory is where they meet. `ttsem/races.py` replays one execution and logs, for every shared-memory
op and every warp, the byte set that warp touches, computed from the layouts and not from an alias
model, tagged with the warp's epoch, the number of barriers its group has passed. Two accesses from
different warps, overlapping bytes, at least one a write, same epoch: a race. Asynchronous copies
are pending from the op that issues them to the op that completes them and race with anything that
touches their bytes in between. Across groups (`warp_specialize` partitions, the TMA engine) the
ordering goes through mbarrier phases and vector clocks. Membar answers the same question
statically; this answers it on one execution.

## Reading the demo

`python -m ttsem demo` replays a recorded launch of triton#11519, one line per group of stages.
A stage is the module its pass receives: stage 23 is what `tritongpu-fuse-nested-loops` receives and
stage 24 is what it returns. The device ran the miscompiled kernel, so it disagrees with every stage
before the faulty pass. In this recording stage 24, the module `canonicalize` receives, is
unsupported, so the recording alone cannot tell `tritongpu-fuse-nested-loops` from the
`canonicalize` after it (the demo names the first of the two); only the live run separates them.
`python -m ttsem demo --live` compiles the same program with the Triton 3.8.0 wheel, which still has
the bug, and runs every stage here against Triton's interpreter on the source: stages 1-20 match,
21-59 mismatch, and it names the same pass (12.9 s and 13.3 s on the machine of
["Limits"](EVIDENCE.md#limits), two runs on 9 Oct 2026).

## Limits

- **Inline PTX.** `tt.elementwise_inline_asm` is a deliberate rejection at the tile level, so it
  reads as "out of scope" rather than "not written yet". The companion LLVM continuation (not
  shipped here) decides many of them; `llvm.inline_asm` templates it has no grammar for are the
  rest.
- **Warp-specialised TTGIR whose partitions wait on barriers** is rejected at level 1 by design:
  running the partitions in sequence would read shared buffers before the producer fills them.
  That is exactly the boundary between level 1 and level 3.
- **Clusters of more than one CTA** are declared unsupported rather than judged, at both levels.
- **`nvvm.ldmatrix` / `stmatrix`** in the m16n16 forms, and a small residue of NVVM intrinsics,
  are outside the companion LLVM continuation's fragment.
- **Everything below the LLVM conversion** is outside level 1; `ttsem/validate.py` stops at the
  first module containing `llvm.func` and reports "past lowering" once.
- **Device deviations** stay mismatches. `SEMANTICS.md` describes each class: the `tt.clampf` NaN
  sign, decided by whether a peephole matched; a non-associative `tt.reduce` combiner, whose answer
  depends on the association the lowering picks; a left fold of narrow floats saturating where a
  balanced tree does not (the semantics has folded as a balanced tree since 19 Sep 2026, so these
  two reduction cases now agree with the device); `arith.remf` losing the sign of a zero
  remainder, because PTX has no `frem`; and the permutation of old values an atomic returns, which
  is the order the lanes arrive in.
- **A few ops raise `Unsupported` by name** rather than guess: the `e2m3` and `e3m2` microscaling
  formats, a `tt.atomic_poll` with no timeout, an im2col TMA copy, a `ttng.tmem_load` with a
  reduction (`redOp`), a `tmem_copy` into the blocked-scales layout, two-CTA and multicast MMAs,
  and libdevice symbols outside the implemented table. Tensor memory and warp-group MMA
  (`ttng.tmem_*`, `ttng.tc_gen5_mma`, `ttng.warp_group_dot`) are modelled; see `SEMANTICS.md`.

