"""Capture kernel launches and check the level-1 semantics against them.

For every ``kernel[grid](...)`` call in a fuzzer-style program (see ``tests/fixtures/``),
:func:`capture_launches` records the JIT function, the grid, the host copies of every tensor
argument before and after the launch, and the device address of each: the pair (pre, post) is
the reference this package's own :class:`ttsem.interp.Interp` is checked against.

Two details make this work without a GPU:

* on a machine without a GPU (``--device cpu``), a real Triton compile still needs an active
  driver to ask for a target; :mod:`ttsem._fakedriver`'s ``_FakeDriver`` supplies exactly
  enough of one, and its ``_stub_torch_cuda`` answers the ``torch.cuda`` queries some backend
  code makes. The launch itself cannot run on real hardware, so it runs through Triton's own
  interpreter instead (``TRITON_INTERPRET=1`` semantics) and *that* result stands in for "the
  device". This needs **two** fresh imports of the same program (``_capture_interpreted`` then
  ``_capture_compilable``): a kernel that calls another ``@triton.jit``'d function inline (a
  ``tl.associative_scan`` combine_fn, say) only interprets correctly when the whole module was
  decorated under ``TRITON_INTERPRET=1`` from the start (every nested jit'd function has to be
  an ``InterpretedFunction`` too, not patched in after the fact), which rules out compiling and
  interpreting the very same ``JITFunction`` object a one-pass "unified mode" would rely on; a
  plain, undecorated second import gets a real, compilable ``JITFunction`` for the same
  launches instead.
* compiling a launch exactly as it happened means reusing the specialization the concrete
  arguments imply; :func:`_compile_asm` does that and keeps the whole ``asm`` dict, because
  ``ir_for_launch`` needs ttir as well as ttgir/llir/ptx.

``_bits``/``compare`` below are deliberately simple: comparison is bitwise, and floats are
compared by bit pattern.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import ctypes
import dataclasses
import importlib.util
import json
import operator
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# The wheel is needed to *record* a launch and to compile it, not to run the semantics over a
# module that was recorded earlier. Guarding the import the same way the level-1 modules below
# are guarded keeps `compare`, `split_dump`, `culprit_of` and the rest of the pure bookkeeping
# importable with nothing but numpy installed; `_require_triton` fails loudly in the few
# functions that really do need a compiler.
try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, make_backend
    from triton.runtime import driver as _driver
    from triton.runtime.jit import JITFunction, create_function_from_signature

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - the triton-free path is a whole CI job, not a branch
    triton = None  # type: ignore[assignment]
    GPUTarget = None  # type: ignore[assignment, misc]
    ASTSource = None  # type: ignore[assignment, misc]
    make_backend = None  # type: ignore[assignment]
    _driver = None  # type: ignore[assignment]
    JITFunction = None  # type: ignore[assignment, misc]
    create_function_from_signature = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def _require_triton() -> None:
    """Raise where a Triton install is the actual missing piece, not ten frames later."""
    if not TRITON_AVAILABLE:
        from ttsem._install import PIP_TRITON

        raise RuntimeError(
            "this needs a Triton install: recording or compiling a launch goes through the "
            f"wheel. Install the extra with `{PIP_TRITON}`. Running an already recorded module "
            "through the semantics needs numpy only."
        )


try:
    from ttsem import mlir  # type: ignore[import-not-found]
except ImportError:
    mlir = None  # type: ignore[assignment]

try:
    from ttsem.memory import Memory, MemoryFault  # type: ignore[import-not-found]
except ImportError:
    Memory = None  # type: ignore[assignment, misc]

    class MemoryFault(Exception):  # type: ignore[no-redef]
        """Placeholder used only while ``memory.py`` does not exist yet."""


try:
    from ttsem.interp import Interp, Unsupported  # type: ignore[import-not-found]
except ImportError:
    Interp = None  # type: ignore[assignment, misc]

    class Unsupported(Exception):  # type: ignore[no-redef]
        """Placeholder used only while ``interp.py`` does not exist yet."""


try:
    from ttsem import values  # type: ignore[import-not-found]
except ImportError:
    values = None  # type: ignore[assignment]

SEMANTICS_AVAILABLE = mlir is not None and Memory is not None and Interp is not None

DEFAULT_CC = 90
LAUNCH_KWARG_KEYS = ("grid", "warmup")


@dataclasses.dataclass
class LaunchRecord:
    """One ``kernel[grid](...)`` call, with enough state to recompile and re-run it."""

    launch_id: int
    fn: JITFunction
    fn_name: str
    fn_file: str
    grid: tuple[Any, ...]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    bound: dict[str, Any]  # every kernel parameter, by name, as passed at the call site
    pre: dict[str, np.ndarray]  # tensor arguments, host copy, before the launch
    post: dict[str, np.ndarray]  # tensor arguments, host copy, after the launch
    ptrs: dict[str, int]  # tensor arguments, device address at launch time
    bases: dict[str, int] = dataclasses.field(default_factory=dict)  # storage base per tensor
    elems: dict[str, str] = dataclasses.field(default_factory=dict)  # torch dtype per tensor
    # the bytes of its storage a tensor spans, as [first, end), where there are any (`_view_spans`)
    views: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    # cpu path: the interpreter's launches, all of the program, which `replay` writes back
    program: list[_InterpretedLaunch] | None = dataclasses.field(default=None, repr=False)

    def seen(self) -> list[_InterpretedLaunch | None]:
        """What the pass that dumps this launch needs to know: every launch on ``cpu``, where it
        replays them, and this one alone on ``cuda``, where they are real."""
        if self.program is not None:
            return [dataclasses.replace(launch, pre={}) for launch in self.program]
        outline = _outline(self.fn.arg_names, self.bound, self.kwargs)
        leaves = [leaf for name, v in outline["bound"].items() for leaf in _flat_args(name, v)]
        launch = _InterpretedLaunch(
            fn_name=self.fn.fn.__name__,
            grid=self.grid,
            bound={k: v for k, v in leaves if not _is_descriptor(v) and not _is_tensor_like(v)},
            pre={},
            post=self.post,
            ptrs=self.ptrs,
            bases=self.bases,
            options=outline["options"],
        )
        return [None] * self.launch_id + [launch]


@dataclasses.dataclass
class Comparison:
    """The verdict of running one launch's IR against its recorded (pre, post) state."""

    verdict: str  # "match" | "mismatch" | "unsupported" | "error"
    n_diff: int
    diffs: list[dict[str, Any]]
    unsupported: list[str]
    message: str = ""
    reads: Any = dataclasses.field(default=None, repr=False)  # byte addresses loaded, if traced

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["reads"] = None if self.reads is None else len(self.reads)
        return d


def _bits(x: np.ndarray) -> np.ndarray:
    """Floats compared by their bit pattern: a signed zero or a NaN payload counts too.

    (See the module docstring for why this is
    copied rather than imported).
    """
    return x.view(f"u{x.dtype.itemsize}") if np.issubdtype(x.dtype, np.floating) else x


def compare(
    ref: np.ndarray,
    dev: np.ndarray,
    max_diffs: int = 32,
    policy: FloatPolicy | None = None,
) -> dict[str, Any]:
    """Compare two flat buffers (no padding layout here:
    level-1 buffers are compared whole).

    Each entry of ``diffs`` is ``[index, ref, dev]`` in the order of the arguments, and
    :func:`run_launch` passes the device's buffer first and the semantics' second: read a
    record's triple as ``[index, device, semantics]``.

    The comparison is always bitwise first, so ``equal`` keeps meaning *bit for bit*. When it
    fails and the buffer holds floats, ``policy`` says which of the differences the device is
    allowed to have: the result then carries ``approx`` (every difference is explained),
    ``max_rel_err`` and, for a buffer of a native numpy float dtype, ``max_ulp``.
    """
    if ref.shape != dev.shape or ref.dtype != dev.dtype:
        return {"equal": False, "n_diff": -1, "diffs": [], "note": "shape or dtype differs"}
    where = np.nonzero(_bits(ref) != _bits(dev))[0]
    diffs = [[int(p), ref[p].item(), dev[p].item()] for p in where[:max_diffs]]
    out: dict[str, Any] = {"equal": len(where) == 0, "n_diff": len(where), "diffs": diffs}
    if not len(where):
        return out
    if np.issubdtype(ref.dtype, np.floating):
        out["max_ulp"] = int(_ulp_distance(ref[where], dev[where]).max())
    if policy is not None and policy.multiset:
        if np.array_equal(np.sort(_bits(ref)), np.sort(_bits(dev))):
            out["approx"] = True
            out["note"] = "the same values in another order, which the program leaves unspecified"
            return out
    whole = _decode_floats(ref, policy)
    fref = _decode_floats(ref[where], policy)
    fdev = _decode_floats(dev[where], policy)
    if whole is None or fref is None or fdev is None:
        return out  # integer and boolean buffers stay bitwise, with no way to be approximate
    finite = whole[np.isfinite(whole)]
    scale = float(np.abs(finite).max()) if finite.size else 1.0
    explained, max_rel, max_abs = _explain_float_diffs(fref, fdev, max(scale, 1.0), policy)
    out["max_rel_err"] = max_rel
    out["max_abs_err"] = max_abs
    out["approx"] = explained
    return out


def _ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Units in the last place between same-dtype floats; huge for a NaN on either side.

    The bit patterns are mapped to a monotone *unsigned* key rather than to a signed one:
    ``1 << 63`` does not fit in an ``int64``, so the signed form silently gave nonsense for
    ``f64``. Both zeros are one key apart, which is IEEE's total order.
    """
    bits = a.dtype.itemsize * 8
    sign = np.uint64(1) << np.uint64(bits - 1)
    ua = _bits(a).astype(np.uint64)
    ub = _bits(b).astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)
    ka = np.where(ua & sign, (~ua) & mask, ua | sign)
    kb = np.where(ub & sign, (~ub) & mask, ub | sign)
    d = (np.maximum(ka, kb) - np.minimum(ka, kb)).astype(np.uint64)
    nan = np.isnan(a) | np.isnan(b)
    return np.where(nan, np.uint64(1) << np.uint64(40), d).astype(np.int64)


APPROX_ULP = 2  # `arith.divf` on NVIDIA is `div.full.f32`, within 2 ulp of the rounded quotient


# --------------------------------------------------------- the float comparison policy

# Every op whose device result the level-1 semantics cannot be expected to reproduce bit for
# bit, and the class of licence it takes. `"div"` is a bounded number of ulp; `"wide"` is a
# relative tolerance, because a reassociated sum or an approximate instruction is off by an
# amount no ulp count bounds. An op absent from this table is exact on both sides, and a
# buffer written by a launch of only such ops is compared bitwise: that is what keeps the
# exactness picture visible instead of dissolving it into tolerances.
INEXACT_OPS: dict[str, str] = {
    # A tensor-core dot sums the products in a hardware reduction tree whose shape is the
    # lowering's choice, and f16/bf16/tf32 operands round before the multiply: hundreds of
    # ulp in an f16 result are normal, not a defect.
    "tt.dot": "wide",
    # The same tree, plus per-block scales.
    "tt.dot_scaled": "wide",
    # A reduction lowers to a butterfly over lanes, not to the left fold this semantics runs,
    # and float addition is not associative.
    "tt.reduce": "wide",
    # A scan lowers to a Kogge-Stone tree, for the same reason.
    "tt.scan": "wide",
    # Float atomics compose in the order the lanes happen to reach the address.
    "tt.atomic_rmw": "wide",
    # libdevice is specified to a few ulp, not to correct rounding.
    "tt.extern_elementwise": "wide",
    # `math.fma` is one fused rounding on the device and two roundings here.
    "math.fma": "wide",
    # These lower to the approximate SASS instructions (`ex2.approx`, `lg2.approx`,
    # `sin.approx`, `rsqrt.approx`, ...), whose error is a few ulp of the result.
    "math.exp": "wide",
    "math.exp2": "wide",
    "math.log": "wide",
    "math.log2": "wide",
    "math.sin": "wide",
    "math.cos": "wide",
    "math.tanh": "wide",
    "math.erf": "wide",
    "math.sqrt": "wide",
    "math.rsqrt": "wide",
    # `arith.divf` lowers to `div.full.f32`, which NVIDIA documents as within 2 ulp of the
    # correctly rounded quotient; `tt.precise_divf` is the rounded one on both sides.
    "arith.divf": "div",
}

# rtol and atol per element type, for a buffer of a launch that contains a `"wide"` op. The
# narrow types get a band a hundred times looser because a single rounding of theirs already
# is: one ulp of bf16 is 0.8% of the value.
WIDE_TOLERANCE: dict[str, tuple[float, float]] = {
    "f16": (1e-2, 1e-2),
    "bf16": (1e-2, 1e-2),
    # One ulp of an fp8 type is 2**-3 or 2**-2 of the value, far more than the 1% above: the
    # accumulation-order noise of a wide op moves an f32 result that sits at an fp8 rounding
    # boundary to the neighbouring code (two elements in a million of a K=416 mxfp8 matmul),
    # and no comparison of outputs can tell that flip from a defect below one ulp of the type.
    "f8E4M3FN": (2.0**-3, 2.0**-3),
    "f8E5M2": (2.0**-2, 2.0**-2),
    # e2m1 pairs packed in a byte by `cvt.rn.satfinite.e2m1x2.f32`: one code is up to half the
    # value (4 to 6), and a packed buffer is decoded to floats only in a launch that packs
    "e2m1x2": (2.0**-1, 2.0**-1),
    # a reassociated sum of thousands of terms (a split scan's carry, a 4096-wide row) leaves an
    # absolute error of a few hundred ulp of the terms it cancelled, which may dwarf the result
    "f32": (1e-4, 1e-4),
    "f64": (1e-4, 1e-4),
}

# An upper bound on the relative spacing of each float type: one ulp is at most this fraction
# of the value. It turns an ulp count into a relative tolerance, which is what an ulp count
# means and, unlike a bit-pattern distance, does not change when the result is widened on the
# way to memory (`test_bin_op` with `/` stores an f32 quotient into an f64 buffer, where one
# f32 ulp is 2**29 f64 ulp).
ULP_AS_RTOL: dict[str, float] = {
    "e2m1x2": 2.0**-1,
    "f8E4M3FN": 2.0**-3,
    "f8E5M2": 2.0**-2,
    "bf16": 2.0**-7,
    "f16": 2.0**-10,
    "f32": 2.0**-23,
    "f64": 2.0**-52,
}


@dataclasses.dataclass(frozen=True)
class FloatPolicy:
    """How much one buffer of a launch is allowed to differ from the device.

    `elem` is the Triton spelling of the element type, which is the only thing that says a
    `uint16` buffer is really `bf16` (bf16 and fp8 travel as bit patterns). A difference is
    allowed when it is within `rtol` relatively or within `atol` times the buffer's own
    largest magnitude. Both zero means "bitwise", and then only two NaNs still compare equal.
    """

    elem: str = ""
    rtol: float = 0.0
    atol: float = 0.0
    # the program leaves the order of the elements unspecified (`tt.cat` with `can_reorder`):
    # the same multiset of bit patterns in another order is explained, anything else is not
    multiset: bool = False


def _float_type(elem: str) -> Any:
    return values.Type(kind="float", shape=None, elem=None, width=None, name=elem, encoding=None)


def _decode_floats(x: np.ndarray, policy: FloatPolicy | None) -> np.ndarray | None:
    """A buffer's elements as numpy floats, or None when the buffer does not hold floats."""
    elem = policy.elem if policy is not None else ""
    if elem == "e2m1x2" and values is not None:
        # two e2m1 codes per byte, the low nibble first (`unpack_fp4`); a decoded buffer has
        # twice the elements, on both sides alike
        codes = np.ascontiguousarray(x).view(np.uint8)
        pairs = np.stack([codes & np.uint8(0xF), codes >> np.uint8(4)], axis=-1).reshape(-1)
        return values.E2M1_VALUES[pairs].astype(np.float64)
    if values is not None and elem in values.FLOAT_FORMATS and elem not in ("f16", "f32", "f64"):
        return np.asarray(values.to_float(x, _float_type(elem)), dtype=np.float64)
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float64)
    return None


def _explain_float_diffs(
    fref: np.ndarray,
    fdev: np.ndarray,
    scale: float,
    policy: FloatPolicy | None,
) -> tuple[bool, float, float]:
    """Whether every listed difference is one the policy allows, and how big the worst is.

    Two NaNs are equal whatever their payloads and signs, always and independently of the
    policy: IEEE leaves the payload of a produced NaN unspecified and the device canonicalises
    it in min/max and in conversions (`test_propagate_nan`). An infinity has to match exactly,
    which it does by falling out of every tolerance below.

    The absolute tolerance is multiplied by `scale`, the largest finite magnitude in the whole
    buffer. A reassociated sum is wrong by an amount proportional to the size of its *partial
    sums*, not to the size of the element that survives a cancellation, so an element that
    cancelled to near zero has an unbounded relative error and a bounded absolute one; the
    buffer's own dynamic range is the only proxy for the partial sums a comparison of outputs
    can see (`test_dot3d` in f16, `test_scan2d` with `cumsum`).
    """
    both_nan = np.isnan(fref) & np.isnan(fdev)
    any_nan = np.isnan(fref) | np.isnan(fdev)
    diff = np.abs(fref - fdev)
    magnitude = np.maximum(np.abs(fref), np.abs(fdev))
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.divide(diff, magnitude, out=np.zeros_like(diff), where=magnitude > 0)
    rel = np.where(both_nan, 0.0, np.where(any_nan | ~np.isfinite(rel), np.inf, rel))
    abs_err = np.where(both_nan, 0.0, np.where(any_nan | ~np.isfinite(diff), np.inf, diff))
    within = both_nan
    if policy is not None and (policy.rtol or policy.atol):
        within = within | (abs_err <= policy.atol * scale) | (rel <= policy.rtol)
    worst_rel = float(np.max(rel)) if rel.size else 0.0
    worst_abs = float(np.max(abs_err)) if abs_err.size else 0.0
    return bool(np.all(within)), worst_rel, worst_abs


@dataclasses.dataclass(frozen=True)
class InexactScan:
    """What a module's inexact float ops are, and in which float types they compute."""

    classes: frozenset[str] = frozenset()
    elems: frozenset[str] = frozenset()
    # packed float formats an inline PTX fragment writes into integer tensors (`"e2m1x2"`)
    packs: frozenset[str] = frozenset()


def _walk_ops(ops: list[Any]) -> Any:
    for op in ops:
        yield op
        for region in op.regions:
            for block in region.blocks:
                yield from _walk_ops(block.ops)


def _float_elems(op: Any) -> set[str]:
    if values is None:
        return set()
    types = [*op.result_types, *op.operand_types]
    return {t.scalar.name for t in types if values.is_float(t)}


def scan_inexact(module: Any) -> InexactScan:
    """The classes of `INEXACT_OPS` a module contains, and the float types they compute in.

    One class is a pattern and not an op: a float add or subtract fed by a float multiply.
    Triton compiles with `enable_fp_fusion` on, so LLVM contracts `a * b + c` into one fused
    multiply-add with a single rounding where this semantics rounds twice; the difference is an
    ulp of the compute type, and every fused pointwise kernel Inductor writes has the pattern.
    """
    classes: set[str] = set()
    elems: set[str] = set()
    packs: set[str] = set()
    table = _definers(module)
    for op in _walk_ops(module.ops):
        if op.name == "tt.elementwise_inline_asm":
            packed = _inline_asm_packs(op)
            if packed:
                packs.add(packed)
        if op.name == "tt.cat" and _truthy_attr(op, "can_reorder"):
            # `can_reorder = true` says the result may hold the elements in any order: the
            # semantics concatenates, a lowering may interleave, and both are the program
            classes.add("reorder")
            continue
        cls = INEXACT_OPS.get(op.name)
        if cls is None and op.name == "tt.elementwise_inline_asm":
            cls = _inline_asm_class(op)  # a known PTX fragment may be approximate (`ex2.approx`)
        if cls is None and op.name in ("arith.addf", "arith.subf") and table is not None:
            feeders = [table.get(id(op), {}).get(name) for name in op.operands]
            if any(
                d is not None and d.op is not None and d.op.name == "arith.mulf" for d in feeders
            ):
                cls = "contract"
        if cls is None:
            continue
        found = _float_elems(op)
        if found or values is None:
            classes.add(cls)
            elems |= found
    return InexactScan(frozenset(classes), frozenset(elems), frozenset(packs))


def _inline_asm_class(op: Any) -> str | None:
    try:
        from ttsem import ops as _ops
    except Exception:  # the semantics is optional for the recorder
        return None
    return _ops.inline_asm_class((getattr(op, "attrs", None) or {}).get("asm_string", ""))


def _inline_asm_packs(op: Any) -> str | None:
    try:
        from ttsem import ops as _ops
    except Exception:
        return None
    return _ops.inline_asm_packs((getattr(op, "attrs", None) or {}).get("asm_string", ""))


def _truthy_attr(op: Any, key: str) -> bool:
    attrs = getattr(op, "attrs", None) or {}
    value = attrs.get(key)
    if isinstance(value, bool):
        return value
    return str(value).strip().split(":")[0].strip().lower() in ("true", "1")


def _definers(module: Any) -> Any:
    try:
        from ttsem.defuse import defs

        return defs(module)
    except Exception:
        return None


def float_policy(elem: str, scan: InexactScan) -> FloatPolicy:
    """The policy for a buffer of element type `elem` in a launch `scan` describes.

    A launch whose only inexact op is a division is held to `APPROX_ULP` ulp, which is what
    NVIDIA promises for `div.full.f32`, taken in the narrowest type any division computes in
    rather than in the buffer's; anything wider moves the whole launch to the relative band,
    because no ulp count bounds a reassociated sum.
    """
    classes = scan.classes - {"reorder"}  # an order, not a rounding: handled by `multiset`
    if elem in ("i8", "u8") and "e2m1x2" in scan.packs:
        # a byte buffer of a launch that packs e2m1 pairs holds e2m1 pairs: decoded, a negative
        # zero equals a positive one and a code moved by the accumulation order is one ulp
        elem = "e2m1x2"
    if values is None or not classes:
        return FloatPolicy(elem)
    if elem != "e2m1x2" and elem not in values.FLOAT_FORMATS:
        return FloatPolicy(elem)
    if classes <= {"div", "contract"}:  # a few ulp: `div.full.f32`, or one fused rounding
        # in the widest of the types the launch computes in and the buffer's own: one rounding
        # of an f32 product still flips the last bit of the bf16 it is stored as
        widths = ({e for e in scan.elems if e in ULP_AS_RTOL} | {elem}) & set(ULP_AS_RTOL)
        band = APPROX_ULP * max(ULP_AS_RTOL[e] for e in widths)
        # relative to the value, or to the buffer's largest magnitude: a fused `a * b + c` whose
        # terms cancel leaves a result far smaller than the rounding of the product it absorbed
        return FloatPolicy(elem, rtol=band, atol=band)
    rtol, atol = WIDE_TOLERANCE.get(elem, WIDE_TOLERANCE["f32"])
    return FloatPolicy(elem, rtol=rtol, atol=atol)


def _is_tensor_like(value: object) -> bool:
    return hasattr(value, "data_ptr") and hasattr(value, "shape")


_BIT_PATTERN_DTYPES = {
    "torch.bfloat16": "int16",
    "torch.float8_e4m3fn": "int8",
    "torch.float8_e5m2": "int8",
}


def _to_numpy(value: Any) -> np.ndarray:
    """Host copy of a tensor. bf16 and fp8 have no numpy dtype: they travel as the unsigned
    bit patterns :mod:`values` uses (uint16 and uint8)."""
    value = _unwrap(value)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    narrow = _BIT_PATTERN_DTYPES.get(str(getattr(value, "dtype", "")))
    if narrow is not None:
        import torch

        bits = value.contiguous().view(getattr(torch, narrow))
        return _host_array(bits).view(np.uint16 if narrow == "int16" else np.uint8)
    return _host_array(value)


def _host_array(value: Any) -> np.ndarray:
    """A fresh numpy copy. A torch tensor goes through ``numpy()`` and not ``np.array(copy=True)``:
    numpy 2 passes the copy keyword to ``__array__``, torch's does not take it, and the resulting
    DeprecationWarning would land in the test whose launch is being recorded."""
    if hasattr(value, "numpy"):
        return np.array(value.numpy(), copy=True)
    return np.array(value, copy=True)


def storage_copy(tensor: Any) -> tuple[int, np.ndarray]:
    """The whole storage behind a tensor, as a host array, with the device address of its
    first byte. A view (a slice, a padded allocation seen through a descriptor) addresses
    memory outside its own elements, so the memory model must hold the storage, not the view."""
    flat = _flat_storage(tensor)
    return int(flat.data_ptr()), _to_numpy(flat)


def _flat_storage(tensor: Any) -> Any:
    """A one-dimensional tensor over the whole storage behind ``tensor``, of its dtype."""
    import torch

    tensor = _unwrap(tensor)
    # the device torch knows, not the one a session makes tensors report (`sanitize._pretend_cuda`)
    where = torch._C.TensorBase.device.__get__(tensor)  # type: ignore[attr-defined]
    flat = torch.empty(0, dtype=tensor.dtype, device=where)
    flat.set_(tensor.untyped_storage())
    return flat


def _unwrap(value: Any) -> Any:
    """The torch tensor behind a `triton.reinterpret` wrapper (whose `dtype` is a Triton
    dtype) or behind a library's stand-in for a tensor that keeps the real one in `_base`
    (FlagGems' `StridedBuffer`): the storage and its bytes are the base tensor's."""
    import torch

    # `triton.reinterpret(t, torch_dtype)` gives a wrapper whose `dtype` *is* a torch dtype
    # (test_typeconvert_downcast_clamping), so the test is on the class, not the dtype.
    while not isinstance(value, torch.Tensor):
        inner = getattr(value, "base", None)
        inner = getattr(value, "_base", None) if inner is None else inner
        if inner is None:
            break
        value = inner
    return value


def _view_span(value: Any, base: int) -> tuple[int, int] | None:
    """The bytes a tensor spans, first to last element, as offsets ``[first, end)`` from the
    address ``base`` of its storage. A stand-in with strides of its own (`_unwrap`) spans what
    they say, a negative one included; a `triton.reinterpret` wrapper what its base tensor does.
    None for a stand-in that does not say enough, and for a tensor with a stride of 0: its shape
    does not say what the kernel may reach (FlagGems' `gather` passes its input with the gathered
    dimension's stride set to 0, and the kernel adds the index times the real one)."""
    if not callable(getattr(value, "stride", None)):
        value = _unwrap(value)
    if not callable(getattr(value, "stride", None)) or not hasattr(value, "element_size"):
        return None
    shape, strides = [int(n) for n in value.shape], [int(s) for s in value.stride()]
    if 0 in strides or len(shape) != len(strides):
        return None
    start, item = int(value.data_ptr()) - base, int(value.element_size())
    steps = [(n - 1) * s for n, s in zip(shape, strides, strict=True)]
    if 0 in shape:
        return start, start
    first = start + item * sum(step for step in steps if step < 0)
    return first, start + item * (1 + sum(step for step in steps if step > 0))


def _view_spans(
    tensors: dict[str, Any], bases: dict[str, int], described: set[str]
) -> dict[str, tuple[int, int]]:
    """`_view_span` by name, without the storages that hold a tensor with no span, or one a host
    descriptor (the names ``described``) is over: its shape and strides are the program's, and may
    reach past the tensor it was given."""
    spans = {name: _view_span(value, bases[name]) for name, value in tensors.items()}
    free = {bases[name] for name, span in spans.items() if span is None or name in described}
    return {name: s for name, s in spans.items() if s is not None and bases[name] not in free}


def _is_descriptor(value: object) -> bool:
    """A host ``TensorDescriptor``: a base tensor plus shape, strides and block shape."""
    base = getattr(value, "base", None)
    return _is_tensor_like(base) and hasattr(value, "block_shape") and hasattr(value, "strides")


_TORCH_ELEM = {
    "torch.float32": ("float", 32, "f32"),
    "torch.float64": ("float", 64, "f64"),
    "torch.float16": ("float", 16, "f16"),
    "torch.bfloat16": ("float", 16, "bf16"),
    "torch.float8_e4m3fn": ("float", 8, "f8E4M3FN"),
    "torch.float8_e5m2": ("float", 8, "f8E5M2"),
    "torch.int8": ("int", 8, "i8"),
    "torch.uint8": ("int", 8, "i8"),
    "torch.int16": ("int", 16, "i16"),
    "torch.uint16": ("int", 16, "i16"),
    "torch.int32": ("int", 32, "i32"),
    "torch.uint32": ("int", 32, "i32"),
    "torch.int64": ("int", 64, "i64"),
    "torch.uint64": ("int", 64, "i64"),
    "torch.bool": ("int", 1, "i1"),
}


_TL_ELEM = {  # a `triton.reinterpret` wrapper's dtype is a Triton dtype, spelled without `torch.`
    "float32": ("float", 32, "f32"),
    "float64": ("float", 64, "f64"),
    "float16": ("float", 16, "f16"),
    "bfloat16": ("float", 16, "bf16"),
    "float8e4nv": ("float", 8, "f8E4M3FN"),
    "float8e5": ("float", 8, "f8E5M2"),
    "float8e4b8": ("float", 8, "f8E4M3FNUZ"),
    "float8e5b16": ("float", 8, "f8E5M2FNUZ"),
    "int8": ("int", 8, "i8"),
    "uint8": ("int", 8, "i8"),
    "int16": ("int", 16, "i16"),
    "uint16": ("int", 16, "i16"),
    "int32": ("int", 32, "i32"),
    "uint32": ("int", 32, "i32"),
    "int64": ("int", 64, "i64"),
    "uint64": ("int", 64, "i64"),
    "int1": ("int", 1, "i1"),
}


def _elem_type(dtype: Any) -> Any:
    """The element type of a buffer or descriptor, from a torch dtype or a Triton one (the
    dtype of a `triton.reinterpret` wrapper: `to_triton(x, dst_type="uint32")` in the
    descriptor tests wraps a tensor torch may not even have a dtype for)."""
    spelled = str(dtype)
    kind, width, name = _TORCH_ELEM.get(spelled) or _TL_ELEM[spelled.removeprefix("tl.")]
    return values.Type(kind=kind, shape=None, elem=None, width=width, name=name, encoding=None)


def descriptor_values(desc: Any, base_ptr: int, emulated: bool = False) -> list[Any]:
    """The block arguments a host descriptor becomes in ``tt.func``.

    With TMA (sm_90 and later) that is the descriptor itself, then its shape as i32 and its
    strides as i64. Without TMA the frontend flattens the descriptor into its fields, in the
    order of the ``TensorDescriptor`` dataclass: the base pointer, the shape and the strides as
    i64, ``padding == "nan"`` and ``round_f32_to_tf32`` as i1, and only then the same trailing
    shape and strides (an RTX 4070, sm_89, on ``test_cat_nd``: 4r+3 block arguments per
    descriptor of rank r instead of 2r+1). ``execute`` picks the layout by the argument count.
    """
    shape = tuple(int(s) for s in desc.shape)
    strides = tuple(int(s) for s in desc.strides)
    block_shape = tuple(int(b) for b in desc.block_shape)
    padding = str(getattr(desc, "padding", "zero"))
    d = values.Descriptor(
        base=int(base_ptr),
        shape=shape,
        strides=strides,
        block_shape=block_shape,
        elem=_elem_type(desc.base.dtype),
        pad=padding,
        unsigned=str(desc.base.dtype).removeprefix("torch.").removeprefix("tl.").startswith("uint"),
        tf32=bool(getattr(desc, "round_f32_to_tf32", False)),
    )
    ints: list[Any] = [np.array(s, dtype=np.int32) for s in shape]
    ints += [np.array(s, dtype=np.int64) for s in strides]
    if not emulated:
        return [d, *ints]
    head: list[Any] = [np.array(int(base_ptr), dtype=np.int64)]
    head += [np.array(s, dtype=np.int64) for s in shape]
    head += [np.array(s, dtype=np.int64) for s in strides]
    head += [np.array(padding == "nan"), np.array(bool(getattr(desc, "round_f32_to_tf32", False)))]
    return [*head, *ints]


def _flat_args(name: str, value: Any) -> list[tuple[str, Any]]:
    """A launch argument and its leaves, named by path.

    The frontend flattens a tuple argument (a namedtuple or a list too) into one block
    argument per leaf, in order, and walks it the same way in ``find_paths_if``; a descriptor
    is a leaf although it is a dataclass. ``shape=(M, N)`` gives ``shape.0`` and ``shape.1``
    (test_tensor_descriptor_load_nd), a descriptor in a tuple gives ``descs.0``
    (test_host_tensor_descriptor_in_tuple).
    """
    if isinstance(value, (tuple, list)) and not _is_descriptor(value):
        leaves: list[tuple[str, Any]] = []
        for i, item in enumerate(value):
            leaves.extend(_flat_args(f"{name}.{i}", item))
        return leaves
    return [(name, value)]


def _flat_typed(name: str, value: Any, ty: Any) -> list[tuple[str, Any, Any]]:
    """The leaves of one signature entry as ``(leaf name, value, leaf type)``, on the same
    paths as :func:`_flat_args`. The type of a tuple argument is a tuple of leaf types, with
    ``"constexpr"`` for the leaves the frontend folded away."""
    if isinstance(ty, (tuple, list)):
        items = list(value) if isinstance(value, (tuple, list)) else [None] * len(ty)
        out: list[tuple[str, Any, Any]] = []
        for i, (item, leaf_ty) in enumerate(zip(items, ty, strict=False)):
            out.extend(_flat_typed(f"{name}.{i}", item, leaf_ty))
        return out
    return [(name, value, ty)]


def _leaf_bound(record: LaunchRecord) -> dict[str, Any]:
    """Every leaf argument of a record by its path name."""
    return {
        leaf: value
        for name, bound in record.bound.items()
        for leaf, value in _flat_args(name, bound)
    }


def _arg_values(
    record: LaunchRecord, runtime_names: list[str], block: Any, emulated: bool
) -> list[Any]:
    """The block-argument values of a launch, in signature order."""
    arg_values: list[Any] = []
    leaves = _leaf_bound(record)
    for name in runtime_names:
        # The cpu path keeps only the scalars in `bound`: tensors live in pre/post/ptrs.
        bound_value = leaves.get(name)
        if _is_descriptor(bound_value):
            arg_values.extend(descriptor_values(bound_value, record.ptrs[name], emulated))
        elif name in record.ptrs:
            arg_values.append(np.array(record.ptrs[name], dtype=np.int64))
        else:
            ty = block.args[len(arg_values)][1] if len(arg_values) < len(block.args) else None
            arg_values.append(_scalar_value(bound_value, ty))
    return arg_values


def _bind_names(
    arg_names: list[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Every kernel parameter, by name, exactly as ``fn[grid](*args, **kwargs)`` bound it.

    A parameter the call site left out keeps the default from the ``@triton.jit``'d function's
    signature: the compiled kernel has a block argument for it either way, and without the
    default there would be no value to pass (``test_default``, ``test_keyword_only_arguments``).
    """
    bound = dict(defaults or {})
    bound.update(zip(arg_names, args, strict=False))
    for name in arg_names[len(args) :]:
        if name in kwargs:
            bound[name] = kwargs[name]
    return bound


def _param_defaults(fn: Any) -> dict[str, Any]:
    params = getattr(fn, "params", None) or []
    return {p.name: p.default for p in params if getattr(p, "has_default", False)}


def _install_fake_driver(cc: int) -> None:
    """Enough of a CUDA driver to compile without a GPU."""
    _require_triton()
    from ttsem._fakedriver import _FakeDriver, _stub_torch_cuda

    _driver.set_active(_FakeDriver(cc))
    _stub_torch_cuda(cc)


def target_for(device: str, cc: int) -> GPUTarget:
    _require_triton()
    if device == "cpu":
        return GPUTarget("cuda", cc, 32)
    if device == "cuda":
        return _driver.active.get_current_target()
    raise ValueError(f"unsupported device {device!r}")


def _run_program(program_path: Path, device: str, extra_argv: tuple[str, ...] = ()) -> None:
    """Import ``program_path`` fresh and call its ``main()`` as if run as a script, with
    ``extra_argv`` after the device and output arguments (the last occurrence wins)."""
    module_name = f"_ttsem_prog_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, program_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {program_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    old_argv = sys.argv
    try:
        spec.loader.exec_module(module)
        if not hasattr(module, "main"):
            raise RuntimeError(f"{program_path} has no main()")
        with tempfile.TemporaryDirectory(prefix="ttsem-out-") as tmp:
            out_path = str(Path(tmp) / "out.npy")
            sys.argv = [str(program_path), "--device", device, "--out", out_path, *extra_argv]
            module.main()
    finally:
        sys.argv = old_argv
        sys.modules.pop(module_name, None)


@contextlib.contextmanager
def _noted(failures: list[Exception]) -> Iterator[None]:
    """Keep the exception of a launch, which the program may catch."""
    try:
        yield
    except Exception as e:
        failures.append(e)
        raise


@contextlib.contextmanager
def _tuners_noted(failures: list[Exception]) -> Iterator[None]:
    """:func:`_noted` for ``triton.autotune`` and ``triton.heuristics``: one that fails may not have
    launched anything yet, and one that ends well has dealt with the configurations that failed."""
    from triton.runtime.autotuner import Autotuner, Heuristics

    def noted(orig_run: Any) -> Any:
        def run(self: Any, *args: Any, **kwargs: Any) -> Any:
            before = len(failures)
            with _noted(failures):
                result = orig_run(self, *args, **kwargs)
            del failures[before:]
            return result

        return run

    originals = [(cls, cls.run) for cls in (Autotuner, Heuristics)]
    for cls, orig_run in originals:
        cls.run = noted(orig_run)
    try:
        yield
    finally:
        for cls, orig_run in originals:
            cls.run = orig_run


def _run_to_end(program_path: Path, device: str, failures: list[Exception]) -> None:
    """``_run_program``, for a caller that wants every launch: a ``main()`` that ends in
    ``sys.exit(0)`` has ended, one that ends in another status has failed, and so has one that
    caught the exception of a launch (:func:`_noted`), which is then missing from the others."""
    try:
        with _tuners_noted(failures):
            _run_program(program_path, device)
    except SystemExit as stop:
        if stop.code not in (None, 0):
            raise RuntimeError(f"{program_path} ended with sys.exit({stop.code!r})") from stop
    if failures:
        raise RuntimeError(f"a launch failed and the program went on: {failures[0]!r}")


@dataclasses.dataclass
class _InterpretedLaunch:
    """One launch as genuine ``TRITON_INTERPRET=1`` semantics see it (no compile involved)."""

    fn_name: str
    grid: tuple[Any, ...]
    bound: dict[str, Any]
    pre: dict[str, np.ndarray]
    post: dict[str, np.ndarray]
    ptrs: dict[str, int]
    elems: dict[str, str] = dataclasses.field(default_factory=dict)
    bases: dict[str, int] = dataclasses.field(default_factory=dict)
    options: dict[str, Any] = dataclasses.field(default_factory=dict)  # num_warps, debug, ...


_INTERP_RUNNER = "ttsem._interp_runner"


def _capture_interpreted(program_path: Path) -> list[_InterpretedLaunch]:
    """Run ``program_path`` under genuine ``TRITON_INTERPRET=1`` semantics, in its own
    subprocess, and record every launch's (pre, post) state.

    This has to be a fresh *process*, not just a flipped env var: ``triton.language``'s own
    ``@triton.jit``-decorated builtins (``tl.zeros``, ``tl.sort``, ``tl.associative_scan``, the
    combine_fn machinery, ...) are wrapped as plain, uninterpretable ``JITFunction`` the first
    time ``triton.language`` is imported into a process, and stay that way for its whole
    lifetime no matter what ``TRITON_INTERPRET`` is set to afterwards. This module's own
    top-level ``import triton`` (needed for the compile side, below) has already done that by
    the time any function here could set the env var, so any kernel using one of those
    builtins would raise ``Cannot call @triton.jit'd outside of the scope of a kernel``. A
    subprocess started with the env var already set, before it ever imports triton, does not
    have this problem. See ``_interp_runner.py``.
    """
    with tempfile.TemporaryDirectory(prefix="ttsem-interp-") as tmp:
        out_path = Path(tmp) / "launches.pkl"
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        result = subprocess.run(
            [sys.executable, "-m", _INTERP_RUNNER, str(program_path), str(out_path)],
            capture_output=True,
            text=True,
            env=env,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"interpreted reference pass failed for {program_path}: {result.stderr[-4000:]}"
            )
        with out_path.open("rb") as f:
            raw: list[dict[str, Any]] = pickle.load(f)
    return [
        _InterpretedLaunch(
            fn_name=item["fn_name"],
            grid=tuple(item["grid"]),
            bound=item["bound"],
            pre=item["pre"],
            post=item["post"],
            ptrs=item["ptrs"],
            elems=item.get("elems", {}),
            bases=item.get("bases", {}),
            options=item.get("options", {}),
        )
        for item in raw
    ]


def _address_in(value: Any, storages: dict[Any, tuple[int, int]]) -> tuple[Any, int] | None:
    """The storage, of ``(base, bytes)``, that an integer is an address of, and the offset in it.
    The address one past the last byte counts, as the end of a loop over the storage does."""
    if type(value) is not int:
        return None
    for last in (0, 1):  # the end of a storage can be the first byte of another
        for name, (base, size) in storages.items():
            if base and base <= value < base + size + last:
                return name, value - base
    return None


def _plain(value: Any) -> Any:
    """A launch argument as another process can read it: a tuple of any class is a tuple, and what
    has no value in the compiled kernel (a function, a dtype, an object of the program) is None."""
    if _is_descriptor(value) or _is_tensor_like(value) or isinstance(value, np.generic):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_plain(item) for item in value)
    for kind in (bool, int, float, str):
        if isinstance(value, kind):
            return kind(value)
    return None


def _outline(
    arg_names: list[str], bound: dict[str, Any], kwargs: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """The part of a launch that is neither a tensor nor a grid, for :func:`_same_launch`: the
    other arguments and the options (``num_warps``) that came with them."""
    return {
        "bound": {k: _plain(v) for k, v in bound.items() if not _is_tensor_like(v)},
        "options": {k: _plain(v) for k, v in kwargs.items() if k not in arg_names},
    }


class Diverged(RuntimeError):
    """A program that launched something else when it was run again."""


def _scalars(
    bound: dict[str, Any], storages: dict[str, tuple[int, int]]
) -> dict[str, tuple[str, Any]]:
    """The plain values among a launch's arguments, by leaf name, in a form two processes can
    compare: an integer that is an address inside one of the launch's storages (``(base, bytes)``)
    becomes the name of the first tensor there and the offset, since the allocator moves them."""
    storages = dict(sorted(storages.items()))
    out: dict[str, tuple[str, Any]] = {}
    for name, value in bound.items():
        for leaf, v in _flat_args(name, value):
            if isinstance(v, (bool, int, float, str, np.generic)):
                address = _address_in(v, storages)
                out[leaf] = ("address", address) if address else (type(v).__name__, repr(v))
    return out


def _same_launch(
    seen: _InterpretedLaunch,
    index: int,
    fn: JITFunction,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, tuple[int, int]]:
    """The storages, as ``(base, bytes)`` by leaf name, of launch number ``index`` of a program that
    runs again. Raises :class:`Diverged` when it is not the launch ``seen`` was: its stages would be
    judged against a reference that is not theirs."""
    where = f"launch {index}"
    if fn.fn.__name__ != seen.fn_name:
        raise Diverged(
            f"{where} is `{seen.fn_name}` in the reference pass and `{fn.fn.__name__}` in the "
            "compile pass"
        )
    bound = _bind_names(fn.arg_names, args, kwargs, _param_defaults(fn))
    leaves = [(leaf, v) for name, value in bound.items() for leaf, v in _flat_args(name, value)]
    tensors = {leaf: v for leaf, v in leaves if _is_tensor_like(v)}
    tensors.update({leaf: v.base for leaf, v in leaves if _is_descriptor(v)})
    flats = {leaf: _flat_storage(v) for leaf, v in tensors.items()}
    now = {leaf: (int(flat.data_ptr()), flat.nbytes) for leaf, flat in flats.items()}
    then = {leaf: (seen.bases[leaf], arr.nbytes) for leaf, arr in seen.post.items()}
    if {leaf: size for leaf, (_, size) in now.items()} != {
        leaf: size for leaf, (_, size) in then.items()
    }:
        raise Diverged(f"{where} (`{seen.fn_name}`) has other tensors in the compile pass")
    outline = _outline(fn.arg_names, bound, kwargs)
    before = _scalars({**seen.options, **seen.bound}, then)
    after = _scalars({**outline["options"], **outline["bound"]}, now)
    if before != after:
        names = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        raise Diverged(
            f"{where} (`{seen.fn_name}`) has other arguments in the compile pass: "
            + ", ".join(names)
        )
    return now


def replay(
    launches: list[_InterpretedLaunch],
    index: int,
    fn: JITFunction,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    """Give launch number ``index`` of a pass that only compiles the outputs the interpreter
    computed for it, so that a program that reads a result to choose its next launch takes the
    same path as in the reference, or raise :class:`Diverged` (:func:`_same_launch`)."""
    if index >= len(launches):
        raise Diverged(f"launch {index} (`{fn.fn.__name__}`) was not made in the reference pass")
    seen = launches[index]
    for leaf, (base, size) in _same_launch(seen, index, fn, args, kwargs).items():
        output = seen.post[leaf].tobytes()
        if size and ctypes.string_at(base, size) != output:  # an input can be read-only memory
            ctypes.memmove(base, output, size)


def _capture_compilable(
    program_path: Path, cc: int, launches: list[_InterpretedLaunch]
) -> list[tuple[JITFunction, tuple[Any, ...], dict[str, Any]]]:
    """Run ``program_path`` a second time, undecorated, purely to get a real ``JITFunction``
    (with a genuine ``.signature``/``.params``) per launch: ``.run`` is replaced so nothing
    ever tries to actually launch on the (absent) GPU, and the outputs of ``launches`` are written
    back instead (:func:`replay`)."""
    _install_fake_driver(cc)
    calls: list[tuple[JITFunction, tuple[Any, ...], dict[str, Any]]] = []
    failures: list[Exception] = []
    orig_run = JITFunction.run

    def run(self: JITFunction, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        if not warmup:
            with _noted(failures):
                replay(launches, len(calls), self, args, kwargs)
            calls.append((self, args, dict(kwargs)))
        return None

    JITFunction.run = run
    try:
        _run_to_end(program_path, "cpu", failures)
    finally:
        JITFunction.run = orig_run
    return calls


def _capture_cpu(program_path: Path, cc: int) -> list[LaunchRecord]:
    launches = _capture_interpreted(program_path)
    calls = _capture_compilable(program_path, cc, launches)
    if len(launches) != len(calls):
        raise RuntimeError(
            f"launch count mismatch between the interpreted ({len(launches)}) and the "
            f"compile ({len(calls)}) pass over {program_path}"
        )
    records: list[LaunchRecord] = []
    for i, (launch, (fn, args, kwargs)) in enumerate(zip(launches, calls, strict=True)):
        records.append(
            LaunchRecord(
                launch_id=i,
                fn=fn,
                fn_name=launch.fn_name,
                fn_file=str(program_path),
                grid=launch.grid,
                args=args,
                kwargs=kwargs,
                bound=launch.bound,
                pre=launch.pre,
                post=launch.post,
                ptrs=launch.ptrs,
                bases=launch.bases,
                elems=launch.elems,
                program=launches,
            )
        )
    return records


def check_launch_grid(grid: Any) -> None:
    """Raise what Triton 3.8's launcher raises for a grid it cannot launch. `JITFunction.run`
    takes `len(grid)` (`kernel[n](...)` with a bare int is a TypeError there) and `grid[0]` (an
    empty grid is an IndexError), and hands three entries (1 for those missing) to the C
    launcher, which parses each with the `i` format: an entry that is not an integer (a tuple or
    a float, as in `grid = lambda meta: ((n,),)`) is a TypeError there, one outside a C `int` an
    OverflowError. The runner of the judge blames an exception raised here on the answer, by
    this function's name."""
    size = len(grid)
    dims = (grid[0], grid[1] if size > 1 else 1, grid[2] if size > 2 else 1)
    for dim in dims:  # CPython's `i` format: `PyLong_AsLong`, then the range of an int
        value = operator.index(dim)
        if not -(1 << 63) <= value < (1 << 63):
            raise OverflowError("Python int too large to convert to C long")
        if value > (1 << 31) - 1:
            raise OverflowError("signed integer is greater than maximum")
        if value < -(1 << 31):
            raise OverflowError("signed integer is less than minimum")


@dataclasses.dataclass
class Recorded:
    record: LaunchRecord
    result: Any


def record_launch(
    fn: JITFunction,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    grid: Any,
    orig_run: Any,
    fn_file: str,
    launch_id: int = 0,
) -> Recorded:
    """Run one launch through ``orig_run`` with the storages of its tensor arguments copied
    before and after, and return the record next to the launch's own result."""
    bound = _bind_names(fn.arg_names, args, kwargs, _param_defaults(fn))
    if callable(grid):
        grid = grid(bound)
    check_launch_grid(grid)
    leaves = [(leaf, v) for name, value in bound.items() for leaf, v in _flat_args(name, value)]
    tensors = {leaf: v for leaf, v in leaves if _is_tensor_like(v)}
    tensors.update({leaf: v.base for leaf, v in leaves if _is_descriptor(v)})
    copies = {name: storage_copy(v) for name, v in tensors.items()}
    pre = {name: arr for name, (_, arr) in copies.items()}
    ptrs = {name: int(v.data_ptr()) for name, v in tensors.items()}
    bases = {name: base for name, (base, _) in copies.items()}
    elems = {name: str(_unwrap(v).dtype) for name, v in tensors.items()}
    views = _view_spans(tensors, bases, {leaf for leaf, v in leaves if _is_descriptor(v)})
    result = orig_run(fn, *args, grid=grid, warmup=False, **kwargs)
    post = {name: storage_copy(v)[1] for name, v in tensors.items()}
    record = LaunchRecord(
        launch_id=launch_id,
        fn=fn,
        fn_name=fn.__name__,
        fn_file=fn_file,
        grid=tuple(grid) if isinstance(grid, (tuple, list)) else (grid,),
        args=args,
        kwargs=dict(kwargs),
        bound=bound,
        pre=pre,
        post=post,
        ptrs=ptrs,
        bases=bases,
        elems=elems,
        views=views,
    )
    return Recorded(record, result)


def _capture_cuda(program_path: Path) -> list[LaunchRecord]:
    records: list[LaunchRecord] = []
    failures: list[Exception] = []
    orig_run = JITFunction.run

    def run(self: JITFunction, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        if warmup:
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        with _noted(failures):
            rec = record_launch(self, args, kwargs, grid, orig_run, str(program_path), len(records))
        records.append(rec.record)
        return rec.result

    JITFunction.run = run
    try:
        _run_to_end(program_path, "cuda", failures)
    finally:
        JITFunction.run = orig_run
    return records


def capture_launches(program_path: Path, device: str, cc: int = DEFAULT_CC) -> list[LaunchRecord]:
    """Run ``program_path`` and record every kernel launch it makes.

    On ``device == "cpu"`` the launch runs through Triton's own interpreter (there is no GPU
    here), which is treated as the reference; on ``device == "cuda"`` the real launch runs and
    its device buffers are the reference. Either way, every :class:`LaunchRecord` carries a
    real, compilable ``JITFunction`` (see the module docstring for why ``cpu`` needs two passes
    to get both a correct interpreted result and a compilable function out of the same launch).
    """
    if device == "cpu":
        return _capture_cpu(program_path, cc)
    if device == "cuda":
        return _capture_cuda(program_path)
    raise ValueError(f"unsupported device {device!r}")


def spread(record: LaunchRecord) -> LaunchRecord:
    """The record with every storage in an address range of its own, 2**40 bytes apart, the low
    bits of its address kept. At the addresses the allocator gave, an index that leaves its tensor
    can land in another argument of the launch, and the access looks like a good one. Left as it is,
    and without its ``views``, when an integer argument is an address in one of the storages, or its
    end: that program does its own pointer arithmetic."""
    storages = {base: (base, record.pre[name].nbytes) for name, base in record.bases.items()}
    if any(_address_in(value, storages) for value in _leaf_bound(record).values()):
        return dataclasses.replace(record, views={})
    moved = {base: ((n + 1) << 40) + base % 4096 for n, base in enumerate(sorted(storages))}
    return dataclasses.replace(
        record,
        ptrs={
            name: moved[record.bases[name]] + ptr - record.bases[name]
            if name in record.bases
            else ptr
            for name, ptr in record.ptrs.items()
        },
        bases={name: moved[base] for name, base in record.bases.items()},
    )


def _specialize(
    fn: JITFunction, args: tuple[Any, ...], kwargs: dict[str, Any], target: GPUTarget
) -> tuple[Any, dict[str, str], dict[Any, Any], dict[Any, Any]]:
    """``(options, signature, constexprs, attrs)`` for a launch on ``args``/``kwargs``.

    ``signature`` maps every kernel parameter name to either its compiled type (``"i32"``,
    ``"*fp32"``, ...) or the string ``"constexpr"``: a plain ``int`` argument whose concrete
    *value* specializes to a constant (e.g. a stride of 1) gets folded away exactly like a
    ``tl.constexpr`` one, dropped from the compiled function's arguments, even though nothing
    in the Python signature marked it that way. This is the one place that decides which
    parameter names still correspond to a ``tt.func`` block argument.
    """
    backend = make_backend(target)
    kwargs = {k: v for k, v in kwargs.items() if k not in LAUNCH_KWARG_KEYS}
    binder = create_function_from_signature(fn.signature, fn.params, backend)
    bound_args, specialization, options = binder(*args, **kwargs)
    return fn._pack_args(backend, kwargs, bound_args, specialization, options)


def _compile_asm(
    fn: JITFunction, args: tuple[Any, ...], kwargs: dict[str, Any], target: GPUTarget
) -> dict[str, Any]:
    """Full ``asm`` dict of the compile a launch on ``args``/``kwargs`` implies.

    Mirrors ``compile_side.compile_like_launch`` (same binder / ``_pack_args`` steps, so the
    compile assumes exactly what the launch assumed), but keeps every IR stage: ``CompiledSide``
    only surfaces ttgir/llir/ptx, and :func:`ir_for_launch` also needs ttir.
    """
    options, signature, constexprs, attrs = _specialize(fn, args, kwargs, target)
    src = _source_class(fn)(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    compiled = triton.compile(src, target=target, options=options.__dict__)
    return dict(compiled.asm)


def _stage_text(record: LaunchRecord, stage: str, target: GPUTarget) -> str:
    """The module of ``record``'s compile after ``stage``, printed, from a compile that runs the
    stages up to that one and no further (no LLVM, no PTX, no cache): what ``triton.compile``
    (3.8.0) holds at that point, with the same options, dialects and stage functions."""
    from triton._C.libtriton import ir as triton_ir

    options, signature, constexprs, attrs = _specialize(
        record.fn, record.args, record.kwargs, target
    )
    src = _source_class(record.fn)(
        fn=record.fn, signature=signature, constexprs=constexprs, attrs=attrs
    )
    backend = make_backend(target)
    options = backend.parse_options(dict(options.__dict__, **src.parse_options()))
    stages: dict[str, Any] = {}
    backend.add_stages(stages, options, src.language)
    names = list(stages)
    if stage not in names or names.index(stage) < names.index(src.ext):
        # a Gluon kernel starts at ttgir: it has no ttir stage
        raise mlir.NotGeneric(f"no {stage} stage in the compile of {record.fn_name}")
    context = triton_ir.context()
    triton_ir.load_dialects(context)
    backend.load_dialects(context)
    module = src.make_ir(
        target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
        context,
    )  # fmt: skip
    metadata: dict[str, Any] = {"target": target, **options.__dict__}
    for name in names[names.index(src.ext) : names.index(stage) + 1]:
        module = stages[name](module, metadata)
    return str(module)


def shared_memory(record: LaunchRecord, target: GPUTarget) -> int:
    """Bytes of shared memory the kernel of ``record``'s launch needs on ``target``: Triton's own
    number (``metadata.shared``, from the allocation pass), the one its runtime compares with the
    device's limit before a launch and its autotuner uses to skip a configuration
    (``OutOfResources``). A full compile for ``target``, kept in Triton's cache."""
    options, signature, constexprs, attrs = _specialize(
        record.fn, record.args, record.kwargs, target
    )
    src = _source_class(record.fn)(
        fn=record.fn, signature=signature, constexprs=constexprs, attrs=attrs
    )
    compiled = triton.compile(src, target=target, options=options.__dict__)
    return int(compiled.metadata.shared)


def _source_class(fn: JITFunction) -> Any:
    """The `ASTSource` a kernel compiles through: a Gluon kernel's frontend emits TTGIR
    directly (`GluonASTSource`, `Language.GLUON`) and the plain one would fail to parse it."""
    if getattr(fn, "is_gluon", lambda: False)():
        from triton.experimental.gluon._runtime import GluonASTSource

        return GluonASTSource
    return getattr(fn, "ASTSource", None) or ASTSource


class DumpTooLarge(RuntimeError):
    """The `MLIR_ENABLE_DUMP` trace of one compile was longer than the bytes kept of it.
    `partial` holds its first `limit` bytes (the last module in it may be cut)."""

    def __init__(self, kernel: str, limit: int, partial: str, detail: str = "") -> None:
        super().__init__(
            f"the MLIR_ENABLE_DUMP trace of compiling `{kernel}` is longer than the {limit:,} "
            f"bytes kept of it{detail}"
        )
        self.kernel, self.limit, self.partial = kernel, limit, partial


class _Drain(threading.Thread):
    """Reads the pipe a compile writes its fd 2 into, to the end, so that the compile never
    blocks on a full pipe or sees a write fail: keeps the first `limit` bytes (every byte with
    None) and counts the rest. A thread of this process is enough: Triton's pass manager, which
    prints the trace, runs with the GIL released (3.8.0, `PassManager.run` in
    `python/src/ir.cc`, `py::gil_scoped_release`)."""

    def __init__(self, fd: int, limit: int | None) -> None:
        super().__init__(name="ttsem-dump", daemon=True)
        self.fd, self.limit = fd, limit
        self.kept = bytearray()
        self.seen = 0
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            while chunk := os.read(self.fd, 1 << 20):
                self.seen += len(chunk)
                room = len(chunk) if self.limit is None else self.limit - len(self.kept)
                if room > 0 and self.error is None:
                    try:
                        self.kept += chunk[:room]
                    except MemoryError as exc:  # read on all the same: the compile must end
                        self.error = exc
        finally:
            os.close(self.fd)


def dump_for_launch(record: LaunchRecord, target: GPUTarget, limit: int | None = None) -> str:
    """The ``MLIR_ENABLE_DUMP`` trace of compiling ``record``'s launch, in the generic form:
    every pass's module, which :func:`validate.split_dump` cuts into stages.

    The compile runs in this process with the cache bypassed, its fd 2 (the dumps come from
    C++) pointed at a pipe that a thread of this process reads, and the wheel's printer switched
    to the generic form for the rest of the process (see :func:`mlir.enable_generic_printing`).
    The whole trace is returned; with ``limit``, only its first ``limit`` bytes are kept, and a
    longer trace raises :class:`DumpTooLarge` with them."""
    if mlir is None:
        raise RuntimeError("mlir.py is not available yet")
    try:
        mlir.enable_generic_printing()
    except RuntimeError:
        pass  # a source build hides the symbol: the dump comes pretty, `to_generic` converts it
    saved = {k: os.environ.get(k) for k in ("MLIR_ENABLE_DUMP", "TRITON_ALWAYS_COMPILE")}
    fd_err = 2  # the C++ side writes to the process's fd 2, whatever sys.stderr is wrapped in
    try:
        sys.stderr.flush()
    except Exception:
        pass
    read_end, write_end = os.pipe()
    drain = _Drain(read_end, limit)
    try:
        drain.start()  # from here the thread closes the read end
    except BaseException:
        os.close(read_end)
        os.close(write_end)
        raise
    keep = None
    try:
        keep = os.dup(fd_err)
        os.dup2(write_end, fd_err)
        os.environ["MLIR_ENABLE_DUMP"] = "1"
        os.environ["TRITON_ALWAYS_COMPILE"] = "1"
        _compile_asm(record.fn, record.args, record.kwargs, target)
    finally:
        try:
            sys.stderr.flush()
        except Exception:
            pass
        if keep is not None:
            os.dup2(keep, fd_err)
            os.close(keep)
        os.close(write_end)  # fd 2 restored, this is the pipe's last write end: the thread ends
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        drain.join()
    if drain.error is not None:
        raise drain.error
    text = drain.kept.decode("utf-8", errors="replace")
    if limit is not None and drain.seen > limit:
        raise DumpTooLarge(record.fn_name, limit, text)
    return text


def ir_for_launch(
    record: LaunchRecord,
    stage: str,
    target: GPUTarget,
    triton_opt: str | None = None,
    dump_limit: int | None = None,
) -> str:
    """The generic-form IR of ``record``'s launch, ``stage`` in ``{"ttir", "ttgir"}``. Where
    the ttgir stage is read off the ``MLIR_ENABLE_DUMP`` trace, ``dump_limit`` bounds the bytes
    of it kept (all of them by default); a stage the part kept does not hold whole raises
    :class:`DumpTooLarge`. The ttir stage is never read off a trace."""
    if stage not in ("ttir", "ttgir"):
        raise ValueError(f"unsupported stage {stage!r}")
    if mlir is None:
        raise RuntimeError("mlir.py is not available yet")
    asm = _compile_asm(record.fn, record.args, record.kwargs, target)
    pretty = asm[stage]
    assert isinstance(pretty, str)
    try:
        return mlir.to_generic(pretty, triton_opt)
    except mlir.NotGeneric:
        if triton_opt:
            raise
    # A wheel: `compiled.asm[...]` comes pretty (a compile made, or cached, before the printer
    # was switched to the generic form), and there is no `triton-opt` to convert it. With the
    # switch on, the module a compile holds prints generic. For `ttir` that is the module after
    # the ttir stage, from a compile that stops there: the full trace below prints every pass of
    # the lowering to LLVM too, gigabytes for a kernel with megabytes of PTX.
    try:
        mlir.enable_generic_printing()
    except RuntimeError:
        pass  # a source build hides the symbol: the module prints pretty, as the dump would
    if stage == "ttir":
        return mlir.to_generic(_stage_text(record, stage, target), None)
    # `ttgir` is the module the LLVM conversion starts from, which the llir stage's first passes
    # (allocation, `scf` to `cf`) have already changed: it is read off the `MLIR_ENABLE_DUMP`
    # trace, which does honour the generic switch, as the last module before that conversion.
    # A trace over the limit still answers when the part kept holds the whole stage: its last
    # module (possibly cut) is dropped, and a module of a later stage must follow the stage's
    # own last one (the lowering to LLVM prints the longest modules, well after them).
    from ttsem import validate  # local: validate imports this module

    try:
        dump, over = dump_for_launch(record, target, dump_limit), None
    except DumpTooLarge as exc:
        dump, over = exc.partial, exc
    stages = [text for _, text in validate.split_dump(dump)]
    if over is not None:
        stages = stages[:-1]
    kept = [i for i, text in enumerate(stages) if "llvm.func" not in text]
    if over is not None and (not kept or kept[-1] == len(stages) - 1):
        detail = f", and the part kept does not hold the whole {stage} stage"
        raise DumpTooLarge(over.kernel, over.limit, over.partial, detail)
    if not kept:
        raise mlir.NotGeneric(f"no {stage} stage in the dump of {record.fn_name}")
    return mlir.to_generic(stages[kept[-1]], None)


def _frontend_target() -> GPUTarget:
    """The device's target when a GPU is present, :data:`DEFAULT_CC` otherwise."""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return GPUTarget("cuda", major * 10 + minor, 32)
    except Exception:  # no torch, or a stubbed one: the default is as good as any
        pass
    return GPUTarget("cuda", DEFAULT_CC, 32)


def _runtime_param_names(record: LaunchRecord) -> list[str]:
    """Kernel parameter names, in ``tt.func``'s block-argument order.

    Not just the ones without a ``tl.constexpr`` annotation: :func:`_specialize` on this
    launch's concrete arguments is the only authority on which parameters the *compiled*
    signature actually kept (see its docstring -- a plain integer argument can specialize away
    too). The frontend decision does not depend on the compute capability, but the frontend
    itself may refuse a target the launch never used (``clc=True`` wants sm_100+), so the
    device's own capability is preferred when there is one.
    """
    _require_triton()
    target = _frontend_target()
    _options, signature, _constexprs, _attrs = _specialize(
        record.fn, record.args, record.kwargs, target
    )
    return [
        leaf
        for name, ty in signature.items()
        for leaf, _value, leaf_ty in _flat_typed(name, record.bound.get(name), ty)
        if leaf_ty != "constexpr"
    ]


def _grid3(grid: tuple[Any, ...]) -> tuple[int, int, int]:
    dims = [int(g) for g in grid[:3]]
    dims += [1] * (3 - len(dims))
    return dims[0], dims[1], dims[2]


def _describe(e: BaseException) -> str:
    """``repr`` of an exception, plus the last frames of its traceback when
    ``TTSEM_TRACEBACK`` is set."""
    text = repr(e)
    notes = getattr(e, "__notes__", None)
    if notes:
        text += " " + "; ".join(notes)
    if os.environ.get("TTSEM_TRACEBACK"):
        import traceback

        tail = traceback.format_exception(type(e), e, e.__traceback__)[-4:]
        text += "\n" + "".join(tail).strip()
    return text


def _scalar_value(value: Any, ty: Any) -> np.ndarray:
    """A non-pointer runtime argument (e.g. a stride) as the numpy value ``ty`` expects.

    A float scalar of a narrow type travels as its bit pattern like every other value of that
    type: ``val: tl.bfloat16 = 42.0`` is ``0x4228``, not the integer 42 in a ``uint16``
    (test_float_annotation read the latter back as ``3.9e-39`` after ``arith.extf``).
    """
    if values is not None and ty is not None:
        try:
            return values.cast_to(np.asarray(value), ty)
        except Exception:
            pass
    return np.array(value)


@dataclasses.dataclass
class Execution:
    """One run of a module on a record's pre-launch state, before any comparison."""

    failure: Comparison | None
    module: Any = None
    memory: Any = None
    runtime_names: list[str] = dataclasses.field(default_factory=list)
    unsupported: list[str] = dataclasses.field(default_factory=list)

    def buffer(self, record: LaunchRecord, name: str) -> np.ndarray | None:
        """The storage of tensor argument ``name`` after the run, or ``None``."""
        if self.memory is None:
            return None
        got = self.memory.buffers().get(record.bases.get(name, record.ptrs[name]))
        return None if got is None else np.asarray(got)


def _entry_candidates(module: Any, fn_name: str) -> list[str]:
    """The functions of `module` that may be the launched kernel, when none carries the
    recorded name.

    A kernel that calls a `noinline` helper is a module of several `tt.func`: the entry is the
    one no `tt.call` targets (the root of the call graph), and the recorded name, which the
    frontend may have suffixed with the names of the functions it specialised on, is only a
    tie-break among the roots.
    """
    names = list(module.funcs)
    if len(names) <= 1:
        return names
    callees = set()
    for op in _walk_ops(module.ops):
        if op.name == "tt.call":
            callees.add(str((getattr(op, "attrs", None) or {}).get("callee", "")).lstrip("@"))
    roots = [n for n in names if n not in callees] or names
    if len(roots) > 1 and fn_name:
        named = [n for n in roots if n.startswith(fn_name)]
        if named:
            return named
    return roots


def execute(
    record: LaunchRecord,
    ir_text: str,
    trace_reads: bool = False,
    raise_faults: bool = False,
    trace_access: bool = False,
    within_views: bool = False,
) -> Execution:
    """Run ``ir_text`` (generic-form IR) on ``record``'s pre-launch state. The memory the run
    leaves behind is in the result, or ``failure`` says why it did not run to the end.
    With ``raise_faults`` a memory fault or a poison leaves as the exception it is, notes and
    all, for a caller that reports it to the author of the kernel (`sanitize.py`). With
    ``within_views`` an access must stay inside a tensor argument and not only inside a storage."""
    if not SEMANTICS_AVAILABLE:
        return Execution(Comparison("error", -1, [], [], "mlir/memory/interp not available yet"))
    try:
        module = mlir.parse(ir_text)
    except Exception as e:  # the parser is someone else's code in progress; never crash on it
        return Execution(Comparison("error", -1, [], [], f"parse failed: {e!r}"))

    fn_name = record.fn_name
    if fn_name not in module.funcs:
        candidates = _entry_candidates(module, fn_name)
        if len(candidates) != 1:
            return Execution(
                Comparison("error", -1, [], [], f"no unique tt.func (have {candidates})")
            )
        fn_name = candidates[0]

    block = module.funcs[fn_name].regions[0].blocks[0]
    runtime_names = _runtime_param_names(record)

    memory = Memory()
    memory.trace_reads = trace_reads
    if trace_access:
        memory.trace()
    registered: set[int] = set()
    for name in runtime_names:
        if name in record.ptrs:
            base = record.bases.get(name, record.ptrs[name])
            if base not in registered:  # two arguments may share one storage
                # A *copy*: `Memory.register` keeps the array it is handed and the stores of
                # the run write through it, so registering `record.pre` itself would leave the
                # record holding post-launch state. The per-pass validator runs the same record
                # once per pass dump, and every stage after the first would then start from
                # already-accumulated inputs (`validate_corpus.py` on the `loops` family: only
                # the programs whose stores are idempotent survived it).
                memory.register(base, np.array(record.pre[name], copy=True))
                registered.add(base)
    if within_views:
        spans: dict[int, list[tuple[int, int]]] = {}
        for name, span in record.views.items():
            if name in runtime_names:
                spans.setdefault(record.bases[name], []).append(span)
        for base, parts in spans.items():
            memory.confine(base, parts)

    arg_values = _arg_values(record, runtime_names, block, emulated=False)
    if len(arg_values) != len(block.args) and any(
        _is_descriptor(value) for value in _leaf_bound(record).values()
    ):
        arg_values = _arg_values(record, runtime_names, block, emulated=True)
    if len(arg_values) != len(block.args):
        message = (
            f"arg count mismatch: {len(runtime_names)} runtime params "
            f"({len(arg_values)} values) vs {len(block.args)} block args"
        )
        return Execution(Comparison("error", -1, [], [], message))

    interp = Interp(module, memory, _grid3(record.grid))
    try:
        interp.run_grid(fn_name, arg_values)
    except values.Poison as e:
        if raise_faults:
            raise
        return Execution(Comparison("poison", -1, [], [], f"undefined by the semantics: {e}"))
    except Unsupported as e:
        unsupported = sorted(set(getattr(interp, "unsupported", None) or [str(e)]))
        return Execution(Comparison("unsupported", -1, [], unsupported, str(e)))
    except Exception as e:
        if raise_faults and isinstance(e, MemoryFault):
            raise
        return Execution(Comparison("error", -1, [], [], _describe(e)))

    unsupported = sorted(set(getattr(interp, "unsupported", None) or []))
    return Execution(None, module, memory, runtime_names, unsupported)


def run_launch(record: LaunchRecord, ir_text: str, trace_reads: bool = False) -> Comparison:
    """Run ``ir_text`` (generic-form IR) on ``record``'s pre-launch state and compare with its
    recorded post-launch state, buffer by buffer."""
    ex = execute(record, ir_text, trace_reads)
    if ex.failure is not None:
        return ex.failure
    reads = ex.memory.read_bytes() if trace_reads else None
    scan = scan_inexact(ex.module)
    diffs: list[dict[str, Any]] = []
    n_diff = 0
    for name in ex.runtime_names:
        if name not in record.ptrs:
            continue
        got = ex.buffer(record, name)
        want = record.post[name]
        if got is None:
            return Comparison("error", -1, [], [], f"buffer {name!r} missing after run")
        policy = float_policy(_elem_spelling(record, name), scan)
        if "reorder" in scan.classes:
            policy = dataclasses.replace(policy, multiset=True)
        cmp = compare(want.reshape(-1), got.reshape(-1), policy=policy)
        n_diff += max(cmp["n_diff"], 0)
        if not cmp["equal"]:
            if not cmp.get("approx") and _only_exchanged_differ(ex.memory, record, name, want, got):
                cmp["approx"] = True
                cmp["note"] = (
                    "a buffer of atomic exchanges: the device's arrival order, not a result"
                )
            if not cmp.get("approx") and _only_pad_writes_differ(
                ex.memory, record, name, want, got
            ):
                cmp["approx"] = True
                cmp["note"] = (
                    "a descriptor store wrote the 16-byte granule past the inner extent with "
                    "the block's values, as triton#11583 describes"
                )
            diffs.append({"name": name, **cmp})

    if ex.unsupported:
        return Comparison("unsupported", n_diff, diffs, ex.unsupported, reads=reads)
    if n_diff == 0:
        return Comparison("match", 0, diffs, [], reads=reads)
    if all(d.get("approx") for d in diffs):
        return Comparison("approx", n_diff, diffs, [], _approx_note(scan.classes), reads=reads)
    return Comparison("mismatch", n_diff, diffs, [], reads=reads)


def _only_pad_writes_differ(
    memory: Any, record: LaunchRecord, name: str, want: np.ndarray, got: np.ndarray
) -> bool:
    """True when every differing element is one a descriptor store padded on the device: an
    element just past the inner extent, in the 16-byte granule of the last element inside it,
    holding the value the block had there (triton#11583). The semantics leave those bytes
    alone; the TMA unit writes whole granules."""
    pads = getattr(memory, "pad_writes", None)
    if not pads:
        return False
    base = record.bases.get(name, record.ptrs[name])
    want = np.asarray(want).reshape(-1)
    where = np.nonzero(_bits(want) != _bits(np.asarray(got).reshape(-1)))[0]
    if not len(where):
        return False
    step = want.dtype.itemsize
    return all(pads.get(base + int(p) * step) == want[p].tobytes() for p in where)


def _only_exchanged_differ(
    memory: Any, record: LaunchRecord, name: str, want: np.ndarray, got: np.ndarray
) -> bool:
    """True when the buffer is one that atomic exchanges or compare-and-swaps write: the
    protocol words of a split scan or a decoupled lookback. Which slot a program claims there
    is the order the programs arrived in (a dynamic block id from an atomic counter), so the
    replay and the device fill different words with different values, and none of it is a
    result of the kernel: the buffer as a whole is the device's schedule, not a mismatch."""
    hits = getattr(memory, "exchanged", None)
    if not hits:
        return False
    addrs = np.concatenate(hits)
    base = record.bases.get(name, record.ptrs[name])
    nbytes = int(np.asarray(want).nbytes)
    return bool(((addrs >= base) & (addrs < base + nbytes)).any())


def final_state(record: LaunchRecord, ir_text: str) -> dict[str, np.ndarray] | Comparison:
    """The tensor arguments after running ``ir_text`` on ``record``'s inputs, by name, or the
    :class:`Comparison` that says why the run did not complete.

    This is the semantics as a function, with no device output in sight: two modules can be
    held against each other on the same inputs, which is what a minimiser needs."""
    ex = execute(record, ir_text)
    if ex.failure is not None:
        return ex.failure
    if ex.unsupported:
        return Comparison("unsupported", -1, [], ex.unsupported)
    out: dict[str, np.ndarray] = {}
    for name in ex.runtime_names:
        if name not in record.ptrs:
            continue
        got = ex.buffer(record, name)
        if got is None:
            return Comparison("error", -1, [], [], f"buffer {name!r} missing after run")
        out[name] = np.array(got, copy=True)
    return out


def _elem_spelling(record: LaunchRecord, name: str) -> str:
    """The Triton spelling of a buffer's element type, from the torch dtype recorded for it."""
    torch_dtype = record.elems.get(name)
    if torch_dtype is None or torch_dtype not in _TORCH_ELEM:
        return ""
    return _TORCH_ELEM[torch_dtype][2]


def _approx_note(classes: frozenset[str]) -> str:
    if "reorder" in classes:
        return "the same values in an order the program leaves unspecified (tt.cat can_reorder)"
    if classes == {"div"}:
        return f"floats within {APPROX_ULP} ulp (approximate device division)"
    if classes:
        return "floats within tolerance (the launch reassociates or approximates), or NaN"
    return "the only differences are NaN payloads"


# A program's verdict is the worst of its launches', in this order. `approx` and `poison` used
# to be missing, so a program with one poisoned launch and one exact one was summarised as
# `match`, which is the one word it certainly is not.
VERDICT_ORDER = ("match", "approx", "poison", "unsupported", "mismatch", "error")


def _aggregate(verdicts: list[str]) -> str:
    if not verdicts:
        return "error"
    return max(
        verdicts, key=lambda v: VERDICT_ORDER.index(v) if v in VERDICT_ORDER else len(VERDICT_ORDER)
    )


def _process_program(
    py: Path, stage: str, device: str, triton_opt: str | None, cc: int
) -> dict[str, Any]:
    """Capture every launch in ``py`` and check it at ``stage``; picklable for a process pool."""
    result: dict[str, Any] = {"program": py.name, "stage": stage, "device": device, "launches": []}
    try:
        records = capture_launches(py, device, cc)
    except Exception as e:
        result["verdict"] = "error"
        result["message"] = f"capture failed: {e!r}"
        return result
    if not records:
        result["verdict"] = "error"
        result["message"] = "no launches captured"
        return result

    target = target_for(device, cc)
    verdicts: list[str] = []
    for record in records:
        entry: dict[str, Any] = {"launch_id": record.launch_id, "fn": record.fn_name}
        try:
            ir_text = ir_for_launch(record, stage, target, triton_opt)
        except Exception as e:
            entry["verdict"] = "error"
            entry["message"] = f"compile failed: {e!r}"
            result["launches"].append(entry)
            verdicts.append("error")
            continue
        cmp = run_launch(record, ir_text)
        entry.update(cmp.to_dict())
        result["launches"].append(entry)
        verdicts.append(cmp.verdict)
    result["verdict"] = _aggregate(verdicts)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--programs", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--stage", choices=("ttir", "ttgir"), default="ttir")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    ap.add_argument("--triton-opt", default=None)
    ap.add_argument("--cc", type=int, default=DEFAULT_CC)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    programs = sorted(args.programs.glob("*.py"))
    if args.limit is not None:
        programs = programs[: args.limit]
    if not programs:
        print("no programs")
        return 0

    args.results.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter[str] = collections.Counter()

    def _handle(res: dict[str, Any]) -> None:
        (args.results / f"{Path(res['program']).stem}.json").write_text(json.dumps(res, indent=1))
        counts[res["verdict"]] += 1
        print(f"{res['program']:>24} {res['verdict']:<12} {res.get('message', '')}")

    if args.jobs <= 1:
        for py in programs:
            _handle(_process_program(py, args.stage, args.device, args.triton_opt, args.cc))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(_process_program, py, args.stage, args.device, args.triton_opt, args.cc)
                for py in programs
            ]
            for future in futures:
                _handle(future.result())

    print(f"{len(programs)} programs: {dict(counts)}")
    return 1 if counts["mismatch"] or counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
