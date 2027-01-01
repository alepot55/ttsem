"""Run a Triton program without a GPU, every launch executed by the semantics.

    python -m ttsem.sanitize program.py [-- args of the program]
    python -m ttsem.sanitize pytest tests/ -q         # a test suite written for a GPU, as it is

``JITFunction.run`` is replaced for the run. Each launch is recorded from the CPU tensors it was
given, compiled to TTIR for the target, executed by the level-1 semantics on a copy of their
storage, and what it computed is written back into the tensors, so the program goes on with the
kernel's results. A launch that reads or writes outside the tensors it was given, or performs an
operation with an undefined result (a division by zero, two lanes of one store writing different
values), stops the program with a :class:`KernelFault`: the op, the buffer, the distance, in words
the author of the kernel (a person or an agent) can act on.

A GPU forgives most of these: the allocator rounds sizes up, so a store a few elements past the
end lands in padding and every test passes. ``TRITON_INTERPRET=1`` does not forgive them and
does not explain them either (``free(): invalid pointer``).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import gc
import json
import os
import re
import sys
import types
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction

from ttsem import harness, pidraces, values
from ttsem.memory import ACCESS_BUDGET, AccessSpans, MemoryFault


@dataclasses.dataclass
class Fault:
    kind: str  # oob_write | oob_read | poison | race
    launch: int
    kernel: str
    op: str
    buffer: str | None = None  # the kernel parameter whose tensor is the nearest one
    elements_past_end: int | None = None
    elements_before_start: int | None = None
    detail: str = ""
    source_file: str = ""  # where the op comes from in the kernel's own source
    source_line: int = 0
    source_text: str = ""


@dataclasses.dataclass
class Report:
    verdict: str  # ok | oob_write | oob_read | poison | race | unsupported | error
    launches: int
    fault: Fault | None = None
    message_for_agent: str = ""
    unsupported: list[str] = dataclasses.field(default_factory=list)
    races_unchecked: int = 0


class KernelFault(Exception):
    """Raised out of the launching call. Its text is the message for the author of the kernel,
    so a test runner that only prints the exception already says what to fix."""

    def __init__(self, fault: Fault) -> None:
        super().__init__(fault.detail)
        self.fault = fault

    def __str__(self) -> str:
        return message(self.fault)


class Unjudged(Exception):
    """The launch could not be judged (unsupported op, internal error): the run ends here."""

    def __init__(self, verdict: str, detail: str, unsupported: list[str]) -> None:
        super().__init__(detail)
        self.verdict, self.detail, self.unsupported = verdict, detail, unsupported


class SharedOverLimit(OutOfResources):
    """Triton's `OutOfResources`, raised by the session for a launch whose kernel needs more
    shared memory than `Session.shared_limit` allows (an autotuner catches it and skips the
    config, as on the device). It names the kernel, and the compute capability it was counted
    for."""

    def __init__(self, required: int, limit: int, kernel: str, cc: int) -> None:
        super().__init__(required, limit, "shared memory")
        self.kernel, self.cc = kernel, cc

    def __reduce__(self) -> Any:
        return (type(self), (self.required, self.limit, self.kernel, self.cc))


def _op_of(exc: BaseException) -> str:
    for note in getattr(exc, "__notes__", None) or []:
        if note.startswith("while evaluating "):
            return note[len("while evaluating ") :]
    return ""


_LOC = re.compile(r'loc\((?:"[^"]*"\()?"([^"]+)":(\d+):\d+')  # plain, or named: loc("x"("f":1:2))
_ALIAS_USE = re.compile(r"loc\((#loc\d*)\)\s*$")
_ALIAS_DEF = re.compile(r"^(#loc\d*) = loc\((.*)\)\s*$", re.M)


def _line_of(path: str, line: int) -> str:
    """The stripped text of `line` in `path`, or `""` where the file cannot be read there."""
    try:
        return Path(path).read_text().splitlines()[line - 1].strip()
    except (OSError, IndexError):
        return ""


def _source_of(op_text: str, ir_text: str = "", kernel_file: str = "") -> tuple[str, int, str]:
    """(file, line, text of the line) the op was compiled from, read off its `loc`. The printer
    writes most locations as aliases (`loc(#loc7)`, defined at the end of the module, possibly
    through a name: `#loc7 = loc("x"(#loc3))`), so the module's text resolves them.

    The path in the `loc` is baked into the IR at compile time. When a Triton cache was filled from
    another checkout, that path is the other checkout's and does not exist here, so the line's text
    cannot be read from it; the line numbers still match the kernel's own file, so `kernel_file`
    (``JITFunction.fn.__code__.co_filename``) is read at the same line instead."""
    m = _LOC.search(op_text)
    use = _ALIAS_USE.search(op_text)
    if m is None and use is not None and ir_text:
        table = dict(_ALIAS_DEF.findall(ir_text))
        alias, body = use.group(1), ""
        for _ in range(8):  # name -> name -> file:line, never deep
            body = table.get(alias, "")
            m = _LOC.search(f"loc({body}")
            inner = re.search(r"\((#loc\d*)\)", body)
            if m is not None or inner is None:
                break
            alias = inner.group(1)
    if m is None:
        return "", 0, ""
    path, line = m.group(1), int(m.group(2))
    text = _line_of(path, line)
    if not text and kernel_file and kernel_file != path:
        # the loc path is unreadable (a cache from another checkout); the kernel's own file has
        # the same lines
        alt = _line_of(kernel_file, line)
        if alt:
            return kernel_file, line, alt
    return path, line, text


def _with_source(fault: Fault, ir_text: str = "", kernel_file: str = "") -> Fault:
    fault.source_file, fault.source_line, fault.source_text = _source_of(
        fault.op, ir_text, kernel_file
    )
    return fault


def _locate(record: harness.LaunchRecord, fault: MemoryFault) -> tuple[str | None, int, int]:
    """(nearest tensor, elements past its end, elements before its start) of a memory fault."""
    addrs = np.asarray(fault.addrs, dtype=np.int64)
    best: tuple[int, str, int, int] | None = None
    for name, storage in record.bases.items():
        arr = record.pre[name]
        first, end = record.views.get(name, (0, arr.nbytes))
        # a stand-in's strides can reach past its storage; what is there is not its own
        first, end = max(first, 0), min(end, arr.nbytes)
        base, size = storage + first, end - first
        item = int(arr.itemsize)
        # an access that starts inside and ends outside is past the end, by its last byte
        last = addrs + fault.itemsize - 1
        past = last[(addrs >= base) & (last >= base + size)]
        before = addrs[addrs < base]
        gap = int(
            min(
                past.min() - (base + size) if past.size else 1 << 62,
                base - before.max() if before.size else 1 << 62,
            )
        )
        n_past = int(np.unique((past - base) // item).size) if past.size else 0
        n_before = int(np.unique((base - before + item - 1) // item).size) if before.size else 0
        # only the side that is nearest to this buffer counts as its overrun
        if past.size and before.size:
            if past.min() - (base + size) <= base - before.max():
                n_before = 0
            else:
                n_past = 0
        if best is None or gap < best[0]:
            best = (gap, name, n_past, n_before)
    if best is None:
        return None, 0, 0
    return best[1], best[2], best[3]


def _inside_storage(record: harness.LaunchRecord, buffer: str | None, fault: MemoryFault) -> bool:
    """Whether every address of a fault is in the storage behind ``buffer``: the access left the
    view the launch was given, not the allocation."""
    if buffer is None:
        return False
    base, size = record.bases[buffer], record.pre[buffer].nbytes
    addrs = np.asarray(fault.addrs, dtype=np.int64)
    return bool(((addrs >= base) & (addrs + fault.itemsize <= base + size)).all())


# `Fault.detail` of an access that leaves its tensor and stays in the storage behind it
_IN_STORAGE = "inside the larger buffer the tensor is a view of"


# TorchInductor's helpers for the decoupled lookback of a split scan, by name in their module
_LOOKBACK_MODULE = "torch._inductor.runtime.triton_helpers"
_LOOKBACK_HELPERS = ("exclusive_scan_decoupled_lookback", "exclusive_scan_decoupled_lookback_64")


def lookback_buffers(fn: Any, source: str) -> frozenset[str]:
    """The kernel's parameters passed as the scratch buffer of TorchInductor's decoupled-lookback
    scan (`_without_protocol_buffers`): the first argument of each call, in the kernel's code, of
    a name that the kernel's globals resolve to one of Inductor's own helper functions
    (`torch._inductor.runtime.triton_helpers.exclusive_scan_decoupled_lookback*`, the very object,
    not a function of the same name). `fn` is the kernel's Python function, `source` its code
    (`JITFunction.src`, what Triton compiles).

    Decided from what runs, never from the text: the code is parsed, so a comment or a string that
    spells the helper's name is not a call, and the callee is looked up in the globals Triton's
    frontend resolves it in, through module dictionaries only (nothing of the program's runs:
    no `__getattr__`, no property). Empty where Inductor's helpers were never imported."""
    module = sys.modules.get(_LOOKBACK_MODULE)
    scope = getattr(fn, "__globals__", None)
    if type(module) is not types.ModuleType or type(scope) is not dict:
        return frozenset()
    table = vars(module)
    helpers = [table[name] for name in _LOOKBACK_HELPERS if name in table]
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return frozenset()
    kernel = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if not helpers or kernel is None:
        return frozenset()
    a = kernel.args
    params = {p.arg for p in [*a.posonlyargs, *a.args, *a.kwonlyargs]}
    found: set[str] = set()
    for node in ast.walk(kernel):
        if not isinstance(node, ast.Call):
            continue
        callee = _global_of(node.func, scope)
        if not any(callee is helper for helper in helpers):
            continue
        base = node.args[0] if node.args else None
        for keyword in node.keywords:
            if keyword.arg == "scratch_base":
                base = keyword.value
        if base is not None:
            found |= {n.id for n in ast.walk(base) if isinstance(n, ast.Name) and n.id in params}
    return frozenset(found)


def _global_of(node: ast.AST, scope: dict[str, Any]) -> Any:
    """What `name` or `module.attr...` stands for in the globals `scope`, through module
    dictionaries only, or None."""
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    value = scope.get(node.id)
    for attr in reversed(attrs):
        if type(value) is not types.ModuleType:
            return None
        value = vars(value).get(attr)
    return value


def _protocol_spans(
    record: harness.LaunchRecord, names: Iterable[str], exchanged: list[np.ndarray]
) -> list[tuple[int, int]]:
    """The byte ranges [start, end) of the scratch buffers of a decoupled-lookback scan: the
    buffers of `names` (`lookback_buffers`) into which this launch made an atomic exchange
    (`exchanged`, `Memory.exchanged`), as the protocol does in every program instance."""
    hits = np.concatenate(exchanged) if exchanged else np.zeros(0, dtype=np.int64)
    spans = []
    for name in sorted(set(names)):
        if name in record.bases:
            arr = record.pre[name]
            lo = record.bases[name]
            hi = lo + arr.size * arr.itemsize
            if ((hits >= lo) & (hits < hi)).any():
                spans.append((lo, hi))
    return spans


def _without_protocol_buffers(
    log: list[Any] | None, spans: list[tuple[int, int]]
) -> list[Any] | None:
    """The access log without the scratch buffer of a decoupled-lookback scan (`spans`,
    `_protocol_spans`).

    TorchInductor's split scan (`triton_helpers.exclusive_scan_decoupled_lookback*`) passes each
    block's partial to the next through a scratch buffer: a plain store of the value, then an
    atomic exchange of a flag with release order; the next block spins on the flag with acquire
    order, then loads the value. The spin makes that order hold in every schedule. A replay that
    runs the program instances one after another sees the plain store and the plain load of two
    instances and cannot tell a forced order from an incidental one, so the scratch buffer of
    that protocol is left out of the race check (and only that buffer: everything else the
    kernel touches is judged as usual). Which buffer that is comes from the kernel's call to
    Inductor's helper (`lookback_buffers`), never from its text, and a judge never leaves any
    buffer out (`session(inductor_lookback=False)`): an answer is untrusted, and could race on
    the very buffer it passes to the helper."""
    if not log or not spans:
        return log
    kept = []
    for entry in log:
        addrs = entry[3]
        inside = np.zeros(addrs.shape, dtype=bool)
        for lo, hi in spans:
            inside |= (addrs >= lo) & (addrs < hi)
        if not inside.all():
            kept.append(
                entry
                if not inside.any()
                else (
                    *entry[:3],
                    addrs[~inside],
                    *entry[4:5],
                    None if entry[5] is None else _drop_raw(entry, inside),
                )
            )
    return kept


def _spans_may_race(spans: AccessSpans | None, protocol: list[tuple[int, int]]) -> bool:
    """Whether a launch whose accesses outran the access log may hold a race, read off the span
    of each access (`pidraces.spans_may_race`): True where the spans were not kept or ran out
    too. A span inside the scratch buffer of a decoupled-lookback scan (`protocol`,
    `_protocol_spans`) is left out, as the exact check leaves those addresses out
    (`_without_protocol_buffers`); one that only meets it stays."""
    if spans is None or spans.overflow:
        return True
    if not protocol:
        return pidraces.spans_may_race(spans.lo, spans.hi, spans.who, spans.write)
    keep = [
        i
        for i in range(len(spans.lo))
        if not any(start <= spans.lo[i] and spans.hi[i] < end for start, end in protocol)
    ]
    return pidraces.spans_may_race(
        [spans.lo[i] for i in keep],
        [spans.hi[i] for i in keep],
        [spans.who[i] for i in keep],
        [spans.write[i] for i in keep],
    )


def _drop_raw(entry: Any, inside: np.ndarray) -> np.ndarray:
    raw = entry[5].reshape(entry[3].size, -1)
    return raw[~inside].reshape(-1)


def _race_fault(
    record: harness.LaunchRecord,
    race: pidraces.PidRace,
    launch: int,
    ir_text: str = "",
    kernel_file: str = "",
) -> Fault:
    """The race as a fault on the storing side, with the buffer and the element it is about."""
    buffer, element = None, None
    for name, base in record.bases.items():
        arr = record.pre[name]
        if base <= race.address < base + arr.size * arr.itemsize:
            buffer, element = name, int((race.address - base) // arr.itemsize)
    sides = sorted((race.first, race.second), key=lambda side: side[1] == "r")  # a writer first
    (pid_a, kind_a, op_a), (pid_b, kind_b, op_b) = sides
    # a silent store (`s`) leaves the bytes it found, but another instance may leave others
    words = {"r": "loads", "w": "stores to", "s": "stores to", "a": "atomically updates"}
    other = _source_of(op_b, ir_text, kernel_file)
    other_where = f"{Path(other[0]).name}:{other[1]}: {other[2]}" if other[1] else op_b[:120]
    detail = (
        f"program instances {pid_a} and {pid_b} both touch element {element} of `{buffer}`: "
        f"{pid_a} {words[kind_a]} it, {pid_b} {words[kind_b]} it (`{other_where}`). "
        f"{race.shared_bytes} byte(s) are shared this way ({race.kind})."
    )
    return Fault("race", launch, record.fn_name, op_a, buffer, detail=detail)


def message(fault: Fault) -> str:
    where = f"kernel `{fault.kernel}`, launch {fault.launch}"
    op = fault.op.split(" loc(")[0][:160]
    if fault.source_line:
        name = Path(fault.source_file).name
        op = f"{name}:{fault.source_line}: {fault.source_text}" if fault.source_text else op
    if fault.kind in ("oob_write", "oob_read"):
        verb = "writes" if fault.kind == "oob_write" else "reads"
        side = (
            f"{fault.elements_past_end} element(s) past the end"
            if fault.elements_past_end
            else f"{fault.elements_before_start} element(s) before the start"
        )
        hidden = (
            f"The access stays {_IN_STORAGE}, so a GPU run does not stop on it: it touches "
            "elements the kernel was not given."
            if fault.detail == _IN_STORAGE
            else "A GPU run usually hides this (allocations are rounded up)."
        )
        return (
            f"{where}: `{op}` {verb} {side} of the tensor passed as `{fault.buffer}`. "
            f"{hidden} Check the mask of this "
            "access against the tensor's real size, for every program id and for sizes that are "
            "not a multiple of the block."
        )
    if fault.kind == "race":
        return (
            f"{where}: `{op}`: {fault.detail} Program instances run in any order and at the same "
            "time. One order can give the right values and another the wrong ones, so comparing "
            "outputs may not show it. Make the instances write disjoint elements, or use an "
            "atomic update (`tl.atomic_add` and the like) for the shared ones."
        )
    return f"{where}: `{op}` is an operation with an undefined result: {fault.detail}"


def _write_back(record: harness.LaunchRecord, execution: harness.Execution) -> None:
    import torch

    leaves = [
        (leaf, v)
        for name, value in record.bound.items()
        for leaf, v in harness._flat_args(name, value)
    ]
    done: set[int] = set()
    for leaf, value in leaves:
        if leaf not in record.ptrs or not harness._is_tensor_like(value):
            continue
        base = record.bases.get(leaf, record.ptrs[leaf])
        got = execution.buffer(record, leaf)
        if got is None or base in done:
            continue
        done.add(base)
        tensor = harness._unwrap(value)
        flat = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        flat.set_(tensor.untyped_storage())
        raw = np.ascontiguousarray(got).view(np.uint8).reshape(-1)
        flat[: raw.size].copy_(torch.from_numpy(raw.copy()))


def _is_cuda(device: Any) -> bool:
    return str(device).startswith("cuda") if device is not None else False


def _cuda_is_cpu() -> Any:
    """A torch function mode that sends every `device="cuda"` to the CPU, so that a program or
    a test suite written for a GPU runs unmodified on a machine without one, and that poisons
    the memory `torch.empty` and its kin return. Nothing else changes: dtypes, shapes, strides
    and values are torch's own."""
    import torch
    from torch.overrides import TorchFunctionMode

    cpu = torch.device("cpu")
    uninitialised = {"empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided"}

    def poison(tensor: Any) -> Any:
        """Memory nobody wrote holds NaN (a loud pattern for integers): `torch.empty` returns
        zero pages often enough, on a GPU too, that a kernel reading its output before writing
        it passes its tests. `TTSEM_POISON=second` selects a second pattern: what differs between
        two runs of one program is memory it returned without ever writing it."""
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return tensor
        second = os.environ.get("TTSEM_POISON") == "second"
        if tensor.dtype.is_floating_point or tensor.dtype.is_complex:
            value: Any = -12345.0 if second else float("nan")
        elif tensor.dtype == torch.bool:
            value = not second
        else:
            value = torch.iinfo(tensor.dtype).max - (0x3C if second else 0x5A)
        with torch.no_grad():  # not the program's operation: a leaf that requires grad takes it
            tensor.fill_(value)
        return tensor

    class CudaIsCpu(TorchFunctionMode):
        def __torch_function__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            kwargs = dict(kwargs or {})
            if _is_cuda(kwargs.get("device")):
                kwargs["device"] = cpu
            name = getattr(func, "__name__", "")
            if name in uninitialised:
                return poison(func(*args, **kwargs))
            if name == "cuda" and args and isinstance(args[0], torch.Tensor):
                return args[0]
            if name == "to" and args and isinstance(args[0], torch.Tensor):
                args = tuple(
                    cpu if _is_cuda(a) and not isinstance(a, torch.Tensor) else a for a in args
                )
            return func(*args, **kwargs)

    return CudaIsCpu()


def _pretend_cuda(mode: Any) -> Any:
    """What a GPU program asks of torch before it launches anything and the fake driver's stub of
    `torch.cuda` does not answer: `assert x.is_cuda`, a device guard, `set_device`. While the
    session is open every tensor is on the one pretend device. Returns the undo."""
    import torch
    from torch.overrides import _get_current_function_mode_stack

    class NoDevice(contextlib.nullcontext):  # type: ignore[type-arg]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()

    answers: dict[str, Any] = {
        "device": NoDevice,
        "_DeviceGuard": NoDevice,
        "set_device": lambda device=None: None,
    }
    saved = {name: getattr(torch.cuda, name, None) for name in answers}
    for name, answer in answers.items():
        setattr(torch.cuda, name, answer)
    # what `torch.Tensor` itself held, put back by the undo: a session opened inside another
    # (a test that opens one, run under `python -m ttsem.sanitize pytest`) gives the outer one
    # its own properties back instead of deleting them
    shadowed = {name: torch.Tensor.__dict__.get(name) for name in ("is_cuda", "device")}
    torch.Tensor.is_cuda = property(lambda self: True)  # type: ignore[assignment,misc]
    # `x.device.type == "cuda"` is the other common guard, and `if out.device.type == "cpu"` a
    # common fallback branch that would skip the kernel: every tensor says it is on the pretend
    # device. A device read from a tensor and passed on (`device=x.device`, `.to(x.device)`) comes
    # back through the function mode, which sends it to the CPU.
    # Only where the function mode is in force, because a pretend device that is passed on must
    # come back through it: not on another thread, and not inside a call the mode is handling
    # (a mode is off while it handles one, and `backward` runs the program's own code that way).
    pretend = torch.device("cuda", 0)
    real = torch._C.TensorBase.device.__get__  # type: ignore[attr-defined]

    def device(self: Any) -> Any:
        return pretend if mode in _get_current_function_mode_stack() else real(self)

    torch.Tensor.device = property(device)  # type: ignore[assignment,misc]
    had_stream = hasattr(torch._C, "_cuda_getCurrentRawStream")
    if not had_stream:  # imported by name by kernels that Inductor generated
        torch._C._cuda_getCurrentRawStream = lambda device=0: 0  # type: ignore[attr-defined]

    def undo() -> None:
        for name, before in shadowed.items():
            if before is not None:
                setattr(torch.Tensor, name, before)
            elif name in torch.Tensor.__dict__:
                delattr(torch.Tensor, name)
        if not had_stream:
            del torch._C._cuda_getCurrentRawStream
        for name, original in saved.items():
            if original is not None:
                setattr(torch.cuda, name, original)

    return undo


def inductor_names(block: int | None = None) -> Any:
    """What code generated by TorchInductor needs to run here. Two names a CPU build of a recent
    torch does not answer: `triton_heuristics.grid` (the launch-grid helper, gone from torch since
    2.6) and `_empty_strided_cuda` (raises without CUDA); models trained on Inductor's output
    (KernelLLM, the KernelBook corpus) write both. And, for the output code of today's
    `torch.compile`, Inductor's own interpret path: `async_compile.triton` loads the kernel
    without compiling it for a device, `CachingAutotuner.run` launches through `self.fn[grid]`
    with its first config (so the session sees the launch), and the kernel source's switch to
    the GPU driver is skipped. `block` caps XBLOCK, YBLOCK and ZBLOCK of that config: a generated
    kernel is valid under every block size its autotuner may pick, and at a test's small shape
    the default one covers the whole tensor with a single program instance, in which no race
    between instances can exist. Importing Inductor costs a second or two, so this is not part
    of every session: call it when the program mentions Inductor. Returns the undo."""
    import torch
    import torch._inductor.runtime.triton_heuristics as heuristics

    guards = torch._C._dynamo.guards

    def grid(*numels: Any) -> Any:
        # as Inductor defined it: the last argument is the x dimension
        x, y, z = (list(reversed(numels)) + [None, None])[:3]

        def dim(numel: Any, block: Any) -> int:
            if numel is None:
                return 1
            return int(numel) if block is None else -(-int(numel) // int(block))

        def launch(meta: dict[str, Any]) -> tuple[int, int, int]:
            return (
                dim(x, meta.get("XBLOCK", 1)),
                dim(y, meta.get("YBLOCK")),
                dim(z, meta.get("ZBLOCK")),
            )

        return launch

    def empty_strided(size: Any, stride: Any, dtype: Any) -> Any:
        return torch.empty_strided(tuple(size), tuple(stride), dtype=dtype)

    had_grid = hasattr(heuristics, "grid")
    if not had_grid:
        heuristics.grid = grid  # type: ignore[attr-defined]
    original = guards._empty_strided_cuda
    guards._empty_strided_cuda = empty_strided

    import torch._inductor.async_compile as async_compile
    import torch._inductor.codecache as codecache
    import torch._inductor.runtime.triton_helpers as helpers

    tuner = heuristics.CachingAutotuner
    made, load, to_gpu = tuner.__init__, async_compile.AsyncCompile.triton, None

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        made(self, *args, **kwargs)
        self.triton_interpret = True  # `run` then launches `self.fn[grid]`, first config
        self._cache_eligible = False
        for name in ("XBLOCK", "YBLOCK", "ZBLOCK"):
            if block is not None and self.configs[0].kwargs.get(name, 0) > block:
                self.configs[0].kwargs[name] = block
        # a kernel the user wrote keeps its constexprs among the constants, not in the config,
        # and the interpret path passes only the config: BLOCK would be missing at the launch
        constants = self.triton_meta.get("constants", {})
        for name in self.inductor_meta.get("declared_constexpr_names", ()):
            if name in constants:
                self.configs[0].kwargs.setdefault(name, constants[name])

    def triton_kernel(self: Any, name: str, source: str, device_str: str = "cuda") -> Any:
        return getattr(codecache.PyCodeCache.load(source), name)

    tuner.__init__ = init  # type: ignore[method-assign]
    async_compile.AsyncCompile.triton = triton_kernel  # type: ignore[method-assign]
    if hasattr(helpers, "set_driver_to_gpu"):
        to_gpu = helpers.set_driver_to_gpu
        helpers.set_driver_to_gpu = lambda: None  # the session has its own driver

    def undo() -> None:
        guards._empty_strided_cuda = original
        if not had_grid:
            del heuristics.grid
        tuner.__init__ = made  # type: ignore[method-assign]
        async_compile.AsyncCompile.triton = load  # type: ignore[method-assign]
        if to_gpu is not None:
            helpers.set_driver_to_gpu = to_gpu

    return undo


def _no_benchmarks() -> Any:
    """Timing means nothing under an interpreter. A benchmark call runs its function once (so
    every configuration an autotuner tries is still executed, and judged) and reports a
    constant; a `perf_report` is skipped with a line saying so. Returns the undo."""
    import triton.testing as testing
    from triton.runtime import driver

    def bench_once(fn: Any, *args: Any, quantiles: Any = None, **kwargs: Any) -> Any:
        fn()
        return [1.0] * len(quantiles) if quantiles else 1.0

    def skip_report(self: Any, *args: Any, **kwargs: Any) -> None:
        print("ttsem: benchmarks are not run without a GPU (perf_report skipped)")

    saved = (testing.do_bench, getattr(testing, "do_bench_cudagraph", None), testing.Mark.run)
    testing.do_bench = bench_once
    if saved[1] is not None:
        testing.do_bench_cudagraph = bench_once
    testing.Mark.run = skip_report
    active = driver.active
    had = getattr(active, "get_benchmarker", None)
    active.get_benchmarker = lambda: bench_once
    if not hasattr(active, "utils"):  # programs size their launches from the device's properties
        import types

        def properties(device: Any = 0) -> dict[str, Any]:
            # the keys of the NVIDIA driver; the register count is Blackwell's, the warp is 32
            sizes = {"max_num_regs": 1 << 16, "warpSize": 32, "multiprocessor_count": 128}
            return {**sizes, "max_shared_mem": 1 << 18, **active.get_device_properties(device)}

        active.utils = types.SimpleNamespace(get_device_properties=properties)

    def undo() -> None:
        testing.do_bench = saved[0]
        if saved[1] is not None:
            testing.do_bench_cudagraph = saved[1]
        testing.Mark.run = saved[2]
        if had is not None:
            active.get_benchmarker = had

    return undo


class _Warm:
    """What `kernel.warmup(...)` and a launch return here, where Triton returns the compiled
    kernel. A library may keep that one and launch it again by itself (FlagGems' `libentry` does
    from the second call with the same shapes). The official softmax tutorial, and the answers
    that copy it, compile a kernel ahead of the launch to read its register count and
    shared-memory use, size the launch grid from them, and launch through `kernel[grid](every
    argument)`.
    There is no binary to read those from without a GPU toolchain: the numbers below are
    placeholders of a plausible size. They change how many program instances share the rows,
    never what a correct kernel computes; the launch itself is judged like any other."""

    n_regs, n_spills = 8, 0

    def __init__(self, fn: JITFunction, kwargs: dict[str, Any]) -> None:
        import types

        self._fn = fn
        options = ("num_warps", "num_stages", "num_ctx", "enable_fp_fusion")
        names = set(getattr(fn, "arg_names", ()))
        self._options = {k: kwargs[k] for k in options if k in kwargs and k not in names}
        self.metadata = types.SimpleNamespace(shared=1024, num_warps=kwargs.get("num_warps", 4))

    def _init_handles(self) -> None:
        return None

    def __getitem__(self, grid: Any) -> Any:
        def launch(*args: Any, stream: Any = None) -> Any:
            return self._fn.run(*args, grid=grid, warmup=False, **self._options)

        return launch


@dataclasses.dataclass
class Session:
    launches: int = 0
    # launches whose accesses outran the access log (`Memory.access_budget`) and whose access
    # spans could not rule a race out: run and compared, but not checked for races
    races_unchecked: int = 0
    # (compute capability, bytes): while set, a launch whose kernel needs more shared memory
    # than that on that GPU raises Triton's `OutOfResources` instead of running, as the runtime
    # does on the device, so an autotuner skips such a configuration as it would there
    shared_limit: tuple[int, int] | None = None
    shared_unknown: int = 0  # launches checked whose compile for that GPU failed (not skipped)
    # with `session(races="record")`: the race of each launch that had one, instead of a raise
    races: list[Fault] = dataclasses.field(default_factory=list)


def _check_shared(state: Session, record: harness.LaunchRecord) -> None:
    """Raise `OutOfResources` (:class:`SharedOverLimit`) when `record`'s kernel needs more shared
    memory than `state.shared_limit` allows, by Triton's own count for that GPU
    (`harness.shared_memory`). A kernel that does not compile for that GPU is let through and
    counted."""
    if state.shared_limit is None:
        return
    cc, limit = state.shared_limit
    try:
        need = harness.shared_memory(record, harness.target_for("cpu", cc))
    except Exception:  # noqa: BLE001  whatever the backend raises for this GPU
        state.shared_unknown += 1
        return
    if need > limit:
        raise SharedOverLimit(need, limit, record.fn_name, cc)


@contextlib.contextmanager
def session(
    cc: int = harness.DEFAULT_CC,
    source: str = "<program>",
    cuda_is_cpu: bool = True,
    on_stop: Callable[[KernelFault | Unjudged], object] | None = None,
    on_launch: Callable[[int], object] | None = None,
    races: str = "raise",
    on_check: Callable[[], object] | None = None,
    on_unchecked: Callable[[], object] | None = None,
    inductor_lookback: bool = True,
) -> Iterator[Session]:
    """While open, every Triton launch of this process is executed by the semantics on the CPU
    tensors it was given and written back into them. A launch that faults raises
    :class:`KernelFault` out of the launching call. With ``cuda_is_cpu`` every request for a
    CUDA device gets the CPU, so code written for a GPU runs as it is. ``races`` is what a race
    between program instances does: ``"raise"`` (a fault, as above), ``"record"`` (kept in
    ``Session.races`` and the program goes on, to see what the schedule run gives) or ``"off"``
    (no access log: faster, for a run that only wants values).

    ``on_stop`` is called with the :class:`KernelFault` or :class:`Unjudged` of a launch before
    it is raised. On a GPU the launch would not raise at all, so code that catches the exception
    and goes on (computing the result some other way) would hide the fault from whoever reads
    the program's outcome: a judge records the exception there, out of the program's reach, and
    ends the process without returning (`ttsem._judge_runner`).

    ``on_launch`` is called with the launch count (``Session.launches`` after this launch) once
    the launch is recorded and before its IR is read or executed: a judge sends the count to its
    parent over a channel the answer cannot reach; it may raise :class:`Unjudged` to stop the run
    there.

    ``on_check`` is called twice per launch: once the kernel is compiled and before the semantics
    run it, and after they ran it and looked for races, before what it computed is written back.
    Code of the program can run before the first (Triton's binder and compiler call into the
    objects it passed) and after the second (the write-back goes through torch), never between:
    what the semantics read of the program's objects is read before the first, as plain values,
    and the garbage collector is off in between, so no finalizer of the program's runs there. A
    judge checks at both points that the checker's own code is the code it snapshotted
    (`ttsem._guard`), and ends the run if not.

    ``on_unchecked`` is called, between those two points, for each launch not checked for races
    (``Session.races_unchecked`` counts them): its accesses outran the access log
    (``Memory.access_budget``) and their spans could not rule a race out (two instances' address
    ranges meet where one of them writes). A judge counts them over its own channel, and does not
    call such a run verified.

    ``inductor_lookback`` leaves out of the race check the scratch buffer of TorchInductor's
    decoupled-lookback scan, whose order a flag protocol forces (`_without_protocol_buffers`): the
    buffer a kernel passes to Inductor's own helper, found from the call itself
    (`lookback_buffers`) and only where the launch made an atomic exchange into it. For code
    Inductor generated. A judge passes False: an answer is untrusted, so every buffer it touches is
    checked, the one it hands to the helper too."""
    if races not in ("raise", "record", "off"):
        raise ValueError(f"races: {races!r}")
    harness._install_fake_driver(cc)
    restore_bench = _no_benchmarks()
    target = harness.target_for("cpu", cc)
    state = Session()
    orig_run = JITFunction.run

    cap = int(os.environ.get("TTSEM_BLOCK_CAP", "0") or 0)

    def run(self: JITFunction, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        __tracebackhide__ = True  # pytest: the failure is the caller's line, not ours
        if warmup:
            return _Warm(self, kwargs)
        if cap and callable(grid):  # TTSEM_BLOCK_CAP: as `inductor_names(block=...)` does for
            for name in ("XBLOCK", "YBLOCK", "ZBLOCK"):  # the autotuner, for direct launches
                if isinstance(kwargs.get(name), int) and kwargs[name] > cap:  # whose grid reads
                    kwargs[name] = cap  # the block from the meta, so it covers what it did
        launch = state.launches
        recorded = harness.record_launch(
            self, args, kwargs, grid, lambda *a, **k: None, source, launch
        )
        record = harness.spread(recorded.record)
        _check_shared(state, record)  # a kernel the GPU could not launch is not a launch
        state.launches += 1
        # the kernel's own source file, whose line numbers match the `loc` even when the IR came
        # from a cache another checkout filled (its baked-in path does not exist here)
        kernel_file = ""
        try:
            kernel_file = self.fn.__code__.co_filename
        except (AttributeError, TypeError):
            pass
        # before the IR is read or the semantics run it: the judge's count over its own channel
        if on_launch is not None:
            on_launch(state.launches)
        ir_text = harness.ir_for_launch(record, "ttir", target)
        # what the semantics read of the program's objects, read now, as plain values: nothing of
        # the program's runs from the first check of `on_check` to the second
        many = int(np.prod([int(g) for g in record.grid])) > 1 and races != "off"
        src = getattr(self, "src", "") or ""
        src = src if type(src) is str else ""
        # the buffers of Inductor's lookback protocol, from the kernel's call to the helper
        lookback = (
            lookback_buffers(getattr(self, "fn", None), src) if inductor_lookback and many else ()
        )
        collecting = gc.isenabled()
        gc.disable()  # no finalizer of the program's runs while the semantics do
        try:
            judged = _judged(record, ir_text, kernel_file, launch, many, lookback)
        finally:
            if collecting:
                gc.enable()
        _write_back(record, judged)
        return _Warm(self, kwargs)

    def _judged(
        record: Any,
        ir_text: str,
        kernel_file: str,
        launch: int,
        many: bool,
        lookback: Iterable[str],
    ) -> harness.Execution:
        """The launch executed by the semantics and checked for races, between the two checks of
        `on_check`; a fault or a race raises :class:`KernelFault`."""
        __tracebackhide__ = True
        if on_check is not None:
            on_check()  # compiled; the program's objects ran what they could, the semantics not yet
        try:
            execution = harness.execute(
                record, ir_text, raise_faults=True, trace_access=many, within_views=True
            )
        except MemoryFault as exc:
            buffer, past, before = _locate(record, exc)
            kind = "oob_write" if exc.kind == "write" else "oob_read"
            why = _IN_STORAGE if _inside_storage(record, buffer, exc) else str(exc)
            fault = Fault(kind, launch, record.fn_name, _op_of(exc), buffer, past, before, why)
            raise KernelFault(_with_source(fault, ir_text, kernel_file)) from None
        except values.Poison as exc:
            raise KernelFault(
                _with_source(
                    Fault("poison", launch, record.fn_name, _op_of(exc), detail=str(exc)),
                    ir_text,
                    kernel_file,
                )
            ) from None
        if execution.failure is not None:
            failure = execution.failure
            raise Unjudged(failure.verdict, failure.message, list(failure.unsupported or []))
        memory = execution.memory
        # past the log's budget only the spans of the accesses are left: enough to rule a race
        # out where no two instances' ranges meet, else the launch is not race-checked
        protocol = _protocol_spans(record, lookback, memory.exchanged) if lookback else []
        if memory.access_overflow and _spans_may_race(memory.access_spans, protocol):
            state.races_unchecked += 1
            if on_unchecked is not None:
                on_unchecked()  # before anything of the program's runs again
        log = _without_protocol_buffers(memory.access_log, protocol)
        race = pidraces.find_race(log) if many else None
        if on_check is not None:
            on_check()  # the semantics and the race finder ran with the checker's own code
        if race is not None:
            fault = _with_source(
                _race_fault(record, race, launch, ir_text, kernel_file), ir_text, kernel_file
            )
            if races == "raise":
                raise KernelFault(fault)
            state.races.append(fault)
        return execution

    def stopping(self: JITFunction, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        try:
            return run(self, *args, grid=grid, warmup=warmup, **kwargs)
        except (KernelFault, Unjudged) as stop:
            if on_stop is not None:
                on_stop(stop)
            raise

    JITFunction.run = run if on_stop is None else stopping
    redirect = _cuda_is_cpu() if cuda_is_cpu else contextlib.nullcontext()
    restore_cuda = _pretend_cuda(redirect) if cuda_is_cpu else (lambda: None)
    try:
        with redirect:
            yield state
    finally:
        JITFunction.run = orig_run
        restore_cuda()
        restore_bench()


def report_of(fault: Fault, launches: int) -> Report:
    return Report(fault.kind, launches, fault, message(fault))


def run_program(
    program: Path, argv: list[str] | tuple[str, ...] = (), cc: int = harness.DEFAULT_CC
) -> Report:
    """Run ``program`` (a script with ``main()``) on the CPU under the semantics."""
    with session(cc, str(program)) as state:
        try:
            harness._run_program(program, "cpu", tuple(argv))
        except KernelFault as stop:
            return report_of(stop.fault, state.launches)
        except Unjudged as stop:
            return Report(stop.verdict, state.launches, None, stop.detail, stop.unsupported)
    return Report("ok", state.launches, races_unchecked=state.races_unchecked)


def run_script(
    script: Path, argv: list[str] | tuple[str, ...] = (), cc: int = harness.DEFAULT_CC
) -> Report:
    """Run any Python script as ``python script.py argv...`` would, under the semantics."""
    import runpy

    old_argv = sys.argv
    sys.argv = [str(script), *argv]
    try:
        with session(cc, str(script)) as state:
            try:
                runpy.run_path(str(script), run_name="__main__")
            except KernelFault as stop:
                return report_of(stop.fault, state.launches)
            except Unjudged as stop:
                return Report(stop.verdict, state.launches, None, stop.detail, stop.unsupported)
    finally:
        sys.argv = old_argv
    return Report("ok", state.launches, races_unchecked=state.races_unchecked)


class _RaceSummary:
    """A pytest plugin that, at the end of the session, says how many launches were too large to
    be checked for races (over ``Memory.access_budget`` accesses, with the address ranges of two
    program instances meeting, so the spans could not rule a race out): those launches were run
    and their values compared, but no race between program instances was looked for in them, so
    the count must not pass silently. The line goes to the terminal summary and, as a fallback for a
    run with no terminal reporter, to stderr."""

    def __init__(self, state: Session) -> None:
        self.state = state
        self.reported = False

    def _line(self) -> str:
        n = self.state.races_unchecked
        return (
            f"ttsem: {n} launch(es) too large to be checked for races (over {ACCESS_BUDGET:,} "
            "memory accesses each, with the address ranges of two program instances meeting): "
            "run and compared, but not race-checked"
        )

    def pytest_terminal_summary(self, terminalreporter: Any, *args: Any, **kwargs: Any) -> None:
        if self.state.races_unchecked:
            terminalreporter.write_line(self._line())
            self.reported = True


def run_pytest(args: list[str], cc: int = harness.DEFAULT_CC) -> int:
    """``pytest args...`` in this process with every launch under the semantics: a kernel fault
    is the failure of the test that launched it, with the message for the author as its text.
    A launch too large for the race check is run and compared all the same; its count is printed
    once at the end of the session (`_RaceSummary`), in the terminal summary, never dropped without
    a word (a run with no terminal reporter gets the same line on stderr).

    pytest is a run-time need of this mode, not of the package, so it is in the `triton` extra
    with Triton and torch; without it this prints one line saying how to install it, rather than
    a traceback."""
    try:
        import pytest
    except ModuleNotFoundError:
        sys.stderr.write(
            "ttsem: `ttsem.sanitize pytest` needs pytest; install it with `pip install pytest` "
            "(ttsem's `triton` extra includes it).\n"
        )
        return 2

    with session(cc, "<pytest>") as state:
        summary = _RaceSummary(state)
        code = int(pytest.main(list(args), plugins=[summary]))
    if state.races_unchecked and not summary.reported:
        sys.stderr.write(summary._line() + "\n")
    return code


def main() -> int:
    """`python -m ttsem.sanitize script.py [args]`, or `python -m ttsem.sanitize pytest [pytest
    args]`."""
    argv = sys.argv[1:]
    if argv and argv[0] == "pytest":
        return run_pytest(argv[1:])
    ap = argparse.ArgumentParser(
        prog="python -m ttsem.sanitize",
        description=__doc__.splitlines()[0] if __doc__ else "",
        epilog="python -m ttsem.sanitize pytest [PYTEST ARGS] runs a test suite the same way.",
    )
    ap.add_argument(
        "program", type=Path, help="the script: its main() if it defines one, else the whole file"
    )
    ap.add_argument(
        "--cc",
        type=int,
        default=harness.DEFAULT_CC,
        help=f"the compute capability the kernels are compiled for (default {harness.DEFAULT_CC})",
    )
    ap.add_argument("--json", type=Path, default=None, help="also write the report to this file")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="arguments of the program, after --")
    args = ap.parse_args()
    rest = [a for a in args.rest if a != "--"]
    has_main = "def main(" in args.program.read_text()
    runner = run_program if has_main else run_script
    report = runner(args.program, rest, args.cc)
    print(f"{report.verdict}: {report.launches} launch(es)")
    if report.races_unchecked:
        print(f"{report.races_unchecked} launch(es) too large to be checked for races")
    if report.message_for_agent:
        print(report.message_for_agent)
    if args.json:
        args.json.write_text(json.dumps(dataclasses.asdict(report), indent=1))
    return 0 if report.verdict == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
