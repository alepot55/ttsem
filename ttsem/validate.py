"""Find the first pass that breaks a launch's semantics.

``MLIR_ENABLE_DUMP=1`` prints the whole module before every pass in the pipeline runs
(``split_dump`` parses that stream); each dump is run, independently, through this package's
own :class:`ttsem.interp.Interp` on the same inputs a real launch used
(:func:`ttsem.harness.capture_launches`), and compared with the recorded device/interpreter
output (:func:`ttsem.harness.run_launch`). The first pass whose output stops matching is the
culprit: this is the whole point of having an executable semantics at all.

Capturing the dump needs a real compile to happen, and on a machine without a GPU that compile
still needs the fake driver (:func:`ttsem.harness._install_fake_driver`) and must never try to
actually launch the compiled kernel; see ``_compile_runner.py``, run as a subprocess so
``MLIR_ENABLE_DUMP``'s stderr stream is captured in isolation.

The command exits 0 when every stage before the LLVM dialect agrees with the reference; 1 when a
stage differs from it, or a pass makes a defined result undefined; 2 when neither was found but some
stage was not decided (``poison``, ``error``, ``unsupported``), or the program or a compile failed.
A pass that only adds reads (``extra_reads``: bytes of the launch's own tensors that the source does
not load) is named in the summary and does not change the exit code: the results still agree.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from ttsem import harness

try:
    from ttsem import ops  # type: ignore[import-not-found]
except ImportError:
    ops = None  # type: ignore[assignment]

_COMPILE_RUNNER = "ttsem._compile_runner"
_COMPILE_FAILED = "[_compile_runner] compile failed: "

_AGREES = ("match", "approx")
_DECIDED = (*_AGREES, "mismatch")
# What `validate_stages` puts in `unsupported` for the entry that closes a stage list at the LLVM
# dialect: the end of the tile semantics, not a stage it failed to decide.
_PAST_LOWERING = (["<llvm dialect>"], ["<all ops>"])

_HEADER_PREFIX = "// -----// IR Dump "
_HEADER_SUFFIX = "//----- //"
_OP_RE = re.compile(r"^'([^']+)' operation(?:: *(\S+))?$")


@dataclasses.dataclass
class PassResult:
    """The verdict of running one pass's dump through :func:`harness.run_launch`."""

    pass_name: str
    verdict: str  # "match" | "approx" | "mismatch" | "poison" | "unsupported" | "error"
    n_diff: int
    unsupported: list[str]
    message: str = ""
    extra_reads: int = 0  # bytes this stage loads that the first decided stage did not


# The continuation below the first `llvm.func`: it receives the launch and the remaining
# `(pass_name, module_text)` stages, LLVM dialect first, and returns their verdicts in the same
# shape, so that `culprit_of` names one pass over the whole chain down to PTX.
BelowLLVM = Callable[["harness.LaunchRecord", list[tuple[str, str]]], list["PassResult"]]


@dataclasses.dataclass
class Report:
    program: str
    passes: list[PassResult]
    first_bad_pass: str | None
    culprit: str | None = None  # the pass after which the IR agrees with a wrong device
    kernel: str = ""  # the tt.func the launch ran; joins with static tables
    changed_by: str | None = None  # the pass whose output first disagrees with the reference
    undefined_by: str | None = None  # the pass whose output is the first with an undefined result
    reads_by: str | None = (
        None  # the pass whose output is the first to read what the source does not
    )


def _parse_header(line: str) -> tuple[str, str, str | None] | None:
    """``(pass_descriptor, op_kind, symbol)`` for one dump header line, or ``None``.

    A header looks like::

        // -----// IR Dump Before CanonicalizerPass: canonicalize{...}
            ('builtin.module' operation) //----- //
        // -----// IR Dump Before SomeFuncPass ('tt.func' operation: @kernel) //----- //
    """
    line = line.strip()
    if not (line.startswith(_HEADER_PREFIX) and line.endswith(_HEADER_SUFFIX)):
        return None
    middle = line[len(_HEADER_PREFIX) : -len(_HEADER_SUFFIX)].strip()
    if middle.startswith("Before "):
        when, rest = "Before", middle[len("Before ") :]
    elif middle.startswith("After "):
        when, rest = "After", middle[len("After ") :]
    else:
        return None
    paren = rest.rfind(" (")
    if paren == -1 or not rest.endswith(")"):
        return None
    pass_descr, op_descr = rest[:paren].strip(), rest[paren + 2 : -1].strip()
    m = _OP_RE.match(op_descr)
    if not m:
        return None
    op_kind, symbol = m.group(1), m.group(2)
    return f"{when} {pass_descr}", op_kind, symbol


def _starts_module(line: str) -> bool:
    """A module's first line, in the pretty form (`module {`) or the generic one
    (`"builtin.module"() ({`)."""
    return line.startswith(("module", '"builtin.module"'))


def _split_modules(lines: list[str]) -> list[str]:
    """One text per ``module`` printed in a dump body.

    A pass that dumps its intermediate steps (``tritongpu-pipeline{dump-intermediate-steps}``)
    prints several modules under one header. Each starts at a line beginning with ``module``;
    the alias lines (``#blocked = ...``, ``#loc = ...``) printed just before it belong to it.
    """
    starts = [i for i, line in enumerate(lines) if _starts_module(line)]
    if not starts:
        return ["\n".join(lines).strip("\n")]
    heads: list[int] = []
    for k, start in enumerate(starts):
        floor = starts[k - 1] + 1 if k else 0
        head = start
        while head > floor and lines[head - 1].startswith("#"):
            head -= 1
        heads.append(head)
    bounds = heads[1:] + [len(lines)]
    chunks = []
    for h, e in zip(heads, bounds, strict=True):
        body = lines[h:e]
        # the step header the pass prints before its next module (`// ...`) and blank lines
        # belong to nobody: left in, two identical modules would differ by a comment
        while body and (not body[-1].strip() or body[-1].lstrip().startswith("//")):
            body.pop()
        chunks.append("\n".join(body).strip("\n"))
    return chunks


# A stage whose printed text the compiler itself cannot re-read is not the semantics' failure:
# the reason is named and the stage is `unsupported`, not `error`.
_UNREADABLE = (
    (
        "cannot name an operation with no results",
        "pretty printer: nvws.warp_group drops its result types (triton#11752)",
    ),
    (
        "region with at least 1 blocks",
        "transient IR of a nested pass pipeline (an empty warp_specialize.partitions)",
    ),
)


def _unreadable_stage(message: str) -> str | None:
    for signature, reason in _UNREADABLE:
        if signature in message:
            return reason
    return None


def split_dump(text: str) -> list[tuple[str, str]]:
    """``(pass_name, module_text)`` for every *whole-module* dump, in order.

    Per-function dumps (``('tt.func' operation: @kernel)``) are dropped: only a
    ``'builtin.module' operation`` dump is a full module ``mlir.parse`` can run.
    """
    modules: list[tuple[str, str]] = []
    pass_name: str | None = None
    body: list[str] = []
    keep = False

    def flush() -> None:
        if keep and pass_name is not None:
            for k, chunk in enumerate(_split_modules(body)):
                name = pass_name if k == 0 else f"{pass_name} (step {k})"
                modules.append((name, chunk))

    for line in text.splitlines():
        header = _parse_header(line)
        if header is not None:
            flush()
            pass_name, op_kind, _symbol = header
            body = []
            keep = op_kind == "builtin.module"
            continue
        if keep:
            body.append(line)
    flush()
    return modules


def capture_dump(
    program_path: Path,
    device: str,
    cc: int = harness.DEFAULT_CC,
    timeout: float = 300.0,
    launch: harness.LaunchRecord | int | None = None,
) -> str:
    """Run ``program_path`` with ``MLIR_ENABLE_DUMP=1`` in a subprocess; return its stderr: the
    dump of every launch's compile, one after the other, or with ``launch`` of that launch alone.

    Pass the record, not its number: on ``cpu`` nothing is executed in the subprocess, and it is
    the record that carries the outputs a program may read to choose its next launch. A compile
    that failed, or a process that did, leaves a line that starts with ``_COMPILE_FAILED``.

    The subprocess switches the wheel's printer to the generic form first, so the dump parses
    without a ``triton-opt`` round trip on any machine."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device {device!r}")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["MLIR_ENABLE_DUMP"] = "1"
    with tempfile.TemporaryDirectory(prefix="ttsem-dump-") as tmp:
        env["TRITON_CACHE_DIR"] = tmp
        cmd = [sys.executable, "-m", _COMPILE_RUNNER, str(program_path), "--cc", str(cc)]
        cmd += ["--device", device, "--generic"]
        if isinstance(launch, int):
            cmd += ["--launch", str(launch)]
        elif launch is not None:
            cmd += ["--launch", str(launch.launch_id)]
            if device == "cpu" and launch.program is not None:
                replay = Path(tmp) / "launches.pkl"
                outputs = [dataclasses.replace(seen, pre={}) for seen in launch.program]
                replay.write_bytes(pickle.dumps(outputs))
                cmd += ["--replay", str(replay)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if result.returncode == 0:
        return result.stderr
    last = next((ln for ln in reversed(result.stderr.splitlines()) if ln.strip()), "")
    return f"{result.stderr}\n{_COMPILE_FAILED}exit status {result.returncode}: {last.strip()}\n"


def _all_ops_unsupported(module: Any) -> bool:
    """True when no op anywhere in ``module`` is one :mod:`ops` implements.

    Independent of :class:`interp.Interp`'s own short-circuiting (it may stop at the first
    unsupported op, which says nothing about the ops after it): this walks the parsed module
    directly, so a pass dump that is entirely LLVM dialect (nothing left to model at level 1)
    can be recognised without running it at all.
    """
    if ops is None:
        return False

    def walk(op_list: list[Any]) -> bool:
        for op in op_list:
            if op.name in ops.OPS:
                return True
            for region in op.regions:
                for block in region.blocks:
                    if walk(block.ops):
                        return True
        return False

    for fn_op in module.funcs.values():
        for region in fn_op.regions:
            for block in region.blocks:
                if walk(block.ops):
                    return False
    return True


def validate(
    program_path: Path,
    record: harness.LaunchRecord,
    device: str = "cpu",
    triton_opt: str | None = None,
    cc: int = harness.DEFAULT_CC,
) -> Report:
    """Run every pass dump of ``record``'s launch through :func:`harness.run_launch`.

    A compile that failed, wherever it did, or a dump that ends before the LLVM dialect, adds one
    ``error`` entry for the passes that never ran, so that the stages before them do not stand for
    the whole pipeline."""
    dump_text = capture_dump(program_path, device, cc, launch=record)
    report = validate_stages(record, split_dump(dump_text), triton_opt, program_path.name)
    why = next((ln for ln in dump_text.splitlines() if ln.startswith(_COMPILE_FAILED)), "")
    lowered = bool(report.passes) and _is_past_lowering(report.passes[-1])
    if lowered and not why:
        return report
    message = f"the compile stopped {'after' if lowered else 'before'} the LLVM dialect"
    if why:
        message += f": {why.removeprefix(_COMPILE_FAILED)[:300]}"
    unfinished = PassResult("the rest of the pipeline", "error", -1, [], message)
    return report_of([*report.passes, unfinished], program_path.name, record.fn_name)


def validate_stages(
    record: harness.LaunchRecord,
    stages: Iterable[tuple[str, str]],
    triton_opt: str | None = None,
    name: str = "",
    below_llvm: BelowLLVM | None = None,
) -> Report:
    """The data API: ``stages`` are ``(pass_name, module_text)`` pairs in pipeline order, from
    any source (an ``MLIR_ENABLE_DUMP`` trace, a pass-by-pass replay, a single module). Each
    module is run on ``record``'s pre-launch state and compared with its post-launch state;
    the report names the first mismatching stage and the culprit boundary.

    The tile semantics stops at the first module that contains an ``llvm.func``. With
    ``below_llvm`` given, that module and every later stage are handed to it instead, and its
    verdicts continue the same list; without it they are one ``unsupported`` entry."""
    results: list[PassResult] = []
    baseline_reads = None
    todo = list(stages)
    for i, (pass_name, module_text) in enumerate(todo):
        if harness.mlir is None:
            results.append(PassResult(pass_name, "error", -1, [], "mlir.py is not available yet"))
            continue
        if "llvm.func" in module_text:
            if below_llvm is None:
                results.append(
                    PassResult(pass_name, "unsupported", -1, ["<llvm dialect>"], "past lowering")
                )
            else:
                results.extend(below_llvm(record, todo[i:]))
            break
        try:
            generic = harness.mlir.to_generic(module_text, triton_opt)
            module = harness.mlir.parse(generic)
        except Exception as e:
            reason = _unreadable_stage(str(e))
            if reason is not None:
                results.append(
                    PassResult(pass_name, "unsupported", -1, [reason], f"parse failed: {e}")
                )
            else:
                results.append(PassResult(pass_name, "error", -1, [], f"parse failed: {e!r}"))
            continue
        if _all_ops_unsupported(module):
            results.append(PassResult(pass_name, "unsupported", -1, ["<all ops>"], "past lowering"))
            break
        cmp = harness.run_launch(record, generic, trace_reads=True)
        extra = 0
        if cmp.reads is not None:
            if baseline_reads is None:
                baseline_reads = cmp.reads
            else:
                extra = int(np.setdiff1d(cmp.reads, baseline_reads).size)
        results.append(
            PassResult(
                pass_name, cmp.verdict, cmp.n_diff, cmp.unsupported, cmp.message, extra_reads=extra
            )
        )

    return report_of(results, name, record.fn_name)


def report_of(results: list[PassResult], name: str = "", kernel: str = "") -> Report:
    """The report over a stage list, every name in it computed from the verdicts."""
    first_bad = next((r.pass_name for r in results if r.verdict == "mismatch"), None)
    changed, undefined = changed_by_index(results), undefined_by_index(results)
    reads = reads_by_index(results)
    return Report(
        name,
        results,
        first_bad,
        culprit_of(results),
        kernel,
        results[changed].pass_name if changed is not None else None,
        results[undefined].pass_name if undefined is not None else None,
        results[reads].pass_name if reads is not None else None,
    )


def changed_by_index(results: list[PassResult]) -> int | None:
    """The index of the last stage that agrees with the reference before the first one that
    disagrees, or ``None``.

    The mirror of :func:`culprit_of`. A dump named "Before P" is the IR that P receives; when
    it agrees with the reference and the next decided stage does not, P's output means something
    P's input did not. This is the reading when the reference computes what the source meant
    (the interpreter on the cpu path); :func:`culprit_of` is the reading when the reference is a
    device that agrees with the end of the pipeline.
    """
    decided = [(i, r) for i, r in enumerate(results) if r.verdict in _DECIDED]
    for (i, r), (_, nxt) in zip(decided, decided[1:], strict=False):
        if r.verdict != "mismatch" and nxt.verdict == "mismatch":
            return i
    return None


def undefined_by_index(results: list[PassResult]) -> int | None:
    """The index of the last stage whose result is defined before the first ``poison`` one, or
    ``None``: that pass received a program with a result and returned one without. ``None`` too
    when the first stage that ran is ``poison`` already, since then no pass is to blame."""
    last = None
    for i, r in enumerate(results):
        if r.verdict == "poison":
            return last
        if r.verdict in _DECIDED:
            last = i
    return None


def reads_by_index(results: list[PassResult]) -> int | None:
    """The index of the last stage that ran before the first one with ``extra_reads``, or ``None``:
    the first stage that ran is the baseline of those reads, so there is one."""
    last = None
    for i, r in enumerate(results):
        if r.extra_reads:
            return last
        if r.verdict in (*_DECIDED, "poison"):
            last = i
    return None


def culprit_of(results: list[PassResult]) -> str | None:
    """The pass that made the IR agree with a device that disagrees with the source.

    A dump named "Before P" is the IR that P receives. When the stages read mismatch up to
    "Before P" and match from the next decided stage on, the device computes what P's output
    means and not what P's input meant: P changed the program. Stages that were not decided
    (unsupported, error, poison) are skipped when looking for the first agreeing one.
    """
    decided = [r for r in results if r.verdict in _DECIDED]
    for i, r in enumerate(decided):
        if r.verdict != "mismatch":
            continue
        later = decided[i + 1 :]
        if later and all(x.verdict != "mismatch" for x in later):
            return r.pass_name
    return None


def _is_past_lowering(result: PassResult) -> bool:
    return result.verdict == "unsupported" and result.unsupported in _PAST_LOWERING


def undecided(results: list[PassResult]) -> list[PassResult]:
    """The stages that say neither that they agree with the reference nor that they differ. The
    entry for the LLVM dialect is not one of them: it is past what is validated."""
    return [r for r in results if r.verdict not in _DECIDED and not _is_past_lowering(r)]


def exit_code(report: Report) -> int:
    """0 only when every stage before the LLVM dialect agrees with the reference; 1 when a stage
    differs or a pass makes the result undefined; 2 when neither, and some stage (or every one)
    was not decided."""
    if report.first_bad_pass is not None or report.undefined_by is not None:
        return 1
    if undecided(report.passes) or not any(r.verdict in _AGREES for r in report.passes):
        return 2
    return 0


def summary_lines(report: Report) -> list[str]:
    """The lines under a launch's stages, the pass first, in the words of the demo.

    The pass is ``changed_by`` (its output is the first to disagree with the reference), or the
    ``culprit`` when the reference is a device that agrees with the IR only after it. The stage
    named next (``first_bad_pass``) is the first dump that differs from the reference: the input
    of some pass, not the pass to blame. "Every stage agrees" is said only when each of them ran
    and agreed; the ones that were not decided are counted on the last line. A pass that adds reads
    is named also when every result agrees: on other inputs the address may not be there."""
    open_stages = undecided(report.passes)
    meaning = report.changed_by if report.changed_by is not None else report.culprit
    if meaning is not None:
        lines = [f"first pass that changes the meaning: {meaning}"]
    elif report.first_bad_pass is not None:
        lines = ["no pass is named: every stage that was decided differs, the first one too"]
    elif report.undefined_by is not None:
        lines = []
    elif exit_code(report) == 0:
        lines = ["no pass changes the meaning: every stage agrees with the reference"]
    elif any(r.verdict in _AGREES for r in report.passes):
        lines = ["no verdict: some stages were not decided, the others agree with the reference"]
    else:
        lines = ["no verdict: no stage was decided"]
    if report.undefined_by is not None:
        lines.append(f"first pass that makes the result undefined: {report.undefined_by}")
    if report.reads_by is not None:
        extra = next(r.extra_reads for r in report.passes if r.extra_reads)
        lines.append(
            f"first pass that reads memory the source does not: {report.reads_by} ({extra} bytes)"
        )
    lines.append(f"first stage whose input differs: {report.first_bad_pass or 'none'}")
    if report.culprit is not None:
        lines.append(f"culprit: {report.culprit} (the device agrees with the IR only after it)")
    if open_stages:
        total = sum(not _is_past_lowering(r) for r in report.passes)
        kinds = collections.Counter(r.verdict for r in open_stages)
        counts = ", ".join(f"{n} {verdict}" for verdict, n in kinds.items())
        lines.append(
            f"not decided: {len(open_stages)} of {total} stages ({counts}), "
            f"the first is {open_stages[0].pass_name}"
        )
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("program", type=Path)
    ap.add_argument("--triton-opt", default=None)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    ap.add_argument("--cc", type=int, default=harness.DEFAULT_CC)
    ap.add_argument("--json", type=Path, default=None, help="write the reports here")
    args = ap.parse_args()

    try:
        records = harness.capture_launches(args.program, args.device, args.cc)
    except Exception as e:  # 1 is a verdict on a pass, and there is none here
        traceback.print_exc()
        why = (str(e).strip() or repr(e)).splitlines()[-1]
        print(f"no verdict: the launches were not captured: {why[:300]}")
        return 2
    if not records:
        print("no launches captured")
        return 2

    codes: list[int] = []
    launches: list[dict[str, Any]] = []
    for record in records:
        try:
            report = validate(
                args.program, record, device=args.device, triton_opt=args.triton_opt, cc=args.cc
            )
        except Exception as e:
            traceback.print_exc()
            failed = PassResult("the launch", "error", -1, [], f"not validated: {e!r}"[:400])
            report = report_of([failed], args.program.name, record.fn_name)
        print(f"=== launch {record.launch_id} ({record.fn_name}) ===")
        for r in report.passes:
            extra = f" extra_reads={r.extra_reads}" if r.extra_reads else ""
            print(f"  {r.verdict:<12} n_diff={r.n_diff:<4} {r.pass_name}  {r.message}{extra}")
        for line in summary_lines(report):
            print(f"  {line}")
        codes.append(exit_code(report))
        launches.append(
            {
                "launch_id": record.launch_id,
                "fn_name": record.fn_name,
                "passes": [dataclasses.asdict(r) for r in report.passes],
                "first_bad_pass": report.first_bad_pass,
                "changed_by": report.changed_by,
                "culprit": report.culprit,
                "undefined_by": report.undefined_by,
                "reads_by": report.reads_by,
                "kernel": report.kernel,
            }
        )
    if args.json is not None:
        report_text = json.dumps({"program": args.program.name, "launches": launches}, indent=1)
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(report_text)
        except OSError as e:
            print(f"the reports were not written: {e}")
            return 2
    return 1 if 1 in codes else max(codes)


if __name__ == "__main__":
    sys.exit(main())
