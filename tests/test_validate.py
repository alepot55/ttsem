"""The per-pass validator: stages it cannot read back, and the summary under a launch."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ttsem import validate


def test_an_unreadable_stage_is_classified_by_its_diagnostic() -> None:
    printer = validate._unreadable_stage(
        "triton-opt cannot re-read the module: <stage>:90:5: error: cannot name an operation "
        "with no results"
    )
    assert printer is not None and "11752" in printer
    nested = validate._unreadable_stage(
        "<stage>:37:5: error: 'ttg.warp_specialize.partitions' op region #0 ('partitionRegions')"
        " failed to verify constraint: region with at least 1 blocks"
    )
    assert nested is not None and "nested" in nested
    assert validate._unreadable_stage("something else entirely") is None


def _report(*verdicts: str) -> validate.Report:
    """The report `validate_stages` makes of stages `Before P0: p0`, `Before P1: p1`, ... with
    these verdicts; `llvm` is the entry that closes the list at the LLVM dialect."""
    results = [
        validate.PassResult(f"Before P{i}: p{i}", "unsupported", -1, ["<llvm dialect>"])
        if v == "llvm"
        else validate.PassResult(f"Before P{i}: p{i}", v, 3 if v == "mismatch" else 0, [])
        for i, v in enumerate(verdicts)
    ]
    return validate.report_of(results, "p.py", "k")


def test_the_summary_leads_with_the_pass_that_changes_the_meaning() -> None:
    """The source is the reference: P1's output is the first to disagree, so P1 leads; the first
    stage that differs is P2's input, named after it and not as the pass to blame."""
    lines = validate.summary_lines(_report("match", "match", "mismatch", "mismatch"))
    assert lines == [
        "first pass that changes the meaning: Before P1: p1",
        "first stage whose input differs: Before P2: p2",
    ]


def test_the_summary_names_the_culprit_when_the_device_is_the_wrong_one() -> None:
    """A device that ran a miscompiled kernel agrees with the IR only after the pass that broke
    it: that pass leads, and the first stage that differs is the very first one."""
    lines = validate.summary_lines(_report("mismatch", "mismatch", "match", "match"))
    assert lines[0] == "first pass that changes the meaning: Before P1: p1"
    assert lines[1] == "first stage whose input differs: Before P0: p0"
    assert lines[2].startswith("culprit: Before P1: p1")


def test_the_summary_when_no_pass_is_named() -> None:
    agree = _report("match", "approx", "match", "llvm")
    assert validate.summary_lines(agree) == [
        "no pass changes the meaning: every stage agrees with the reference",
        "first stage whose input differs: none",
    ]
    assert validate.exit_code(agree) == 0
    differ = _report("mismatch", "mismatch")
    assert validate.summary_lines(differ)[0].startswith("no pass is named")
    assert validate.exit_code(differ) == 1


@pytest.mark.parametrize("verdict", ["unsupported", "error"])
def test_an_undecided_stage_is_not_counted_as_agreeing(verdict: str) -> None:
    report = _report("match", verdict, "match", "llvm")
    assert validate.summary_lines(report) == [
        "no verdict: some stages were not decided, the others agree with the reference",
        "first stage whose input differs: none",
        f"not decided: 1 of 3 stages (1 {verdict}), the first is Before P1: p1",
    ]
    assert validate.exit_code(report) == 2


@pytest.mark.parametrize("verdicts", [(), ("llvm",), ("poison", "poison"), ("error", "llvm")])
def test_with_no_stage_decided_there_is_no_verdict(verdicts: tuple[str, ...]) -> None:
    """A source that is undefined from the first stage is among them: no pass is to blame."""
    report = _report(*verdicts)
    assert validate.summary_lines(report)[0] == "no verdict: no stage was decided"
    assert validate.exit_code(report) == 2


def test_the_summary_names_the_pass_that_makes_the_result_undefined() -> None:
    """triton#11407: the stages agree up to the pipeliner's input, and its output divides by
    zero on a trip the source never takes."""
    report = _report("match", "match", "poison", "poison", "llvm")
    assert report.undefined_by == "Before P1: p1"
    assert validate.summary_lines(report) == [
        "first pass that makes the result undefined: Before P1: p1",
        "first stage whose input differs: none",
        "not decided: 2 of 4 stages (2 poison), the first is Before P2: p2",
    ]
    assert validate.exit_code(report) == 1


def test_a_changed_meaning_leads_and_the_undecided_stages_are_still_counted() -> None:
    lines = validate.summary_lines(_report("match", "mismatch", "poison"))
    assert lines[0] == "first pass that changes the meaning: Before P0: p0"
    assert lines[1] == "first pass that makes the result undefined: Before P1: p1"
    assert lines[-1].startswith("not decided: 1 of 3 stages")


STAGE = """// -----// IR Dump Before P: p ('builtin.module' operation) //----- //
module {
}
"""


@pytest.mark.parametrize(
    ("dump", "agreeing"),
    [
        ("[_compile_runner] compile failed: ValueError('no such op')\n", 0),
        (STAGE + "[_compile_runner] compile failed: ValueError('no such op')\n", 1),
    ],
)
def test_a_compile_that_stops_early_is_not_a_pipeline_that_agrees(
    dump: str, agreeing: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stages(record: object, modules: list, triton_opt: object, name: str) -> validate.Report:
        return validate.report_of([validate.PassResult(n, "match", 0, []) for n, _ in modules])

    monkeypatch.setattr(validate, "capture_dump", lambda *_, **__: dump)
    monkeypatch.setattr(validate, "validate_stages", stages)
    report = validate.validate(Path("p.py"), SimpleNamespace(fn_name="k", launch_id=0))  # type: ignore[arg-type]
    assert [r.verdict for r in report.passes] == ["match"] * agreeing + ["error"]
    assert "ValueError('no such op')" in report.passes[-1].message
    assert validate.exit_code(report) == 2


def test_a_compile_that_fails_past_the_llvm_dialect_is_not_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dump = STAGE + "[_compile_runner] compile failed: PTXASError('fatal')\n"
    monkeypatch.setattr(validate, "capture_dump", lambda *_, **__: dump)
    monkeypatch.setattr(validate, "validate_stages", lambda *_: _report("match", "llvm"))
    report = validate.validate(Path("p.py"), SimpleNamespace(fn_name="k", launch_id=0))  # type: ignore[arg-type]
    assert report.passes[-1].message.startswith("the compile stopped after the LLVM dialect")
    assert "PTXASError('fatal')" in report.passes[-1].message
    assert validate.exit_code(report) == 2


@pytest.mark.parametrize(
    ("launches", "code"),
    [
        ([("match", "llvm")], 0),
        ([("match", "llvm"), ("error", "llvm")], 2),
        ([("error", "llvm"), ("match", "mismatch"), ("match", "llvm")], 1),
        ([("match", "poison", "llvm")], 1),
        ([], 2),
    ],
)
def test_the_exit_code_of_the_command_is_that_of_its_worst_launch(
    launches: list[tuple[str, ...]],
    code: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    reports = [_report(*verdicts) for verdicts in launches]
    records = [SimpleNamespace(launch_id=i, fn_name="k") for i in range(len(reports))]
    monkeypatch.setattr(validate.harness, "capture_launches", lambda *_: records)
    monkeypatch.setattr(validate, "validate", lambda _, record, **__: reports[record.launch_id])
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["validate", "p.py", "--json", str(out)])
    assert validate.main() == code
    if launches:
        written = [launch["undefined_by"] for launch in json.loads(out.read_text())["launches"]]
        assert written == [r.undefined_by for r in reports]


def test_a_failure_of_the_validator_is_not_a_verdict_on_a_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Python exits 1 on a traceback, and 1 is what a stage that differs gives."""
    records = [SimpleNamespace(launch_id=i, fn_name="k") for i in range(2)]

    def judge(_: Path, record: SimpleNamespace, **__: object) -> validate.Report:
        if record.launch_id == 0:
            raise TimeoutError("too long")
        return _report("match", "llvm")

    monkeypatch.setattr(validate.harness, "capture_launches", lambda *_: records)
    monkeypatch.setattr(validate, "validate", judge)
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["validate", "p.py", "--json", str(out)])
    assert validate.main() == 2
    first, second = json.loads(out.read_text())["launches"]
    assert first["passes"][0]["verdict"] == "error"
    assert "too long" in first["passes"][0]["message"]
    assert second["passes"][0]["verdict"] == "match"

    def refuse(*_: object) -> None:
        raise RuntimeError("the reference failed:\nTraceback\nValueError: no such file")

    monkeypatch.setattr(validate.harness, "capture_launches", refuse)
    capsys.readouterr()
    assert validate.main() == 2
    assert capsys.readouterr().out == (
        "no verdict: the launches were not captured: ValueError: no such file\n"
    )


def test_the_json_names_the_pass_the_summary_leads_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    record = SimpleNamespace(launch_id=0, fn_name="k")
    monkeypatch.setattr(validate.harness, "capture_launches", lambda *_: [record])
    monkeypatch.setattr(validate, "validate", lambda *_, **__: _report("match", "mismatch"))
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["validate", "p.py", "--json", str(out)])
    assert validate.main() == 1
    assert json.loads(out.read_text())["launches"][0]["changed_by"] == "Before P0: p0"
    monkeypatch.setattr(sys, "argv", ["validate", "p.py", "--json", str(tmp_path)])
    assert validate.main() == 2  # a directory: no report, and no verdict either


def test_the_command_reports_the_undefined_division_of_the_pipeliner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """triton#11407 end to end, on the Triton 3.8.0 wheel: 30 stages after the pipeliner's
    second step are `poison`, and the command said that every stage agrees and exited 0."""
    pytest.importorskip("triton")
    program = Path(__file__).resolve().parents[1] / "examples" / "e2_repro.py"
    monkeypatch.setattr(sys, "argv", ["validate", str(program)])
    assert validate.main() == 1
    out = capsys.readouterr().out
    assert "every stage agrees" not in out
    assert "first pass that makes the result undefined: Before TritonGPUPipeline" in out


def test_a_pass_that_only_adds_reads_is_named() -> None:
    report = _report("match", "match", "match", "llvm")
    report.passes[2].extra_reads = 4
    report = validate.report_of(report.passes)
    assert report.reads_by == "Before P1: p1"
    assert (
        "first pass that reads memory the source does not: Before P1: p1 (4 bytes)"
        in validate.summary_lines(report)
    )
    assert validate.exit_code(report) == 0


def test_the_command_names_the_pass_that_hoists_a_load(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """triton#11601 end to end: the outputs agree at every stage, so only the reads tell."""
    pytest.importorskip("triton")
    program = Path(__file__).resolve().parents[1] / "examples" / "e11601_repro.py"
    monkeypatch.setattr(sys, "argv", ["validate", str(program)])
    assert validate.main() == 0
    out = capsys.readouterr().out
    assert "the source does not: Before TritonGPUFuseNestedLoops" in out


KERNELS = """
import torch
import triton
import triton.language as tl


@triton.jit
def shift(p, out, C: tl.constexpr, B: tl.constexpr):
    o = tl.arange(0, B)
    tl.store(out + o, tl.load(p + o) + C)


@triton.jit
def divide(p, out, n, B: tl.constexpr):
    o = tl.arange(0, B)
    tl.store(out + o, tl.load(p + o) // n)
"""

LAUNCHES = """
def main():
    p = torch.arange(64, dtype=torch.int32)
    out = torch.zeros(64, dtype=torch.int32)
    shift[(1,)](p, out, C=1, B=64)
    shift[(1,)](p, out, C=2, B=64)
    divide[(1,)](p, out, DIVISOR, B=64)
"""


@pytest.mark.parametrize(("divisor", "last", "code"), [(3, "match", 0), (0, "poison", 2)])
def test_every_launch_is_validated_on_its_own_stages(
    divisor: int,
    last: str,
    code: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The stages of the first launch were used for the others too: the second differed from its
    own reference, and the third stopped at its arguments."""
    pytest.importorskip("triton")
    program, out = tmp_path / "p.py", tmp_path / "out.json"
    program.write_text(KERNELS + LAUNCHES.replace("DIVISOR", str(divisor)))
    monkeypatch.setattr(sys, "argv", ["validate", str(program), "--json", str(out)])
    assert validate.main() == code
    launches = json.loads(out.read_text())["launches"]
    verdicts = [{row["verdict"] for row in launch["passes"][:-1]} for launch in launches]
    assert verdicts == [{"match"}, {"match"}, {last}]


def _validate_program(
    body: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[int, list[set[str]]]:
    """The exit code on `KERNELS` followed by `body`, and the verdicts of each launch."""
    pytest.importorskip("triton")
    program, out = tmp_path / "p.py", tmp_path / "out.json"
    program.write_text(KERNELS + body)
    monkeypatch.setattr(sys, "argv", ["validate", str(program), "--json", str(out)])
    code = validate.main()
    launches = json.loads(out.read_text())["launches"] if out.exists() else []
    return code, [{row["verdict"] for row in launch["passes"][:-1]} for launch in launches]


READS_A_RESULT = """
def main():
    p = torch.arange(64, dtype=torch.int32)
    out = torch.zeros(64, dtype=torch.int32)
    shift[(1,)](p, out, C=1, B=64)
    if out[0] == 1:  # what the launch wrote
        divide[(1,)](p, out, DIVISOR, B=64)
    else:
        shift[(1,)](p, out, C=2, B=64)
"""


@pytest.mark.parametrize(
    ("divisor", "last", "code"), [("int(out[2])", "match", 0), ("int(out[0]) - 1", "poison", 2)]
)
def test_a_program_that_reads_a_result_is_validated_on_the_launches_it_makes(
    divisor: str, last: str, code: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nothing is launched while the stages are captured without a GPU, so the program saw zeros
    and took the other branch: the stages of `shift` were judged in place of those of `divide`."""
    body = READS_A_RESULT.replace("DIVISOR", divisor)
    assert _validate_program(body, monkeypatch, tmp_path) == (code, [{"match"}, {last}])


def test_a_program_that_launches_something_else_the_second_time_has_no_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = """
import os

def main():
    p = torch.arange(64, dtype=torch.int32)
    divide[(1,)](p, torch.zeros_like(p), os.getpid(), B=64)
"""
    assert _validate_program(body, monkeypatch, tmp_path) == (2, [])
    assert "launch 0 (`divide`) has other arguments in the compile pass: n" in (
        capsys.readouterr().out
    )


def test_a_grid_that_is_a_function_and_a_main_that_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = """
def main():
    p = torch.arange(64, dtype=torch.int32)
    shift[lambda meta: (p.numel() // meta["B"],)](p, torch.zeros_like(p), C=1, B=64)
    raise SystemExit(STATUS)
"""
    ok = _validate_program(body.replace("STATUS", "0"), monkeypatch, tmp_path)
    assert ok == (0, [{"match"}])
    (tmp_path / "out.json").unlink()
    assert _validate_program(body.replace("STATUS", "3"), monkeypatch, tmp_path) == (2, [])


def test_a_launch_that_fails_and_is_caught_by_the_program_is_not_left_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The interpreter has no inline assembly. The launch had no record, the compile pass met it
    and raised, the program caught that too, and what was left agreed."""
    body = """
@triton.jit
def asm(p, out, B: tl.constexpr):
    o = tl.arange(0, B)
    x = tl.inline_asm_elementwise(
        "add.s32 $0, $1, 7;", "=r,r", [tl.load(p + o)], dtype=tl.int32, is_pure=True, pack=1
    )
    tl.store(out + o, x)


def main():
    p = torch.arange(64, dtype=torch.int32)
    try:
        asm[(1,)](p, torch.zeros_like(p), B=64)
    except Exception:
        pass
    shift[(1,)](p, torch.zeros_like(p), C=1, B=64)
"""
    assert _validate_program(body, monkeypatch, tmp_path) == (2, [])
    assert "a launch failed and the program went on" in capsys.readouterr().out


def test_a_read_only_input_the_end_of_a_storage_and_a_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """What a launch can be given besides tensors to write and numbers: writing an input back
    crashed on read-only memory, the end of a storage moved with it, a default was left out."""
    np.arange(64, dtype=np.int32).tofile(tmp_path / "input.bin")
    body = """
import numpy as np


@triton.jit
def add(p, end, out, B: tl.constexpr, n=3):
    o = tl.arange(0, B)
    tl.store(out + o, tl.load(p + o) + n + (end != 0))


def main():
    p = torch.from_numpy(np.memmap("INPUT", dtype=np.int32, mode="r"))
    add[(1,)](p, p.data_ptr() + 4 * p.numel(), torch.zeros_like(p), B=64)
""".replace("INPUT", str(tmp_path / "input.bin"))
    assert _validate_program(body, monkeypatch, tmp_path) == (0, [{"match"}])


def test_a_tuner_that_fails_before_it_launches_is_not_left_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`triton.autotune` asks for a GPU to time its launches: with none, it makes none."""
    body = """
tuned = triton.autotune(configs=[triton.Config({"C": 1}), triton.Config({"C": 2})], key=[])(shift)


def main():
    p = torch.arange(64, dtype=torch.int32)
    try:
        tuned[(1,)](p, torch.zeros_like(p), B=64)
    except Exception:
        pass
    shift[(1,)](p, torch.zeros_like(p), C=1, B=64)
"""
    assert _validate_program(body, monkeypatch, tmp_path) == (2, [])
    assert "a launch failed and the program went on" in capsys.readouterr().out


def test_arguments_that_only_the_program_can_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A function and a class of the program do not survive the trip to the other process."""
    body = """
from typing import NamedTuple


class Shape(NamedTuple):
    m: int
    n: int


@triton.jit
def twice(x):
    return x * 2


@triton.jit
def apply(p, out, shape, B: tl.constexpr, F: tl.constexpr = twice):
    o = tl.arange(0, B)
    tl.store(out + o, F(tl.load(p + o)) + shape.n)


def main():
    p = torch.arange(64, dtype=torch.int32)
    apply[(1,)](p, torch.zeros_like(p), Shape(8, 5), B=64)
"""
    assert _validate_program(body, monkeypatch, tmp_path) == (0, [{"match"}])


def test_the_stages_are_those_of_the_options_the_launch_is_compiled_with(tmp_path: Path) -> None:
    """`debug=True` is an attribute of the kernel, added when it is launched: without it the
    device asserts were missing from the stages."""
    pytest.importorskip("triton")
    program = tmp_path / "p.py"
    program.write_text("""
import torch
import triton
import triton.language as tl


@triton.jit(debug=True)
def checked(p, B: tl.constexpr):
    o = tl.arange(0, B)
    tl.device_assert(tl.load(p + o) >= 0, "negative")


def main():
    checked[(1,)](torch.arange(64, dtype=torch.int32), B=64)
""")
    stages = validate.split_dump(validate.capture_dump(program, "cpu", launch=0))
    assert "tt.assert" in stages[0][1]
