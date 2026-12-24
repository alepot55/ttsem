"""The corpus driver keeps the runners' failures instead of counting them silently."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ttsem import validate_corpus


def test_a_failed_runner_is_kept_with_its_last_stderr_line() -> None:
    reports = [
        {
            "program": "ok.py",
            "launches": [
                {
                    "passes": [{"pass_name": "Before A: a", "verdict": "match"}],
                    "first_bad_pass": None,
                }
            ],
        },
        {
            "program": "oom.py",
            "error": (
                "Traceback (most recent call last):\n  ...\n"
                "torch.AcceleratorError: CUDA error: out of memory\n"
            ),
        },
        {"program": "slow.py", "error": "timeout"},
    ]
    summary = validate_corpus.summarize(reports)
    assert summary["programs"] == 3
    assert summary["errors"] == 2
    assert summary["per_pass"] == {"Before A: a": {"match": 1}}
    assert summary["error_programs"] == {
        "oom.py": "torch.AcceleratorError: CUDA error: out of memory",
        "slow.py": "timeout",
    }


def test_an_empty_message_still_names_the_program() -> None:
    summary = validate_corpus.summarize([{"program": "p.py", "error": ""}])
    assert summary["error_programs"] == {"p.py": "unknown error"}


@pytest.mark.parametrize("code", [0, 1, 2])
def test_a_report_is_read_whatever_the_exit_code_of_its_verdict(
    code: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A program with a stage that differs exits 1: it was counted as an error, and the stage was
    missing from the summary."""
    report = {"program": "p.py", "launches": [{"passes": [], "first_bad_pass": "Before A: a"}]}

    def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(report))
        return subprocess.CompletedProcess(cmd, code, "", "")

    monkeypatch.setattr(validate_corpus.subprocess, "run", run)
    read = validate_corpus._one(Path("p.py"), tmp_path, "cpu", None, 90)
    assert read == report
    assert validate_corpus.summarize([read])["first_bad_pass"] == {"Before A: a": 1}


def test_a_failed_run_does_not_read_the_report_of_an_earlier_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "p.json").write_text(json.dumps({"program": "p.py", "launches": []}))
    failed = subprocess.CompletedProcess([], 1, "", "ValueError: no")
    monkeypatch.setattr(validate_corpus.subprocess, "run", lambda *_, **__: failed)
    read = validate_corpus._one(Path("p.py"), tmp_path, "cpu", None, 90)
    assert read == {"program": "p.py", "error": "ValueError: no"}
