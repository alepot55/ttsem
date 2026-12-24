"""``python -m ttsem``: what the package can do, and which module does it."""

from __future__ import annotations

import sys

from ttsem import __version__

USAGE = f"""ttsem {__version__} - an executable semantics of Triton's TTIR and TTGIR.

The package is a library first; every entry point below is a module you run with `-m`.
After a pip install, the `ttsem` command is the same as `python -m ttsem`.

  python -m ttsem demo [--live]
      The whole idea on one real bug (triton#11519): replay the committed recording of a
      per-pass validation, or, with --live and the Triton wheel, redo it here. No GPU.

  python -m ttsem demo --torch
      Races in the kernels torch.compile generates (pytorch#197829, #198033), found by
      running Inductor's Triton code under the semantics. Needs torch; no GPU.

  python -m ttsem judge TASK.py ANSWER.py [--json] [--rule kernelbench|v3]
  python -m ttsem judge --manifest M.jsonl --out DIR [--jobs N]
      A KernelBench answer written with Triton, judged by KernelBench's own correctness
      rule with every launch executed by the semantics: verified, wrong, unsafe (with the
      kernel's line), no_kernel (no Triton kernel launched), error, too_slow or not_judged.
      Each answer runs in its own bwrap sandbox. Needs torch and Triton; no GPU.
      With --tritonbench, a TritonBench answer against its task's reference, by value.

  python -m ttsem.validate PROGRAM.py [--device cpu|cuda] [--json OUT]
      Compile each launch of PROGRAM.py with the dump on and run every pass's input
      through the semantics. Names the first pass whose output the semantics reads
      differently from the device. Exits 0 only if every stage before the LLVM dialect
      agrees; 1 if one differs or a pass makes the result undefined; 2 if some stage
      was not decided. Needs Triton.

  python -m ttsem.minimize PROGRAM.py [--stage PASS] [--out small.mlir]
      Shrink that module to the smallest one on which the pass still changes the meaning.

  python -m ttsem.sanitize pytest [PYTEST ARGS] | SCRIPT.py
      Run a test suite or a script written for a GPU on a machine without one: every
      launch is executed by the semantics, and an out-of-bounds access, a race between
      program instances or an operation with an undefined result fails the test with the
      kernel's own line.

  python -m ttsem.races MODULE.generic.mlir [--strip-barriers]
      Shared-memory races between the warps of a CTA, from one execution of the module.
      Needs no Triton and no GPU.

  python -m ttsem.check_fixtures [--dir DIR] [--pattern GLOB]
      Level-2 layout checks over a directory of generic-form TTGIR dumps. No Triton.

  python -m ttsem.bot summary RUN/ | diff PREVIOUS/ CURRENT/
      Bookkeeping over the JSONL a validated test run writes.

  pytest -p ttsem.pytest_ttsem ...            validate every launch of a test run
  python -m ttsem.inductor_trace --out DIR SCRIPT.py
                                              the same for torch.compile's kernels
  python -m ttsem.validate_corpus --programs DIR --results OUT
  python -m ttsem.pass_stress --programs DIR  which passes a corpus actually wakes
  python -m ttsem.dump_corpus --programs DIR --out DIR

In Python:

  from ttsem import parse, Interp, Memory        # level 1, numpy only
  from ttsem import check_module                 # level 2, layouts
  from ttsem import detect                       # level 3, races
  from ttsem import validate_stages, culprit_of  # validate_stages needs Triton, culprit_of does not
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "demo":
        from ttsem.demo import main as demo_main

        return demo_main(argv[1:])
    if argv and argv[0] == "judge":
        from ttsem.judge import main as judge_main

        return judge_main(argv[1:])
    if argv and argv[0] in ("-h", "--help"):
        sys.stdout.write(USAGE)
        return 0
    if argv:
        sys.stderr.write(f"unknown command {argv[0]!r}\n\n")
        sys.stderr.write(USAGE)
        return 2
    sys.stdout.write(USAGE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
