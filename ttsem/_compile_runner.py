"""Subprocess entry point for ``validate.py``'s ``MLIR_ENABLE_DUMP`` capture without a GPU.

Installs the fake CUDA driver (:func:`ttsem.harness._install_fake_driver`) and
replaces ``JITFunction.run`` so every launch is compiled for that fake target -- which is what
actually produces the ``MLIR_ENABLE_DUMP`` pass-by-pass text on stderr, the whole point of
running this -- and never executed: there is no GPU here to launch a real kernel on.

With ``--launch N`` only the N-th launch is dumped, so that a program of several launches gives
the stages of the one that is validated. On ``--device cuda`` the launches are real, and the N-th is
compiled once more, with the dump on, after it ran. ``--replay FILE`` holds the launches of the pass
that made the reference (``LaunchRecord.seen``): the N-th must be the same one here, and on
``--device cpu`` their outputs are written back, so that the program makes the same launches.

Not meant to be imported: run as ``python -m ttsem._compile_runner PROGRAM.py --cc CC``.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Any

from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import JITFunction

from ttsem import harness


def _compile(fn: JITFunction, args: tuple[Any, ...], kwargs: Any, target: GPUTarget) -> None:
    options = dict(kwargs)  # with the two options `JITFunction.run` adds to those of the launch
    options["debug"] = kwargs.get("debug", fn.debug) or knobs.runtime.debug
    options["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    try:
        harness._compile_asm(fn, args, options, target)
    except Exception as e:  # the dump on stderr is what matters, not this return value
        print(f"[_compile_runner] compile failed: {e!r}", file=sys.stderr)


def _install(target: GPUTarget) -> None:
    def run(self: JITFunction, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        if not warmup:
            _compile(self, args, kwargs, target)
        return None

    JITFunction.run = run


def _install_one(
    launch: int, device: str, cc: int, launches: list[Any] | None, failures: list[Exception]
) -> None:
    """Dump the compile of launch number ``launch`` and of no other, counted as
    :func:`harness.capture_launches` counts them."""
    orig_run = JITFunction.run
    os.environ.pop("MLIR_ENABLE_DUMP", None)
    real = device == "cuda"
    seen = 0

    def run(self: JITFunction, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        nonlocal seen
        if warmup:
            return orig_run(self, *args, grid=grid, warmup=True, **kwargs) if real else None
        result = None
        with harness._noted(failures):
            if real:
                result = orig_run(self, *args, grid=grid, warmup=False, **kwargs)
                if launches is not None and seen == launch:
                    harness._same_launch(launches[seen], seen, self, args, kwargs)
            elif launches is not None:
                harness.replay(launches, seen, self, args, kwargs)
        if seen == launch:
            dump = {"MLIR_ENABLE_DUMP": "1", "TRITON_ALWAYS_COMPILE": "1"}
            os.environ.update(dump)
            _compile(self, args, kwargs, harness.target_for(device, cc))
            for key in dump:
                del os.environ[key]
        seen += 1
        return result

    JITFunction.run = run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("program", type=Path)
    ap.add_argument("--cc", type=int, default=harness.DEFAULT_CC)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--launch", type=int, default=None, help="dump this launch only, from 0")
    ap.add_argument("--replay", type=Path, default=None, help="the interpreter's launches")
    ap.add_argument(
        "--generic",
        action="store_true",
        help="switch the wheel's printer to the generic form, so the dump needs no triton-opt",
    )
    args = ap.parse_args()

    if args.generic:
        from ttsem import mlir

        try:
            mlir.enable_generic_printing()
        except RuntimeError as exc:  # a source build hides the symbol: the dump comes pretty
            print(f"ttsem: {exc}", file=sys.stderr)
    if args.device == "cpu":
        harness._install_fake_driver(args.cc)
    failures: list[Exception] = []
    if args.launch is not None:
        launches = pickle.loads(args.replay.read_bytes()) if args.replay is not None else None
        _install_one(args.launch, args.device, args.cc, launches, failures)
    elif args.device == "cpu":
        _install(harness.target_for("cpu", args.cc))
    harness._run_to_end(args.program, args.device, failures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
