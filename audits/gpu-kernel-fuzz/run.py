"""One tool on gpu-kernel-fuzz cases: a report it filed, or random cases of one of its targets.

    python run.py ttsem|gkf PROJECTS report 88 [--dim D=16]
    python run.py ttsem|gkf PROJECTS random vllm awq_gemm 5

PROJECTS is the `projects` folder of a gpu-kernel-fuzz clone. Prints one JSON line per case. The
random cases depend only on the project and target names, so the two tools get the same ones.
Linux only: a case is stopped after 25 seconds (120 for a report) with an alarm.
"""

from __future__ import annotations

import json
import os
import random
import signal
import sys
from pathlib import Path

GUARD = 1 << 20


class Timeout(Exception):
    pass


def alarm(*_):
    raise Timeout


def parse(args: list[str]):
    if len(args) < 4 or args[0] not in ("ttsem", "gkf") or args[2] not in ("report", "random"):
        sys.exit(__doc__)
    return args[0], Path(args[1]), args[2], args[3:]


def guarded(x):
    """The same tensor inside a storage with GUARD spare elements on both sides, so that an access
    outside it does not land in another tensor: the source interpreter works on real addresses."""
    import torch

    n = x.untyped_storage().nbytes() // x.element_size()
    wide = torch.zeros(n + 2 * GUARD, dtype=x.dtype)
    wide[GUARD : GUARD + n] = torch.empty(0, dtype=x.dtype).set_(x.untyped_storage())
    return wide.as_strided(x.shape, x.stride(), GUARD + x.storage_offset())


def install_memcheck():
    """gpu-kernel-fuzz's checker on Triton 3.8.0, which is older than the one it is written for.

    Masked loads and stores pass (cache_modifier, eviction_policy) where the checker takes one
    argument, and 3.8.0 does not visit the value of an assignment, where the checker rewrites
    `a and b` on tensors."""
    from gpu_kernel_fuzz import memcheck
    from triton.runtime import interpreter

    builder = interpreter.InterpreterBuilder
    load, store = builder.create_masked_load, builder.create_masked_store
    builder.create_masked_load = lambda s, p, m, o, c, v: load(s, p, m, o, c[0], c[1], v)
    builder.create_masked_store = lambda s, p, x, m, c: store(s, p, x, m, c[0], c[1])
    memcheck.install()
    load2, store2 = builder.create_masked_load, builder.create_masked_store
    builder.create_masked_load = lambda s, p, m, o, a, b, v: load2(s, p, m, o, (a, b), v)
    builder.create_masked_store = lambda s, p, x, m, a, b: store2(s, p, x, m, (a, b))

    transformer = interpreter.ASTTransformer
    visit = transformer.visit_Assign

    def visit_assign(self, node):
        node.value = self.visit(node.value)
        return visit(self, node)

    transformer.visit_Assign = visit_assign
    return memcheck


def fill_gemlite_table() -> None:
    """gemlite builds its fp4 table on each CUDA device; without one the list is empty."""
    import gemlite.triton_kernels.gemv_kernels as gemv
    import torch

    values = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]

    class Table(list):
        def __getitem__(self, key):
            return list.__getitem__(self, 0 if key is None else key)

    gemv.fp4_mapping = Table(list(gemv.fp4_mapping) or [torch.tensor(values, dtype=torch.int8)])


def load_target(projects: Path, project: str, name: str):
    from gpu_kernel_fuzz.project import load_project

    found = load_project(str(projects / project)).targets
    return next(t for t in found if t.name == name)


def random_cases(target, project: str, n: int):
    from gpu_kernel_fuzz.generate import sample_case

    rng = random.Random(f"2027-01-01/{project}/{target.name}")
    target.max_numel = min(target.max_numel, 1 << 16)
    cases = []
    while len(cases) < n:
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        try:
            case = sample_case(target, rng)
        except Timeout:
            continue  # the size loop cannot always fit the budget
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if project in ("vllm", "sglang") and case.dims.get("D", 16) < 16:
            case.dims["D"] = 16  # Triton 3.8.0 refuses tl.dot below 16
        cases.append(case)
    return cases


def run_gkf(memcheck, target, case):
    from gpu_kernel_fuzz import tuning
    from gpu_kernel_fuzz.case import build_inputs

    inputs = {k: guarded(v) for k, v in build_inputs(target, case, "cpu").items()}
    error = None
    with memcheck.watch() as found, tuning.case_tuning(case.tune):
        try:
            target.kernel(**inputs, **case.params)
        except Timeout:
            raise
        except Exception as exc:
            error = exc
    kinds = "+".join(sorted({f.kind for f in found}))
    return kinds or ("error" if error else "clean"), str([f.detail for f in found][:2] or error)


def run_ttsem(target, case):
    from gpu_kernel_fuzz import tuning
    from gpu_kernel_fuzz.case import build_inputs
    from triton.compiler.errors import CompilationError

    from ttsem import sanitize

    with sanitize.session() as session, tuning.case_tuning(case.tune):
        inputs = build_inputs(target, case, "cpu")
        try:
            target.kernel(**inputs, **case.params)
        except sanitize.KernelFault as exc:
            return exc.fault.kind, str(exc)
        except sanitize.Unjudged as exc:
            return "unjudged", str(exc)
        except CompilationError as exc:
            return "no_compile", str(exc)[-250:]
        return ("races_unchecked" if session.races_unchecked else "clean"), ""


def main() -> int:
    tool, projects, what, rest = parse(sys.argv[1:])
    os.environ.pop("TRITON_INTERPRET", None)
    if tool == "gkf":
        os.environ["TRITON_INTERPRET"] = "1"
    else:
        os.environ["GEMS_VENDOR"] = "nvidia"  # FlagGems takes its backend from here, or the CPU
    signal.signal(signal.SIGALRM, alarm)

    from gpu_kernel_fuzz.case import Case

    from ttsem import sanitize

    limit = 25
    if what == "report":
        rows = json.loads((Path(__file__).parent / "reports.json").read_text())
        row = next(r for r in rows if r["report"] == int(rest[0]))
        if rest[1:2] == ["--dim"]:
            key, value = rest[2].split("=")
            row["case"]["dims"][key] = int(value)
        project, name, limit = row["project"], row["case"]["target"], 120
    else:
        project, name = rest[0], rest[1]

    memcheck = install_memcheck() if tool == "gkf" else None
    if tool == "gkf":
        target = load_target(projects, project, name)
    else:
        with sanitize.session():  # the libraries ask for a GPU when they are imported
            target = load_target(projects, project, name)
            if project == "gemlite":
                fill_gemlite_table()
    if what == "report":
        cases = [Case(**row["case"])]
    else:
        cases = random_cases(target, project, int(rest[2]))

    for k, case in enumerate(cases):
        signal.alarm(limit)
        try:
            verdict, detail = (
                run_gkf(memcheck, target, case) if memcheck else run_ttsem(target, case)
            )
        except Timeout:
            verdict, detail = "timeout", ""
        except Exception as exc:
            verdict, detail = "error", repr(exc)
        finally:
            signal.alarm(0)
        out = {"tool": tool, "project": project, "target": name, "case": k, "verdict": verdict}
        print(json.dumps(out | {"detail": detail[:400], "input": json.loads(case.to_json())}))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
