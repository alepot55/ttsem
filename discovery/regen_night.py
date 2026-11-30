# ruff: noqa: E501
"""Step 9 of the night of 29-30 Nov: every table the night wrote, regenerated from scratch into a
temporary folder with one command and compared with the committed files.

Each generator runs with its output folder redirected (its inputs, the FA4 sheet and the stored
datasets of ``results/o3``, are read where they are). A JSON file is compared value by value
(numbers to a relative 10⁻⁹), a Lean file byte for byte.

    python -m discovery.regen_night          # prints one line per file; exit 1 on a difference
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def _cmp(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys differ ({sorted(set(a) ^ set(b))[:4]})"]
        return [d for k in a for d in _cmp(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths {len(a)} != {len(b)}"]
        return [
            d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _cmp(x, y, f"{path}[{i}]")
        ]
    if (
        isinstance(a, bool)
        or isinstance(b, bool)
        or not isinstance(a, int | float)
        or not isinstance(b, int | float)
    ):
        return [] if a == b else [f"{path}: {str(a)[:40]} != {str(b)[:40]}"]
    if math.isnan(a) and math.isnan(b):
        return []
    if a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b)):
        return []
    return [f"{path}: {a!r} != {b!r}"]


def main() -> int:
    from discovery import (
        firstorder_att,
        kcheck,
        kclosed,
        kfold,
        kterms,
        misses,
        odisc_kc,
        welfordfo,
    )

    tmp = Path(tempfile.mkdtemp(prefix="regen-night-"))
    out = {"o1": tmp / "o1", "o2": tmp / "o2", "o3": tmp / "o3"}
    for d in out.values():
        d.mkdir()
    for f in ("attention-oracle.json", "welford-oracle.json"):  # inputs of odisc_kc's part 2
        shutil.copy(RES / "o3" / f, out["o3"] / f)
    misses.OUT = out["o1"]
    misses.main()
    firstorder_att.OUT = out["o2"]
    firstorder_att.main(["--statements", "--check"])
    kcheck.OUT = out["o2"]
    kcheck.main()
    kterms.OUT = out["o2"]
    kterms.main()
    welfordfo.OUT = out["o2"]
    welfordfo.main([])
    welfordfo.main(["--statements"])
    kclosed.OUT = out["o2"]
    kclosed.main()
    for kind, name in (("kernel-noE", "T23-kernel-noE-statements.lean"), ("kernel-variant", "T23-kernel-variant-statements.lean"),
                       ("kernel-tight", "T7-kernel-tight-statements.lean"), ("kernel-variant-tight", "T7-kernel-variant-tight-statements.lean"),
                       ("kernel-tightm", "T7-kernel-tightm-statements.lean"), ("kernel-variant-tightm", "T7-kernel-variant-tightm-statements.lean"),
        ("kernel-poly", "T23-kernel-poly-statements.lean")):  # fmt: skip
        fp, b = kfold.statement(kind)
        (out["o2"] / name).write_text(fp.statements(b), encoding="utf-8")
    odisc_kc.OUT = out["o3"]
    odisc_kc.main()
    bad = 0
    for sub, d in out.items():
        for f in sorted(d.iterdir()):
            if sub == "o3" and f.name in ("attention-oracle.json", "welford-oracle.json"):
                continue
            ref = RES / sub / f.name
            if not ref.exists():
                print(f"NEW      {sub}/{f.name} (not committed)")
                bad += 1
                continue
            if f.suffix == ".json":
                diffs = _cmp(
                    json.loads(f.read_text(encoding="utf-8")),
                    json.loads(ref.read_text(encoding="utf-8")),
                )
                same = not diffs
                note = "" if same else f"  {len(diffs)} values differ, e.g. {diffs[0]}"
            else:
                same = f.read_bytes() == ref.read_bytes()
                note = "" if same else "  bytes differ"
            print(f"{'SAME' if same else 'DIFFERS':8s} {sub}/{f.name}{note}")
            bad += 0 if same else 1
    print(f"regenerated in {tmp}; {bad} file(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
