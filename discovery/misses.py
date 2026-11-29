# ruff: noqa: E501
"""The 16 validation cases that miss the oracle plan's test (|direct/oracle − 1| ≤ 10⁻⁶ at
u = 2⁻²⁴): for each, the gap at five units from 2⁻²⁴ to 2⁻⁴⁴, its slope against u, the implied
second-order coefficient, and the conditioning that explains it (night of 29-30 Nov, step 3).

The cases are rebuilt exactly as ``oracle.validate`` builds them (same seed, same draws in the same
order: the library's programs, then the attention with one shared exp, which come first in the
validation's loop), so they are the cases of ``results/o1/validation.json``.

    python -m discovery.misses      # results/o1/misses.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from discovery import fptable
from discovery import oracle as O

OUT = Path(__file__).resolve().parent / "results" / "o1"
UNITS = [2.0**-k for k in (24, 29, 34, 39, 44)]


def _units(u: float) -> dict[str, float]:
    return {"u": u, "ue": 4 * u, "ul": 5 * u, "ueE": 4 * u, "ueP": 4 * u, "ueR": 4 * u}


def conditioning(problem: str, args: tuple) -> dict[str, float]:
    """The quantity's conditioning: for the variance, Σx² / Σ(x − mean)² (the cancellation of the
    sum of squares); for the attention, Σ p|v| / |o| (the cancellation in the weighted mean)."""
    if problem == "variance":
        (x,) = args
        return {
            "sum_sq_over_centred": float(np.sum(x**2) / np.sum((x - x.mean()) ** 2)),
            "mean": float(x.mean()),
            "var": float(x.var()),
        }
    if problem == "attention":
        s, v = args
        p = np.exp(s - s.max())
        p /= p.sum()
        o = float(np.sum(p * v))
        return {"sum_p_abs_v_over_abs_o": float(np.sum(p * np.abs(v)) / abs(o)), "o": o}
    return {}


def main() -> int:
    rng = np.random.default_rng(0)
    cases = []
    for module, problem, _prog in fptable.library():
        prog = O.library(module)[1]
        model = O.ir_model(problem, prog)
        for n, b, tname, R in (
            (64, 8, "balanced", 30.0),
            (64, 8, "left", 4.0),
            (96, 16, "random", 1000.0),
        ):
            if problem == "variance":
                R = {30.0: 1000.0, 4.0: 5.0, 1000.0: 100.0}[R]
            args = O._rows(problem, n, R, rng)
            cuts = [(i, min(i + b, n)) for i in range(0, n, b)]
            nb = len(cuts)
            t = {
                "balanced": O.balanced_tree(nb),
                "left": O.left_tree(nb),
                "random": O.random_tree(nb, rng),
            }[tname]
            orc = O.oracle(model, *args, cuts=cuts, t=t)
            gaps = [
                O.direct(model, orc, _units(u), *args, cuts=cuts, t=t) / orc.value(_units(u)) - 1
                for u in UNITS
            ]
            cases.append((module, problem, n, b, tname, R, args, orc, gaps))
    for n, b, tname, R in (
        (64, 8, "balanced", 30.0),
        (64, 8, "left", 4.0),
        (96, 16, "random", 1000.0),
    ):
        s, v = O._rows("attention", n, R, rng)
        cuts = [(i, min(i + b, n)) for i in range(0, n, b)]
        nb = len(cuts)
        t = {
            "balanced": O.balanced_tree(nb),
            "left": O.left_tree(nb),
            "random": O.random_tree(nb, rng),
        }[tname]
        orc = O.oracle(O.attention_shared, s, v, cuts, t)
        gaps = [
            O.direct(O.attention_shared, orc, _units(u), s, v, cuts, t) / orc.value(_units(u)) - 1
            for u in UNITS
        ]
        cases.append(("attention-shared", "attention", n, b, tname, R, (s, v), orc, gaps))
    rows = []
    for module, problem, n, b, tname, R, args, orc, gaps in cases:
        g = np.abs(np.array(gaps))
        slope = (
            float(np.polyfit(np.log2(UNITS), np.log2(g), 1)[0]) if np.all(g > 0) else float("nan")
        )
        rows.append({
            "model": module, "problem": problem, "n": n, "block": b, "tree": tname, "R_or_level": R,
            "S": orc.S, "gap_by_u": {f"2^-{int(-math.log2(u))}": gg for u, gg in zip(UNITS, gaps, strict=True)},
            "slope_log_gap_vs_log_u": slope,
            "second_order_coefficient": abs(gaps[0]) / UNITS[0],
            "misses_1e-6_at_2^-24": abs(gaps[0]) > 1e-6,
            "conditioning": conditioning(problem, args),
        })  # fmt: skip
    miss = [r for r in rows if r["misses_1e-6_at_2^-24"]]
    out = {
        "what": "the validation's cases rebuilt; the gap |direct/oracle − 1| at u = 2^-24 … 2^-44 (ue = 4u, ul = 5u)",
        "cases": len(rows), "misses": len(miss),
        "misses_by_model": {m: sum(1 for r in miss if r["model"] == m) for m in sorted({r["model"] for r in miss})},
        "slopes_of_the_misses": [round(r["slope_log_gap_vs_log_u"], 4) for r in miss],
        "rows": rows,
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "misses.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(rows), "cases;", len(miss), "miss 1e-6 at 2^-24:", out["misses_by_model"])
    for r in miss:
        c = r["conditioning"]
        cond = c.get("sum_sq_over_centred") or c.get("sum_p_abs_v_over_abs_o")
        print(
            f"{r['model']:28s} n={r['n']:3d} b={r['block']:2d} {r['tree']:8s} R/level={r['R_or_level']:6.0f} gap24={r['gap_by_u']['2^-24']: .2e} gap44={r['gap_by_u']['2^-44']: .2e} slope={r['slope_log_gap_vs_log_u']:.3f} coef={r['second_order_coefficient']:9.1f} cond={cond:.3g}"
        )
    ok = [
        r
        for r in rows
        if not r["misses_1e-6_at_2^-24"] and r["problem"] in ("attention", "variance")
    ]
    for r in ok:
        c = r["conditioning"]
        cond = c.get("sum_sq_over_centred") or c.get("sum_p_abs_v_over_abs_o")
        print(
            f"   (passes) {r['model']:22s} {r['tree']:8s} R/level={r['R_or_level']:6.0f} gap24={r['gap_by_u']['2^-24']: .2e} slope={r['slope_log_gap_vs_log_u']:.3f} coef={r['second_order_coefficient']:8.1f} cond={cond:.3g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
