"""Tightness by logit range: every proved bound with a logit range in it, at R = 4, 30, 100, 1000.

The review of PR 13 (28 Nov 2026) noted that the F1 files measure tightness only at small ranges
(R from 0.7 to 27 on the families of M1), while the bounds carry an R·u term. Here each row has
n = 4096 logits in [−R, 0], its maximum at 0 and its minimum at −R; five families, two seeds
each, then a climb on error / B from the worst start that keeps the range (`adversary.mutate`,
clipped back to [−R, 0]); every blocking and merge order of `fpbound.ratio` (and, for the
conditional policy, τ in {0, 2, 8} with right combs, `policyrun.ratio`). B is evaluated at each
run's own atoms; tightness is B / error at the run where error / B is largest.

The policy's bounds proved without subnormal results (F.η = F.ηe = 0) do not apply once
exp(−R) is below float32's normal range (R > 87.3): those cells are marked, not measured.
The variances are left out: their bounds carry the data's scale (Q, S2, M), not a logit range.

    python -m discovery.tightr            # writes results/m6/tightness-by-R.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from discovery import adversary, bound, fpbound, fptable, fsem, ir, policies, policyrun, problems

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUT = RESULTS / "m6" / "tightness-by-R.json"
RANGES = (4.0, 30.0, 100.0, 1000.0)
N = 4096
SEEDS = (0, 1)
CLIMB = 150
NORMAL_EXP = math.log(2.0**-126)  # below it, exp's float32 result is subnormal

FAMILIES = {
    "uniform": lambda rng, R: rng.uniform(-R, 0.0, N),
    "gauss": lambda rng, R: -R / 2 + R / 6 * rng.standard_normal(N),
    "top-heavy": lambda rng, R: -R * rng.beta(0.5, 4.0, N),
    "bottom-heavy": lambda rng, R: -R * (1.0 - rng.beta(0.5, 4.0, N)),
    "two-level": lambda rng, R: (
        np.where(rng.random(N) < 0.5, 0.0, -R) + 1e-2 * rng.standard_normal(N)
    ),
}


def pin(x: np.ndarray, R: float) -> np.ndarray:
    """The row in float32, inside [−R, 0], with its maximum at 0 and its minimum at −R."""
    F = fsem.FORMATS["float32"]
    x = np.clip(np.asarray(x, dtype=np.float64), -R, 0.0)
    x[0], x[1] = 0.0, -R
    return np.asarray(F.value(x), dtype=np.float64)


def _record_B(path: Path) -> str:
    rec = json.loads(path.read_text(encoding="utf-8"))
    return rec["proved"]["B"]


def bounds() -> list[dict]:
    """The proved bounds with a logit range: label, problem, program, B and the record."""
    lib = {m: (p, prog) for m, p, prog in fptable.library()}
    summary = json.loads((RESULTS / "m3" / "summary.json").read_text(encoding="utf-8"))
    out = []
    for module in ("SoftmaxOnline", "SoftmaxLse", "AttentionOnline"):
        p, prog = lib[module]
        out.append(
            {
                "label": module,
                "problem": p,
                "program": prog,
                "B": summary["programs"][module]["B"],
                "record": "m3/summary.json",
            }
        )
    certs = json.loads((RESULTS / "m5" / "certificates.json").read_text(encoding="utf-8"))
    for key, rec in json.loads(
        (RESULTS / "m5" / "elite-proofs.json").read_text(encoding="utf-8")
    ).items():
        if rec.get("proved"):
            out.append(
                {
                    "label": f"M5 elite {key[:8]} ({rec['name']})",
                    "problem": "softmax",
                    "program": ir.parse(certs[key]["text"]),
                    "B": rec["B"],
                    "record": "m5/elite-proofs.json",
                }
            )
    cond = policies.program("conditional")
    for label, rel, nounderflow in (
        (
            "conditional, no subnormal result",
            "m6/m4/SoftmaxConditional-fp-nounderflow-agent.json",
            True,
        ),
        (
            "conditional, no subnormal result (with the hint)",
            "m4/nounderflow/SoftmaxConditional-fp-nounderflow-agent.json",
            True,
        ),
        ("conditional, full (with the hint)", "m4/v4/SoftmaxConditional-fp-agent.json", False),
    ):
        out.append(
            {
                "label": label,
                "problem": "policy",
                "program": cond,
                "B": _record_B(RESULTS / rel),
                "record": rel,
                "nounderflow": nounderflow,
            }
        )
    return out


def _ratio(item: dict, b: bound.Bound, x: np.ndarray, rng) -> tuple[float, dict]:
    if item["problem"] == "policy":
        return policyrun.ratio(item["program"], b, x)
    if item["problem"] == "attention":
        v = np.random.default_rng(int(abs(x[2]) * 1e6) % 2**32).standard_normal(
            (x.size, problems.ATT_DIM)
        )
        el = {"s": x[:, None], "v": v}
    else:
        el = {"x": x[:, None]}
    return fpbound.ratio(item["problem"], item["program"], b, el, rng)


def at_range(item: dict, R: float, climb: int = CLIMB) -> dict:
    """The worst error / B found on rows of range R, and the spread of the errors seen."""
    if item.get("nounderflow") and -R < NORMAL_EXP:
        return {"R": R, "outside": "exp(−R) is subnormal in float32: outside the statement"}
    b = bound.parse(item["B"], item["problem"])  # "policy" adds the atoms tau and rd
    F = fsem.FORMATS["float32"]
    best, best_x, errors = {"ratio": -1.0}, None, []
    for fam, make in FAMILIES.items():
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * seed + int(R))
            x = pin(make(rng, R), R)
            q, info = _ratio(item, b, x, rng)
            if info:
                errors.append(info["error"] / fpbound.U32)
            if q > best["ratio"]:
                best, best_x = {"ratio": q, "family": fam, "seed": seed, **info}, x
    rng = np.random.default_rng(int(R) + 7)
    x, cur, start = best_x, best["ratio"], best["family"]
    for _ in range(climb):
        cand = adversary.mutate("softmax", {"x": x[:, None]}, F, rng, 256)["x"][:, 0]
        cand = pin(cand, R)
        q, info = _ratio(item, b, cand, rng)
        if info:
            errors.append(info["error"] / fpbound.U32)
        if math.isfinite(q) and q > cur:
            x, cur = cand, q
            best = {**best, "ratio": q, "family": f"{start}, climbed", **info}
    keep = ("family", "block", "order", "d", "R", "M", "tau", "rd")
    return {
        "R": R,
        "tightness": 1.0 / best["ratio"] if best["ratio"] > 0 else math.inf,
        "B_u": best["B"] / fpbound.U32,
        "error_u": best["error"] / fpbound.U32,
        "errors_seen_u": [min(errors), max(errors)] if errors else None,
        "runs": len(errors),
        **{k: best[k] for k in keep if k in best},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", help="a substring of one bound's label")
    ap.add_argument("--climb", type=int, default=CLIMB)
    args = ap.parse_args(argv)
    rows = []
    for item in bounds():
        if args.only and args.only not in item["label"]:
            continue
        cells = [at_range(item, R, args.climb) for R in RANGES]
        rows.append(
            {"label": item["label"], "B": item["B"], "record": item["record"], "by_R": cells}
        )
        print(item["label"], [round(c.get("tightness", math.nan), 1) for c in cells], flush=True)
    rec = {
        "ranges": list(RANGES),
        "n": N,
        "families": list(FAMILIES),
        "seeds": list(SEEDS),
        "climb_steps": args.climb,
        "orders_blocks": {
            "fpbound": [list(fpbound.BLOCKS), list(fpbound.ORDERS)],
            "policyrun": [list(policyrun.BLOCKS), list(policyrun.ORDERS), list(policyrun.TAUS)],
        },
        "bounds": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
