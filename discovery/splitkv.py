"""N5: the overflow rule of conditional rescaling in closed form, per accumulator format and n.

The theorem proved in Lean for the tree-merge model of conditional rescaling (`policies.py`;
`results/m6/m4/SoftmaxConditional-overflow-*`): the sum field is at most n·e^(τρ), ρ the merge
tree's right depth. A left fold (the loop of a kernel) has ρ = 1, so its sum is at most n·e^τ.
A merge that always rescales (to the larger of the two references) adds no right step; its lag
is at most the larger of its children's, so left-fold splits combined by such merges keep the
sums at most n·e^τ (an argument, not proved in Lean). The exact sum fits a format whose largest
finite value is Fmax while

    ln n + τ·ρ ≤ ln Fmax,   that is   τ ≤ τ_max(n, ρ) = (ln Fmax − ln n) / ρ;

with the rounding, only the left fold is proved (2·n·e^τ, `results/n3/FA4Loop-sum-v2-*`).

No model is involved: the table is the formula, evaluated. τ is in natural units (the exponent
of exp); FlashAttention-4's threshold is 8 in base 2, 8·ln 2 ≈ 5.545 in natural units.

    python -m discovery.splitkv            # writes results/n5/splitkv.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

OUT = Path(__file__).parent / "results" / "n5" / "splitkv.json"

# the largest finite value of each format
FMAX = {
    "float32": (2.0 - 2.0**-23) * 2.0**127,
    "bfloat16": (2.0 - 2.0**-7) * 2.0**127,
    "float16": (2.0 - 2.0**-10) * 2.0**15,
}
NS = (256, 1024, 4096, 16384, 65536, 2**20)
RHOS = (1, 2, 4, 8, 11, 15)
TAUS = {"FA4 (8 in base 2)": 8 * math.log(2.0), "2": 2.0, "4": 4.0, "8": 8.0}


def tau_max(fmt: str, n: int, rho: int) -> float:
    """The largest threshold whose sum bound n·e^(τρ) stays finite in ``fmt``."""
    return (math.log(FMAX[fmt]) - math.log(n)) / rho


def first_overflowing_rho(fmt: str, n: int, tau: float) -> int | None:
    """The smallest right depth at which n·e^(τρ) exceeds the format, or None if ρ = 0 does."""
    room = math.log(FMAX[fmt]) - math.log(n)
    if room < 0:
        return None
    return math.floor(room / tau) + 1 if tau > 0 else None


def table() -> dict:
    return {
        "formula": "tau_max(n, rho) = (ln Fmax - ln n) / rho; overflow: ln n + tau*rho > ln Fmax",
        "fmax": FMAX,
        "tau_max": {
            fmt: {str(n): {str(r): round(tau_max(fmt, n, r), 4) for r in RHOS} for n in NS}
            for fmt in FMAX
        },
        "first_overflowing_rho": {
            fmt: {
                name: {str(n): first_overflowing_rho(fmt, n, tau) for n in NS}
                for name, tau in TAUS.items()
            }
            for fmt in FMAX
        },
        "taus": TAUS,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rec = table()
    Path(args.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for fmt in FMAX:
        print(fmt, {name: rec["first_overflowing_rho"][fmt][name]["4096"] for name in TAUS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
