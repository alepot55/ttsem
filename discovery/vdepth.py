# ruff: noqa: E501
"""T2.3b's depth hypothesis at parameters that are not FA4's (30 Nov). The variant (the carried sum
added once after the block's reduction, ``kfold.KERNEL_V*``, proved) assumes
(blocks·(D + 3) + 2)(u + ueR) ≤ 1/16 where the kernel (the carried sum in lane 0, ``kfold.KERNEL*``,
proved) assumes (blocks·(D + 2) + 2)(u + ueR) ≤ 1/16, D the depth of the block's addition tree: over
N + 1 leaves for the kernel (the carried sum is one of them), over N for the variant. At FA4's shape
(``fadd_reduce``, N = 128) the kernel's D is 19 and the variant's 18, so the two hypotheses coincide
(21 per block) and a check at FA4 cannot tell them apart.

Here the block adds pairwise (adjacent pairs level by level, ``oracle.tree_sum``) and N = 96: the
kernel's tree on 97 leaves and the variant's on 96 both have depth 7, so the variant's hypothesis
charges 10 per block and the kernel's 9.

1. The reach: the largest number of blocks each hypothesis allows, at u = 2⁻²⁴ and at u = 2⁻¹⁶,
   ueR = 4u; FA4's shape beside them (equal there).
2. At u = 2⁻¹⁶ (where the limits are 81 blocks for the variant and 90 for the kernel): rows of 81
   blocks (both hypotheses hold), 82 and 90 (only the kernel's) and 91 (neither), three families
   (a sink, keys all equal, block maxima rising past the threshold) and τ₂ = 0 and 8. For each, the
   run that reaches the first-order oracle (mpmath, δ_k = unit_k·sign(s_k), ``oracle.direct``,
   second order included) of both models against each one's proved tight bound
   (``kernel-tightm``, ``kernel-variant-tightm``) with the row's own rescale count. One run per row,
   not the worst case: where a hypothesis fails, a bound that covers this run says nothing of the
   others.

    python -m discovery.vdepth      # results/o2/T23-variant-depth.json
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "o2"
N = 96
INNER = "pairwise"
U16 = 2.0**-16
U24 = 2.0**-24
ETA = 2.0**-150  # η = ηe: the subnormal step, any tiny value (the hypothesis n·e^(2τ₂+1)(η+ηe) ≤ u)
BLOCKS = (81, 82, 90, 91)
FAMILIES = ("sink", "equal", "rising")
TAUS = (0.0, 8.0)


def depth_pairwise(m: int) -> int:
    """The depth of ``oracle.tree_sum``'s pairwise tree on m leaves."""
    d = 0
    while m > 1:
        m = m // 2 + m % 2
        d += 1
    return d


D_KERNEL = depth_pairwise(N + 1)  # the carried sum is a leaf: N + 1 leaves
D_VARIANT = depth_pairwise(N)  # the block's own tree, then one addition of the carried sum
D_FA4_KERNEL, D_FA4_VARIANT = 19, 18  # fadd_reduce at N = 128: N/8 + 3 and N/8 + 2


def max_blocks(u: float, ueR: float, D: int, extra: int) -> int:
    """The largest number of blocks with (blocks·(D + extra) + 2)(u + ueR) ≤ 1/16."""
    k = math.floor((1 / (16 * (u + ueR)) - 2) / (D + extra))
    while (k * (D + extra) + 2) * (u + ueR) > 1 / 16:
        k -= 1
    while ((k + 1) * (D + extra) + 2) * (u + ueR) <= 1 / 16:
        k += 1
    return k


def reach() -> dict:
    out = {}
    for label, u in (("2^-24", U24), ("2^-16", U16)):
        out[label] = {
            "here_kernel_D+2": max_blocks(u, 4 * u, D_KERNEL, 2),
            "here_variant_D+3": max_blocks(u, 4 * u, D_VARIANT, 3),
            "FA4_kernel_D+2": max_blocks(u, 4 * u, D_FA4_KERNEL, 2),
            "FA4_variant_D+3": max_blocks(u, 4 * u, D_FA4_VARIANT, 3),
        }
    return out


def row(family: str, nb: int, level: float = 0.0, R: float = 30.0) -> np.ndarray:
    """``fa4sheet.row`` with blocks of N = 96: natural logits S·c·ln 2 of the family, the last
    block visited first."""
    from discovery import fa4sheet

    c = fa4sheet._c()
    ln2 = math.log(2.0)
    n = nb * N
    x = np.full(n, level - R)
    if family == "sink":
        x[(nb - 1) * N] = level
    elif family == "equal":
        x[:] = level
    elif family == "rising":
        step = (8.0 + 0.5) * ln2
        for k in range(nb):
            x[k * N] = level - k * step
            x[k * N + 1 : (k + 1) * N] = level - k * step - R
    else:
        raise ValueError(family)
    return np.asarray(np.float32(x / (c * ln2)), dtype=np.float64)


def bound(S: np.ndarray, tau2: float, K: int, u: float, variant: bool) -> float:
    """The proved tight bound (``kernel-tightm``; ``kernel-variant-tightm`` when ``variant``), no
    polynomial (ueE = ueR = 4u)."""
    from discovery import fa4sheet

    c = fa4sheet._c()
    ln2 = math.log(2.0)
    nat = S * c * ln2
    M = float(nat.max())
    w = np.exp(nat - M)
    p = w / w.sum()
    G = float(np.sum(p * (M - nat)))
    nb = S.size // N
    lvlm = max(abs(float(nat[(nb - 1) * N :].max())), abs(float(nat.max())))
    adds = (D_VARIANT + nb + 3 * K + 1) if variant else (D_KERNEL * nb + 3 * K + 2)
    ue = 4 * u
    return (64 / 63) * (2 * u * G + 3 * u * (tau2 * ln2) + 2 * u * lvlm + adds * u + K * ue + ue) + 4 * S.size * u * u


def hypotheses(S: np.ndarray, tau2: float, u: float, variant: bool) -> dict[str, bool]:
    from discovery import fa4sheet

    c = fa4sheet._c()
    nat = S * c * math.log(2.0)
    lvl = float(np.max(np.abs(nat)))
    nb = S.size // N
    D, extra = (D_VARIANT, 3) if variant else (D_KERNEL, 2)
    return {
        f"depth (blocks(D+{extra})+2)(u+ueR)<=1/16": (nb * (D + extra) + 2) * (u + 4 * u) <= 1 / 16,
        "u(tau2+lvl+1)<=1/16": u * (tau2 + lvl + 1) <= 1 / 16,
        "n e^(2tau2+1)(eta+etae)<=u": S.size * math.exp(2 * tau2 + 1) * 2 * ETA <= u,
        "ueE<=1/128, ueR<=1/64": 4 * u <= 1 / 128,
    }


def cell(args: tuple) -> dict:
    family, nb, tau2, carried = args
    import torch

    torch.set_num_threads(1)
    from discovery import fa4sheet
    from discovery import oracle as O

    c = fa4sheet._c()
    S = row(family, nb)
    kw = {"inner": INNER, "carried": carried}
    orc = O.oracle(O.kernel_fa4, S, N, c, tau2, **kw)
    units = {"u": U16, "ueE": 4 * U16, "ueP": 4 * U16, "ueR": 4 * U16}
    d = O.direct(O.kernel_fa4, orc, units, S, N, c, tau2, **kw)
    K = orc.units.count("ueR")
    variant = carried == "outside"
    B = bound(S, tau2, K, U16, variant)
    hyp = hypotheses(S, tau2, U16, variant)
    return {
        "family": family, "blocks": nb, "n": S.size, "tau2": tau2, "carried": carried,
        "statement": "kernel-variant-tightm (D + 3)" if variant else "kernel-tightm (D + 2)",
        "rescales": K, "oracle_u": orc.value(units) / U16, "direct_u": d / U16, "bound_u": B / U16,
        "hypotheses": hyp, "hypotheses_hold": all(hyp.values()),
        "bound_covers_the_run": abs(d) <= B, "bound_over_run": B / abs(d) if d else float("inf"),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cells = [(f, nb, t, cr) for nb in BLOCKS for f in FAMILIES for t in TAUS for cr in ("lane", "outside")]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(cell, cells))
    var = [r for r in rows if r["carried"] == "outside"]
    only_kernel = [r for r in var if not r["hypotheses_hold"] and r["blocks"] in (82, 90)]
    rec = {
        "what": "T2.3b's depth hypothesis D + 3 at parameters that are not FA4's: blocks of N = 96 added pairwise, where the kernel's tree (97 leaves) and the variant's (96) both have depth 7, so the variant's hypothesis charges 10 per block and the kernel's 9",
        "asked": "30 Nov: D + 3 accepted as a declared hypothesis; a test with parameters other than FA4's, where it does not coincide with the kernel's",
        "D_kernel": D_KERNEL, "D_variant": D_VARIANT, "N": N, "inner": INNER,
        "reach_max_blocks": reach(),
        "rows_at": "u = 2^-16, ueE = ueR = 4u, no polynomial, eta = etae = 2^-150; the run reaching the first-order oracle (one run per row, not the worst case)",
        "variant_rows_with_its_hypotheses": sum(r["hypotheses_hold"] for r in var),
        "variant_covers_on_its_hypotheses": all(r["bound_covers_the_run"] for r in var if r["hypotheses_hold"]),
        "variant_rows_only_the_kernels_hypothesis": len(only_kernel),
        "variant_covers_where_only_the_kernels_holds": all(r["bound_covers_the_run"] for r in only_kernel),
        "kernel_covers_on_its_hypotheses": all(r["bound_covers_the_run"] for r in rows if r["carried"] == "lane" and r["hypotheses_hold"]),
        "rows": rows,
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "T23-variant-depth.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "rows"}, indent=1))
    for r in rows:
        print(r["carried"], r["family"], r["blocks"], r["tau2"], "K", r["rescales"], "hyp", r["hypotheses_hold"],
              f"oracle {r['oracle_u']:.1f} run {r['direct_u']:.1f} bound {r['bound_u']:.1f}", r["bound_covers_the_run"])  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
