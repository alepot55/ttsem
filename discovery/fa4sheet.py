# ruff: noqa: E501
"""FlashAttention-4's forward row: the exact first-order error of its model on built rows, per row
length, threshold, polynomial frequency, variant and logits' level (the oracle plan of 29 Nov,
evening; T4).

For each configuration the exact first-order oracle of the kernel's model (``oracle.kernel_fa4``:
p = fl(m·c) per block, the exponents fma(S, c, −p), exp2 with 4u on the hardware's positions and the
polynomial's 1,471 u on its own, the rescale's exponent fl(fl(m_old − m_new)·c) and its exp2 with 4u,
``fadd_reduce`` with the carried sum in lane 0, blocks visited from the last one down) is computed on
three built rows: a sink (one key at the maximum, in the block visited first, at the position whose
lane is longest), keys all equal, and block maxima rising past the threshold (a rescale at every
block at τ₂ = 0 and 8). These are a lower end of the worst case over inputs, not the worst case: the
level enters through the two roundings of p, so the sink is also run at level 400. Beside it, the
bound the kernel's theorem (``kfold.KERNEL``, proved in T3) gives on the same row, where its
hypotheses hold (with the polynomial, KFold's single ueE set to its 1,471 u at every position, where
the oracle keeps 4u on the hardware's): the oracle reaches it from below, the theorem covers it from
above. The variants:
the carried sum added once after the block's reduction (the same number of additions; as the
quantized row sum of native MXFP8 PV on sm_100/sm_103 does for O's normalization, Path B in
``results/t3/fa4-source.json``, while the LSE's sum and tensor-wise FP8 keep it in lane 0; and as the
commented line in ``update_row_sum`` would), the threshold τ* (fewer rescales) and no polynomial
(every exp2 on the hardware). Their cost is not measured here. τ* is the optimum of N3's fold bound
(sqrt(3.625·Δ), ``kfold.threshold_table``), not of the kernel's theorem.

    python -m discovery.fa4sheet       # results/o4/fa4-sheet.json
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "o4"
U = 2.0**-24
HW = 4 * U  # the hardware's ex2.approx, 2 ulp
POLY = 8.768786266874276e-05  # the degree-3 polynomial's largest relative error (results/t3/kernel-review.json)
UNITS = {"u": U, "ueE": HW, "ueP": POLY, "ueR": HW}
N = 128
D_FA4 = 19  # the carried sum's additions per block in fadd_reduce at N = 128
NS = (4096, 8192, 16384, 32768, 65536, 131072)


def _c() -> float:
    from discovery import fa4kernel

    return fa4kernel.scale_log2(1 / math.sqrt(128))


def row(family: str, n: int, level: float, R: float = 30.0) -> np.ndarray:
    """Scores S whose natural logits S·c·ln 2 are the family's (visit order: the last block first)."""
    c = _c()
    ln2 = math.log(2.0)
    nb = n // N
    x = np.full(n, level - R)
    if family == "sink":
        x[(nb - 1) * N] = level  # the block visited first, column 0 (lane 0)
    elif family == "equal":
        x[:] = level
    elif family == "rising":
        # each block visited raises the maximum by 8.5 (log2 units) past the reference: a rescale
        # at every block under FlashAttention-4's threshold 8; block k is visited (nb − 1 − k)-th
        step = (8.0 + 0.5) * ln2
        for k in range(nb):
            x[k * N] = level - k * step
            x[k * N + 1 : (k + 1) * N] = level - k * step - R
    else:
        raise ValueError(family)
    S = x / (c * ln2)
    return np.asarray(np.float32(S), dtype=np.float64)


def kernel_bound(S: np.ndarray, tau2: float, ueE: float, K: int) -> tuple[float, bool]:
    """``kfold.KERNEL`` on the row, and whether its hypotheses hold."""
    c = _c()
    ln2 = math.log(2.0)
    nat = S * c * ln2
    M = float(nat.max())
    w = np.exp(nat - M)
    p = w / w.sum()
    G = float(np.sum(p * (M - nat)))
    lvl = float(np.max(np.abs(nat)))
    n = S.size
    nb = n // N
    B = (9 / 8) * (
        2 * U * G
        + 3 * U * (tau2 * ln2)
        + 2 * U * lvl
        + (D_FA4 * nb + K + 2 * nb + 1) * U
        + K * HW
        + ueE
    ) + 4 * n * U * U
    eta = 2.0**-150 + 2.0**-148
    ok = (
        (nb * (D_FA4 + 2) + 2) * (U + ueE + HW) <= 1 / 16
        and U * (tau2 + lvl + 1) <= 1 / 16
        and n * math.exp(2 * tau2 + 1) * eta <= U
        and ueE <= 1 / 64
    )
    return B, ok


def cell(args: tuple) -> dict:
    family, n, level, tau2, freq, carried, tau_label = args
    import torch

    torch.set_num_threads(1)
    from discovery import fa4kernel
    from discovery import oracle as O

    c = _c()
    S = row(family, n, level)
    emu = fa4kernel.emulated_positions(N, freq) if freq else None
    if family == "sink" and freq:
        # the sink on a polynomial position of the block visited first: the worst for ueP
        pos = int(np.flatnonzero(emu)[0])
        nb = n // N
        S = S.copy()
        S[(nb - 1) * N], S[(nb - 1) * N + pos] = S[(nb - 1) * N + pos], S[(nb - 1) * N]
    orc = O.oracle(O.kernel_fa4, S, N, c, tau2, emu=emu, carried=carried)
    val = orc.value(UNITS)
    # rescales the rule makes on this row
    nat = S * c * math.log(2.0)
    order = list(range(0, n, N))[::-1]
    m = nat[order[0] : order[0] + N].max() / math.log(2.0)
    K = 0
    for s in order[1:]:
        mn = max(m, nat[s : s + N].max() / math.log(2.0))
        if (m - mn) < -tau2:
            K += 1
            m = mn
    B, ok = kernel_bound(S, tau2, POLY if freq else HW, K)
    return {
        "family": family, "n": n, "level": level, "tau2": tau2, "tau": tau_label, "freq": freq,
        "carried": carried, "S": orc.S, "oracle_u": val / U, "rescales": K,
        "theorem_u": B / U if carried == "lane" else None, "theorem_hypotheses_hold": ok if carried == "lane" else None,
    }  # fmt: skip


def plan() -> list[tuple]:
    cells = []
    for n in NS:
        for freq in (0, 16):
            for carried in ("lane", "outside"):
                for family in ("sink", "equal"):
                    for tau2, lab in ((0.0, "0"), (8.0, "8 ln 2")):
                        cells.append((family, n, 0.0, tau2, freq, carried, lab))
                for tau2, lab in ((0.0, "0"), (8.0, "8 ln 2")):  # the level, through p = fl(m·c)
                    cells.append(("sink", n, 400.0, tau2, freq, carried, lab))
                # rising maxima: the threshold 0, 8 and N3's fold bound's τ* for the row's Δ
                nb = n // N
                delta = (nb - 1) * (8.0 + 0.5) * math.log(2.0)
                tau_star = math.sqrt(3.625 * delta) / math.log(2.0)
                for tau2, lab in ((0.0, "0"), (8.0, "8 ln 2"), (tau_star, "tau*")):
                    cells.append(("rising", n, 0.0, tau2, freq, carried, lab))
    return cells


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-n", type=int, default=131072)
    args = ap.parse_args(argv)
    cells = [c for c in plan() if c[1] <= args.max_n]
    cells.sort(key=lambda c: c[1])
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(cell, cells):
            rows.append(r)
            print(
                json.dumps(
                    {
                        k: (round(v, 2) if isinstance(v, float) else v)
                        for k, v in r.items()
                        if k != "S"
                    }
                ),
                flush=True,
            )
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "fa4-sheet.json").write_text(
                json.dumps({"units": {"u": "2^-24", "ueE": "4u (hardware)", "ueP": f"{POLY} (polynomial)", "ueR": "4u"},
                            "N": N, "D": D_FA4, "rows": rows}, indent=1),
                encoding="utf-8",
            )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
