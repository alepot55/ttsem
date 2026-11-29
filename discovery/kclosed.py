# ruff: noqa: E501
"""Step 5 of the night of 29-30 Nov: the FA4 kernel's exact first order in closed form, from the
model (``oracle.kernel_fa4``) and checked against the oracle's exact values (reverse mode).

The quantity is Q = ln2·p_last + log l − M (the computed log-sum-exp less the exact maximum, natural
units). Visit the blocks in the kernel's order (the last block first); let P_j be block j's softmax
mass, C_j the mass carried into block j (the blocks visited before it), M_j = ln2·m_j·c the running
maximum the block uses (natural units), and r the rescales. Each rounding's |∂Q/∂δ|:

* p_j = fl(m_j·c): ln2·|p_j| times P_j (its own block's terms move, the carried ones do not), and
  times 1 − P_last for the last p, which also enters Q directly;
* each exponent fl(S_i·c − p_j): p_i·|nat_i − M_j| (the distance to the running maximum, not to M:
  under the threshold an element may lie above it by up to τ₂·ln2);
* each exp2: p_i, with ueE on the hardware's positions and ueP on the polynomial's;
* each addition: the mass below it: Σ_i p_i·a_i (a_i the additions on i's path in its block's
  ``fadd_reduce``) plus the carried mass C_j times the additions on the carried sum's path, N/8 + 3
  in lane 0 (the kernel), or one addition of C_j + P_j after the block's reduction (the variant);
* a rescale r (m from m_old to m_new, a = (m_old − m_new)·c): the subtraction and the product by c,
  ln2·|a_r|·C_r each, the product of the carried sum by α, C_r; α's exp2, C_r with ueR.

    python -m discovery.kclosed      # results/o2/T5-kernel-closed.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from discovery import fa4kernel, fa4sheet
from discovery import oracle as O

OUT = Path(__file__).resolve().parent / "results" / "o2"
SHEET = Path(__file__).resolve().parent / "results" / "o4" / "fa4-sheet.json"


def lane_additions(N: int, carried_in: bool) -> list[int]:
    """a_i for the N positions of ``oracle.fa4_reduce``: lane L = i mod 8 adds its elements left
    to right, then the three levels over the eight lanes; with a carried sum, position 0's first
    addition is fl(init + P[0])."""
    K = N // 8
    a = []
    for i in range(N):
        m = i // 8
        own = (K - 1) if m == 0 else (K - m)
        a.append(own + 3 + (1 if (carried_in and i == 0) else 0))
    return a


def kernel_closed(S: np.ndarray, N: int, c: float, tau2: float, emu: np.ndarray | None = None,
                  carried: str = "lane", parts: bool = False) -> dict:  # fmt: skip
    """The first order of ``oracle.kernel_fa4`` (inner 'fa4', the rescale rule, reverse order)."""
    ln2 = math.log(2.0)
    S = np.asarray(S, dtype=np.float64)
    n = S.size
    nat = S * c * ln2
    Mx = float(nat.max())
    w = np.exp(nat - Mx)
    p = w / w.sum()
    order = list(range(0, n, N))[::-1]
    out = {"u": 0.0, "ueE": 0.0, "ueP": 0.0, "ueR": 0.0}
    part = {
        "p": 0.0,
        "exponent": 0.0,
        "element_additions": 0.0,
        "carried_additions": 0.0,
        "rescale": 0.0,
    }
    poly = np.zeros(N, dtype=bool) if emu is None else np.asarray(emu, dtype=bool)
    C = 0.0  # the mass carried into the block
    m = None
    for k, s in enumerate(order):
        blk = slice(s, s + N)
        Pj = float(p[blk].sum())
        if k == 0:
            m = float(S[blk].max())
        else:
            mn = max(m, float(S[blk].max()))
            a = (m - mn) * c
            if a < -tau2:
                out["u"] += (2 * ln2 * abs(a) + 1) * C
                part["rescale"] += (2 * ln2 * abs(a) + 1) * C
                out["ueR"] += C
                m = mn
        pj = m * c
        last = k == len(order) - 1
        t_p = ln2 * abs(pj) * ((1 - Pj) if last else Pj)
        t_e = float(np.sum(p[blk] * np.abs(nat[blk] - ln2 * pj)))
        out["u"] += t_p + t_e
        part["p"] += t_p
        part["exponent"] += t_e
        out["ueE"] += float(np.sum(p[blk][~poly]))
        out["ueP"] += float(np.sum(p[blk][poly]))
        carried_in = k > 0 and carried == "lane"
        t_a = float(np.sum(p[blk] * np.asarray(lane_additions(N, carried_in))))
        out["u"] += t_a
        part["element_additions"] += t_a
        if k > 0:
            t_c = C * (N // 8 + 3) if carried == "lane" else (C + Pj)
            out["u"] += t_c
            part["carried_additions"] += t_c
        C += Pj
    if parts:
        out["parts_u"] = part
    return out


def _row(r: dict) -> tuple[np.ndarray, np.ndarray | None]:
    S = fa4sheet.row(r["family"], r["n"], r["level"])
    emu = fa4kernel.emulated_positions(fa4sheet.N, r["freq"]) if r["freq"] else None
    if r["family"] == "sink" and r["freq"]:
        pos = int(np.flatnonzero(emu)[0])
        nb = r["n"] // fa4sheet.N
        S = S.copy()
        S[(nb - 1) * fa4sheet.N], S[(nb - 1) * fa4sheet.N + pos] = (
            S[(nb - 1) * fa4sheet.N + pos],
            S[(nb - 1) * fa4sheet.N],
        )
    return S, emu


def check_sheet() -> dict:
    """Against the sheet's stored oracle sums (216 rows, reverse mode in float64)."""
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    c = fa4sheet._c()
    worst, rows = 0.0, []
    for r in sheet["rows"]:
        S, emu = _row(r)
        cf = kernel_closed(S, fa4sheet.N, c, r["tau2"], emu, r["carried"], parts=True)
        rel = {
            k: abs(cf[k] - r["S"].get(k, 0.0)) / max(abs(r["S"].get(k, 0.0)), 1e-300)
            for k in ("u", "ueE", "ueP", "ueR")
            if r["S"].get(k, 0.0) or cf[k]
        }
        worst = max(worst, max(rel.values()))
        rows.append({"family": r["family"], "n": r["n"], "level": r["level"], "tau": r["tau"], "freq": r["freq"],
                     "carried": r["carried"], "oracle": r["S"], "closed": cf, "max_rel_diff": max(rel.values())})  # fmt: skip
    return {"rows": rows, "max_rel_diff": worst}


def check_random(seed: int = 3, cases: int = 40) -> dict:
    """Against fresh reverse-mode oracles on random rows: random levels and spreads, random
    thresholds, the polynomial on or off, both variants, a few blocks of 128."""
    rng = np.random.default_rng(seed)
    c = fa4sheet._c()
    ln2 = math.log(2.0)
    worst = 0.0
    for _ in range(cases):
        nb = int(rng.integers(1, 6))
        n = nb * fa4sheet.N
        level = float(rng.choice([0.0, 5.0, -40.0, 300.0]))
        spread = float(rng.choice([1.0, 10.0, 40.0]))
        nat = (
            level
            + spread * rng.standard_normal(n)
            + np.repeat(rng.standard_normal(nb) * float(rng.choice([0.0, 4.0, 20.0])), fa4sheet.N)
        )
        S = np.asarray(np.float32(nat / (c * ln2)), dtype=np.float64)
        tau2 = float(rng.choice([0.0, 2.0, 8.0, 30.0]))
        emu = fa4kernel.emulated_positions(fa4sheet.N, 16) if rng.random() < 0.5 else None
        carried = "lane" if rng.random() < 0.5 else "outside"
        orc = O.oracle(O.kernel_fa4, S, fa4sheet.N, c, tau2, emu=emu, carried=carried)
        cf = kernel_closed(S, fa4sheet.N, c, tau2, emu, carried)
        for k, v in cf.items():
            o = orc.S.get(k, 0.0)
            if o or v:
                worst = max(worst, abs(v - o) / max(abs(o), 1e-300))
    return {"cases": cases, "max_rel_diff": worst}


def main() -> int:
    sh = check_sheet()
    rnd = check_random()
    out = {"what": "the kernel's first order in closed form (this module's docstring) against the reverse-mode oracle",
           "sheet": sh, "random": rnd}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "T5-kernel-closed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("sheet rows:", len(sh["rows"]), "max rel diff", sh["max_rel_diff"])
    print("random rows:", rnd["cases"], "max rel diff", rnd["max_rel_diff"])
    bad = sorted(sh["rows"], key=lambda r: -r["max_rel_diff"])[:5]
    for r in bad:
        print(
            r["family"],
            r["n"],
            r["level"],
            r["tau"],
            r["freq"],
            r["carried"],
            r["oracle"],
            r["closed"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
