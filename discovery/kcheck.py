# ruff: noqa: E501
"""T2.3 of the oracle plan (night of 29-30 Nov): the kernel's two new statements against the oracle
of the FA4 sheet (``results/o4/fa4-sheet.json``), with no model.

* ``kernel-noE`` (proved by hand, ``results/o2/T23-kernel-noE-*``): the T3 kernel theorem with ueE
  out of the depth hypothesis and ueE ≤ 1/128. Its bound is unchanged; on the sheet's rows with the
  carried sum in lane 0 it now applies with the polynomial at every n, where the T3 theorem applied
  only at n = 4,096.
* ``kernel-variant``: the carried sum added once after the block's reduction, bound with
  (D + 3·blocks + k + 1)·u in place of (D·blocks + k + 2·blocks + 1)·u, and the depth
  hypothesis with D + 3 in place of D + 2 (evaluated with the variant's block depth, 18).
* ``kernel-tight``, ``kernel-tightm`` and the variant's (step 7, proved): 64/63, 3k, and the level
  through the running maxima (``tight_bound_u``, ``tightm_bound_u``).
* ``kernel-poly`` (T2.3c, stated, not proved): kernel-tightm with the polynomial's error weighted
  by the mass on its positions (``poly_bound_u``, ``pmass``).

For every sheet row the input is rebuilt exactly as the sheet built it (``fa4sheet.row``, the sink
moved to a polynomial position when the polynomial is on), the hypotheses are checked, and the
bound is compared with the sheet's first-order oracle (a first-order check on built rows, not a
proof).

    python -m discovery.kcheck      # results/o2/T23-kernel-check.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from discovery import fa4kernel, fa4sheet

OUT = Path(__file__).resolve().parent / "results" / "o2"
SHEET = Path(__file__).resolve().parent / "results" / "o4" / "fa4-sheet.json"


def _S(family: str, n: int, level: float, freq: int) -> np.ndarray:
    S = fa4sheet.row(family, n, level)
    if family == "sink" and freq:
        emu = fa4kernel.emulated_positions(fa4sheet.N, freq)
        pos = int(np.flatnonzero(emu)[0])
        nb = n // fa4sheet.N
        S = S.copy()
        S[(nb - 1) * fa4sheet.N], S[(nb - 1) * fa4sheet.N + pos] = (
            S[(nb - 1) * fa4sheet.N + pos],
            S[(nb - 1) * fa4sheet.N],
        )
    return S


def bound(
    S: np.ndarray,
    tau2: float,
    ueE: float,
    K: int,
    variant: bool,
    tight: bool = False,
    lm: bool = False,
) -> tuple[float, dict]:
    """The bound of ``kernel-noE`` (of the variant; of ``kernel-tight`` when ``tight``) on the row,
    in units of u, and its hypotheses."""
    U, HW, D, N = fa4sheet.U, fa4sheet.HW, fa4sheet.D_FA4, fa4sheet.N
    if variant:  # the block's own tree, fadd_reduce without the carried sum: N/8 - 1 + 3 = 18
        D -= 1
    c = fa4sheet._c()
    ln2 = math.log(2.0)
    nat = S * c * ln2
    M = float(nat.max())
    w = np.exp(nat - M)
    p = w / w.sum()
    G = float(np.sum(p * (M - nat)))
    lvl = float(np.max(np.abs(nat)))
    nbk = S.size // N
    # lvlm: the maximum of the block visited first (the last in memory) and the row's
    lvlm = max(abs(float(nat[(nbk - 1) * N :].max())), abs(float(nat.max())))
    n = S.size
    nb = n // N
    adds = (D + K + 3 * nb + 1) if variant else (D * nb + K + 2 * nb + 1)
    fac = 9 / 8
    if tight:
        adds, fac = (D + nb + 3 * K + 1) if variant else (D * nb + 3 * K + 2), 64 / 63
    B = (
        fac
        * (
            2 * U * G
            + 3 * U * (tau2 * ln2)
            + 2 * U * (lvlm if lm else lvl)
            + adds * U
            + K * HW
            + ueE
        )
        + 4 * n * U * U
    )
    eta = 2.0**-150 + 2.0**-148
    hyps = {
        "ueE<=1/128": ueE <= 1 / 128,
        # the variant's depth hypothesis has D + 3 (its proof's budget; 29-30 Nov, 23:20 UTC)
        "depth (blocks(D+2+variant)+2)(u+ueR)<=1/16": (nb * (D + 2 + int(variant)) + 2) * (U + HW)
        <= 1 / 16,
        "u(tau2+lvl+1)<=1/16": U * (tau2 + lvl + 1) <= 1 / 16,
        "n e^(2tau2+1)(eta+etae)<=u": n * math.exp(2 * tau2 + 1) * eta <= U,
        "T3 depth (blocks(D+2)+2)(u+ueE+ueR)<=1/16": (nb * (D + 2) + 2) * (U + ueE + HW) <= 1 / 16,
    }
    return B / U, hyps


def pmass(S: np.ndarray, freq: int) -> float:
    """The softmax mass on the polynomial's positions (none when freq is 0)."""
    if not freq:
        return 0.0
    c = fa4sheet._c()
    nat = S * c * math.log(2.0)
    w = np.exp(nat - nat.max())
    p = w / w.sum()
    emu = np.asarray(fa4kernel.emulated_positions(fa4sheet.N, freq), dtype=bool)
    mask = np.tile(emu, S.size // fa4sheet.N)
    return float(p[mask].sum())


def poly_bound(S: np.ndarray, tau2: float, K: int, freq: int) -> float:
    """``kernel-poly`` (T2.3c) on a lane row, in units of u: kernel-tightm's bound with ueE replaced
    by the weighted error HW + (POLY − HW)·pmass, plus (POLY − HW)² (ueP = HW without the polynomial)."""
    ueP = fa4sheet.POLY if freq else fa4sheet.HW
    uw = fa4sheet.HW + (ueP - fa4sheet.HW) * pmass(S, freq)
    b, _ = bound(S, tau2, uw, K, False, True, True)
    return b + (ueP - fa4sheet.HW) ** 2 / fa4sheet.U


def main() -> int:
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    rows = []
    for r in sheet["rows"]:
        S = _S(r["family"], r["n"], r["level"], r["freq"])
        ueE = fa4sheet.POLY if r["freq"] else fa4sheet.HW
        variant = r["carried"] == "outside"
        b, hyps = bound(S, r["tau2"], ueE, r["rescales"], variant)
        new_ok = all(v for k, v in hyps.items() if not k.startswith("T3"))
        rows.append({
            "family": r["family"], "n": r["n"], "level": r["level"], "tau": r["tau"], "tau2": r["tau2"],
            "freq": r["freq"], "carried": r["carried"], "rescales": r["rescales"],
            "oracle_u": r["oracle_u"], "statement": "kernel-variant" if variant else "kernel-noE",
            "bound_u": b, "hypotheses": hyps, "hypotheses_hold": new_ok,
            "tight_bound_u": bound(S, r["tau2"], ueE, r["rescales"], variant, True)[0],
            "tightm_bound_u": bound(S, r["tau2"], ueE, r["rescales"], variant, True, True)[0],
            "poly_bound_u": None if variant else poly_bound(S, r["tau2"], r["rescales"], r["freq"]),
            "pmass": pmass(S, r["freq"]),
            "bound_over_oracle": b / r["oracle_u"] if r["oracle_u"] > 0 else None,
            "holds_first_order": b >= r["oracle_u"],
        })  # fmt: skip
    ok_rows = [x for x in rows if x["hypotheses_hold"]]
    out = {
        "what": "kernel-noE (proved), kernel-tight and kernel-variant against the sheet's first-order oracle; units of u = 2^-24",
        "rows": rows,
        "rows_with_hypotheses": len(ok_rows),
        "bound_at_least_oracle_everywhere": all(x["holds_first_order"] for x in ok_rows),
        "noE_lane_sink_level0": {
            str(x["n"]) + f"/freq{x['freq']}/tau{x['tau']}": [round(x["oracle_u"], 1), round(x["bound_u"], 1)]
            for x in rows if x["carried"] == "lane" and x["family"] == "sink" and x["level"] == 0.0
        },
        "tight_lane_sink_level0": {
            str(x["n"]) + f"/freq{x['freq']}/tau{x['tau']}": [round(x["oracle_u"], 1), round(x["tight_bound_u"], 1)]
            for x in rows if x["carried"] == "lane" and x["family"] == "sink" and x["level"] == 0.0
        },
        "tight_at_least_oracle_everywhere": all(x["tight_bound_u"] >= x["oracle_u"] for x in ok_rows if x["tight_bound_u"] is not None),
        "tightm_at_least_oracle_everywhere": all(x["tightm_bound_u"] >= x["oracle_u"] for x in ok_rows),
        "poly_at_least_oracle_everywhere": all(
            x["poly_bound_u"] >= x["oracle_u"] for x in ok_rows if x["poly_bound_u"] is not None
        ),
        "tightm_sink_level0": {
            x["carried"] + "/" + str(x["n"]) + f"/freq{x['freq']}/tau{x['tau']}": [round(x["oracle_u"], 1), round(x["tightm_bound_u"], 1)]
            for x in rows if x["family"] == "sink" and x["level"] == 0.0
        },
        "variant_tight_sink_level0": {
            str(x["n"]) + f"/freq{x['freq']}/tau{x['tau']}": [round(x["oracle_u"], 1), round(x["tight_bound_u"], 1)]
            for x in rows if x["carried"] == "outside" and x["family"] == "sink" and x["level"] == 0.0
        },
        "variant_sink_level0": {
            str(x["n"]) + f"/freq{x['freq']}/tau{x['tau']}": [round(x["oracle_u"], 1), round(x["bound_u"], 1)]
            for x in rows if x["carried"] == "outside" and x["family"] == "sink" and x["level"] == 0.0
        },
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "T23-kernel-check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(
        len(rows),
        "rows;",
        len(ok_rows),
        "with the hypotheses;",
        "bound >= oracle everywhere:",
        out["bound_at_least_oracle_everywhere"],
    )
    ratios = [x["bound_over_oracle"] for x in ok_rows if x["bound_over_oracle"]]
    print("bound/oracle range", round(min(ratios), 3), round(max(ratios), 1))
    for k, v in list(out["noE_lane_sink_level0"].items())[:24]:
        print("noE lane", k, v)
    for k, v in list(out["tight_lane_sink_level0"].items())[:24]:
        print("tight lane", k, v)
    print("tight >= oracle everywhere:", out["tight_at_least_oracle_everywhere"])
    for k, v in list(out["variant_sink_level0"].items())[:24]:
        print("variant", k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
