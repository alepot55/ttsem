# ruff: noqa: E501
"""Where the kernel's tightened bound (``kernel-tightm`` and its variant, proved on the night of
29-30 Nov) spends its units off the sink row: the bound split into its terms on every sheet row
where its hypotheses hold, the share of each term on the ``equal`` and ``rising`` rows, and what
the bound would be against the oracle without the carried sum's charge.

Terms, in units of u (all times 64/63 but the last):
* ``gap``: 2·G, G = Σ p·(M − x) in natural units;
* ``tau``: 3·τ₂·ln 2;
* ``level``: 2·lvlm (the larger of |m·c·ln 2| for the first visited block's maximum and the row's);
* ``carried``: the lane's D·blocks (the carried sum is a leaf of every block's tree, D additions
  per block), the variant's blocks (one addition per block after the reduction);
* ``tree``: the variant's D (its first block's tree; the lane's D·blocks already counts it);
* ``rescales``: 3k + k·ueR/u;
* ``const``: the lane's 2, the variant's 1;
* ``ueE``: ueE/u (the polynomial's unweighted error when it is on);
* ``n``: 4n·u (not times 64/63).

    python -m discovery.kterms      # results/o2/T7-kernel-terms.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from discovery import fa4sheet, kcheck

OUT = Path(__file__).resolve().parent / "results" / "o2"


def terms(S: np.ndarray, tau2: float, ueE: float, K: int, variant: bool) -> dict[str, float]:
    """``kcheck.bound(..., tight=True, lm=True)`` split into its terms (units of u)."""
    U, HW, D, N = fa4sheet.U, fa4sheet.HW, fa4sheet.D_FA4, fa4sheet.N
    if variant:
        D -= 1
    c = fa4sheet._c()
    ln2 = math.log(2.0)
    nat = S * c * ln2
    M = float(nat.max())
    w = np.exp(nat - M)
    p = w / w.sum()
    G = float(np.sum(p * (M - nat)))
    nb = S.size // N
    lvlm = max(abs(float(nat[(nb - 1) * N :].max())), abs(float(nat.max())))
    f = 64 / 63
    return {
        "gap": f * 2 * G,
        "tau": f * 3 * tau2 * ln2,
        "level": f * 2 * lvlm,
        "carried": f * (nb if variant else D * nb),
        "tree": f * (D if variant else 0),
        "rescales": f * (3 * K + K * HW / U),
        "const": f * (1 if variant else 2),
        "ueE": f * ueE / U,
        "n": 4 * S.size * U,
    }


def main() -> int:
    sheet = json.loads(kcheck.SHEET.read_text(encoding="utf-8"))
    rows = []
    worst = 0.0
    for r in sheet["rows"]:
        if r["family"] not in ("equal", "rising") or r["oracle_u"] <= 0:
            continue
        S = kcheck._S(r["family"], r["n"], r["level"], r["freq"])
        ueE = fa4sheet.POLY if r["freq"] else fa4sheet.HW
        variant = r["carried"] == "outside"
        _, hyps = kcheck.bound(S, r["tau2"], ueE, r["rescales"], variant)
        if not all(v for k, v in hyps.items() if not k.startswith("T3")):
            continue
        t = terms(S, r["tau2"], ueE, r["rescales"], variant)
        total = sum(t.values())
        ref = kcheck.bound(S, r["tau2"], ueE, r["rescales"], variant, True, True)[0]
        worst = max(worst, abs(total - ref) / ref)
        no_carry = total - t["carried"]
        rows.append({
            "family": r["family"], "carried": r["carried"], "n": r["n"], "level": r["level"],
            "tau": r["tau"], "freq": r["freq"], "rescales": r["rescales"], "oracle_u": r["oracle_u"],
            "tightm_bound_u": total, "terms_u": t,
            "share": {k: v / total for k, v in t.items()},
            "over_oracle": total / r["oracle_u"],
            "over_oracle_without_carried": no_carry / r["oracle_u"],
            "poly_over_oracle": None if variant or not r["freq"] else kcheck.poly_bound(S, r["tau2"], r["rescales"], r["freq"]) / r["oracle_u"],
        })  # fmt: skip

    def rng(xs: list[float]) -> list[float]:
        return [min(xs), max(xs)] if xs else []

    summary = {}
    for fam in ("equal", "rising"):
        for car in ("lane", "outside"):
            sel = [x for x in rows if x["family"] == fam and x["carried"] == car]
            key = f"{fam}/{car}"
            summary[key] = {
                "rows": len(sel),
                "over_oracle": rng([x["over_oracle"] for x in sel]),
                "over_oracle_without_carried": rng([x["over_oracle_without_carried"] for x in sel]),
                "share": {k: rng([x["share"][k] for x in sel]) for k in sel[0]["share"]}
                if sel
                else {},
                "poly_over_oracle": rng(
                    [x["poly_over_oracle"] for x in sel if x["poly_over_oracle"] is not None]
                ),
            }
            top = max(sel, key=lambda x: x["over_oracle"]) if sel else None
            if top:
                summary[key]["loosest_row"] = {
                    "n": top["n"], "level": top["level"], "tau": top["tau"], "freq": top["freq"],
                    "over_oracle": top["over_oracle"], "share": top["share"],
                }  # fmt: skip
    out = {
        "what": "kernel-tightm (lane) and kernel-variant-tightm (outside) split into terms on the sheet's equal and rising rows where their hypotheses hold; units of u = 2^-24; terms as in discovery/kterms.py",
        "terms_sum_to_kcheck_bound_rel_err": worst,
        "summary": summary,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "T7-kernel-terms.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("terms sum to kcheck's bound, worst rel err", worst)
    for k, v in summary.items():
        print(k, v["rows"], "rows; bound/oracle", [round(x, 2) for x in v["over_oracle"]],
              "without carried", [round(x, 2) for x in v["over_oracle_without_carried"]])  # fmt: skip
        for t, s in v["share"].items():
            print(f"   {t:9s} {s[0]:.3f}-{s[1]:.3f}")
        if v["poly_over_oracle"]:
            print("   T2.3c bound/oracle", [round(x, 2) for x in v["poly_over_oracle"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
