# ruff: noqa: E501
"""Step 4 of the night of 29-30 Nov: Welford, from the validated closed form toward a proof.

1. Why the bound the loop proved (``results/t4/welford-loop2.json``, round 2, candidate 1),

       B₁ = 6(D + d + 2)·u·Var + 2d(2d + 1)(D + d + 2)·u·Rng·Labs,

   is 4.5–4.9 times the oracle on one block and 7.5–17,088 times on perfect trees of depth 1–5
   (``results/t4/welford-model-ratio.json``): the oracle's closed form (``oracle.welford_closed``)
   split, row by row, into a variance part (the roundings that perturb a centred sum of squares,
   weight 1/n each) and a level part (the roundings that perturb a mean, weight
   2(n_v/n)(mean_v − mean)), and B₁ split the same way.

2. A first-order bound with the closed form's shape and atoms a Lean statement can carry:

       u·[(max(D, 2) + 2d + 4)·Var + (2(D + 1)·Labs·MDb + (2·Labs + 6·Rng)·MDi) / n],

   MDb = Σ_blocks n_b·|mean_b − mean|, MDi = Σ_merges n_v·|mean_v − mean| (the deviations of the
   block and subtree means from the row's mean), plus the second-order and absolute rests of the
   proved statement. Checked against the oracle on the ratio file's rows and on random blockings
   and trees; written as a Lean statement (compiled, not proved). ``second_order`` runs the four
   runs that reach the oracle at u = 2⁻¹² … 2⁻²⁴, where the statement's hypotheses hold: the
   candidate plus the proved rest covers them all; where the first order is tight the error exceeds
   it by the second order only, and uses at most 2·10⁻⁴ of the rest (the first version, at 2⁻⁸ and
   2⁻¹², tested nothing beyond the first order; step 10 of the night).

3. The route to a proof, the softmax's technique (an invariant for every constant c):
   (a) exact, proved in ``results/o2/FO-welford-route.lean``: S_v(c) = q_v + n_v·(μ_v − c)² adds
       along the merge (``merge_centre``) and equals Σ_{x∈v}(x − c)² on a block
       (``block_centre``), for every c;
   (b) the invariant per node, for every c: |q̂_v + n_v(μ̂_v − c)² − Σ_{x∈v}(x − c)²| ≤ u·E_v(c)
       + rest, E_v(c) the closed form's terms with |mean_w − mean| replaced by |mean_w − c|; the
       local step is the eight roundings of q (6X + q_L + q_R + q_v) plus
       n_v·(μ̂_v − μ*_v)·(μ̂_v + μ*_v − 2c), μ*_v the exact merge of the computed children, whose
       cross term is second order;
   (c) at the root c = mean: |q̂ − Q| ≤ u·E(mean) + rest + n(μ̂ − mean)², the last term second
       order, then the output's division;
   (d) E(mean) ≤ the statement's first order: Σ over a block's sum tree ≤ D·q_b (≤ D·n_b·Labs for
       the sum of x), Σ_merges (6X + q_L + q_R + q_v) = 5·Σ X + 2·Σ q_v ≤ 5(Q − Σ q_b) + 2dQ, and
       |Δ_v| ≤ Rng.

    python -m discovery.welfordfo                # results/o2/FO-welford-split.json
    python -m discovery.welfordfo --statements   # results/o2/FO-welford-statements.lean
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from discovery import discover
from discovery import oracle as O
from discovery import welfordmodel as WM

OUT = Path(__file__).resolve().parent / "results" / "o2"
RATIO = Path(__file__).resolve().parent / "results" / "t4" / "welford-model-ratio.json"


def split(x: np.ndarray, cuts, t, inner: str = "pairwise") -> dict[str, float]:
    """``oracle.welford_closed`` term by term, in units of u: the variance part, the level part,
    and the two deviation atoms MDb, MDi (divided by n)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    mean = float(np.mean(x))
    V = L = MDb = MDi = 0.0
    for a, b in cuts:
        seg = x[a:b]
        nb = seg.size
        mb = float(np.mean(seg))
        dev = abs(mb - mean)
        L += sum(2 * abs(v) * dev / n for v in O._pair_nodes(seg, inner))  # the block's sum of x
        L += 2 * (nb / n) * dev * abs(mb)  # the division by n_b
        sq = (seg - mb) ** 2
        V += 3 * float(np.sum(sq)) / n + sum(v / n for v in O._pair_nodes(sq, inner))
        MDb += nb * dev / n

    def st(a: int, b: int) -> tuple[int, float, float]:
        seg = x[a:b]
        mu = float(np.mean(seg))
        return seg.size, mu, float(np.sum((seg - mu) ** 2))

    for (la, lb), (ra, rb) in O._internal(t, cuts):
        nL, mL, qL = st(la, lb)
        nR, mR, qR = st(ra, rb)
        nv, mv, qv = st(la, rb)
        dev = abs(mv - mean)
        delta = mR - mL
        X = delta * delta * nL * nR / nv
        L += 6 * abs(delta) * nR * dev / n + 2 * (nv / n) * dev * abs(mv)
        V += 6 * X / n + (qL + qR) / n + qv / n
        MDi += nv * dev / n
    V += float(np.sum((x - mean) ** 2)) / n  # the output's division
    return {"var_part": V, "level_part": L, "MDb": MDb, "MDi": MDi}


def candidate(x: np.ndarray, D: int, d: int, s: dict[str, float]) -> dict[str, float]:
    """The closed-form bound's first-order part (units of u), split as the oracle is split."""
    var = float(np.mean((x - x.mean()) ** 2))
    Labs = float(np.max(np.abs(x)))
    Rng = float(x.max() - x.min())
    cv = (max(D, 2) + 2 * d + 4) * var
    cl = 2 * (D + 1) * Labs * s["MDb"] + (2 * Labs + 6 * Rng) * s["MDi"]
    return {"var": cv, "level": cl, "total": cv + cl}


def explain() -> dict:
    """The ratio file's 50 rows, rebuilt with the same draws, each split."""
    ref = json.loads(RATIO.read_text(encoding="utf-8"))["rows"]
    rng = np.random.default_rng(0)
    out, k = [], 0
    for D in (4, 7):
        for d in (0, 1, 2, 3, 5):
            for name, x in WM.rows(D, d, rng).items():
                r = ref[k]
                k += 1
                assert (r["D"], r["d"], r["row"]) == (D, d, name)
                b = 2**D
                cuts = [(i, i + b) for i in range(0, x.size, b)]
                t = O.balanced_tree(2**d)
                s = split(x, cuts, t)
                closed = O.welford_closed(x, cuts, t)["u"]
                assert abs(s["var_part"] + s["level_part"] - closed) <= 1e-9 * max(closed, 1e-300)
                var = float(np.mean((x - x.mean()) ** 2))
                Rng, Labs = r["Rng"], r["Labs"]
                T1 = 6 * (D + d + 2) * var
                T2 = 2 * d * (2 * d + 1) * (D + d + 2) * Rng * Labs
                orc = s["var_part"] + s["level_part"]
                means = [float(np.mean(x[a:e])) for a, e in cuts]
                cand = candidate(x, D, d, s)
                out.append({
                    "D": D, "d": d, "row": name, "variance": var, "Rng": Rng, "Labs": Labs,
                    "B1_u": r["B1_u"], "B1_var_term": T1, "B1_level_term": T2,
                    "oracle_u": orc, "oracle_from_reverse_mode": r["worst_first_order_u"],
                    "closed_form_matches_reverse_mode": bool(abs(orc - r["worst_first_order_u"]) <= 1e-6 * max(orc, 1e-12)),
                    "oracle_var_part": s["var_part"], "oracle_level_part": s["level_part"],
                    "ratio_B1_over_oracle": r["B1_u"] / orc if orc > 0 else None,
                    "var_ratio": T1 / s["var_part"] if s["var_part"] > 0 else None,
                    "level_ratio": T2 / s["level_part"] if s["level_part"] > 0 else None,
                    "spread_of_block_means": max(means) - min(means),
                    "MDb": s["MDb"], "MDi": s["MDi"],
                    "candidate_u": cand["total"], "candidate_var": cand["var"], "candidate_level": cand["level"],
                    "candidate_over_oracle": cand["total"] / orc if orc > 0 else None,
                })  # fmt: skip
    return {"rows": out}


def general(seed: int = 1, cases: int = 300) -> dict:
    """The candidate against the closed form on random blockings (blocks of 1 to 2^D elements,
    the sum along fsem's pairwise tree), random, left and balanced trees, rows at a level."""
    rng = np.random.default_rng(seed)
    worst, rows = math.inf, 0
    for _ in range(cases):
        D = int(rng.integers(0, 6))
        nb = int(rng.integers(1, 12))
        lens = rng.integers(1, 2**D + 1, size=nb)
        n = int(lens.sum())
        cuts, a = [], 0
        for ell in lens:
            cuts.append((a, a + int(ell)))
            a += int(ell)
        kind = ["random", "left", "balanced"][int(rng.integers(0, 3))]
        if kind == "random":
            t = O.random_tree(nb, rng)
        else:
            t = O.left_tree(nb) if kind == "left" else O.balanced_tree(nb)
        level = float(rng.choice([0.0, 1.0, 100.0, 1e4]))
        x = level + rng.standard_normal(n) * float(rng.choice([1e-3, 1.0, 10.0]))
        if rng.random() < 0.3:  # blocks at different levels
            for lo, hi in cuts:
                x[lo:hi] += float(rng.standard_normal()) * level / 10
        Dd = max(int(math.ceil(math.log2(int(lens.max())))) if lens.max() > 1 else 0, 0)
        s = split(x, cuts, t)
        orc = s["var_part"] + s["level_part"]
        cand = candidate(x, Dd, O.tree_depth(t), s)["total"]
        rows += 1
        if orc == 0.0:  # one element, or a constant row: no first order at all
            continue
        worst = min(worst, cand / orc)
    return {"cases": rows, "min_candidate_over_oracle": worst, "holds": bool(worst >= 1 - 1e-12)}


def second_order(seed: int = 2) -> dict:
    """The runs that reach the oracle (δ_k = u·sign), at u from 2^-12 to 2^-24, against the
    candidate's first-order part alone and with the proved statement's second-order rest, in the
    IR model. Where the statement's hypotheses hold and the second order is small, the first-order
    part alone must already cover the error reached (it is at least the oracle); the rest is
    reported with the share of it the error uses. (Step 10 of the night of 29-30 Nov: the first
    version tested at 2^-8 and 2^-12 only, where the rest is 10^3-10^6 times the error.)"""
    rng = np.random.default_rng(seed)
    prog = O.library("VarianceWelford")[1]
    model = O.ir_model("variance", prog)
    out = []
    for D, nb, tname, level in (
        (3, 4, "balanced", 1000.0),
        (3, 5, "left", 5.0),
        (4, 3, "random", 100.0),
        (2, 8, "balanced", 0.0),
    ):
        b = 2**D
        n = nb * b
        x = level + rng.integers(0, 2, size=n).astype(float) + 0.25 * rng.standard_normal(n)
        cuts = [(i, i + b) for i in range(0, n, b)]
        t = {
            "balanced": O.balanced_tree(nb),
            "left": O.left_tree(nb),
            "random": O.random_tree(nb, rng),
        }[tname]
        d = O.tree_depth(t)
        orc = O.oracle(model, x, cuts=cuts, t=t)
        s = split(x, cuts, t)
        Labs = float(np.max(np.abs(x)))
        for k in (12, 16, 20, 24):
            u = 2.0**-k
            units = {"u": u, "ue": u, "ul": u}
            reach = abs(float(O.direct(model, orc, units, x, cuts=cuts, t=t)))
            first = u * candidate(x, D, d, s)["total"]
            rest = 144 * (d + 1) ** 3 * (D + d + 2) ** 2 * u * u * Labs * Labs
            hyp = (d + D + 1) * 3 * u <= 1 / 16 and n * u <= 1
            out.append({"D": D, "blocks": nb, "tree": tname, "level": level, "u": f"2^-{k}",
                        "reach": reach, "first": first, "rest": rest,
                        "reach_over_first": reach / first if first > 0 else None,
                        "first_alone_covers": bool(reach <= first),
                        "share_of_rest_used": max(reach - first, 0.0) / rest if rest > 0 else None,
                        "holds": bool(reach <= first + rest), "hypotheses_hold": bool(hyp)})  # fmt: skip
    ok = [r for r in out if r["hypotheses_hold"]]
    return {
        "rows": out,
        "holds_where_hypotheses_hold": all(r["holds"] for r in ok),
        "max_reach_over_first_at_2^-24": max(
            r["reach_over_first"] for r in out if r["u"] == "2^-24"
        ),
        "max_share_of_rest_used": max(r["share_of_rest_used"] for r in ok),
    }


# --------------------------------------------------------------------------- the Lean statement

DEV_DEFS = """
/-- Σ over the blocks `b` of `t` of `|b|·|mean b − c|`. -/
noncomputable def bdev (c : ℝ) : Discovery.Tree ℝ → ℝ
  | Discovery.Tree.leaf b => (b.length : ℝ) * |amean b - c|
  | Discovery.Tree.node l r => bdev c l + bdev c r

/-- Σ over the merges `v` of `t` of `|v|·|mean v − c|`, `v` the elements below the merge. -/
noncomputable def idev (c : ℝ) : Discovery.Tree ℝ → ℝ
  | Discovery.Tree.leaf _ => 0
  | Discovery.Tree.node l r =>
    idev c l + idev c r + ((l.flat ++ r.flat).length : ℝ) * |amean (l.flat ++ r.flat) - c|
"""

WELFORD_B = (
    "F.u * ((max (D : ℝ) 2 + 2 * (t.depth : ℝ) + 4) * vr X"
    " + (2 * ((D : ℝ) + 1) * lmax (X.map abs) * bdev (amean X) t"
    " + (2 * lmax (X.map abs) + 6 * (lmax X - lmin X)) * idev (amean X) t) / (X.length : ℝ))"
    " + 144 * ((t.depth : ℝ) + 1) ^ 3 * ((D : ℝ) + (t.depth : ℝ) + 2) ^ 2 * F.u ^ 2"
    " * lmax (X.map abs) * lmax (X.map abs)"
    " + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η"
    " + 8 * ((X.length : ℝ) + (t.depth : ℝ)) ^ 2 * F.η * lmax (X.map abs) * lmax (X.map abs)"
)
WELFORD_TEXT = (
    "u·[(max(D,2) + 2d + 4)·Var + (2(D+1)·Labs·MDb + (2·Labs + 6·Rng)·MDi)/n]"
    " + 144(d+1)³(D+d+2)²u²·Labs² + 8(n+d)²η(1 + Labs²)"
)


@dataclasses.dataclass(frozen=True)
class LeanBound:
    text: str
    lean_expr: str

    def lean(self) -> str:
        return self.lean_expr

    def atoms(self) -> set[str]:
        return set()


def statement():
    fp = discover.statement_file(discover.TARGETS["welford"])
    fp = dataclasses.replace(fp, definitions=fp.definitions + "\n" + DEV_DEFS)
    return fp, LeanBound(WELFORD_TEXT, f"({WELFORD_B})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--statements", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.statements:
        fp, b = statement()
        (OUT / "FO-welford-statements.lean").write_text(fp.statements(b), encoding="utf-8")
        print("written")
        return 0
    rec = explain()
    rec["general"] = general()
    rec["second_order"] = second_order()
    rec["candidate"] = WELFORD_TEXT
    (OUT / "FO-welford-split.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    rows = rec["rows"]
    print(
        "closed form = reverse mode on all rows:",
        all(r["closed_form_matches_reverse_mode"] for r in rows),
    )
    for r in rows:
        print(f"D={r['D']} d={r['d']} {r['row']:24s} B1/orc={r['ratio_B1_over_oracle'] or float('nan'):9.2f}"
              f" var:{r['B1_var_term']:9.2f}/{r['oracle_var_part']:8.3f}={r['var_ratio'] or float('nan'):5.2f}"
              f" level:{r['B1_level_term']:10.1f}/{r['oracle_level_part']:9.3f}"
              f" spread={r['spread_of_block_means']:.4f} cand/orc={r['candidate_over_oracle'] or float('nan'):6.3f}")  # fmt: skip
    print("general:", rec["general"])
    print(
        "second order:",
        rec["second_order"]["holds_where_hypotheses_hold"],
        [(round(r["reach"] / (r["first"] + r["rest"]), 3)) for r in rec["second_order"]["rows"]],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
