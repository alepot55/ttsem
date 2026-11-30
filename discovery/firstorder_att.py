# ruff: noqa: E501
"""T2.2 of the oracle plan (night of 29-30 Nov): the attention with one exp per key shared by both
sums (``discover.ATT_SHARED_DEFS``, the model of the afternoon's second check), its first order for
every merge tree in the path-weighted centred form, as a Lean statement, and its numerical check.

The oracle (``oracle.attention_shared_closed``) gives the exact first order (signed partial sums
over subtrees) and the bound by the triangle inequality, coefficient 1 on every term:

    u·Σ p_i (M − s_i)|v_i − o| + u·Σ p_i |v_i| (1 + a_i + 2 d_i) + u·|o| (1 + Σ p_i (a_i + 2 d_i))
      + ue·Σ p_i |v_i − o| (1 + d_i),

a_i the additions on element i's path in its block (≤ D), d_i its block's depth in the merge tree.
The statement takes it with a_i ≤ D, the path weights as Lean functions of the tree (``admass``,
``apathw``), and a second-order rest 64n(D + 2d + 2)²(u + ue)²·max|v| plus the absolute errors of
the proved uniform bound (results/t4, round 2's second candidate). Not proved; the check is on the
runs that reach the oracle (δ_k = unit_k·sign(s_k)), at u = 2^-24 and 2^-8, ue = u.

    python -m discovery.firstorder_att --statements   # results/o2/FO-attention-upper-statements.lean
    python -m discovery.firstorder_att --check        # results/o2/FO-attention-check.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from discovery import discover

OUT = Path(__file__).resolve().parent / "results" / "o2"

ATT_PATH_DEFS = """
/-- Σ over the blocks of `t` of (the block's depth below the root, plus `k`) times Σ e^s·g over the
block. -/
noncomputable def admass (g : ℝ × ℝ → ℝ) : Discovery.Tree (ℝ × ℝ) → ℕ → ℝ
  | Discovery.Tree.leaf b, k => (k : ℝ) * (b.map fun e => Real.exp e.1 * g e).sum
  | Discovery.Tree.node l r, k => admass g l (k + 1) + admass g r (k + 1)

/-- The path weight Σ_i p_i·g_i·d_i: each key's softmax weight times `g` times its block's depth. -/
noncomputable def apathw (g : ℝ × ℝ → ℝ) (t : Discovery.Tree (ℝ × ℝ)) (X : List (ℝ × ℝ)) : ℝ :=
  admass g t 0 / (X.map fun e => Real.exp e.1).sum
"""

UPPER_B = (
    "F.u * xmom (lmax (X.map Prod.fst)) (aout X) X"
    " + F.u * (1 + (D : ℝ)) * vmom 1 1 0 X + 2 * F.u * apathw (fun e => |e.2|) t X"
    " + F.u * |aout X| * (1 + (D : ℝ) + 2 * apathw (fun _ => 1) t X)"
    " + F.ue * vmom 1 1 (aout X) X + F.ue * apathw (fun e => |e.2 - aout X|) t X"
    " + 64 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2"
    " * lmax ((X.map Prod.snd).map abs)"
    " + 8 * (X.length : ℝ) * F.η * (1 + lmax ((X.map Prod.snd).map abs))"
    " + 8 * (X.length : ℝ) * ((t.depth : ℝ) + 1) * F.ηe * lmax ((X.map Prod.snd).map abs)"
)
UPPER_TEXT = (
    "u·Σp(M − s)|v − o| + u·Σp|v|(1 + D + 2d_i) + u|o|(1 + D + 2·PW) + ue·Σp|v − o|(1 + d_i)"
    " + 64n(D + 2d + 2)²(u + ue)²·max|v| + 8nη(1 + max|v|) + 8n(d + 1)ηe·max|v|"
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
    fp = discover.attention_shared_file()
    fp = dataclasses.replace(fp, definitions=fp.definitions + "\n" + ATT_PATH_DEFS)
    return fp, LeanBound(UPPER_TEXT, f"({UPPER_B})")


def check(seed: int = 0) -> dict:
    """The statement's bound against the run that reaches the oracle, in the model."""
    from discovery import oracle as O

    rng = np.random.default_rng(seed)
    rows = []
    for D in (2, 3, 4):
        for nb in (3, 5, 8):
            for tname in ("balanced", "left", "random"):
                for R in (4.0, 30.0, 100.0):
                    b = 2**D
                    n = nb * b
                    s = np.asarray(np.float32(-R * rng.random(n)), dtype=np.float64)
                    s[int(rng.integers(n))] = 0.0
                    v = np.asarray(np.float32(rng.standard_normal(n)), dtype=np.float64)
                    cuts = [(i, i + b) for i in range(0, n, b)]
                    t = {
                        "balanced": O.balanced_tree(nb),
                        "left": O.left_tree(nb),
                        "random": O.random_tree(nb, rng),
                    }[tname]
                    depth = O.tree_depth(t)
                    dep = O.leaf_depths(t)
                    orc = O.oracle(O.attention_shared, s, v, cuts, t)
                    M = float(s.max())
                    w = np.exp(s - M)
                    p = w / w.sum()
                    o = float(np.sum(p * v))
                    dpath = np.zeros(n)
                    for k, (lo, hi) in enumerate(cuts):
                        dpath[lo:hi] = dep[k]
                    Gc = float(np.sum(p * (M - s) * np.abs(v - o)))
                    Sv = float(np.sum(p * np.abs(v)))
                    Svd = float(np.sum(p * np.abs(v) * dpath))
                    PW = float(np.sum(p * dpath))
                    Sc = float(np.sum(p * np.abs(v - o)))
                    Scd = float(np.sum(p * np.abs(v - o) * dpath))
                    vmax = float(np.max(np.abs(v)))
                    for u in (2.0**-8, 2.0**-24):
                        ue = u
                        units = {"u": u, "ue": ue, "ul": u}
                        reach = O.direct(O.attention_shared, orc, units, s, v, cuts, t)
                        first = (
                            u * Gc
                            + u * (1 + D) * Sv
                            + 2 * u * Svd
                            + u * abs(o) * (1 + D + 2 * PW)
                            + ue * Sc
                            + ue * Scd
                        )
                        rest = 64 * n * (D + 2 * depth + 2) ** 2 * (u + ue) ** 2 * vmax
                        bound = first + rest
                        hyp = (depth + D + 1) * (u + ue + u) <= 1 / 16 and R * u <= 1 / 16
                        rows.append({
                            "D": D, "blocks": nb, "tree": tname, "depth": depth, "R": R, "u": u,
                            "oracle": orc.value(units), "reach": reach, "first_order": first, "bound": bound,
                            "hypotheses_hold": hyp, "holds": abs(reach) <= bound,
                            "first_over_oracle": first / orc.value(units),
                        })  # fmt: skip
    ok = [r for r in rows if r["hypotheses_hold"]]
    return {
        "statement": UPPER_TEXT, "ue": "= u in the check", "rows": rows,
        "rows_with_hypotheses": len(ok),
        "holds_everywhere_with_hypotheses": all(r["holds"] for r in ok),
        "holds_everywhere": all(r["holds"] for r in rows),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--statements", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.statements:
        fp, b = statement()
        (OUT / "FO-attention-upper-statements.lean").write_text(fp.statements(b), encoding="utf-8")
        print("written")
    if args.check:
        rec = check()
        (OUT / "FO-attention-check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        ok = [r for r in rec["rows"] if r["hypotheses_hold"]]
        f24 = [r["first_over_oracle"] for r in rec["rows"] if r["u"] < 1e-6]
        print(
            len(rec["rows"]),
            "rows;",
            len(ok),
            "with the hypotheses; holds there:",
            rec["holds_everywhere_with_hypotheses"],
            "; holds on all rows:",
            rec["holds_everywhere"],
        )
        print(f"first order / oracle at u = 2^-24: {min(f24):.3f}–{max(f24):.3f}")
        b24 = [r["bound"] / abs(r["reach"]) for r in rec["rows"] if r["u"] < 1e-6]
        b8 = [
            r["bound"] / abs(r["reach"])
            for r in rec["rows"]
            if r["u"] > 1e-6 and r["hypotheses_hold"]
        ]
        print(
            f"bound / reached error at 2^-24: {min(b24):.3f}–{max(b24):.3f}; at 2^-8 (with hypotheses): {min(b8) if b8 else float('nan'):.3f}–{max(b8) if b8 else float('nan'):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
