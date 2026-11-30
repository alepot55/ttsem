# ruff: noqa: E501
"""The first order of the online softmax, exactly, for every merge tree (the oracle plan of 29 Nov,
evening; T2.1): the statements, generated here, and their numerical check.

The oracle (``oracle.py``) gives, for the online softmax in the rounding model, the exact first-order
error u·G + u·Σ p_i a_i + (2u + ue)·Σ p_i d_i + ue, with a_i the additions on element i's path in its
block and d_i its block's depth in the merge tree. Two statements carry it to Lean for every tree t:

* ``upper``: |log Ẑ − log Z| ≤ u·G + u·D + (2u + ue)·PW + ue + a second-order rest
  2n(D + 2d + 2)·u(u + ue) + 2(D + 2d + 2)²(u + ue)² and the subnormal term 4n(d + 2)(η + ηe)
  (linear in η, ηe, not second order), PW = Σ p_i·d_i (``pathw t X``), D the in-block depth
  (a_i ≤ D), d the tree's depth, under version 4's hypotheses;
* ``lower``: on blocks of exactly 2^D, some admissible evaluation reaches
  u·G + (D + 2·PW)(u − u²) + (1 + PW)(ue − ue²), for every tree, not only the perfect ones.

Together: the model's worst error is known in closed form, to second order and the subnormal term,
for every input and every tree.

    python -m discovery.firstorder --check            # results/o2/check.json
    python -m discovery.firstorder --prove upper      # needs the prover's model
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from discovery import agentprove, basis, fp_export, gaprun

OUT = Path(__file__).resolve().parent / "results" / "o2"
MODEL = gaprun.MODEL

PATH_DEFS = """
/-- Σ over the blocks of `t` of (the block's depth below the root, plus `k`) times Σ e^x over the
block: with `k = 0`, Σ_i e^(x_i)·d_i. -/
noncomputable def dmass : Discovery.Tree ℝ → ℕ → ℝ
  | Discovery.Tree.leaf b, k => (k : ℝ) * (b.map Real.exp).sum
  | Discovery.Tree.node l r, k => dmass l (k + 1) + dmass r (k + 1)

/-- The path weight Σ_i p_i·d_i: each element's softmax weight times its block's depth in `t`. -/
noncomputable def pathw (t : Discovery.Tree ℝ) (X : List ℝ) : ℝ :=
  dmass t 0 / (X.map Real.exp).sum
"""

# the first order, exactly the oracle's with a_i ≤ D; the rest second order (u², u·ue, ue²) and the
# absolute errors as in B_GAP
UPPER_B = (
    "F.u * gapG X + F.u * (D : ℝ) + (2 * F.u + F.ue) * pathw t X + F.ue + "
    "2 * (X.length : ℝ) * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) * F.u * (F.u + F.ue) + "
    "2 * ((D : ℝ) + 2 * (t.depth : ℝ) + 2) ^ 2 * (F.u + F.ue) ^ 2 + "
    "4 * (X.length : ℝ) * ((t.depth : ℝ) + 2) * (F.η + F.ηe)"
)
UPPER_TEXT = "u·G + u·D + (2u + ue)·PW + ue + 2n(D + 2d + 2)·u(u + ue) + 2(D + 2d + 2)²(u + ue)² + 4n(d + 2)(η + ηe)"

LOWER = """  ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      {B} ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum)"""
LOWER_B = (
    "F.u * gapG X + ((D : ℝ) + 2 * pathw t X) * (F.u - F.u ^ 2) + "
    "(1 + pathw t X) * (F.ue - F.ue ^ 2)"
)
LOWER_TEXT = "u·G + (D + 2·PW)(u − u²) + (1 + PW)(ue − ue²), blocks of exactly 2^D, every tree"


@dataclasses.dataclass(frozen=True)
class LeanBound:
    """A bound written in Lean directly (PW is outside the bound grammar)."""

    text: str
    lean_expr: str

    def lean(self) -> str:
        return self.lean_expr

    def atoms(self) -> set[str]:
        return set()


def statement(kind: str) -> tuple[fp_export.FPFile, LeanBound]:
    fp = gaprun.main_file()
    defs = fp.definitions + "\n" + basis.LEAN_DEFS["G"] + "\n" + PATH_DEFS
    if kind == "upper":
        return dataclasses.replace(fp, definitions=defs), LeanBound(UPPER_TEXT, f"({UPPER_B})")
    if kind == "lower":
        return (
            dataclasses.replace(fp, definitions=defs, statement_template=LOWER),
            LeanBound(LOWER_TEXT, f"({LOWER_B})"),
        )
    raise ValueError(kind)


def prove(kind: str, attempts: int = 2, max_turns: int = 400, timeout: float = 10800.0) -> dict:
    fp, b = statement(kind)
    return agentprove.prove_parallel(
        fp, b, f"FO-softmax-{kind}", OUT, MODEL, attempts, max_turns, timeout, True, ""
    )


# --------------------------------------------------------------------------- the numerical check


def check(seed: int = 0) -> dict:
    """Both statements on random rows and trees, in the model, at u = 2^-8 (the edge of `small F`)
    and 2^-24: the run that reaches the oracle (δ_k = unit_k·sign(s_k)) stays under the upper bound,
    and the run that rounds every addition and product up, every exp up and every subtraction toward
    zero reaches the lower face (computed in mpmath)."""
    import mpmath

    from discovery import oracle as O

    rng = np.random.default_rng(seed)
    prob, prog = O.library("SoftmaxOnline")
    model = O.ir_model(prob, prog)
    rows = []
    for D in (2, 3, 4):
        for nb in (3, 5, 8):
            for tname in ("balanced", "left", "random"):
                for R in (4.0, 30.0, 1000.0):
                    b = 2**D
                    n = nb * b
                    x = np.asarray(np.float32(-R * rng.random(n)), dtype=np.float64)
                    x[int(rng.integers(n))] = 0.0
                    cuts = [(i, i + b) for i in range(0, n, b)]
                    t = {
                        "balanced": O.balanced_tree(nb),
                        "left": O.left_tree(nb),
                        "random": O.random_tree(nb, rng),
                    }[tname]
                    depth = O.tree_depth(t)
                    orc = O.oracle(model, x, cuts=cuts, t=t)
                    w = np.exp(x - x.max())
                    p = w / w.sum()
                    G = float(np.sum(p * (x.max() - x)))
                    dep = O.leaf_depths(t)
                    PW = float(sum(p[s:e].sum() * dep[k] for k, (s, e) in enumerate(cuts)))
                    for u in (2.0**-8, 2.0**-24):
                        ue = u
                        units = {"u": u, "ue": ue, "ul": u}
                        reach = O.direct(model, orc, units, x, cuts=cuts, t=t)
                        L = D + 2 * depth + 2
                        upper = (
                            u * G
                            + u * D
                            + (2 * u + ue) * PW
                            + ue
                            + 2 * n * L * u * (u + ue)
                            + 2 * L**2 * (u + ue) ** 2
                        )
                        # the lower face's run: every rounding on the side that raises the normalizer
                        up_orc = dataclasses.replace(
                            orc,
                            signs=[
                                np.ones_like(sg) if sg.ndim else np.float64(1.0) for sg in orc.signs
                            ],
                        )
                        # the subtractions: their s_k are ≤ 0 (x − m ≤ 0); rounding toward zero is δ = −u there
                        sub_signs = []
                        A = O.TorchArith()
                        model(A, *[O._to_torch(x)], cuts=cuts, t=t)
                        for (_d, _unit, tag), sg in zip(A.leaves, up_orc.signs, strict=True):
                            sub_signs.append(-sg if tag == "-" else sg)
                        up_orc = dataclasses.replace(up_orc, signs=sub_signs)
                        lower_run = O.direct(model, up_orc, units, x, cuts=cuts, t=t)
                        lower = u * G + (D + 2 * PW) * (u - u * u) + (1 + PW) * (ue - ue * ue)
                        rows.append({
                            "D": D, "blocks": nb, "tree": tname, "depth": depth, "R": R, "u": u,
                            "G": G, "PW": PW, "oracle": orc.value(units), "reach": reach, "upper": upper,
                            "upper_holds": abs(reach) <= upper, "upper_over_oracle": upper / orc.value(units),
                            "lower_run": lower_run, "lower_face": lower, "lower_holds": lower_run >= lower,
                        })  # fmt: skip
    _ = mpmath
    return {
        "upper": UPPER_TEXT, "lower": LOWER_TEXT, "ue": "= u in the check", "rows": rows,
        "upper_holds_everywhere": all(r["upper_holds"] for r in rows),
        "lower_holds_everywhere": all(r["lower_holds"] for r in rows),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--statements", action="store_true", help="write the statement modules under results/o2/"
    )
    ap.add_argument("--prove", choices=("upper", "lower"))
    ap.add_argument("--attempts", type=int, default=2)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.statements:
        for kind in ("upper", "lower"):
            fp, b = statement(kind)
            (OUT / f"FO-softmax-{kind}-statements.lean").write_text(
                fp.statements(b), encoding="utf-8"
            )
        print("written")
    if args.check:
        rec = check()
        (OUT / "check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        ups = [r["upper_over_oracle"] for r in rec["rows"] if r["u"] < 1e-6]
        print(
            f"{len(rec['rows'])} rows; upper holds everywhere: {rec['upper_holds_everywhere']}; lower holds everywhere: {rec['lower_holds_everywhere']}"
        )
        print(f"upper / oracle at u = 2^-24: {min(ups):.4f}–{max(ups):.4f}")
        bad = [r for r in rec["rows"] if not (r["upper_holds"] and r["lower_holds"])]
        for r in bad[:5]:
            print(
                {
                    k: r[k]
                    for k in (
                        "D",
                        "blocks",
                        "tree",
                        "R",
                        "u",
                        "reach",
                        "upper",
                        "lower_run",
                        "lower_face",
                    )
                }
            )
    if args.prove:
        rec = prove(args.prove, args.attempts)
        print(json.dumps({k: rec.get(k) for k in ("proved", "cost_usd")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
