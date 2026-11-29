"""T2 of the plan of 29 Nov 2026: the complete lower face of the gap theorem.

N2 proved that the model admits an evaluation with error ≥ u·G, on one block. The plan asks for
the lower face on every merge tree, for an evaluation that also reaches the depth terms
(error ≥ u·G + a·(D + 2d)·u + b·(d + 1)·ue − rest, with a and b explicit, at least on balanced
trees), for the ratio of the proved bound to the proved lower face as a number (the tightness in
the model, beside the one in float32), and for the variant of the model in which exp(0) = 1, as a
machine computes it. The form of the lower face is the plan's (given from outside); a = b = 1
and the rests below are my instantiation. Three statements, each given to provers:

* ``every-tree`` (L1): for every merge tree whose blocks have at most 2^D elements, an evaluation
  with error ≥ u·G (only the subtractions round, towards zero, by u: N1's telescoping read
  backwards);
* ``perfect`` (L2): for every perfect merge tree (every leaf at the same depth d) whose blocks
  have exactly 2^D elements, an evaluation with error ≥ u·G + (D + 2d)·u + (d + 1)·ue −
  (D + 2d)·u² − (d + 1)·ue² (a = b = 1);
* ``exp0`` (L3): the same trees in the variant where exp(0) = 1 and a multiplication by exactly 1
  is exact: an evaluation with error ≥ u·G + (D + d)·u − (D + d)·u², for every row. In the variant
  the side of a merge that holds the larger maximum is exact, so a bound that holds for every row
  can promise only the additions there;
* ``exp0-rising`` (L4): the variant on rows whose block maxima rise along the leaves: the first
  block is on the smaller side of every merge, so the share of its terms below its maximum
  (``wfirst``) pays an exp, and at every merge a product and an exp: error ≥ u·G + (D + d)·u +
  wfirst·(ue + d·(u + ue)) − rest. As wfirst → 1 this is L2's face: the variant's bound is
  reached too, on such rows.

    python -m discovery.lowerface --kind every-tree --attempts 2
    python -m discovery.lowerface --kind perfect
    python -m discovery.lowerface --kind exp0
    python -m discovery.lowerface --kind exp0-rising
    python -m discovery.lowerface --ratio          # results/t2/model-ratio.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

from discovery import agentprove, bound, fp_export, gaprun

OUT = Path(__file__).parent / "results" / "t2"
MODEL = gaprun.MODEL

PERFECT_DEF = """
/-- A perfect merge tree: every leaf at the same depth. -/
def perfect : Discovery.Tree ℝ → Prop
  | Discovery.Tree.leaf _ => True
  | Discovery.Tree.node l r => perfect l ∧ perfect r ∧ l.depth = r.depth
"""

EXP0_DEFS = """
/-- The variant of the model in which `exp 0 = 1` exactly, as a machine computes it. -/
def fexp0 (F : Discovery.Rounding) (x v : ℝ) : Prop := (x = 0 ∧ v = 1) ∨ (x ≠ 0 ∧ F.exp x v)

/-- The variant in which a multiplication by exactly `1` is exact. -/
def fmul1 (F : Discovery.Rounding) (a b v : ℝ) : Prop := (b = 1 ∧ v = a) ∨ (b ≠ 1 ∧ F.mul (a * b) v)

/-- Pass `a` on one block `A` in the variant: as `fblock_a`, with `fexp0` for `exp`. -/
def fblock_e (F : Discovery.Rounding) (D : ℕ) (A : List (ℝ)) (st : State_a) : Prop :=
  ∃ v_m v_d r1 r2,
    r1 = lmax A ∧
    v_m = r1 ∧
    Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - v_m) q1 ∧ fexp0 F q1 q2 ∧ y = q2) A r2 ∧
    v_d = r2 ∧
    st = ⟨v_m, v_d⟩

/-- Pass `a`, two adjacent summaries merged in the variant: as `fmerge_a`, with `fexp0` for `exp`
and `fmul1` for the products. -/
def fmerge_e (F : Discovery.Rounding) (L R st : State_a) : Prop :=
  ∃ v_m v_d r1 r2 r3 r4 r5 r6 r7,
    v_m = (max L.m R.m) ∧
    F.add (L.m - v_m) r1 ∧
    fexp0 F r1 r2 ∧
    fmul1 F L.d r2 r3 ∧
    F.add (R.m - v_m) r4 ∧
    fexp0 F r4 r5 ∧
    fmul1 F R.d r5 r6 ∧
    F.add (r3 + r6) r7 ∧
    v_d = r7 ∧
    st = ⟨v_m, v_d⟩
"""

_ERR = "Real.log (znorm st) - Real.log ((X.map Real.exp).sum)"

EVERY_TREE = f"""  ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → (∀ b ∈ t.leaves, b ≠ [] ∧ b.length ≤ 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      {{B}} ≤ {_ERR}"""

PERFECT = f"""  ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) t st ∧
      {{B}} - ((D : ℝ) + 2 * (t.depth : ℝ)) * F.u ^ 2 - ((t.depth : ℝ) + 1) * F.ue ^ 2 ≤
        {_ERR}"""

EXP0 = f"""  ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_e F D) (fmerge_e F) t st ∧
      {{B}} - ((D : ℝ) + (t.depth : ℝ)) * F.u ^ 2 ≤ {_ERR}"""

RISING_DEF = """
/-- The mass of the first block's terms below that block's maximum, as a share of the row's:
in the variant their exps are not at 0, so the model may round them. -/
noncomputable def wfirst (t : Discovery.Tree ℝ) (X : List ℝ) : ℝ :=
  (((t.leaves.headD []).filter (fun x => x < lmax (t.leaves.headD []))).map Real.exp).sum /
    (X.map Real.exp).sum
"""

# The variant on rows whose block maxima rise along the tree's leaves: at every merge the left side
# holds the smaller maximum, so the first block's mass is rescaled at every level and its terms
# below the block's maximum are not exp(0); the rest pays the additions only.
EXP0_RISING = f"""  ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ) (t : Discovery.Tree ℝ),
    t.flat = X → perfect t → (∀ b ∈ t.leaves, b.length = 2 ^ D) →
    (t.leaves.map lmax).Pairwise (· < ·) →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_e F D) (fmerge_e F) t st ∧
      {{B}} + wfirst t X * (F.ue + (t.depth : ℝ) * (F.u + F.ue)) -
          ((D : ℝ) + 2 * (t.depth : ℝ)) * F.u ^ 2 - ((t.depth : ℝ) + 1) * F.ue ^ 2 ≤ {_ERR}"""

KINDS = {
    "every-tree": (EVERY_TREE, "u*G", ""),
    "exp0-rising": (EXP0_RISING, "u*G + (D + d)*u", PERFECT_DEF + EXP0_DEFS + RISING_DEF),
    "perfect": (PERFECT, "u*G + (D + 2*d)*u + (d+1)*ue", PERFECT_DEF),
    "exp0": (EXP0, "u*G + (D + d)*u", PERFECT_DEF + EXP0_DEFS),
}


def statement(kind: str) -> tuple[fp_export.FPFile, bound.Bound]:
    template, btext, defs = KINDS[kind]
    fp = gaprun.main_file()
    fp = dataclasses.replace(fp, definitions=fp.definitions + defs, statement_template=template)
    return fp, bound.parse(btext, "softmax")


def prove(kind: str, attempts: int, max_turns: int, timeout: float) -> dict:
    fp, b = statement(kind)
    return agentprove.prove_parallel(
        fp, b, f"Lower-{kind}", OUT, MODEL, attempts, max_turns, timeout, True, ""
    )


# --------------------------------------------------------------------------- the ratio


def ratio_table() -> dict:
    """The proved bound over the proved lower face, in float32's parameters (u = 2^-24,
    ue = 4u, the η terms of B_GAP at n = 2^(D+d)), on perfect trees: the tightness in the model,
    for G = 0 and for G = ln n (the largest G a row of n logits can have)."""
    u = 2.0**-24
    ue = 4 * u
    b_gap = bound.parse(gaprun.B_GAP, "softmax")
    rows = []
    for D in (6, 7, 8):
        for d in (0, 2, 4, 6):
            n = 2 ** (D + d)
            for G in (0.0, math.log(n)):
                env = {"u": u, "ue": ue, "ul": 5 * u, "eta": 2.0**-150, "etae": 2.0**-148}
                env.update({"G": G, "D": D, "d": d, "n": n})
                up = b_gap.value(env)
                low_l2 = u * G + (D + 2 * d) * (u - u * u) + (d + 1) * (ue - ue * ue)
                low_l3 = u * G + (D + d) * (u - u * u)
                rows.append(
                    {
                        "D": D,
                        "d": d,
                        "n": n,
                        "G": G,
                        "B_u": up / u,
                        "lower_model_u": low_l2 / u,
                        "ratio_model": up / low_l2,
                        "lower_exp0_every_row_u": low_l3 / u,
                        "ratio_exp0_every_row": up / low_l3,
                    }
                )
    return {"B": gaprun.B_GAP, "params": {"u": "2^-24", "ue": "4u"}, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=sorted(KINDS))
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=10800.0)
    ap.add_argument("--ratio", action="store_true")
    ap.add_argument("--check", action="store_true", help="compile the statements only")
    args = ap.parse_args(argv)
    if args.ratio:
        rec = ratio_table()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "model-ratio.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        for r in rec["rows"]:
            print(
                r["D"],
                r["d"],
                round(r["G"], 2),
                round(r["ratio_model"], 3),
                round(r["ratio_exp0_every_row"], 3),
            )
        return 0
    if args.check:
        from discovery import fpbound
        from discovery import prove as prv

        for kind in KINDS:
            fp, b = statement(kind)
            work = prv.WORKDIR / "lowerface-check" / kind
            work.mkdir(parents=True, exist_ok=True)
            src = work / f"{fpbound.STATEMENTS}.lean"
            src.write_text(fp.statements(b), encoding="utf-8")
            out, _ = prv.run_lean(src, olean=work / f"{fpbound.STATEMENTS}.olean")
            errs = [m for m in prv.parse_messages(out) if m.severity == "error"]
            print(kind, "ok" if not errs else errs[0].text[:400])
        return 0
    rec = prove(args.kind, args.attempts, args.max_turns, args.timeout)
    print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
