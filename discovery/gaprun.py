"""N1, N2, N4 and N6 of the gap plan: the conjecture's bound, attacked, then given to provers.

N1–N2 on the online softmax in float32 (B_GAP); N4, its version 5 for bfloat16 and float16
(B_FORMATS); N6, its form for the attention (B_ATT). The conjecture is given from outside
(`conjecture.md`, the plan of 28 Nov 2026); the model does not propose it. Its form in the
grammar of `bound.py`, ``B_GAP`` below, is my instantiation:

* "(1 + piccolo)" in front of u·G becomes an additive n·u². A factor alone does not hold for every
  rounding the model allows (u may be as large as 1/256 there), while the second-order term of
  log Σ p_i e^(u·t_i), t_i = max − x_i, is at most 0.273·n·u² (t² e^(−(1−u)t) ≤ 0.546);
* c = 1 in (D + 2d + c)·u, and (17/16)·(d + 1)·ue: the second-order terms of −log(1 − u) and
  −log(1 − ue) under the statement's depth hypothesis;
* the underflow terms as in M5's certificate of the same program, 4n(d + 2)(η + ηe).

    python -m discovery.gaprun --kind attack      # the plan's F1: float32 runs against B_GAP
    python -m discovery.gaprun --kind prove       # N1: agents prove B_GAP (parallel attempts)
    python -m discovery.gaprun --kind lnn         # the lemma G ≤ ln n
    python -m discovery.gaprun --kind corollary   # u·ln n in place of u·G, from the two proofs
    python -m discovery.gaprun --kind lower       # N2: an admissible evaluation with error ≥ u·G
    python -m discovery.gaprun --kind table       # N2: float32 rows that maximise G, by R and n
    python -m discovery.gaprun --kind formats     # N4: agents prove B_FORMATS (version 5)
    python -m discovery.gaprun --kind formats-check  # N4: bfloat16 and float16 runs against it
    python -m discovery.gaprun --kind attention-attack  # N6: float32 runs against B_ATT
    python -m discovery.gaprun --kind attention   # N6: agents prove B_ATT
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import textwrap
from pathlib import Path

import numpy as np

from discovery import (
    adversary,
    agentprove,
    basis,
    bound,
    fp_export,
    fpbound,
    fptable,
    fsem,
    problems,
    prove,
    tightr,
)

HERE = Path(__file__).parent
OUT1 = HERE / "results" / "n1"
OUT2 = HERE / "results" / "n2"
# The model of every proposer, prover and ablation run: a parameter since 30 Nov (the variable
# DISCOVERY_MODEL), recorded in every record beside its cost. Until 29 Nov it was claude-fable-5-2;
# the account the CLI uses from 30 Nov has no Fable 5.2, and its strongest model is
# claude-opus-5-5 (a one-word probe answered on 30 Nov, results/o0/transcripts/preflight.jsonl.gz).
MODEL = os.environ.get("DISCOVERY_MODEL") or "claude-opus-5-5"
MODULE = "SoftmaxOnline"

B_GAP = "u*G + n*u^2 + (D + 2*d + 1)*u + (17/16)*(d+1)*ue + 4*n*(d+2)*(eta+etae)"
B_COR = B_GAP.replace("u*G", "u*lnn", 1)

LOWER = """  ∀ (F : Discovery.Rounding) (D : ℕ) (X : List ℝ), X ≠ [] → X.length ≤ 2 ^ D →
    ∃ (st : State_a), Discovery.Tree.FEval (fblock_a F D) (fmerge_a F) (Discovery.Tree.leaf X) st ∧
      {B} ≤ Real.log (znorm st) - Real.log ((X.map Real.exp).sum)"""

LEMMA = """  ∀ (X : List ℝ), X ≠ [] →
    gapG X ≤ {B}"""


def _program():
    lib = {m: (p, prog) for m, p, prog in fptable.library()}
    return lib[MODULE][1]


def main_file() -> fp_export.FPFile:
    """The online softmax's statement module (version 4), the one B_GAP is proved against."""
    return fp_export.export(_program(), problems.SOFTMAX, MODULE)


def lemma_file() -> fp_export.FPFile:
    """A module with G alone: ``gapG X ≤ ln n`` for every nonempty row."""
    head = "".join(f"import {m}\n" for m in (*fp_export.IMPORTS, "Discovery.Blocked"))
    defs = (
        f"{head}\n/-! The lemma G ≤ ln n of the gap plan (`discovery/gaprun.py`). -/\n\n"
        "namespace Discovery.FP.GapLog\n\nopen Discovery\n\n" + basis.LEAN_DEFS["G"]
    )
    return fp_export.FPFile(
        module="Discovery/FP/GapLog.lean",
        namespace="Discovery.FP.GapLog",
        program="",
        problem="softmax",
        library="",
        definitions=defs,
        statement_template=LEMMA,
    )


def context() -> str:
    text = (HERE / "conjecture.md").read_text(encoding="utf-8")
    return text[text.index("**Congettura") :]


def attack(out: Path, steps: int = 150) -> dict:
    """The plan's F1: the float32 adversary of M3 (every family, every blocking and order) and
    rows of range exactly R = 4, 30, 100, 1000 (`tightr.at_range`), against B_GAP."""
    prog = _program()
    b = bound.parse(B_GAP, "softmax")
    found = fpbound.attack(prog, b, steps=steps, seeds=(0, 1))
    item = {"label": "gap", "problem": "softmax", "program": prog, "B": B_GAP}
    cells = [tightr.at_range(item, R) for R in tightr.RANGES]
    worst = max([found["ratio"], *(1 / c["tightness"] for c in cells)])
    rec = {
        "B": B_GAP,
        "attack": {k: v for k, v in found.items() if k != "x"},
        "by_R": cells,
        "worst_ratio": worst,
        "F1_violated": worst > 1.0,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "gap-attack.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def prove_main(out: Path, attempts: int, max_turns: int, timeout: float) -> dict:
    b = bound.parse(B_GAP, "softmax")
    return agentprove.prove_parallel(
        main_file(), b, f"{MODULE}-gap", out, MODEL, attempts, max_turns, timeout, True, context()
    )


def prove_lemma(out: Path, attempts: int, max_turns: int, timeout: float) -> dict:
    b = bound.parse("lnn", "softmax")
    return agentprove.prove_parallel(
        lemma_file(), b, "GapLog", out, MODEL, attempts, max_turns, timeout, False, context()
    )


def prove_lower(out: Path, attempts: int, max_turns: int, timeout: float) -> dict:
    fp = dataclasses.replace(main_file(), statement_template=LOWER)
    b = bound.parse("u*G", "softmax")
    return agentprove.prove_parallel(
        fp, b, f"{MODULE}-gap-lower", out, MODEL, attempts, max_turns, timeout, True, context()
    )


def corollary_file() -> fp_export.FPFile:
    """The corollary's statement module: version 4's, with G defined (its proof uses G, its
    bound does not)."""
    main_fp = main_file()
    return dataclasses.replace(
        main_fp, definitions=main_fp.definitions + "\n" + basis.LEAN_DEFS["G"]
    )


def corollary(out: Path) -> dict:
    """|log Ẑ − log Z| ≤ u·ln n + …: the two accepted proofs, as helper theorems, and three lines
    that combine them; judged by the same judge."""
    main_fp, lemma_fp = main_file(), lemma_file()
    b_gap, b_ln, b_cor = (bound.parse(t, "softmax") for t in (B_GAP, "lnn", B_COR))
    h_main, p_main = agentprove.extract((out / f"{MODULE}-gap-proof.lean").read_text("utf-8"))
    h_ln, p_ln = agentprove.extract((out / "GapLog-proof.lean").read_text("utf-8"))
    ind = lambda s: textwrap.indent(textwrap.dedent(s).strip("\n"), "  ")  # noqa: E731
    gap_main = main_fp.statement_template.replace("{B}", b_gap.lean()).strip()
    gap_ln = lemma_fp.statement_template.replace("{B}", b_ln.lean()).strip()
    helpers = (
        f"{h_main}\n\n{h_ln}\n\n"
        f"theorem gap_main : {gap_main} := by\n{ind(p_main)}\n\n"
        f"theorem gap_le_log : {gap_ln} := by\n{ind(p_ln)}\n"
    )
    proof = """intro F D lo hi X hX hlo hsmall htiny t hflat hleaves hdeep st hst
have h1 := gap_main F D lo hi X hX hlo hsmall htiny t hflat hleaves hdeep st hst
have h2 := mul_le_mul_of_nonneg_left (gap_le_log X hX) F.hu
exact le_trans h1 (by linarith)"""
    fp = corollary_file()
    v = fpbound.judge(fp, b_cor, helpers, proof, prove.WORKDIR / "fp-agent" / "gap-corollary")
    rec = {"B": B_COR, "ok": v.ok, "stage": v.stage, "errors": v.errors[:3], "axioms": v.axioms}
    if v.ok:
        (out / f"{MODULE}-gap-lnn-proof.lean").write_text(
            fp.proofs(b_cor, helpers, proof, fpbound.STATEMENTS), encoding="utf-8"
        )
        (out / f"{MODULE}-gap-lnn-statements.lean").write_text(fp.statements(b_cor), "utf-8")
    (out / f"{MODULE}-gap-lnn.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


# N4: the formats. Version 5 of the statement relaxes `small F` (no bound on η, which excluded
# float16) and the depth hypothesis (1/16 allowed bfloat16 only trees a few levels deep); the
# second-order constants grow from 17/16 to 9/8 (−log(1 − x) ≤ (16/15)·x for x ≤ 1/16).
B_FORMATS = "u*G + n*u^2 + (9/8)*(D + 2*d + 1)*u + (9/8)*(d+1)*ue + 4*n*(d+2)*(eta+etae)"
SMALL5 = "F.u ≤ 1 / 16 ∧ F.ue ≤ 1 / 16 ∧ F.ul ≤ 1 / 16"
DEEP5 = "((t.depth : ℝ) + D + 1) * (F.u + F.ue + F.ul) ≤ 1 / 4"


def formats_file() -> fp_export.FPFile:
    fp = main_file()
    old_small = fp_export._SMALL_DEF
    new_small = (
        "\n/-- The rounding is small: float32, bfloat16 and float16 satisfy this (version 5). -/\n"
        f"def small (F : Discovery.Rounding) : Prop := {SMALL5}\n"
    )
    if old_small not in fp.definitions or fp_export.DEEP not in fp.statement_template:
        raise fp_export.FPExportError("version 4's hypotheses are not where version 5 expects them")
    return dataclasses.replace(
        fp,
        definitions=fp.definitions.replace(old_small, new_small),
        statement_template=fp.statement_template.replace(fp_export.DEEP, DEEP5),
    )


def prove_formats(out: Path, attempts: int, max_turns: int, timeout: float) -> dict:
    b = bound.parse(B_FORMATS, "softmax")
    return agentprove.prove_parallel(
        formats_file(),
        b,
        f"{MODULE}-gap-v5",
        out,
        MODEL,
        attempts,
        max_turns,
        timeout,
        True,
        context(),
    )


def formats_check(out: Path) -> dict:
    """N4 in floats: the version-5 bound against bfloat16 and float16 runs of the online softmax
    (`fsem`: every operation rounded to the format), on rows of range R; runs outside the version-5
    hypotheses (depth times rounding above 1/4, n(η + ηe) above u) are counted, not measured."""
    prog = _program()
    b = bound.parse(B_FORMATS, "softmax")
    families = {
        "uniform": lambda rng, n, R: rng.uniform(-R, 0.0, n),
        "top-heavy": lambda rng, n, R: -R * rng.beta(0.5, 4.0, n),
        "two-level": lambda rng, n, R: np.where(rng.random(n) < 0.5, 0.0, -R),
        "large G": lambda rng, n, R: (
            np.full(n, -min(math.log((n - 1) / 7.0), 0.9 * R)) + 1e-3 * rng.standard_normal(n)
        ),
    }
    cells = []
    for fmt in ("bfloat16", "float16"):
        F = fsem.FORMATS[fmt]
        # exp and log rounded to the format after a float64 evaluation: ue, ul ≤ u; taken as 2u
        base = {"u": F.u, "ue": 2 * F.u, "ul": 2 * F.u, "eta": F.eta, "etae": F.eta}
        for n in (256, 1024, 4096):
            for R in (4.0, 30.0):
                worst, info, outside, runs = -1.0, {}, 0, 0
                for name, make in families.items():
                    for seed in (0, 1):
                        rng = np.random.default_rng(seed + n)
                        x = make(rng, n, R)
                        x[0], x[1] = 0.3, 0.3 - R
                        x = np.asarray(F.value(x + 0.0), dtype=np.float64)
                        for block in (64, 256):
                            for order in ("left", "balanced"):
                                r = fsem.run(prog, {"x": x[:, None]}, fmt, block=block, order=order)
                                env = {
                                    **base,
                                    **basis.logit_atoms(x),
                                    "D": float(math.ceil(math.log2(min(block, n)))),
                                    "d": float(r.depth),
                                    "n": float(n),
                                    "R": float(x.max() - x.min()),
                                    "M": float(np.abs(x).max()),
                                }
                                deep = (env["d"] + env["D"] + 1) * (F.u + 4 * F.u)
                                tiny = n * 2 * F.eta
                                if deep > 0.25 or tiny > F.u:
                                    outside += 1
                                    continue
                                m = float(x.max())
                                zhat = fsem._normalizer(prog, r, m)
                                if not (zhat > 0 and math.isfinite(zhat)):
                                    continue
                                ref = math.log(math.fsum(np.exp(x - m).tolist()))
                                err = abs(math.log(zhat) - ref)
                                runs += 1
                                q = err / b.value(env)
                                if q > worst:
                                    worst = q
                                    info = {
                                        "family": name,
                                        "block": block,
                                        "order": order,
                                        "error_u": err / F.u,
                                        "B_u": b.value(env) / F.u,
                                        "d": env["d"],
                                    }
                cells.append(
                    {
                        "format": fmt,
                        "n": n,
                        "R": R,
                        "worst_ratio": worst,
                        "runs": runs,
                        "outside_hypotheses": outside,
                        **info,
                    }
                )
                print(fmt, n, R, round(worst, 3), runs, outside, flush=True)
    rec = {
        "B": B_FORMATS,
        "hypotheses": {"small": SMALL5, "deep": DEEP5},
        "cells": cells,
        "violated": any(c["worst_ratio"] > 1 for c in cells),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "formats-check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


# N6: the attention (weighted values). Σ p_i·|v_i|·(max − s_i) ≤ V·G, and the normalizer adds
# S·u·G; the factor 3 and the other terms are those of the attention's version-4 bound, the
# second-order term n·u²·V as in B_GAP.
B_ATT = (
    "3*(V*u*G + S*u*G + V*n*u^2 + S*((d+1)*ue + (2*d+D+2)*u)) + 5*n*eta"
    " + 3*(d+1)*n*etae*V + 3*S*n*(eta+(d+1)*etae)"
)


def attention_file() -> fp_export.FPFile:
    lib = {m: (p, prog) for m, p, prog in fptable.library()}
    return fp_export.export(lib["AttentionOnline"][1], problems.ATTENTION, "AttentionOnline")


def attention_attack(out: Path, steps: int = 150) -> dict:
    lib = {m: (p, prog) for m, p, prog in fptable.library()}
    prog = lib["AttentionOnline"][1]
    b = bound.parse(B_ATT, "attention")
    found = fpbound.attack(prog, b, steps=steps, seeds=(0, 1), problem="attention")
    item = {"label": "attention gap", "problem": "attention", "program": prog, "B": B_ATT}
    cells = [tightr.at_range(item, R) for R in tightr.RANGES]
    worst = max([found["ratio"], *(1 / c["tightness"] for c in cells)])
    rec = {
        "B": B_ATT,
        "attack": {k: v for k, v in found.items() if k != "x"},
        "by_R": cells,
        "worst_ratio": worst,
        "F1_violated": worst > 1.0,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "attention-attack.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def prove_attention(out: Path, attempts: int, max_turns: int, timeout: float) -> dict:
    b = bound.parse(B_ATT, "attention")
    return agentprove.prove_parallel(
        attention_file(),
        b,
        "AttentionOnline-gap",
        out,
        MODEL,
        attempts,
        max_turns,
        timeout,
        True,
        context(),
    )


NS = (256, 1024, 4096, 16384)


def g_rows(n: int, R: float, rng) -> np.ndarray:
    """A row that makes G large (one maximum, the rest at distance t with (n − 1)e^(−t) ≈ 7) and
    whose subtractions x − m round: the maximum m is a float with random low bits, so that
    fl(x − m) needs more bits than float32 has. Range exactly R."""
    t = min(math.log((n - 1) / 7.0), 0.9 * R)
    m = float(rng.uniform(0.05, 0.95))
    x = m - t + 1e-3 * rng.standard_normal(n)
    x[0], x[1] = m, m - R
    return np.asarray(fsem.FORMATS["float32"].value(x), dtype=np.float64)


def _keep_range(x: np.ndarray, R: float) -> np.ndarray:
    m = float(x.max())
    x = np.clip(x, m - R, m)
    x[int(np.argmin(x))] = m - R
    return np.asarray(fsem.FORMATS["float32"].value(x), dtype=np.float64)


def table(out: Path, starts: int = 8, steps: int = 300) -> dict:
    """N2's float32 side: for each n and R, the worst error / B_GAP found from rows that make G
    large, over the maximum's low bits and a climb (ulp moves, ties, spikes) that keeps R."""
    prog = _program()
    b = bound.parse(B_GAP, "softmax")
    F = fsem.FORMATS["float32"]
    cells = []
    for n in NS:
        for R in tightr.RANGES:
            best = (-1.0, None, {})
            for s in range(starts):
                rng = np.random.default_rng(100 * s + n + int(R))
                x = g_rows(n, R, rng)
                q, info = fpbound.ratio("softmax", prog, b, {"x": x[:, None]}, rng)
                if q > best[0]:
                    best = (q, x, info)
            q, x, info = best
            rng = np.random.default_rng(n + int(R) + 7)
            for _ in range(steps):
                cand = adversary.mutate("softmax", {"x": x[:, None]}, F, rng, 256)["x"][:, 0]
                cand = _keep_range(cand, R)
                q2, info2 = fpbound.ratio("softmax", prog, b, {"x": cand[:, None]}, rng)
                if math.isfinite(q2) and q2 > q:
                    q, x, info = q2, cand, info2
            cells.append(
                {
                    "n": n,
                    "R": R,
                    "tightness": 1.0 / q if q > 0 else math.inf,
                    "error_u": info["error"] / fpbound.U32,
                    "B_u": info["B"] / fpbound.U32,
                    "G": info["G"],
                    **{k: info[k] for k in ("block", "order", "d", "D")},
                }
            )
            print(
                n,
                R,
                round(1 / q, 1),
                round(info["error"] / fpbound.U32, 2),
                round(info["G"], 2),
                flush=True,
            )
    rec = {"B": B_GAP, "starts": starts, "climb_steps": steps, "cells": cells}
    out.mkdir(parents=True, exist_ok=True)
    (out / "gap-table.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--kind",
        required=True,
        choices=[
            "attack",
            "prove",
            "lnn",
            "corollary",
            "lower",
            "table",
            "formats",
            "formats-check",
            "attention-attack",
            "attention",
        ],
    )
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=10800.0)
    ap.add_argument("--steps", type=int, default=150)
    args = ap.parse_args(argv)
    if args.kind == "attack":
        rec = attack(OUT1, args.steps)
        print(json.dumps({k: rec[k] for k in ("worst_ratio", "F1_violated")}))
        print(
            [(c["R"], round(c["tightness"], 1)) for c in rec["by_R"]],
            round(1 / rec["attack"]["ratio"], 1),
        )
    elif args.kind == "prove":
        rec = prove_main(OUT1, args.attempts, args.max_turns, args.timeout)
        print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    elif args.kind == "lnn":
        rec = prove_lemma(OUT1, args.attempts, args.max_turns, args.timeout)
        print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    elif args.kind == "corollary":
        print(json.dumps(corollary(OUT1)))
    elif args.kind == "attention-attack":
        rec = attention_attack(HERE / "results" / "n6", args.steps)
        print(json.dumps({k: rec[k] for k in ("worst_ratio", "F1_violated")}))
    elif args.kind == "attention":
        rec = prove_attention(HERE / "results" / "n6", args.attempts, args.max_turns, args.timeout)
        print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    elif args.kind == "formats-check":
        rec = formats_check(HERE / "results" / "n4")
        print(json.dumps({"violated": rec["violated"]}))
    elif args.kind == "formats":
        rec = prove_formats(HERE / "results" / "n4", args.attempts, args.max_turns, args.timeout)
        print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    elif args.kind == "table":
        table(OUT2, steps=args.steps)
    else:
        rec = prove_lower(OUT2, args.attempts, args.max_turns, args.timeout)
        print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
