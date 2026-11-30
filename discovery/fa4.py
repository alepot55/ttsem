"""N3: FlashAttention-4's loop, measured: a left fold in which each block reads the reference.

The loop of the kernel, on one row of logits split into blocks, in float32 (numpy: every
operation rounded to nearest; ``exp`` numpy's):

    r = the first block's maximum, d = 0
    for each block b:
        if max(b) − r > τ:  d = d · exp(r − max(b));  r = max(b)      (rescale)
        d = d + Σ exp(b − r)                                            (pairwise sum in the block)
    log Ẑ = r + log d

so between rescales every element is read against a reference that lags the running maximum by
at most τ, and the sum holds terms up to e^τ. τ = 0 rescales whenever the maximum grows (the
online softmax); τ = ∞ never rescales. FlashAttention-4's τ is 8 in base 2, 8·ln 2 ≈ 5.545 in
natural units.

The conjecture of the gap plan (`conjecture.md`): the data term becomes u·(G + 2Λ), Λ the largest
lag of the reference, Λ = τ for this loop; the threshold costs about 2uτ. The plan's F4: the
measured error grows more than linearly in τ. Here: for τ from 0 to ∞, the worst error found over
rows built to make the reference lag (block maxima rising by 0.98τ per block), rows that make G
large, and random rows, then a climb; with the bound of N1 plus 2u·τ evaluated on each run.

    python -m discovery.fa4                    # writes results/n3/fa4-tau.json
    python -m discovery.fa4 --prove error      # N3: the loop's error bound, proved by agents
    python -m discovery.fa4 --prove sum        # N3: the loop's sum is at most 2·n·e^τ

The statements are generated here for this loop (``FFold``, a left fold whose blocks read the
state), not yet from a general construct of the IR. B_FA4 is N1's bound with d = blocks − 1, the
lag's 2u·τ and, under the hypothesis n·e^τ·(η + ηe) ≤ u, the underflow terms folded into
2(d + 1)·u (as the policy statements of M4 do).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from discovery import adversary, agentprove, basis, bound, fp_export, fpbound, fsem

OUT = Path(__file__).parent / "results" / "n3" / "fa4-tau.json"
N = 4096
BLOCKS = (128, 256)
TAUS = (0.0, 0.5, 1.0, 2.0, 4.0, 8 * math.log(2.0), 8.0, 16.0, math.inf)
F32 = np.float32
# N1's bound for the fold's tree (a left comb: depth = blocks − 1) plus 2u·τ (the conjecture), with
# its underflow terms replaced by 2(d + 1)·u under n·e^τ·(η + ηe) ≤ u, hence (D + 4d + 3)·u
B_FA4 = "u*G + 2*u*tau + n*u^2 + (D + 4*d + 3)*u + (17/16)*(d+1)*ue"


def numpy_sum_depth(n: int) -> int:
    """The depth of numpy's float32 sum of ``n`` contiguous values (its pairwise summation: below
    8 a chain; up to 128, 8 chains of n/8 then 3 levels; above, two halves and one level more):
    18 for 128 and 19 for 256, not log2 n (the review of the gap plan, 28 Nov 2026; a test)."""
    if n < 8:
        return max(n - 1, 0)
    if n <= 128:
        return n // 8 - 1 + 3 + n % 8
    half = n // 2
    half -= half % 8
    return max(numpy_sum_depth(half), numpy_sum_depth(n - half)) + 1


def run(x: np.ndarray, block: int, tau: float) -> dict:
    """One float32 run of the loop on the row ``x`` (float64 copies of float32 values)."""
    xs = np.asarray(x, dtype=F32)
    r, d, lag, top, rescales = None, F32(0.0), 0.0, 0.0, 0
    for s in range(0, xs.size, block):
        b = xs[s : s + block]
        bm = b.max()
        if r is None:
            r = bm
        elif float(bm) - float(r) > tau:
            d = F32(d * np.exp(F32(r - bm)))
            r, rescales = bm, rescales + 1
        p = np.exp((b - r).astype(F32)).astype(F32)
        d = F32(d + p.sum(dtype=F32))
        lag = max(lag, float(xs[: s + block].max()) - float(r))
        top = max(top, float(d))
    x64 = xs.astype(np.float64)
    m = float(x64.max())
    ref = m + math.log(math.fsum(np.exp(x64 - m).tolist()))
    ok = math.isfinite(float(d)) and float(d) > 0
    err = abs(float(r) + math.log(float(d)) - ref) if ok else math.inf
    blocks = math.ceil(xs.size / block)
    return {
        "error": err,
        "lag": lag,
        "largest_sum": top,
        "rescales": rescales,
        "overflow": not ok,
        "env": {
            **fpbound.ENV32,
            **basis.logit_atoms(x64),
            "n": float(xs.size),
            "D": float(numpy_sum_depth(block)),
            "d": float(blocks - 1),
            "tau": tau if math.isfinite(tau) else lag,
        },
    }


def _ratio(b: bound.Bound, x: np.ndarray, tau: float) -> tuple[float, dict]:
    worst, info = -1.0, {}
    for block in BLOCKS:
        got = run(x, block, tau)
        if not math.isfinite(got["error"]):
            continue
        B = b.value(got["env"])
        q = got["error"] / B
        if q > worst:
            worst, info = q, {"block": block, "B": B, **got}
    return worst, info


def starts(tau: float, rng) -> dict[str, np.ndarray]:
    step = 0.98 * tau if math.isfinite(tau) and tau > 0 else 1.0
    lagging = 0.1 * rng.standard_normal(N)
    for k, s in enumerate(range(0, N, 128)):
        lagging[s : s + 128] += k * step
    g = np.full(N, -math.log((N - 1) / 7.0)) + 1e-3 * rng.standard_normal(N)
    g[0] = float(rng.uniform(0.05, 0.95))
    rows = {
        "lag": lagging,
        "large G": g,
        "normal 1": rng.standard_normal(N),
        "normal 10": 10 * rng.standard_normal(N),
    }
    F = fsem.FORMATS["float32"]
    return {k: np.asarray(F.value(v), dtype=np.float64) for k, v in rows.items()}


def measure(steps: int = 200, seeds=(0, 1)) -> dict:
    b = bound.parse(B_FA4, "policy")
    F = fsem.FORMATS["float32"]
    rows = []
    for tau in TAUS:
        best = {"ratio": -1.0}
        largest_error, by_start = 0.0, {}
        for seed in seeds:
            rng = np.random.default_rng(500 + seed)
            for name, x in starts(tau, rng).items():
                q, info = _ratio(b, x, tau)
                if info:
                    largest_error = max(largest_error, info["error"])
                    prev = by_start.get(name, {"error_u": -1.0})
                    if info["error"] / fpbound.U32 > prev["error_u"]:
                        by_start[name] = {
                            "error_u": info["error"] / fpbound.U32,
                            "lag": info["lag"],
                        }
                if q > best["ratio"]:
                    best = {"ratio": q, "start": name, "seed": seed, "x": x, **info}
        x, cur = best["x"], best["ratio"]
        rng = np.random.default_rng(77)
        for _ in range(steps):
            cand = adversary.mutate("softmax", {"x": x[:, None]}, F, rng, 128)["x"][:, 0]
            q, info = _ratio(b, cand, tau)
            if info:
                largest_error = max(largest_error, info["error"])
            if math.isfinite(q) and q > cur:
                x, cur = cand, q
                best = {**best, "ratio": q, "start": best["start"] + ", climbed", **info}
        rows.append(
            {
                "tau": tau if math.isfinite(tau) else "never",
                "worst_ratio": best["ratio"],
                "tightness": 1 / best["ratio"] if best["ratio"] > 0 else math.inf,
                "error_u_at_worst_ratio": best["error"] / fpbound.U32,
                "largest_error_u": largest_error / fpbound.U32,
                "B_u": best["B"] / fpbound.U32,
                "lag": best["lag"],
                "largest_sum": best["largest_sum"],
                "sum_bound_n_e_tau": N * math.exp(tau) if math.isfinite(tau) else None,
                "rescales": best["rescales"],
                "G": best["env"]["G"],
                "start": best["start"],
                "block": best["block"],
                "by_start_before_the_climb": by_start,
            }
        )
        print(
            rows[-1]["tau"],
            round(rows[-1]["largest_error_u"], 2),
            round(rows[-1]["tightness"], 1),
            flush=True,
        )
    return {"B": B_FA4, "n": N, "blocks": list(BLOCKS), "climb_steps": steps, "rows": rows}


# --------------------------------------------------------------------------- the statements (N3)

FOLD_DEFS = """/-- The state of the loop: the reference `m` and the running sum `d`. -/
@[ext] structure LoopState where
  m : ℝ
  d : ℝ

/-- The first block `A`, in floating point: the reference is its maximum; every in-block sum
along a tree of depth at most `D`. -/
def ffirst (F : Discovery.Rounding) (D : ℕ) (A : List ℝ) (st : LoopState) : Prop :=
  st.m = lmax A ∧
    Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - st.m) q1 ∧ F.exp q1 q2 ∧ y = q2) A st.d

/-- One later block `A` from the state `s`, in floating point: when the block's maximum exceeds
the reference by more than `tau` the sum is rescaled to it; otherwise the reference stays. Each
element is read against the reference in use, `exp (x - r)`. -/
def fstep (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (s : LoopState) (A : List ℝ)
    (st : LoopState) : Prop :=
  ∃ r d1 w,
    ((tau < lmax A - s.m ∧ r = lmax A ∧
        ∃ q1 q2, F.add (s.m - lmax A) q1 ∧ F.exp q1 q2 ∧ F.mul (s.d * q2) d1) ∨
      (lmax A - s.m ≤ tau ∧ r = s.m ∧ d1 = s.d)) ∧
    Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - r) q1 ∧ F.exp q1 q2 ∧ y = q2) A w ∧
    F.add (d1 + w) st.d ∧ st.m = r

/-- The loop over the blocks, a left fold: `FFold F D tau Bs st` when `st` is one possible final
state on the blocks `Bs`, in order. -/
inductive FFold (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) : List (List ℝ) → LoopState → Prop
  | first {A : List ℝ} {st : LoopState} : ffirst F D A st → FFold F D tau [A] st
  | step {Bs : List (List ℝ)} {A : List ℝ} {s st : LoopState} :
      FFold F D tau Bs s → fstep F D tau s A st → FFold F D tau (Bs ++ [A]) st
"""

# Version 2 adds u·τ ≤ 1/16: the prover refuted version 1's sum bound (u = 1/256, τ = 512: the
# rounding of x − r ≤ τ multiplies a term by e^(uτ)); float32 meets it for every τ ≤ 2^20.
# Version 1 is kept: its error statement was proved, and the outside review of 29 Nov asked for
# its generator (T0).
_UTAU = "F.u * tau ≤ 1 / 16 → "


def _hyps(version: int = 2) -> str:
    return f"""  ∀ (F : Discovery.Rounding) (D : ℕ) (tau : ℝ) (Bs : List (List ℝ)) (X : List ℝ),
    0 ≤ tau → {_UTAU if version >= 2 else ""}Bs ≠ [] → (∀ b ∈ Bs, b ≠ []) → Bs.flatten = X →
    small F → (X.length : ℝ) * Real.exp tau * (F.η + F.ηe) ≤ F.u →
    ((Bs.length : ℝ) + D) * (F.u + F.ue + F.ul) ≤ 1 / 16 →
    ∀ (st : LoopState), FFold F D tau Bs st →"""


def error_template(version: int = 2) -> str:
    return (
        _hyps(version)
        + """
      |Real.log (st.d * Real.exp st.m) - Real.log ((X.map Real.exp).sum)| ≤ {B}"""
    )


def sum_template(version: int = 2) -> str:
    return (
        _hyps(version)
        + """
      st.d ≤ 2 * {B} * Real.exp tau"""
    )


ERROR, SUM = error_template(2), sum_template(2)
OUT3 = Path(__file__).parent / "results" / "n3"
MODEL = "claude-fable-5-2"


@dataclasses.dataclass(frozen=True)
class FoldBound:
    """A bound of the grammar whose merge depth d is the loop's number of steps, blocks − 1."""

    inner: bound.Bound

    @property
    def text(self) -> str:
        return self.inner.text

    def lean(self) -> str:
        return self.inner.lean().replace("(t.depth : ℝ)", "((Bs.length : ℝ) - 1)")

    def atoms(self) -> set[str]:
        return self.inner.atoms()

    def value(self, env: dict) -> float:
        return self.inner.value(env)


def statement_file(template: str) -> fp_export.FPFile:
    head = "".join(f"import {m}\n" for m in (*fp_export.IMPORTS, "Discovery.Blocked"))
    defs = (
        f"{head}\n/-! FlashAttention-4's loop as a left fold whose blocks read the state "
        "(generated by `discovery/fa4.py`). -/\n\nnamespace Discovery.FP.FA4Loop\n\n"
        "open Discovery\n\n" + FOLD_DEFS + fp_export._SMALL_DEF
    )
    return fp_export.FPFile(
        module="Discovery/FP/FA4Loop.lean",
        namespace="Discovery.FP.FA4Loop",
        program="",
        problem="policy",
        library="",
        definitions=defs,
        statement_template=template,
    )


def statement(kind: str, version: int = 2) -> tuple[fp_export.FPFile, FoldBound]:
    """The statement module and bound of N3: ``kind`` "error" or "sum", version 1 or 2."""
    if kind == "error":
        return statement_file(error_template(version)), FoldBound(bound.parse(B_FA4, "policy"))
    return statement_file(sum_template(version)), FoldBound(bound.parse("n", "policy"))


def prove(kind: str, attempts: int, max_turns: int, timeout: float, tag: str = "") -> dict:
    from discovery import gaprun

    fp, b = statement(kind, 2)
    return agentprove.prove_parallel(
        fp,
        b,
        f"FA4Loop-{kind}-v2{tag}",
        OUT3,
        MODEL,
        attempts,
        max_turns,
        timeout,
        False,
        gaprun.context(),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prove", choices=["error", "sum"])
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=10800.0)
    ap.add_argument("--tag", default="", help="a suffix for a second batch of attempts")
    args = ap.parse_args(argv)
    if args.prove:
        rec = prove(args.prove, args.attempts, args.max_turns, args.timeout, args.tag)
        print(json.dumps({"proved": rec["proved"], "cost_usd": rec["cost_usd"]}))
        return 0
    rec = measure(args.steps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
