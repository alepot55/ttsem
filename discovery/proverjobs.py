# ruff: noqa: E501
"""The prover jobs of 30 Nov (results/p1): what the night left unproved goes to the provers, with
the day's model (``gaprun.MODEL``: the variable DISCOVERY_MODEL, else claude-opus-5-5) and the
author's material declared in each record (``starting_material``): no more hand proofs.

* ``t22``: T2.2, the attention's first order with one exp per key (``firstorder_att.statement()``,
  checked on the oracle's runs in results/o2/FO-attention-check.json). ``FPProofs.lean`` starts from
  the night's hand proof (results/o2/FO-attention-partial.lean), complete but for the lemma
  ``final2B``.
* ``t23c``: T2.3c, ``kernel-poly`` (``kfold.statement("kernel-poly")``, at least the oracle on every
  sheet row with its hypotheses, results/o2/T23-kernel-check.json), from the bare template; the hand
  proof of ``kernel-tightm`` (results/o2/T7-kernel-tightm-proof.lean, judge ok) is in the sandbox as
  a reference to adapt.

    python -m discovery.proverjobs --show t22      # the material and the prompt's addition; no run
    python -m discovery.proverjobs --job t23c      # 3 attempts, 400 turns, 3 h each
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from discovery import agentprove, fpbound, gaprun

HERE = Path(__file__).resolve().parent
O2 = HERE / "results" / "o2"
OUT = HERE / "results" / "p1"
WRITTEN_BY = "the coordinating session by hand (not a prover run), night of 29-30 Nov"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rel(p: Path) -> str:
    return p.relative_to(HERE.parent).as_posix()


T22_NOTE = """\
Starting material, given by the person who set the task (declared in the record). `FPProofs.lean`
is not the bare template: it holds a proof written on the night of 29-30 Nov outside the prover
runs, complete except for one lemma, `final2B`, whose proof is `sorry`; the comment above it says
which of the proved lemmas it should combine and how. Every other lemma checks. Finish the proof:
prove `final2B` as stated, or change or replace any helper lemma (`final2B`'s statement included)
if that is easier. Only the statement of `fp_bound` and the file's frame are fixed."""

T23C_NOTE = """\
Starting material, given by the person who set the task (declared in the record). The file
`reference-kernel-tightm-proof.lean` in this directory is a complete proof, accepted by the judge,
of a related statement, `kernel-tightm`: the same kernel without the flags, one exp2 error `ueE` at
every position. This statement gives every position a flag, with exp2 error `ueP` where the flag is
true and `ueE` elsewhere, and its bound has `ueE + (ueP - ueE) * pmass c X` where kernel-tightm's
has `ueE`, plus `(ueP - ueE) ^ 2`. The reference imports a different statements module (namespace
`Discovery.FP.FA4Kernel`), so it does not check here as it is: copy into `FPProofs.lean` what you
need and adapt it."""


def t22(search_note: str = "") -> dict:
    """T2.2 seeded with the night's partial proof (``search_note``: what the seeded search of
    final2B found, added to the prompt when given)."""
    from discovery import firstorder_att

    fp, b = firstorder_att.statement()
    src = O2 / "FO-attention-partial.lean"
    text = src.read_text(encoding="utf-8")
    helpers, proof = agentprove.extract(text)
    seed = fp.proofs(b, helpers, proof, fpbound.STATEMENTS)
    if helpers.count("sorry") != 1 or "sorry" in proof or "theorem final2B" not in helpers:
        raise ValueError("the partial proof should leave exactly final2B's sorry")
    note = T22_NOTE + (("\n\n" + search_note.strip()) if search_note else "")
    return {
        "fp": fp,
        "b": b,
        "module": "T22-attention",
        "seed": seed,
        "extra_files": None,
        "extra_prompt": note,
        "material": {
            "what": "FPProofs.lean starts from a hand proof complete but for final2B",
            "written_by": WRITTEN_BY,
            "seed_from": _rel(src),
            "seed_file_sha256": _sha(text),
            "seed_sha256": _sha(seed),
            "seed_is_the_file": seed == text,
            "sorry_left": ["final2B"],
            "extra_files": {},
            "prompt_addition": note,
        },
    }


def t23c() -> dict:
    """T2.3c from the bare template, with kernel-tightm's hand proof beside it."""
    from discovery import kfold

    fp, b = kfold.statement("kernel-poly")
    ref = O2 / "T7-kernel-tightm-proof.lean"
    text = ref.read_text(encoding="utf-8")
    name = "reference-kernel-tightm-proof.lean"
    return {
        "fp": fp,
        "b": b,
        "module": "T23c-kernel-poly",
        "seed": None,
        "extra_files": {name: text},
        "extra_prompt": T23C_NOTE,
        "material": {
            "what": "the hand proof of kernel-tightm (judge ok) beside FPProofs.lean, as a reference to adapt",
            "written_by": WRITTEN_BY,
            "seed_from": None,
            "extra_files": {name: {"from": _rel(ref), "sha256": _sha(text)}},
            "prompt_addition": T23C_NOTE,
        },
    }


JOBS = {"t22": t22, "t23c": t23c}


def run(job: str, attempts: int, max_turns: int, timeout: float, model: str, **kw) -> dict:
    j = JOBS[job](**kw)
    return agentprove.prove_parallel(
        j["fp"], j["b"], j["module"], OUT, model, attempts, max_turns, timeout,
        library_text=True, context="", seed=j["seed"], extra_files=j["extra_files"],
        extra_prompt=j["extra_prompt"], material=j["material"],
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", choices=sorted(JOBS))
    ap.add_argument("--show", choices=sorted(JOBS))
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=10800.0)
    ap.add_argument("--model", help="default: DISCOVERY_MODEL, else gaprun.MODEL")
    ap.add_argument("--search-note", default="", help="t22 only: the seeded search's finding")
    args = ap.parse_args(argv)
    kw = {"search_note": args.search_note} if args.search_note else {}
    if args.show:
        print(json.dumps(JOBS[args.show](**kw)["material"], indent=1))
        return 0
    if not args.job:
        ap.error("--job or --show")
    model = args.model or gaprun.MODEL
    print(f"{args.job}: {args.attempts} attempts with {model}", flush=True)
    rec = run(args.job, args.attempts, args.max_turns, args.timeout, model, **kw)
    print(json.dumps({k: rec.get(k) for k in ("program", "model", "proved", "cost_usd")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
