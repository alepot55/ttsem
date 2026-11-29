# ruff: noqa: E501
"""T0 of the oracle plan (29 Nov, evening): the proposer's ablation.

The two checks of 29 Nov (the loop wrote G for the softmax and the centred form for the attention)
had the functional in the proposer's first ``check`` call, a table that could not tell it apart,
and a grammar that held it as an atom. This runs the same proposer, the same model, under four
conditions, two runs each, and records each run's first ``check`` call and its candidates:

* ``base``: as on 29 Nov, but the syntax example replaced by placeholders outside the grammar;
* ``notable``: no table and no ``check`` tool: the program and the grammar only;
* ``shuffled``: the table with the atoms' values permuted across rows (one permutation for all the
  atom columns; the configurations and the errors stay), so the values no longer belong to the
  rows they sit in;
* ``blind``: the atoms renamed A01, A02, ... in a random order, their definitions hidden, only
  their values in the table (the ``check`` tool maps the names back, outside the sandbox).

If ``notable`` writes G and the centred form, the checks measured what the model knew before.

    python -m discovery.ablate --target softmax --cond notable --runs 2     # results/o0/
    python -m discovery.ablate --summary
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

from discovery import agentprove, discover, grammar

OUT = Path(__file__).resolve().parent / "results" / "o0"
CONDITIONS = ("base", "notable", "shuffled", "blind")
EXAMPLE_OLD = "`(D + 2*d)*u + d*ue + 3*n*u^2` (only an example of syntax)"
EXAMPLE_NEW = (
    "`2*P*u + Q*ue`, where P and Q stand for products of counts and functionals (they are "
    "placeholders, not names of the grammar)"
)
# what the checks of 29 Nov found, per target: the atoms that make the known answer
KNOWN = {"softmax": ("W11top",), "attention": ("X1top1out", "V11out")}


def task(cond: str, quantity: str) -> str:
    text = discover.PROPOSER_TASK.replace("{QUANTITY}", quantity)
    assert EXAMPLE_OLD in text
    text = text.replace(EXAMPLE_OLD, EXAMPLE_NEW)
    if cond == "notable":
        text = text.replace(
            "- `table.csv`: for many configurations, the largest error an adversary found (column\n"
            "  `error_u`, in units of u) and the value of every functional on the input where that error was\n"
            "  found; the columns n, R, level, order, block, D, d, template describe the configuration;\n",
            "",
        )
        text = re.sub(
            r"You have one\ntool, `check`.*?theorem prover\.\n",
            "Candidates are attacked by an adversary searching for bad inputs, then given to a\ntheorem prover.\n",
            text,
            flags=re.S,
        )
        text = text.replace("as tight as the data allow", "as tight as you can")
        assert "check" not in text and "table.csv" not in text, text
    return text


def grammar_blind(names: list[str]) -> str:
    return (
        "# The functionals of the data\n\n"
        f"{', '.join(names)}: functionals of the row (their definitions are hidden); table.csv gives "
        "their value on every row.\n\nCounts: n (elements), D (depth of a block's addition tree), "
        "d (depth of the merge tree).\n\n# The form of a bound\n\nA sum of terms: a nonnegative "
        "constant × one rounding unit (u, ue, ul, u^2, eta, etae) × a product of counts (n, D, d) × "
        "at most two of the functionals above. Names as written above.\n"
    )


def _first_check(transcript: Path) -> dict | None:
    if not transcript.exists():
        return None
    reads = 0
    for line in gzip.open(transcript, "rt", encoding="utf-8"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "assistant":
            continue
        for c in (e.get("message") or {}).get("content") or []:
            if c.get("type") != "tool_use":
                continue
            if c.get("name", "").endswith("Read"):
                reads += 1
            elif "check" in c.get("name", ""):
                return {"reads_before": reads, "bound": (c.get("input") or {}).get("bound")}
    return None


def run(target: str, cond: str, k: int, dry: bool = False) -> dict:
    t = discover.TARGETS[target]
    rows = discover.read_csv(discover.OUT / f"{t.key}-table.csv")
    atoms = grammar.atoms(t.kind)
    rng = np.random.default_rng(1000 * (CONDITIONS.index(cond) + 1) + 10 * k + len(target))
    root = agentprove.new_root()
    (root / "program.md").write_text(discover.program_text(t), encoding="utf-8")
    (root / "history.md").write_text("# History\n\n(none yet)\n", encoding="utf-8")
    mapping: dict[str, str] = {}
    if cond == "blind":
        order = list(rng.permutation(len(atoms)))
        mapping = {f"A{j + 1:02d}": atoms[i] for j, i in enumerate(order)}
        back = {v: a for a, v in mapping.items()}
        (root / "grammar.md").write_text(grammar_blind(list(mapping)), encoding="utf-8")
        rows = [{back.get(c, c): v for c, v in r.items()} for r in rows]
        # the columns in the order of their opaque names, so that a column's place says nothing
        keep = [c for c in rows[0] if c not in mapping]
        rows = [{**{c: r[c] for c in keep}, **{a: r[a] for a in sorted(mapping)}} for r in rows]
    else:
        (root / "grammar.md").write_text(discover.grammar_text(t), encoding="utf-8")
    if cond == "shuffled":
        perm = rng.permutation(len(rows))
        rows = [{**r, **{a: rows[int(perm[i])][a] for a in atoms}} for i, r in enumerate(rows)]
    servers = None
    allowed = "Read,Write(./**),Edit(./**)"
    if cond != "notable":
        discover.write_csv(rows, root / "table.csv")
        args = ["-m", "discovery.discmcp", str(root), t.bkey]
        if mapping:
            cfg = root.parent / "_cfg"
            cfg.mkdir(exist_ok=True)
            mp = cfg / f"{root.name}-alias.json"
            mp.write_text(json.dumps(mapping), encoding="utf-8")
            args.append(str(mp))
        env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
        import os

        env.update({k2: os.environ.get(k2, "") for k2 in ("SYSTEMROOT", "PATH")})
        servers = {
            "disc": {
                "command": sys.executable,
                "args": args,
                "env": {a: b for a, b in env.items() if b},
            }
        }
        allowed += ",mcp__disc__check"
    prompt = task(cond, discover.QUANTITY[t.problem])
    (OUT / "prompts").mkdir(parents=True, exist_ok=True)
    (OUT / "prompts" / f"{target}-{cond}.txt").write_text(prompt, encoding="utf-8")
    if dry:
        return {
            "root": str(root),
            "files": sorted(p.name for p in root.iterdir()),
            "mapping": mapping,
        }
    tr = OUT / "transcripts" / f"{target}-{cond}-{k}.jsonl.gz"
    out = agentprove.run_agent(prompt, root, discover.MODEL, 120, 5400.0, transcript=tr,
                               system=discover.PROPOSER_SYSTEM, servers=servers, allowed=allowed)  # fmt: skip
    cands = discover.parse_candidates(out["result"])
    real = [re.sub(r"\bA\d\d\b", lambda m: mapping.get(m.group(0), m.group(0)), c) for c in cands]
    first = _first_check(tr)
    if first and mapping and first.get("bound"):
        first["bound_real_names"] = re.sub(
            r"\bA\d\d\b", lambda m: mapping.get(m.group(0), m.group(0)), first["bound"]
        )
    rec = {
        "target": target, "condition": cond, "run": k, "model": discover.MODEL,
        "candidates": cands, "candidates_real_names": real, "first_check": first,
        "mapping": mapping or None, "reply": out["result"][-1500:],
        **{key: v for key, v in out.items() if key not in ("result",)},
    }  # fmt: skip
    rec["known_atoms_in_first_check"] = _has_known(
        target, (first or {}).get("bound_real_names") or (first or {}).get("bound") or ""
    )
    rec["known_atoms_in_candidates"] = [_has_known(target, c) for c in real]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{target}-{cond}-{k}.json").write_text(
        json.dumps(rec, indent=1, default=str), encoding="utf-8"
    )
    return rec


def _has_known(target: str, text: str) -> bool:
    return bool(text) and all(re.search(rf"\b{a}\b", text) for a in KNOWN[target])


def summary() -> dict:
    out = []
    for f in sorted(OUT.glob("*-*-*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        out.append(
            {
                k: r.get(k)
                for k in (
                    "target",
                    "condition",
                    "run",
                    "known_atoms_in_first_check",
                    "known_atoms_in_candidates",
                    "cost_usd",
                    "turns",
                )
            }
        )
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return {"runs": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", choices=sorted(KNOWN))
    ap.add_argument("--cond", choices=CONDITIONS)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--dry", action="store_true", help="build the sandbox only")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--all", action="store_true", help="every target and condition")
    args = ap.parse_args(argv)
    if args.summary:
        for r in summary()["runs"]:
            print(r)
        return 0
    jobs = (
        [(tg, c) for tg in sorted(KNOWN) for c in CONDITIONS]
        if args.all
        else [(args.target, args.cond)]
    )
    for tg, c in jobs:
        for k in range(args.runs):
            r = run(tg, c, k, args.dry)
            print(
                json.dumps(
                    {
                        x: r.get(x)
                        for x in (
                            "target",
                            "condition",
                            "run",
                            "files",
                            "known_atoms_in_first_check",
                            "known_atoms_in_candidates",
                            "cost_usd",
                        )
                    },
                    default=str,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
