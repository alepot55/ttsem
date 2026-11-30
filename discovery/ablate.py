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

The model is a parameter (``--model``, else ``DISCOVERY_MODEL``, else ``gaprun.MODEL``) and is
written in every record. From 30 Nov the model is ``claude-opus-5-5``: the runs of 29 Nov with
``claude-fable-5-2`` are not the comparison; the reference is the ``base`` arm run again with the
new model, and T0's conclusions hold for that model (``REFERENCE``, in every record).

    python -m discovery.ablate --all --runs 3 --workers 8                 # results/o0/
    python -m discovery.ablate --target softmax --cond notable --runs 2
    python -m discovery.ablate --summary
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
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
REFERENCE = (
    "T0 run again on 30 Nov with {model}: the runs of 29 Nov with claude-fable-5-2 are not the "
    "comparison; the reference is the base arm of this model, and T0's conclusions hold for "
    "this model only"
)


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


CREDITS = "model_requires_usage_credits"


class Blocked(RuntimeError):
    """The CLI refused the model: no usage credits, or a rate-limit window rejected."""


def _when(epoch) -> str:
    import datetime as dt

    if not epoch:
        return "unknown"
    return dt.datetime.fromtimestamp(float(epoch), dt.UTC).strftime("%Y-%m-%d %H:%M UTC")


def blocked_reason(events: list[dict]) -> str | None:
    """The CLI's refusal in a stream-json transcript, or None: an assistant event carrying
    ``api_error == model_requires_usage_credits`` or a 429 ``rate_limit`` error (the CLI answers
    with a synthetic message and a result that says success at no cost), or a
    ``rate_limit_event`` rejected with no overage to pay from. A window rejected while the request
    is paid from usage credits (``isUsingOverage``, overage allowed) is not a refusal: the run goes
    on (step 10 of the night of 29-30 Nov; the first version stopped a working CLI there)."""
    for e in events:
        if e.get("type") == "assistant" and (
            e.get("api_error") == CREDITS
            or (e.get("error") == "rate_limit" and e.get("api_error_status") == 429)
        ):
            info = (e.get("api_error_params") or {}).get("rate_limit_info") or {}
            what = e.get("api_error") or e.get("error")
            return (
                f"the CLI refused the model ({what}, HTTP {e.get('api_error_status')}): window "
                f"{info.get('rateLimitType', '?')} {info.get('status', '?')}, overage "
                f"{info.get('overageStatus', '?')} ({info.get('overageDisabledReason', '-')}), "
                f"resets {_when(info.get('resetsAt'))}"
            )
    for e in events:
        info = e.get("rate_limit_info") or {}
        if (
            e.get("type") == "rate_limit_event"
            and info.get("status") == "rejected"
            and not info.get("isUsingOverage")
            and info.get("overageStatus") in ("rejected", "disabled")
        ):
            return (
                f"the CLI's rate limit is rejected: window {info.get('rateLimitType', '?')}, "
                f"resets {_when(info.get('resetsAt'))}"
            )
    return None


def _events(path: Path) -> list[dict]:
    """The events of a gzipped stream-json transcript; a line cut short (a run killed at its
    timeout) is skipped, not fatal."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    out = []
    for line in lines:
        if line.strip().startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _probe(model: str) -> list[dict]:
    """One minimal run of the CLI with the runs' own launcher: a one-word prompt, one turn, no
    tools beyond reading the empty sandbox. Its transcript is kept under results/o0/."""
    tr = OUT / "transcripts" / "preflight.jsonl.gz"
    agentprove.run_agent(
        "Reply with the single word: ok", agentprove.new_root(), model, 1, 300.0,
        transcript=tr, system="Reply with one word.", servers=None, allowed="Read",
    )  # fmt: skip
    return _events(tr)


def preflight(model: str | None = None, runner=None) -> None:
    """Before any run: one minimal call with the runs' model. Stops with a clear message if the
    CLI refuses the model or gives no result, so that no run starts and fails one by one."""
    events = (runner or _probe)(model or discover.MODEL)
    why = blocked_reason(events)
    if why is None and not any(e.get("type") == "result" for e in events):
        why = "the CLI gave no result (is it installed and logged in?)"
    if why:
        raise Blocked(
            f"{why}. Nothing was run. Log the CLI in with the account that has credit "
            "(`claude auth status`), add usage credits, or wait for the reset; then run again."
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


def run(target: str, cond: str, k: int, dry: bool = False, model: str | None = None) -> dict:
    model = model or discover.MODEL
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
    out = agentprove.run_agent(prompt, root, model, 120, 5400.0, transcript=tr,
                               system=discover.PROPOSER_SYSTEM, servers=servers, allowed=allowed)  # fmt: skip
    # a refusal mid-ablation: the run is recorded (its turns before the refusal cost money, and
    # the ledger reads the records), marked, and the ablation stops after writing it
    why = blocked_reason(_events(tr))
    cands = discover.parse_candidates(out["result"])
    real = [re.sub(r"\bA\d\d\b", lambda m: mapping.get(m.group(0), m.group(0)), c) for c in cands]
    first = _first_check(tr)
    if first and mapping and first.get("bound"):
        first["bound_real_names"] = re.sub(
            r"\bA\d\d\b", lambda m: mapping.get(m.group(0), m.group(0)), first["bound"]
        )
    rec = {
        "target": target, "condition": cond, "run": k, "model": model,
        "reference": REFERENCE.format(model=model),
        "candidates": cands, "candidates_real_names": real, "first_check": first,
        "mapping": mapping or None, "reply": out["result"][-1500:],
        **{key: v for key, v in out.items() if key not in ("result",)},
    }  # fmt: skip
    rec["known_atoms_in_first_check"] = _has_known(
        target, (first or {}).get("bound_real_names") or (first or {}).get("bound") or ""
    )
    rec["known_atoms_in_candidates"] = [_has_known(target, c) for c in real]
    rec["blocked"] = why
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{target}-{cond}-{k}.json").write_text(
        json.dumps(rec, indent=1, default=str), encoding="utf-8"
    )
    if why:
        raise Blocked(f"{target}/{cond}/{k}: {why}. Recorded as blocked; the ablation stops here.")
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
                    "model",
                    "known_atoms_in_first_check",
                    "known_atoms_in_candidates",
                    "first_check",
                    "candidates_real_names",
                    "cost_usd",
                    "seconds",
                    "turns",
                    "subtype",
                    "error",
                    "blocked",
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
    ap.add_argument("--model", help="default: DISCOVERY_MODEL, else gaprun.MODEL")
    ap.add_argument(
        "--workers", type=int, default=1, help="target x condition jobs run in parallel"
    )
    ap.add_argument("--dry", action="store_true", help="build the sandbox only")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--all", action="store_true", help="every target and condition")
    ap.add_argument(
        "--no-preflight", action="store_true", help="skip the minimal call made before the runs"
    )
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
    model = args.model or discover.MODEL
    try:
        if not args.dry and not args.no_preflight:
            preflight(model)
            print("preflight: the CLI answers with", model, flush=True)
    except Blocked as exc:
        print(f"ABLATION STOPPED: {exc}", file=sys.stderr)
        return 3
    abort = threading.Event()
    stopped: list[str] = []

    def job(tg: str, c: str) -> None:
        for k in range(args.runs):
            if abort.is_set():
                return
            try:
                _report(run(tg, c, k, args.dry, model))
            except Blocked as exc:
                abort.set()
                stopped.append(str(exc))
                return

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in [pool.submit(job, tg, c) for tg, c in jobs]:
            f.result()
    if stopped:
        print(f"ABLATION STOPPED: {stopped[0]}", file=sys.stderr)
        return 3
    return 0


def _report(r: dict) -> None:
    keys = ("target", "condition", "run", "files", "known_atoms_in_first_check",
            "known_atoms_in_candidates", "cost_usd")  # fmt: skip
    print(json.dumps({x: r.get(x) for x in keys}, default=str), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
