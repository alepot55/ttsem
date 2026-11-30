"""M6: every proof the session accepted, judged again by the fixed judge.

The review of the judge (diary, 12:35 UTC) found four holes and a latent fifth. Two of them are
the judge's own: the deny list read Unicode identifiers unlike Lean (`λdef` passed as one word),
and the statements module sat at a path an agent could predict while its Lean could write files;
both are fixed in `fpbound.judge` and `prove.banned`. This module takes every accepted proof
under `results/`, reads the program and the namespace from the saved statements, generates the
statements again with the current exporter, checks that they say what the saved ones said once
comments are removed (the review also changed two docstrings), and judges the saved proof
again, in a fresh directory.

    python -m discovery.rejudge          # writes results/m6/rejudge.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import time
from pathlib import Path

from discovery import agentprove, bound, fp_export, fpbound, problems, prove

RESULTS = Path(__file__).parent / "results"
OUT = RESULTS / "m6" / "rejudge.json"

# (the saved proofs module, its record holding B, the problem, the kind): kind None is the
# library export of M3, otherwise the policy export of that kind (M4, and M5's elites)
PROOFS = [
    ("m3/agent/SoftmaxOnline-proof.lean", "m3/agent/SoftmaxOnline-agent.json", "softmax", None),
    ("m3/agent/SoftmaxLse-proof.lean", "m3/agent/SoftmaxLse-agent.json", "softmax", None),
    ("m3/agent/SoftmaxLse-proof-sonnet.lean", "m3/agent/SoftmaxLse-rejudged.json", "softmax", None),
    ("m3/agent/VarianceSumsq-proof.lean", "m3/agent/VarianceSumsq-agent.json", "variance", None),
    (
        "m3/agent/AttentionOnline-v4-1-proof.lean",
        "m3/agent/AttentionOnline-v4-1-agent.json",
        "attention",
        None,
    ),
    (
        "m4/SoftmaxConditional-exact-proof.lean",
        "m4/SoftmaxConditional-exact-agent.json",
        "policy",
        "exact",
    ),
    (
        "m4/SoftmaxConditional-overflow-proof.lean",
        "m4/SoftmaxConditional-overflow-agent.json",
        "policy",
        "overflow",
    ),
    (
        "m4/nounderflow/SoftmaxConditional-fp-nounderflow-proof.lean",
        "m4/nounderflow/SoftmaxConditional-fp-nounderflow-agent.json",
        "policy",
        "fp-nounderflow",
    ),
    ("m5/proofs/Cand4f04f56628-proof.lean", "m5/proofs/Cand4f04f56628-agent.json", "policy", "fp"),
    ("m5/proofs/Cand4fb632176b-proof.lean", "m5/proofs/Cand4fb632176b-agent.json", "policy", "fp"),
    ("m5/proofs/Candfbc0a9179c-proof.lean", "m5/proofs/Candfbc0a9179c-agent.json", "policy", "fp"),
]

# The proofs accepted after the review: the runs again in the closed sandbox (results/m6/), and
# the τ-parametric proof of the run started before the review (old sandbox, old judge, the hint).
AFTER = [
    (
        "m6/m4/SoftmaxConditional-exact-proof.lean",
        "m6/m4/SoftmaxConditional-exact-agent.json",
        "policy",
        "exact",
    ),
    (
        "m6/m4/SoftmaxConditional-overflow-proof.lean",
        "m6/m4/SoftmaxConditional-overflow-agent.json",
        "policy",
        "overflow",
    ),
    (
        "m6/m4/SoftmaxConditional-fp-nounderflow-proof.lean",
        "m6/m4/SoftmaxConditional-fp-nounderflow-agent.json",
        "policy",
        "fp-nounderflow",
    ),
    (
        "m6/m3-sonnet/VarianceWelford-v4-1-proof.lean",
        "m6/m3-sonnet/VarianceWelford-v4-1-agent.json",
        "variance",
        None,
    ),
    (
        "m6/m3-orig/VarianceWelford-proof.lean",
        "m6/m3-orig/VarianceWelford-agent.json",
        "variance",
        None,
    ),
    (
        "m4/v4/SoftmaxConditional-fp-proof.lean",
        "m4/v4/SoftmaxConditional-fp-agent.json",
        "policy",
        "fp",
    ),
]
SETS = {"review": (PROOFS, OUT), "after": (AFTER, RESULTS / "m6" / "rejudge-after.json")}
GAP_OUT = RESULTS / "t0" / "rejudge-gap.json"


def gap_entries() -> list[tuple[str, object]]:
    """The ten proofs of the gap plan (N1–N6), each with the generator of its statement module:
    the outside review of 29 Nov found that they had one verdict only, taken during the run, and
    no digest of their text (T0)."""
    from discovery import fa4, gaprun

    soft = lambda t: bound.parse(t, "softmax")  # noqa: E731
    return [
        ("n1/GapLog-proof.lean", lambda: (gaprun.lemma_file(), soft("lnn"))),
        ("n1/SoftmaxOnline-gap-proof.lean", lambda: (gaprun.main_file(), soft(gaprun.B_GAP))),
        (
            "n1/SoftmaxOnline-gap-lnn-proof.lean",
            lambda: (gaprun.corollary_file(), soft(gaprun.B_COR)),
        ),
        (
            "n2/SoftmaxOnline-gap-lower-proof.lean",
            lambda: (
                dataclasses.replace(gaprun.main_file(), statement_template=gaprun.LOWER),
                soft("u*G"),
            ),
        ),
        ("n3/FA4Loop-error-proof.lean", lambda: fa4.statement("error", 1)),
        ("n3/FA4Loop-error-v2-proof.lean", lambda: fa4.statement("error", 2)),
        ("n3/FA4Loop-error-v2b-proof.lean", lambda: fa4.statement("error", 2)),
        ("n3/FA4Loop-sum-v2-proof.lean", lambda: fa4.statement("sum", 2)),
        (
            "n4/SoftmaxOnline-gap-v5-proof.lean",
            lambda: (gaprun.formats_file(), soft(gaprun.B_FORMATS)),
        ),
        (
            "n6/AttentionOnline-gap-proof.lean",
            lambda: (gaprun.attention_file(), bound.parse(gaprun.B_ATT, "attention")),
        ),
    ]


def plan29_entries() -> list[tuple[str, object]]:
    """The proofs of the plan of 29 Nov (T2 lower faces, T3 kernel and fold statements, T4
    discovered bounds), found by their saved records, each with its statement's generator."""
    import json as _json

    from discovery import discover, kfold, lowerface

    out = []
    for f in sorted(RESULTS.glob("t2/Lower-*-proof.lean")):
        kind = f.name[len("Lower-") : -len("-proof.lean")]
        out.append((f"t2/{f.name}", lambda k=kind: lowerface.statement(k)))
    for f in sorted(RESULTS.glob("t3/T3-*-proof.lean")):
        kind = f.name[len("T3-") : -len("-proof.lean")]
        out.append((f"t3/{f.name}", lambda k=kind: kfold.statement(k)))
    for f in sorted(RESULTS.glob("t4/Disc-*-proof.lean")):
        rec = _json.loads(
            f.with_name(f.name.replace("-proof.lean", "-agent.json")).read_text("utf-8")
        )
        key = f.name.split("-")[1]
        t = discover.TARGETS[key]
        b = bound.parse(rec["B"], t.bkey)
        make = (
            discover.lower_file if f.name.endswith("-lower-proof.lean") else discover.statement_file
        )
        out.append((f"t4/{f.name}", lambda t=t, b=b, make=make: (make(t), b)))
    return out


def night_entries() -> list[tuple[str, object]]:
    """The proofs written by hand on the night of 29-30 Nov (``NOTTE.md``, ``results/o2``): T2's
    two faces of the softmax, Welford's closed-form first order and the kernel's theorems, each
    with its statement's generator."""
    from discovery import firstorder, kfold, welfordfo

    out: list[tuple[str, object]] = [
        (f"o2/FO-softmax-{side}-proof.lean", lambda s=side: firstorder.statement(s))
        for side in ("lower", "upper")
    ]
    out.append(("o2/FO-welford-proof.lean", welfordfo.statement))
    files = sorted(RESULTS.glob("o2/T23-kernel-*-proof.lean"))
    files += sorted(RESULTS.glob("o2/T7-kernel-*-proof.lean"))
    for f in files:
        kind = f.name.split("-", 1)[1][: -len("-proof.lean")]
        out.append((f"o2/{f.name}", lambda k=kind: kfold.statement(k)))
    return out


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rejudge_gap(
    only: list[str] | None = None, out: Path = GAP_OUT, entries: list | None = None
) -> list[dict]:
    """Each proof of :func:`gap_entries`: its statements generated again and compared with the
    saved ones byte for byte, the saved proof judged again in a fresh directory, and the sha256
    of the saved statements, the generated statements and the saved proof."""
    rows = []
    for path, make in entries if entries is not None else gap_entries():
        if only and not any(s in path for s in only):
            continue
        proof_file = RESULTS / path
        stmts_file = proof_file.with_name(
            proof_file.name.replace("-proof.lean", "-statements.lean")
        )
        saved, proof_text = (f.read_text(encoding="utf-8") for f in (stmts_file, proof_file))
        row: dict = {
            "proof": path,
            "statements_sha256": sha(saved),
            "proof_sha256": sha(proof_text),
        }
        try:
            fp, b = make()
            now = fp.statements(b)
            row["generated_statements_sha256"] = sha(now)
            row["same_statement_bytes"] = now == saved
            row["same_statement"] = strip_comments(now) == strip_comments(saved)
            if not row["same_statement"]:
                row["difference"] = _first_difference(strip_comments(saved), strip_comments(now))
            # the saved proof module must be exactly what the generator writes around its text
            helpers, body = agentprove.extract(proof_text)
            row["proof_module_regenerates"] = fp.proofs(b, helpers, body, fpbound.STATEMENTS) == (
                proof_text
            )
            t0 = time.time()
            v = fpbound.judge(fp, b, helpers, body, prove.WORKDIR / "rejudge-gap" / proof_file.stem)
            row.update(
                {
                    "ok": v.ok,
                    "stage": v.stage,
                    "errors": v.errors[:3],
                    "axioms": v.axioms,
                    "seconds": round(time.time() - t0, 1),
                    "proof_lines": proof_text.count("\n") + 1,
                }
            )
        except Exception as exc:  # noqa: BLE001  recorded, and the next proof is judged
            row.update({"ok": False, "stage": "error", "errors": [repr(exc)]})
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("proof", "ok", "stage", "same_statement")}))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"proofs": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return rows


def strip_comments(text: str) -> str:
    """Lean source without its comments (block comments nest), whitespace collapsed."""
    out, i, depth = [], 0, 0
    while i < len(text):
        if text.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif depth and text.startswith("-/", i):
            depth, i = depth - 1, i + 2
        elif depth:
            i += 1
        elif text.startswith("--", i):
            i = text.find("\n", i)
            i = len(text) if i < 0 else i
        else:
            out.append(text[i])
            i += 1
    return " ".join("".join(out).split())


def saved_program(statements: str) -> tuple[str, str, str]:
    """The namespace, the program text and the digest prefix the saved statements name."""
    ns = re.search(r"^namespace Discovery\.FP\.(\S+)", statements, re.M)
    text = re.search(r"```\n(\(program .*?)\n```", statements, re.S)
    digest = re.search(r"\(digest ([0-9a-f]+)\)", statements)
    if not (ns and text and digest):
        raise ValueError("the saved statements do not name their program")
    return ns.group(1), text.group(1), digest.group(1)


def _first_difference(a: str, b: str) -> str:
    k = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return f"saved …{a[max(0, k - 60) : k + 60]}… now …{b[max(0, k - 60) : k + 60]}…"


def rejudge_one(proof_path: str, record_path: str, problem: str, kind: str | None) -> dict:
    proof_file = RESULTS / proof_path
    stmts_file = proof_file.with_name(
        proof_file.name.replace("-proof-sonnet.lean", "-statements.lean").replace(
            "-proof.lean", "-statements.lean"
        )
    )
    saved = stmts_file.read_text(encoding="utf-8")
    ns, text, digest = saved_program(saved)
    record = json.loads((RESULTS / record_path).read_text(encoding="utf-8"))
    b = bound.parse(record["B"], problem)
    parse = problems.SOFTMAX.parse if problem == "policy" else problems.PROBLEMS[problem].parse
    prog = parse(text)
    item: dict = {
        "proof": proof_path,
        "namespace": ns,
        "kind": kind or "library",
        "B": record["B"],
        "digest_matches": prog.digest().startswith(digest),
        "statements_sha256": sha(saved),
        "proof_sha256": sha(proof_file.read_text(encoding="utf-8")),
    }
    if kind is None:
        fp = fp_export.export(prog, problems.PROBLEMS[problem], ns)
    else:
        fp = fp_export.export_policy(prog, problems.SOFTMAX, ns, kind)
    now = fp.statements(b)
    a, c = strip_comments(saved), strip_comments(now)
    item["same_statement"] = a == c
    if a != c:
        item["difference"] = _first_difference(a, c)
    helpers, body = agentprove.extract(proof_file.read_text(encoding="utf-8"))
    work = prove.WORKDIR / "rejudge" / proof_file.stem
    t0 = time.time()
    v = fpbound.judge(fp, b, helpers, body, work)
    item.update(
        {
            "ok": v.ok,
            "stage": v.stage,
            "errors": v.errors[:3],
            "axioms": v.axioms,
            "seconds": round(time.time() - t0, 1),
        }
    )
    return item


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=[*sorted(SETS), "gap", "plan29", "night"], default="review")
    ap.add_argument("--out", help="default: rejudge.json for the review's set")
    ap.add_argument("--only", nargs="*", help="substrings of the proofs to judge")
    ap.add_argument("--table", nargs="*", help="print the table of these rejudge records")
    args = ap.parse_args(argv)
    if args.table is not None:
        print(f"{'proof':58s} {'ok':5s} {'same':5s} {'statements':16s} {'proof':16s} axioms")
        for f in args.table:
            for r in json.loads(Path(f).read_text(encoding="utf-8"))["proofs"]:
                same = r.get("same_statement_bytes", r.get("same_statement"))
                ax = ",".join(a.split(".")[-1] for a in r.get("axioms") or [])
                print(
                    f"{r['proof'][:58]:58s} {str(r.get('ok')):5s} {str(same):5s} "
                    f"{(r.get('statements_sha256') or '')[:16]:16s} "
                    f"{(r.get('proof_sha256') or '')[:16]:16s} {ax}"
                )
        return 0
    if args.set in ("gap", "plan29", "night"):
        default = {"gap": GAP_OUT, "plan29": RESULTS / "t6" / "rejudge-plan29.json",
                   "night": RESULTS / "o2" / "rejudge-night.json"}[args.set]  # fmt: skip
        entries = {"gap": gap_entries, "plan29": plan29_entries, "night": night_entries}[args.set]()
        rows = rejudge_gap(args.only, Path(args.out) if args.out else default, entries)
        ok = sum(1 for r in rows if r.get("ok") and r.get("same_statement_bytes"))
        print(f"{ok}/{len(rows)} accepted again, with the statement unchanged byte for byte")
        return 0
    entries, default_out = SETS[args.set]
    out = Path(args.out) if args.out else default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in entries:
        if args.only and not any(s in entry[0] for s in args.only):
            continue
        try:
            row = rejudge_one(*entry)
        except Exception as exc:  # noqa: BLE001  recorded, and the next proof is judged
            row = {"proof": entry[0], "ok": False, "stage": "error", "errors": [repr(exc)]}
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("proof", "ok", "stage", "same_statement")}))
        out.write_text(json.dumps({"proofs": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for r in rows if r.get("ok") and r.get("same_statement"))
    print(f"{ok}/{len(rows)} accepted again, with the statement unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
