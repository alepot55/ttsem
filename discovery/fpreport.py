"""The M3 summary: proved bounds, their tightness and F1 check, and the order they certify (F4).

Reads the agentic prover's records (``results/m3/agent/``), the F1 checks (``results/m3/f1/``) and
the measured errors of M1 (``results/m1/library.json``), and writes ``results/m3/summary.json``:

* per program: B, who proved it, rounds or turns, cost, tightness (B / the worst error the long
  attack found) and whether that attack broke it (F1);
* F4: for each pair the brief names, the certified bounds at reference points against the errors
  measured there; the certified order must match the measured one on every pair whose measured
  errors differ by more than ``FAR`` times. Every proved bound of a program counts, the tightest
  at the point decides: M3's, the later ones of M6, and M5's proofs of an elite that is the same
  program up to the names it chooses (its canonical digest).

    python -m discovery.fpreport
"""

from __future__ import annotations

import json
from pathlib import Path

from discovery import bound, fpbound, fptable, ir

RESULTS = Path(__file__).parent / "results"
U = fpbound.U32
BASE = {**fpbound.ENV32, "D": 8.0, "d": 15.0, "n": 4096.0}
FAR = 10.0  # the brief's threshold: pairs whose measured errors differ by more must agree

# reference points: the families of M1 (n = 4096, blocks of 256, left fold)
POINTS = {
    "logits around 100": {**BASE, "R": 8.0, "M": 104.0},
    "logits around 1e4": {**BASE, "R": 8.0, "M": 10004.0},
    "variance: mean 1e4, spread 0.1": {**BASE, "R": 0.8, "M": 10000.4, "S2": 0.01, "Q": 1e8 + 0.01},
}

# (program A, program B, point, family of results/m1 that measures it, metric scale)
PAIRS = [
    ("SoftmaxOnline", "SoftmaxLse", "logits around 100", "normal100"),
    ("SoftmaxOnline", "SoftmaxLse", "logits around 1e4", "normal1e4"),
    ("VarianceWelford", "VarianceSumsq", "variance: mean 1e4, spread 0.1", "offset"),
]
PROBLEM = {
    "SoftmaxOnline": "softmax",
    "SoftmaxLse": "softmax",
    "AttentionOnline": "attention",
    "VarianceWelford": "variance",
    "VarianceSumsq": "variance",
}


def _in_u(module: str, value: float, point: dict) -> float:
    """A certified bound in the unit of M1's measurements: u for the softmax (the log of the
    normalizer is its relative error to first order); for the variance, relative to the variance."""
    if PROBLEM[module] == "variance":
        return value / point["S2"] / U
    return value / U


def _attempts(rec: dict) -> list[dict]:
    keys = ("model", "stage", "ok", "turns", "seconds", "cost_usd")
    return [{k: a.get(k) for k in keys} for a in rec.get("attempts", [])]


def same_program_in_m5(prog: ir.Program) -> list[dict]:
    """M5's proved certificates of an elite that is ``prog`` up to every name it chooses (the same
    canonical digest), with the long attack on each (``results/m5/f1/``)."""
    proofs, certs = RESULTS / "m5" / "elite-proofs.json", RESULTS / "m5" / "certificates.json"
    if not proofs.exists() or not certs.exists():
        return []
    texts = json.loads(certs.read_text(encoding="utf-8"))
    want, out = prog.canonical_digest(), []
    for key, rec in json.loads(proofs.read_text(encoding="utf-8")).items():
        if not rec.get("proved") or "text" not in texts.get(key, {}):
            continue
        if ir.parse(texts[key]["text"]).canonical_digest() != want:
            continue
        stem = f"Cand{key[:10]}"
        record = RESULTS / "m5" / "proofs" / f"{stem}-agent.json"
        proved = json.loads(record.read_text(encoding="utf-8")).get("proved") or {}
        if proved.get("B") != rec["B"]:
            continue
        entry = {
            "B": rec["B"],
            "by": proved.get("model"),
            "record": record.relative_to(RESULTS).as_posix(),
        }
        check = RESULTS / "m5" / "f1" / f"{stem}.json"
        if check.exists():
            c = json.loads(check.read_text(encoding="utf-8"))
            if c.get("B") == rec["B"]:
                entry.update({k: c[k] for k in ("F1_violated", "tightness", "worst_ratio")})
        out.append(entry)
    return out


def settings() -> dict:
    """The grids the adversaries climb over, as the code sets them, for the docs to cite."""
    from discovery import adversary, policyrun

    n, deepest = 4096, min(fpbound.BLOCKS)
    return {
        "rows": n,
        "F4_far_ratio": FAR,
        "fpbound": {
            "blocks": list(fpbound.BLOCKS),
            "orders": list(fpbound.ORDERS),
            "families": {p: adversary.families(p) for p in ("softmax", "attention", "variance")},
            "float32": fpbound.ENV32,
            "proposal_attack": {"steps": 150, "seeds": [0, 1]},
            "deepest_left_fold": n // deepest - 1,
        },
        "fpcheck_F1": {
            "steps": 400,
            "seeds": [0, 1, 2, 3],
            "plus": "the worst rows of M1, climbed",
        },
        "policyrun": {
            "taus": list(policyrun.TAUS),
            "blocks": list(policyrun.BLOCKS),
            "orders": list(policyrun.ORDERS),
            "proposal_attack": {"steps": 100, "seeds": [0, 1]},
            "F1": {"steps": 400, "seeds": [0, 1, 2, 3]},
            "skips": "runs that overflow (outside the model)",
        },
    }


def main() -> int:
    agent = RESULTS / "m3" / "agent"
    f1 = RESULTS / "m3" / "f1"
    measured = {
        (r["program"], r["format"]): r
        for r in json.loads((RESULTS / "m1" / "library.json").read_text(encoding="utf-8"))
    }
    library = {m: prog for m, _, prog in fptable.library()}
    programs = {}
    for module in PROBLEM:
        rec_path = agent / f"{module}-agent.json"
        rejudged = agent / f"{module}-rejudged.json"
        if not rec_path.exists() and not rejudged.exists():
            programs[module] = {"proved": False, "status": "no record"}
            continue
        rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
        item = {
            "B": rec.get("B"),
            "proved": bool(rec.get("proved")),
            "by": (rec.get("proved") or {}).get("model"),
            "attempts": _attempts(rec),
            "cost_usd": rec.get("cost_usd"),
        }
        # when a later record proves the bound, its attempts and cost replace the first record's
        earlier = {"attempts": item["attempts"], "cost_usd": item["cost_usd"]}
        if rejudged.exists():  # a proof refused by the old deny list, judged again after its fix
            again = json.loads(rejudged.read_text(encoding="utf-8"))
            if again.get("ok"):
                item.update(B=again["B"], proved=True, by=again["model"], rejudged=again["note"])
        # a later statement version (the attention's v4) has its own records
        for later in sorted(agent.glob(f"{module}-v*.json")):
            again = json.loads(later.read_text(encoding="utf-8"))
            if again.get("proved"):
                item.update(B=again["proved"]["B"], proved=True, by=again["proved"].get("model"))
                if "attempts" in again:  # the agent's record of the proof
                    item.update(attempts=_attempts(again), cost_usd=again.get("cost_usd"))
                    item["first_record"] = earlier
                else:  # the version's record of proposals
                    item["version"] = later.stem.split("-v")[-1]
        # later proofs of the same program, in the closed sandbox of M6, other bounds included
        extra = []
        for later in sorted((RESULTS / "m6").glob(f"m3-*/{module}*-agent.json")):
            again = json.loads(later.read_text(encoding="utf-8"))
            if again.get("proved"):
                entry = {
                    "B": again["proved"]["B"],
                    "by": again["proved"].get("model"),
                    "record": later.relative_to(RESULTS).as_posix(),
                }
                check = later.parent / "f1" / f"{module}.json"  # its long attack, if made
                if check.exists():
                    c = json.loads(check.read_text(encoding="utf-8"))
                    if c.get("B") == entry["B"]:
                        entry.update(
                            F1_violated=c["F1_violated"],
                            tightness=c["tightness"],
                            worst_ratio=c["worst_ratio"],
                        )
                extra.append(entry)
        # M5's certificates of the same program under another name, proved in the old sandbox
        extra += same_program_in_m5(library[module])
        if extra:
            item["also_proved"] = extra
            if not item["proved"]:
                first = extra[0]
                item.update(B=first["B"], proved=True, by=first["by"])
                for k in ("F1_violated", "tightness", "worst_ratio"):
                    if k in first:
                        item[k] = first[k]
                proof = json.loads((RESULTS / first["record"]).read_text(encoding="utf-8"))
                item.update(attempts=_attempts(proof), cost_usd=proof.get("cost_usd"))
                item["first_record"] = earlier
        check = f1 / f"{module}.json"
        if check.exists():
            c = json.loads(check.read_text(encoding="utf-8"))
            item.update(
                F1_violated=c["F1_violated"], tightness=c["tightness"], worst_ratio=c["worst_ratio"]
            )
        programs[module] = item
    pairs = []
    for a, b, point, family in PAIRS:
        env = POINTS[point]
        row = {"pair": [a, b], "point": point, "family": family}
        for m in (a, b):
            p = programs.get(m, {})
            meas = measured.get((m, "float32"), {})
            # every proved bound of the program certifies; the tightest at the point counts
            texts = list(dict.fromkeys([p["B"]] if p.get("B") else []))
            texts += [e["B"] for e in p.get("also_proved", []) if e["B"] not in texts]
            values = {t: _in_u(m, bound.parse(t, PROBLEM[m]).value(env), env) for t in texts}
            row[m] = {
                "proved": p.get("proved", False),
                "certified_u": min(values.values()) if values else None,
                "measured_max_u": meas.get(f"{family}_max"),
                "adversary_max_u": meas.get("adversary_max"),
            }
            if len(values) > 1:
                row[m]["each_bound_u"] = values
        ma, mb = row[a]["measured_max_u"], row[b]["measured_max_u"]
        ca, cb = row[a]["certified_u"], row[b]["certified_u"]
        row["measured_ratio"] = (mb / ma) if ma and mb else None
        row["certified_ratio"] = (cb / ca) if ca and cb else None
        unproved = [m for m in (a, b) if not row[m]["proved"]]
        if unproved:
            # a proposed bound that is not proved certifies nothing: the pair is not counted
            row["F4"] = f"unresolved: no proved bound for {', '.join(unproved)}"
        elif row["measured_ratio"] and row["certified_ratio"]:
            far = row["measured_ratio"] > FAR or row["measured_ratio"] < 1 / FAR
            same = (row["measured_ratio"] > 1) == (row["certified_ratio"] > 1)
            row["F4"] = "agrees" if same else ("DISAGREES" if far else "differs, within 10x")
        pairs.append(row)
    out = {"programs": programs, "F4": pairs, "points": POINTS, "settings": settings()}
    path = RESULTS / "m3" / "summary.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
