"""The proposer's one tool in T4: ``check``, a candidate bound evaluated on the data table.

The proposer reads the table (the largest errors the adversary found, with every functional of
the grammar on each row) and may ask this tool, for a candidate in the bound grammar, how it
compares with every row: the largest error/B (above 1: the candidate is broken by the table
itself) and the rows where B is tightest and loosest. It computes what the proposer could
compute by hand from the table; it knows nothing else.

    python -m discovery.discmcp ROOT PROBLEM [MAPPING]   (started by Claude Code from --mcp-config)

With MAPPING (a JSON file outside the sandbox, the oracle plan's T0), the table's columns and the
candidates use opaque names (A01, A02, ...): the tool maps them back to the grammar's names before
it parses and evaluates, and the proposer never sees the mapping.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from discovery import bound, fpbound

U = 2.0**-24
TOOL = {
    "name": "check",
    "description": (
        "Evaluate a candidate bound (in the grammar of grammar.md) on every row of table.csv. "
        "Returns whether it parses, the largest ratio error/B over the rows (a ratio above 1 "
        "means a row of the table already breaks the candidate), and the rows where error/B is "
        "largest (the bound is tightest) and smallest (the bound is loosest)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"bound": {"type": "string", "description": "e.g. (D + 2*d)*u + d*ue"}},
        "required": ["bound"],
    },
}


def load(root: Path) -> list[dict]:
    with open(root / "table.csv", encoding="utf-8") as fh:
        return [{k: float(v) if _num(v) else v for k, v in r.items()} for r in csv.DictReader(fh)]


def _num(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def check(rows: list[dict], problem: str, text: str) -> dict:
    try:
        b = bound.parse(text, problem)
    except bound.BoundError as e:
        return {"parses": False, "error": str(e)}
    scored = []
    for r in rows:
        env = {**fpbound.ENV32, **{k: v for k, v in r.items() if isinstance(v, float)}}
        try:
            B = b.value(env)
        except (KeyError, ValueError, OverflowError) as e:
            return {"parses": True, "error": f"cannot evaluate: {e}"}
        q = r["error_u"] * U / B if B > 0 else float("inf")
        scored.append((q, r, B))
    scored.sort(key=lambda t: t[0], reverse=True)
    keys = ("row", "n", "R", "level", "order", "block", "D", "d", "template", "error_u")

    def show(t):
        q, r, B = t
        return {**{k: r.get(k) for k in keys}, "B_u": round(B / U, 3), "error_over_B": round(q, 4)}

    return {
        "parses": True,
        "rows": len(scored),
        "largest_error_over_B": round(scored[0][0], 4),
        "rows_above_1": sum(1 for q, _, _ in scored if q > 1),
        "tightest": [show(t) for t in scored[:5]],
        "loosest": [show(t) for t in scored[-5:]],
    }


def serve(root: Path, problem: str, mapping: Path | None = None) -> None:
    rows = load(root)
    alias: dict[str, str] = {}
    if mapping is not None:
        alias = json.loads(mapping.read_text(encoding="utf-8"))
        rows = [{alias.get(k, k): v for k, v in r.items()} for r in rows]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:
            continue
        if method == "initialize":
            version = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
            result = {
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "disc", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call":
            params = msg.get("params") or {}
            text = str((params.get("arguments") or {}).get("bound", ""))
            if alias:
                text = re.sub(r"\bA\d\d\b", lambda m: alias.get(m.group(0), m.group(0)), text)
            out = check(rows, problem, text)
            result = {"content": [{"type": "text", "text": json.dumps(out, indent=1)}]}
        elif method == "ping":
            result = {}
        else:
            sys.stdout.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {"code": -32601, "message": f"unknown method {method}"},
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            continue
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    from discovery import discover  # registers the grammar's atoms with the bound grammar

    discover.register()
    serve(
        Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]) if len(sys.argv) > 3 else None
    )
