"""The prover's only way to run Lean: an MCP server with one tool, ``lean``, over stdio.

Until T0 of the plan of 29 Nov 2026 the agent had Claude Code's ``Bash`` tool restricted to
commands starting with ``lean``. A prefix rule does not close a shell: the review found an
``ls`` in a sandbox, and ``lean --stdin``, ``--run`` or ``-D`` would have bypassed the guard that
reads the files. Here there is no shell: the agent calls this tool with the name of a ``.lean``
file of its own sandbox, the file is refused if it names file or process IO, an elaborator that
runs code, or ``include_str``, and otherwise Lean checks it with the judge's memory limit.

    python leanmcp.py ROOT LEAN MEMORY_MB     (started by Claude Code from --mcp-config)

JSON-RPC 2.0, one message per line, as the MCP stdio transport specifies.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

# What a checked file may not name. A scratch file may use `#check`, `example`, `exact?` and
# `#eval` of numbers; it may not read or write files, start processes, read the environment, or
# run elaborator code (`run_cmd`, `elab`, `macro`, ...), through which any of these is reachable.
BAN = re.compile(
    r"IO\.|\bIO\b|\bFS\b|readFile|readBinFile|writeFile|FilePath|getEnv|appPath|currentDir"
    r"|Handle|System\.|\bProcess\b|include_str|include_bin|#eval|#exit|\brun_cmd\b|\brun_elab\b"
    r"|\brun_meta\b|\brun_tac\b|\binitialize\b|\bbuiltin_initialize\b|implemented_by|\bextern\b"
    r"|\bunsafe\b|\belab\b|\belab_rules\b|\bmacro\b|\bmacro_rules\b|\bsyntax\b|\bimport\b(?!\s+"
    r"(FPStatements|Mathlib|Discovery)\b)|\bLean\.(Elab|Meta|Environment|Compiler)"
)
TIMEOUT = 1800.0  # seconds for one check
CLIP = 40_000  # characters of Lean's output returned

TOOL = {
    "name": "lean",
    "description": (
        "Check a Lean 4 file of the sandbox with Lean (the toolchain, Mathlib and the statements "
        "module are on the path). Argument: the file's name relative to the sandbox, for example "
        "FPProofs.lean or Scratch.lean. Returns Lean's messages; an empty output means no error "
        "and no warning. A file that names file or process IO, #eval, or elaborator code is "
        "refused before Lean runs."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"file": {"type": "string", "description": "e.g. FPProofs.lean"}},
        "required": ["file"],
    },
}


def check(root: Path, lean: str, mem: str, name: str) -> tuple[str, bool]:
    """Lean's output on the sandbox file ``name``, and whether it is an error of the tool."""
    rel = Path(str(name).strip())
    if rel.is_absolute() or rel.drive or ".." in rel.parts or rel.suffix != ".lean":
        return "refused: give the name of a .lean file inside the sandbox, e.g. FPProofs.lean", True
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file():
        return f"refused: {name} is not a file of the sandbox", True
    text = path.read_text(encoding="utf-8", errors="replace")
    found = sorted({m.group() for m in BAN.finditer(text)})
    if found:
        return (
            f"refused before Lean ran: the file names {', '.join(found)} (file or process IO, "
            "#eval, elaborator code and imports other than Mathlib, Discovery and FPStatements "
            "are not allowed in the sandbox)",
            True,
        )
    try:
        proc = subprocess.run(
            [lean, f"--memory={mem}", str(path)],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return f"Lean did not finish in {TIMEOUT:.0f} s", True
    out = (proc.stdout + proc.stderr).replace(str(root) + os.sep, "")
    if len(out) > CLIP:
        out = out[: CLIP // 2] + "\n…(output clipped)…\n" + out[-CLIP // 2 :]
    if proc.returncode != 0 and not out.strip():
        out = f"Lean exited with code {proc.returncode}"
    return out, False


def reply(msg_id, result=None, error=None) -> None:
    body = {"jsonrpc": "2.0", "id": msg_id}
    body.update({"error": error} if error is not None else {"result": result})
    sys.stdout.write(json.dumps(body) + "\n")
    sys.stdout.flush()


def serve(root: Path, lean: str, mem: str) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:  # a notification
            continue
        if method == "initialize":
            version = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
            reply(
                msg_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "lean", "version": "1"},
                },
            )
        elif method == "tools/list":
            reply(msg_id, {"tools": [TOOL]})
        elif method == "tools/call":
            params = msg.get("params") or {}
            if params.get("name") != "lean":
                reply(msg_id, error={"code": -32602, "message": "unknown tool"})
                continue
            out, bad = check(root, lean, mem, (params.get("arguments") or {}).get("file", ""))
            reply(
                msg_id,
                {"content": [{"type": "text", "text": out or "(no messages)"}], "isError": bad},
            )
        elif method == "ping":
            reply(msg_id, {})
        else:
            reply(msg_id, error={"code": -32601, "message": f"unknown method {method}"})


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])
