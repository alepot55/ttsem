"""An agentic prover: the model with Lean in the loop, in a sandbox outside the repository.

The prover of :mod:`discovery.fpbound` asks for a whole proof in one reply and gives Lean's errors
back for the next round. A long proof never gets written that way: in the first runs the models
replied with an outline marked INCOMPLETE, and the deny list refuses ``sorry``, so a partial proof
never reaches Lean. Here ``claude -p`` runs as an agent:

* four tools: ``Read``, ``Write`` and ``Edit``, and ``lean``, an MCP tool that checks one
  ``.lean`` file of the sandbox (:mod:`discovery.leanmcp`); no shell, no web, no other MCP, no
  user settings. Until the review of 28 Nov (diary, 12:35 UTC) the first three reached the whole
  disk and Lean's ``#eval`` could read any file; then :data:`DENIED` kept them out of the
  repository, the home directory and the first sandboxes, and a guard refused Lean files naming
  IO. The outside review of 29 Nov found what that left open: the sandboxes sat side by side in
  ``C:\\dev\\fpbox2``, which no rule denied (the siblings and the accepted proofs were readable),
  ``Bash(lean:*)`` was a shell (a prover ran ``ls``), and no transcript was kept. Since T0 of the
  plan of 29 Nov: each sandbox is a folder named by a random token under ``C:\\dev\\fpbox3`` and
  every other name there is denied (:func:`sibling_denies`), both earlier roots are denied, the
  shell is gone, the guard also refuses ``include_str`` and elaborator code, and the whole
  transcript of every attempt is kept and audited for reads outside the sandbox (:func:`audit`);
* the sandbox holds the compiled statements module (first on ``LEAN_PATH``), its source for
  reading, and one file to edit, ``FPProofs.lean``, with the statement fixed and ``sorry`` in
  place of the proof. ``sorry`` is allowed while the agent works;
* the repository is not in the sandbox: no diary, no research notes, no prior bounds. The prompt
  is the prover's prompt of ``fpbound`` (statement, framework signatures, exact semantics) and the
  rules of the sandbox.

When the agent stops, the helper lemmas and the proof are cut out of its file and judged by
:func:`discovery.fpbound.judge`, which rebuilds the module around the generated statement, so
what the agent did to the statement's text does not count.

    python -m discovery.agentprove --program SoftmaxOnline --bound "2*u*(d+1)*R + ..."
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

from discovery import bound, fp_export, fpbound, fptable, llm, problems, prove

SANDBOXES = Path(r"C:\dev\fpbox3")  # outside the repository; a path without spaces
SANDBOXES_POSIX = "//c/dev/fpbox3"
# The roots of the runs before T0 of 29 Nov: their folders hold the earlier proofs.
EARLIER = (Path(r"C:\dev\fpbox"), Path(r"C:\dev\fpbox2"))
TOKEN_CHARS = 16  # hex characters of a sandbox's name

# What the agent's Read, Write and Edit may not touch, as Claude Code's permission rules write
# Windows paths (a deny beats an allow): the projects (the diary, the research notes, the
# results), the home directory (the session's transcripts and notes, the judge's temporary
# files), the earlier sandboxes and the personal folders. The other sandboxes of SANDBOXES are
# denied by :func:`sibling_denies`.
DENIED = (
    "//c/dev/progetti/**",
    "//c/Users/**",
    "//c/dev/fpbox/**",
    "//c/dev/fpbox2/**",
    "//c/dev/assistente/**",
    "//c/dev/.claude/**",
    "//c/dev/.playwright-mcp/**",
    "//c/dev/CLAUDE.md",
)


def sibling_denies(token: str) -> list[str]:
    """A rule for every other entry of SANDBOXES when the agent starts. A deny beats an allow,
    so the own folder cannot be carved out of a deny of the whole root, and a pattern for "every
    name but this one" does not work: the sandbox test of T0 (29 Nov) found that Claude Code's
    file rules read `[!c]` and `[^c]` as no negation, and a rule naming a prefix of the token
    denied the own folder (a rule is matched as a path prefix). So the siblings are named one by
    one; the parallel attempts of a statement are all created before any starts; a sandbox made
    later cannot be found, since its name is a random token, a directory cannot be listed with
    Read (EISDIR) and there is no shell; and the transcript audit would show a read of it."""
    names = sorted(p.name for p in SANDBOXES.iterdir()) if SANDBOXES.exists() else []
    out = [f"{SANDBOXES_POSIX}/{n}" for n in names if n != token]
    return [p for q in out for p in (q, q + "/**")]


def denied_tools(token: str = "") -> str:
    paths = [*DENIED, *(sibling_denies(token) if token else [])]
    return ",".join(f"{tool}({path})" for tool in ("Read", "Write", "Edit") for path in paths)


SYSTEM = (
    "You are an expert in Lean 4 and Mathlib and a careful numerical analyst. You work alone in "
    "a sandbox directory and check your work with Lean."
)

RULES = """\
You work in the current directory, a sandbox. It holds:

- `FPStatements.lean`: the generated statements module, already compiled (read it; do not edit
  it; your file imports it);
- `FPProofs.lean`: your file. It contains the theorem `fp_bound` with its statement fixed and
  `sorry` in place of the proof. Write helper lemmas where the file says so, and the proof of
  `fp_bound`.

Check your file with the `lean` tool, giving it the file name `FPProofs.lean` (there is no shell;
a check may take a minute or more). You may also create other files here, such as `Scratch.lean`
(starting with `import FPStatements` or `import Mathlib`) with `#check` or `example` lines, and
check them with the same tool; `exact?` and `apply?` work there. The tool refuses a file that
names `#eval`, IO, `include_str` or elaborator code. Use only the files of this directory.

You may use `sorry` while you work, but the final file must have none, and Lean must report no
error. Helper lemmas are `theorem` or `lemma` declarations only (no `def`, `abbrev`, `instance`,
attribute, `set_option` other than `set_option maxHeartbeats N in` before a declaration, no `#`
command in FPProofs.lean); no `native_decide`, `admit` or `axiom`. Do not change the statement of
`fp_bound`, the `fp_bound_holds` line or the file's first lines: they are restored before judging.
If the statement is false, say why in your final message instead of proving it.

Work until the `lean` tool reports no error and no `sorry` on `FPProofs.lean`, then reply with
one line: DONE or FALSE."""


def new_root() -> Path:
    """An empty folder named by a fresh random token under SANDBOXES."""
    SANDBOXES.mkdir(parents=True, exist_ok=True)
    while True:
        root = SANDBOXES / secrets.token_hex(TOKEN_CHARS // 2)
        try:
            root.mkdir()
            return root
        except FileExistsError:
            continue


def sandbox(fp: fp_export.FPFile, b: bound.Bound, name: str) -> Path:
    """A fresh sandbox with the compiled statements module and the file to edit. ``name`` is
    recorded, not used in the path: a sibling cannot guess another's folder."""
    root = new_root()
    src = root / f"{fpbound.STATEMENTS}.lean"
    src.write_text(fp.statements(b), encoding="utf-8")
    out, _ = prove.run_lean(src, olean=root / f"{fpbound.STATEMENTS}.olean")
    errs = [m for m in prove.parse_messages(out) if m.severity == "error"]
    if errs:
        raise prove.LeanError(f"the statements do not compile: {errs[0].text[:300]}")
    template = fp.proofs(b, "-- helper lemmas here", "sorry", fpbound.STATEMENTS)
    (root / f"{fpbound.PROOFS}.lean").write_text(template, encoding="utf-8")
    return root


def _env(root: Path) -> dict[str, str]:
    env = dict(prove.lean_env())
    env["LEAN_PATH"] = os.pathsep.join([str(root), env["LEAN_PATH"]])
    return env


def mcp_config(root: Path, servers: dict | None = None) -> Path:
    """The MCP configuration of one sandbox (outside it, under a name the sibling rules deny):
    by default the `lean` tool of :mod:`discovery.leanmcp`, with the toolchain's Lean and the
    judge's memory limit, LEAN_PATH starting at the sandbox; ``servers`` replaces it (the
    proposer of T4 gets its own tool, :mod:`discovery.discmcp`)."""
    if servers is None:
        env = _env(root)
        keep = {k: env[k] for k in ("LEAN_PATH", "PATH", "ELAN_HOME", "SYSTEMROOT", "TEMP", "TMP")}
        servers = {
            "lean": {
                "command": sys.executable,
                "args": [
                    str(Path(__file__).with_name("leanmcp.py")),
                    str(root),
                    env["LEAN"],
                    str(fpbound.LEAN_MEMORY_MB),
                ],
                "env": {k: v for k, v in keep.items() if v},
            }
        }
    cfg = {"mcpServers": servers}
    folder = SANDBOXES / "_cfg"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{root.name}.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p)) if p else ""


def audit(events: list[dict], root: Path) -> dict:
    """Every tool call of a transcript: the files read, written or checked, and those outside
    the sandbox; a call outside it whose result is not an error is a leak."""
    calls, results = {}, {}
    for ev in events:
        msg = ev.get("message") if isinstance(ev, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for c in content:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use":
                calls[c.get("id")] = {"tool": c.get("name"), "input": c.get("input") or {}}
            elif c.get("type") == "tool_result":
                results[c.get("tool_use_id")] = bool(c.get("is_error"))
    home = _norm(str(root))
    rows, outside, leaks, tools = [], [], [], {}
    for cid, call in calls.items():
        inp, tool = call["input"], call["tool"] or "?"
        tools[tool] = tools.get(tool, 0) + 1
        path = inp.get("file_path") or inp.get("path") or inp.get("file") or ""
        if path and not os.path.isabs(path) and not str(path).startswith("\\\\"):
            path = str(root / path)  # the agent's relative paths are read from its sandbox
        p = _norm(str(path)) if path else ""
        inside = bool(p) and (p == home or p.startswith(home + os.sep))
        row = {"tool": tool, "path": str(path), "error": results.get(cid)}
        rows.append(row)
        if path and not inside:
            outside.append(row)
            if results.get(cid) is False:
                leaks.append(row)
        if not path and tool not in ("TodoWrite",):
            outside.append(row)  # a call that names no file of the sandbox: shown, not judged
    return {"calls": len(rows), "by_tool": tools, "outside": outside[:50], "leaks": leaks}


_HOME = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)[^\\/\"]+")


def redact(text: str) -> str:
    """A home directory's path names a person: written as ~ (every spelling: backslashes,
    escaped backslashes in JSON, slashes, the 8.3 short name)."""
    return _HOME.sub("~", text)


def save_transcript(stdout: str, path: Path) -> list[dict]:
    """The stream-json transcript, with the home directory redacted, gzipped; its events."""
    stdout = redact(stdout)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(stdout)
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract(text: str) -> tuple[str, str]:
    """The helper lemmas and the proof of ``fp_bound`` in the agent's file."""
    head = text.index("theorem fp_bound :")
    opened = text.rfind("\nopen ", 0, head)
    start = text.index("\n", opened + 1) if opened >= 0 else 0
    helpers = text[start:head].strip()
    body_start = text.index(":= by", head) + len(":= by")
    end = text.index("theorem fp_bound_holds", body_start)
    return helpers or "-- none", text[body_start:end].strip("\n")


def run_agent(
    prompt: str,
    root: Path,
    model: str,
    max_turns: int,
    timeout: float,
    stop=None,
    transcript: Path | None = None,
    system: str = SYSTEM,
    servers: dict | None = None,
    allowed: str = "Read,Write(./**),Edit(./**),mcp__lean__lean",
) -> dict:
    """One agent in ``root``; ``stop`` (a threading.Event) ends it early, when another attempt
    of the same statement has already been accepted. The whole transcript (stream-json) is kept
    at ``transcript`` (gzipped) and audited."""
    exe = shutil.which("claude") or "claude"
    cmd = [
        exe,
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        model,
        "--tools",
        "Read,Write,Edit",
        "--mcp-config",
        str(mcp_config(root, servers)),
        "--strict-mcp-config",
        "--allowedTools",
        # a bare `Write` let a test agent write outside the sandbox (T0, 29 Nov)
        allowed,
        "--disallowedTools",
        denied_tools(root.name),
        "--permission-mode",
        "acceptEdits",
        "--no-session-persistence",
        "--setting-sources",
        "",
        "--max-turns",
        str(max_turns),
        "--system-prompt",
        system,
    ]
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=root,
        env=_env(root),
    )
    error, first, stdout, stderr = "", True, "", ""
    while True:
        try:
            stdout, stderr = proc.communicate(input=prompt if first else None, timeout=15)
            break
        except subprocess.TimeoutExpired:
            first = False
            stopped = stop is not None and stop.is_set()
            if stopped or time.time() - t0 > timeout:
                proc.kill()
                stdout, stderr = proc.communicate()
                error = (
                    "stopped: another attempt was accepted"
                    if stopped
                    else (f"timeout after {timeout:.0f} s")
                )
                break
    path = transcript or (SANDBOXES / "_transcripts" / f"{root.name}.jsonl.gz")
    events = save_transcript(stdout or "", path)
    out = next((e for e in reversed(events) if e.get("type") == "result"), {})
    if not error and not out:
        error = stderr[-500:] or (stdout or "")[-500:]
    return {
        "seconds": round(time.time() - t0, 1),
        "cost_usd": float(out.get("total_cost_usd") or 0.0),
        "turns": out.get("num_turns"),
        "result": str(out.get("result", ""))[-1500:],
        "subtype": out.get("subtype"),
        "error": error,
        "transcript": redact(str(path)),
        "transcript_sha256": hashlib.sha256(redact(stdout or "").encode("utf-8")).hexdigest(),
        "audit": audit(events, root),
    }


def prove_agentic(
    module: str,
    btext: str,
    out: Path,
    models: tuple[str, ...] = ("sonnet", "opus"),
    max_turns: int = 150,
    timeout: float = 3600.0,
) -> dict:
    """Run the agent on the statement of ``module`` with bound ``btext``; judge what it leaves."""
    lib = {m: (p, prog) for m, p, prog in fptable.library()}
    pname, prog = lib[module]
    b = bound.parse(btext, pname)
    fp = fp_export.export(prog, problems.PROBLEMS[pname], module)
    return prove_file(fp, b, module, out, models, max_turns, timeout)


def prove_file(
    fp: fp_export.FPFile,
    b: bound.Bound,
    module: str,
    out: Path,
    models: tuple[str, ...] = ("sonnet", "opus"),
    max_turns: int = 150,
    timeout: float = 3600.0,
    library_text: bool = True,
    context: str = "",
) -> dict:
    """Run the agent on the statement ``fp`` (with ``b`` when it has a bound); judge the result.
    ``context`` is a text given from outside, put before the task (the gap plan's conjecture)."""
    out.mkdir(parents=True, exist_ok=True)
    prompt = _prompt(fp, b, library_text, context)
    (out / "prompts").mkdir(exist_ok=True)
    (out / "prompts" / f"{module}-agent.txt").write_text(prompt, encoding="utf-8")
    record: dict = {"program": module, "B": b.text, "attempts": [], "proved": None}
    for k, model in enumerate(models):
        root = sandbox(fp, b, module)
        tr = out / "transcripts" / f"{module}-{k}.jsonl.gz"
        run = run_agent(prompt, root, model, max_turns, timeout, transcript=tr)
        text = (root / f"{fpbound.PROOFS}.lean").read_text(encoding="utf-8")
        attempt = {"model": model, "sandbox": str(root), **run}
        try:
            helpers, proof = extract(text)
            v = fpbound.judge(fp, b, helpers, proof, prove.WORKDIR / "fp-agent" / module)
            attempt.update({"stage": v.stage, "ok": v.ok, "errors": v.errors[:3]})
        except (ValueError, fp_export.FPExportError) as e:
            attempt.update({"stage": "extract", "ok": False, "errors": [str(e)]})
            v = None
        if run["audit"]["leaks"]:
            attempt.update({"ok": False, "stage": "leak"})
            v = None
        record["attempts"].append(attempt)
        if v is not None and v.ok:
            proof_text = fp.proofs(b, helpers, proof, fpbound.STATEMENTS)
            record["proved"] = {
                "model": model,
                "axioms": v.axioms,
                "B": b.text,
                "lean": b.lean(),
                "statements_sha256": sha256(fp.statements(b)),
                "proof_sha256": sha256(proof_text),
            }
            (out / f"{module}-proof.lean").write_text(proof_text, encoding="utf-8")
            (out / f"{module}-statements.lean").write_text(fp.statements(b), encoding="utf-8")
            break
    record["cost_usd"] = round(sum(a["cost_usd"] for a in record["attempts"]), 4)
    (out / f"{module}-agent.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def propose_and_prove(
    module: str,
    out: Path,
    proposals: int = 3,
    models: tuple[str, ...] = ("sonnet", "opus"),
    max_turns: int = 150,
    timeout: float = 3600.0,
) -> dict:
    """The whole path for one library program: the model proposes B, the adversary attacks it,
    and a surviving B goes to the agent; a B the agent does not prove goes back to the proposer
    with the agent's own last words (its counterexample, when it gives one)."""
    lib = {m: (p, prog) for m, p, prog in fptable.library()}
    pname, prog = lib[module]
    problem = problems.PROBLEMS[pname]
    fp = fp_export.export(prog, problem, module)
    model = llm.from_spec("claude:sonnet")
    history: list[str] = []
    rec: dict = {"program": module, "proposals": []}
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    for k in range(proposals):
        prompt = fpbound.bound_prompt(fp, problem, history)
        (out / "prompts" / f"{module}-v{fp_export.VERSION}-bound-{k + 1}.txt").write_text(
            prompt, encoding="utf-8"
        )
        reply = model(prompt, fpbound.SYSTEM)
        try:
            b = fpbound.parse_bound_reply(reply, pname)
        except bound.BoundError as e:
            history.append(f"- proposal {k + 1}: not in the grammar ({e})")
            rec["proposals"].append({"k": k + 1, "rejected": str(e)})
            continue
        found = fpbound.attack(prog, b, 150, problem=pname)
        item = {"k": k + 1, "B": b.text, "ratio": found["ratio"]}
        rec["proposals"].append(item)
        if found["ratio"] > 1:
            history.append(
                f"- proposal {k + 1}: B = {b.text}. A float32 run breaks it: measured "
                f"{fpbound.QUANTITY[pname]} = {found['error']:.4g} where B = {found['B']:.4g} "
                f"(n = {found['n']:.0f}, R = {found['R']:.6g}, M = {found['M']:.6g}, "
                f"{found['order']} tree of depth {found['d']:.0f}, blocks of {found['block']})."
            )
            continue
        item["tightness_attack"] = 1.0 / found["ratio"] if found["ratio"] > 0 else None
        proof = prove_file(
            fp, b, f"{module}-v{fp_export.VERSION}-{k + 1}", out, models, max_turns, timeout
        )
        item["proof"] = {k2: proof[k2] for k2 in ("proved", "cost_usd")}
        if proof.get("proved"):
            rec["proved"] = {"B": b.text, **proof["proved"]}
            break
        said = (proof["attempts"][-1].get("result") or "")[-600:] if proof["attempts"] else ""
        history.append(f"- proposal {k + 1}: B = {b.text} was not proved. The prover said: {said}")
    rec["proposer_cost_usd"] = float(llm.usage(model).get("cost_usd", 0.0))
    (out / f"{module}-v{fp_export.VERSION}.json").write_text(
        json.dumps(rec, indent=1), encoding="utf-8"
    )
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--program", required=True)
    ap.add_argument("--bound", help="B in the grammar of discovery.bound; without it, proposed")
    ap.add_argument("--out", default="discovery/results/m3/agent")
    ap.add_argument("--models", nargs="+", default=["sonnet", "opus"])
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--proposals", type=int, default=3)
    args = ap.parse_args(argv)
    if args.bound is None:
        rec = propose_and_prove(
            args.program,
            Path(args.out),
            args.proposals,
            tuple(args.models),
            args.max_turns,
            args.timeout,
        )
    else:
        rec = prove_agentic(
            args.program,
            args.bound,
            Path(args.out),
            tuple(args.models),
            args.max_turns,
            args.timeout,
        )
    print(json.dumps(rec, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _prompt(fp: fp_export.FPFile, b: bound.Bound, library_text: bool, context: str) -> str:
    head = ""
    if context:
        head = (
            "The bound below is a conjecture given from outside by the person who set the task, "
            "not a proposal of yours; their text, verbatim, is the only guidance besides the "
            f"statement:\n\n{context.strip()}\n\n---\n\n"
        )
    return head + fpbound.proof_prompt(fp, b, library_text) + "\n\n" + RULES


def prove_parallel(
    fp: fp_export.FPFile,
    b: bound.Bound,
    module: str,
    out: Path,
    model: str,
    attempts: int = 3,
    max_turns: int = 400,
    timeout: float = 10800.0,
    library_text: bool = True,
    context: str = "",
    seed: str | None = None,
    extra_files: dict[str, str] | None = None,
    extra_prompt: str = "",
    material: dict | None = None,
) -> dict:
    """``attempts`` agents at once on the same statement, each in its own sandbox; the first
    proof the judge accepts stops the others. Every attempt is recorded.

    Starting material from the author (30 Nov): ``seed`` replaces the bare template of
    ``FPProofs.lean`` (it must be in this statement's frame: the same text ``fp.proofs`` writes
    around its own helpers and proof), ``extra_files`` are written beside it (name -> text),
    ``extra_prompt`` is appended to the prompt, and ``material`` declares all of it in the
    record (``starting_material``)."""
    import threading

    if seed is not None:
        helpers, proof = extract(seed)
        if fp.proofs(b, helpers, proof, fpbound.STATEMENTS) != seed:
            raise ValueError("the seed is not in the frame of this statement")
    for name in extra_files or {}:
        if "/" in name or "\\" in name or name in (f"{fpbound.PROOFS}.lean", f"{fpbound.STATEMENTS}.lean"):
            raise ValueError(f"an extra file must be a new plain name in the sandbox: {name}")
    out.mkdir(parents=True, exist_ok=True)
    prompt = _prompt(fp, b, library_text, context)
    if extra_prompt:
        prompt += "\n\n" + extra_prompt.strip()
    (out / "prompts").mkdir(exist_ok=True)
    (out / "prompts" / f"{module}-agent.txt").write_text(prompt, encoding="utf-8")
    record: dict = {"program": module, "B": b.text, "model": model, "attempts": [], "proved": None}
    if material is not None:
        record["starting_material"] = material
    stop, lock = threading.Event(), threading.Lock()

    def save() -> None:
        record["cost_usd"] = round(sum(a["cost_usd"] for a in record["attempts"]), 4)
        path = out / f"{module}-agent.json"
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")

    def one(i: int, root: Path) -> None:
        tr = out / "transcripts" / f"{module}-{i}.jsonl.gz"
        run = run_agent(prompt, root, model, max_turns, timeout, stop, transcript=tr)
        text = (root / f"{fpbound.PROOFS}.lean").read_text(encoding="utf-8")
        attempt = {"model": model, "index": i, "sandbox": str(root), **run}
        v = None
        if not stop.is_set():
            try:
                helpers, proof = extract(text)
                work = prove.WORKDIR / "fp-agent" / f"{module}-{i}"
                v = fpbound.judge(fp, b, helpers, proof, work)
                attempt.update({"stage": v.stage, "ok": v.ok, "errors": v.errors[:3]})
            except (ValueError, fp_export.FPExportError) as e:
                attempt.update({"stage": "extract", "ok": False, "errors": [str(e)]})
        if run["audit"]["leaks"]:
            attempt.update({"ok": False, "stage": "leak"})
            v = None
        with lock:
            record["attempts"].append(attempt)
            if v is not None and v.ok and record["proved"] is None:
                proof_text = fp.proofs(b, helpers, proof, fpbound.STATEMENTS)
                record["proved"] = {
                    "model": model,
                    "index": i,
                    "axioms": v.axioms,
                    "B": b.text,
                    "statements_sha256": sha256(fp.statements(b)),
                    "proof_sha256": sha256(proof_text),
                }
                (out / f"{module}-proof.lean").write_text(proof_text, encoding="utf-8")
                (out / f"{module}-statements.lean").write_text(fp.statements(b), encoding="utf-8")
                stop.set()
            save()

    roots = [sandbox(fp, b, f"{module}-{i}") for i in range(attempts)]  # before any agent starts
    for root in roots:
        if seed is not None:
            (root / f"{fpbound.PROOFS}.lean").write_text(seed, encoding="utf-8")
        for name, text in (extra_files or {}).items():
            (root / name).write_text(text, encoding="utf-8")
    threads = [threading.Thread(target=one, args=(i, roots[i])) for i in range(attempts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with lock:
        save()
    return record
