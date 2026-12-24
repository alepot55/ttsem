"""Write `task.py` and `answer.py` for the nine rows of GFT-Triton-Kernels-SFT-H100-Verified that
access memory out of bounds at the sizes of their own prompts.

    python extract.py [train.jsonl] [--out DIR]

Reads the set at revision 913db363 (the version of 28 Oct 2026) from the Hugging Face Hub, or a
local copy of its `data/train.jsonl`, and writes `DIR/<id>/task.py` (the architecture of the
prompt) and `DIR/<id>/answer.py` (the code of the answer). The set is gated: the download needs an
account that has been given access, and its token in the environment variable HF_TOKEN. Standard
library only. The answers are model-written: run them only through `python -m ttsem judge`, which
runs each one in a sandbox.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REVISION = "913db363bbc8c243295f90b0a244482fad4f8267"
PAGE = "https://huggingface.co/datasets/g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified"
URL = f"{PAGE}/resolve/{REVISION}/data/train.jsonl"
IDS = (
    "1859e3cb250f4163",
    "316599bdea47f096",
    "76008fbfbe3dfade",
    "7b6ce6bf21d49545",
    "cda132a90fb0637c",
    "f4a5e223a779af19",
    "f791a0b9e6b01e41",
    "9a065f01216220ee",
    "fbf5ba38ddfef6f8",
)
TASK = re.compile(
    r"You are given the following architecture:\s*\n(.*?)\n\s*Note: The kernels", re.S
)
CODE = re.compile(r"```python\n(.*?)```", re.S)


def read_rows(source: Path | None) -> list[dict[str, Any]]:
    if source is not None:
        text = source.read_text(encoding="utf-8")
    else:
        request = urllib.request.Request(URL)
        if token := os.environ.get("HF_TOKEN", "").strip():
            # unredirected: the Hub answers with a redirect to its storage, which must not see it
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code not in (401, 403):
                raise
            raise SystemExit(
                f"the set is gated (HTTP {e.code}): ask for access on {PAGE}, then set HF_TOKEN to "
                "a read token of that account, or pass a local copy of data/train.jsonl"
            ) from None
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def extract(rows: Iterable[dict[str, Any]], out: Path) -> list[dict[str, Any]]:
    """Write the two files of every row in `IDS`; return those rows, in the order read."""
    written = []
    for row in rows:
        if row["id"] not in IDS:
            continue
        task = TASK.search(row["messages"][1]["content"])
        code = CODE.search(row["messages"][2]["content"])
        if task is None or code is None:
            raise ValueError(f"row {row['id']}: no architecture in the prompt or no code block")
        folder = out / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "task.py").write_text(task.group(1).strip() + "\n", encoding="utf-8")
        (folder / "answer.py").write_text(code.group(1), encoding="utf-8")
        written.append(row)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("train", type=Path, nargs="?", help="a local data/train.jsonl (default: Hub)")
    ap.add_argument("--out", type=Path, default=Path("."), help="where to write <id>/ (default: .)")
    args = ap.parse_args(argv)
    written = extract(read_rows(args.train), args.out)
    for row in written:
        print(row["id"], row["task"])
    missing = sorted(set(IDS) - {row["id"] for row in written})
    if missing:
        print(f"not in this copy of the set: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
