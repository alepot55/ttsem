"""The verdicts of the two tools on the same random cases, side by side.

    python compare.py OUT/*.jsonl

Reads the lines `run.py ... random` printed. A case is comparable when each tool reached a verdict:
clean, out of bounds or race.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

CLASS = {
    "clean": "clean",
    "oob_read": "out of bounds",
    "oob_write": "out of bounds",
    "out_of_bounds": "out of bounds",
    "race": "race",
    "data_race": "race",
    "data_race+out_of_bounds": "race and out of bounds",
}


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cases: dict[tuple, dict[str, dict]] = {}
    for path in sys.argv[1:]:
        for line in Path(path).read_text().splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                cases.setdefault((r["project"], r["target"], r["case"]), {})[r["tool"]] = r
    both = {k: v for k, v in cases.items() if len(v) == 2}
    pairs: Counter = Counter()
    differ = []
    for key, tools in sorted(both.items()):
        theirs, ours = (CLASS.get(tools[t]["verdict"]) for t in ("gkf", "ttsem"))
        if theirs is None or ours is None:
            pairs["not comparable"] += 1
            continue
        pairs[f"gpu-kernel-fuzz: {theirs}, ttsem: {ours}"] += 1
        if ours not in theirs:  # ttsem stops at the first fault, so one of two kinds is enough
            differ.append((key, tools))
    print(f"{len(both)} cases with both tools")
    for name, n in pairs.most_common():
        print(f"{n:5}  {name}")
    for key, tools in differ:
        print("differ:", *key)
        for tool, r in tools.items():
            print(f"    {tool}: {r['verdict']} {r['detail'][:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
