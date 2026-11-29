#!/bin/sh
# replay.sh (T6 of the plan of 29 Nov 2026): from a clean clone, rebuild the framework and judge
# every accepted proof again, each against its statement generated again, in a fresh directory;
# print one line per proof: verdict, statement unchanged, the sha256 of statements and proof, the
# axioms. Needs Lean's toolchain (elan; ELAN_HOME without spaces on Windows) and Python with numpy.
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
OUT=discovery/results/t6
mkdir -p "$OUT"
(cd discovery/lean && lake exe cache get && lake build Discovery)
"$PY" -m discovery.rejudge --set review --out "$OUT/replay-review.json"   # M3–M5, judged in M6
"$PY" -m discovery.rejudge --set after --out "$OUT/replay-after.json"     # accepted after M6's fix
"$PY" -m discovery.rejudge --set gap --out "$OUT/replay-gap.json"         # N1–N6
"$PY" -m discovery.rejudge --set plan29 --out "$OUT/replay-plan29.json"   # T2–T4
"$PY" -m discovery.rejudge --set night --out "$OUT/replay-night.json"     # by hand, night of 29–30 Nov
"$PY" -m discovery.rejudge --table "$OUT"/replay-*.json
