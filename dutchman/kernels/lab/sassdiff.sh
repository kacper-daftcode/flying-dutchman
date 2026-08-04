#!/bin/bash
# Dump and compare one kernel's SASS. Optional args 5/6 bound the hot-loop
# instruction window by hexadecimal byte offset.
set -euo pipefail

if [ "$#" -lt 4 ] || [ "$#" -gt 6 ]; then
  echo "usage: $0 BEFORE.cubin AFTER.cubin KERNEL OUTDIR [START_HEX END_HEX]"
  exit 2
fi

before=$1
after=$2
kernel=$3
outdir=$4
start=${5:-0x0}
end=${6:-0xffffffffffffffff}

test -f "$before"
test -f "$after"
mkdir -p "$outdir"

dump_one() {
  local tag=$1
  local cubin=$2
  cuobjdump -fun "$kernel" -sass "$cubin" > "$outdir/$tag.cuobjdump.sass"
  if command -v cubit > /dev/null 2>&1; then
    cubit disassemble "$cubin" -k "$kernel" --frozen \
      > "$outdir/$tag.cubit.sass"
  else
    # Instruction accounting below runs off cuobjdump; the cubit view is
    # required only for scheduling work (track 3), where cubit is present.
    echo "WARN: cubit not on PATH, skipping cubit disassembly" >&2
  fi
  python3 - "$outdir/$tag.cuobjdump.sass" \
    "$outdir/$tag.instructions.json" "$start" "$end" <<'PY'
import collections
import json
import re
import sys

source, output, start_raw, end_raw = sys.argv[1:]
start, end = int(start_raw, 0), int(end_raw, 0)
pattern = re.compile(
    r"/\*([0-9a-fA-F]+)\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)"
)
counts = collections.Counter()
offsets = []
with open(source, encoding="utf-8", errors="replace") as handle:
    for line in handle:
        match = pattern.search(line)
        if not match:
            continue
        offset = int(match.group(1), 16)
        if not start <= offset < end:
            continue
        opcode = match.group(2)
        counts[opcode] += 1
        offsets.append(offset)
payload = {
    "window": {"start": hex(start), "end": hex(end)},
    "issue_slots": len(offsets),
    "first_offset": hex(min(offsets)) if offsets else None,
    "last_offset": hex(max(offsets)) if offsets else None,
    "opcodes": dict(sorted(counts.items())),
}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
}

dump_one before "$before"
dump_one after "$after"

set +e
diff -u "$outdir/before.cuobjdump.sass" \
  "$outdir/after.cuobjdump.sass" > "$outdir/cuobjdump.diff"
diff_rc=$?
set -e
if [ "$diff_rc" -gt 1 ]; then
  exit "$diff_rc"
fi

python3 - "$outdir/before.instructions.json" \
  "$outdir/after.instructions.json" \
  "$outdir/instruction-delta.json" <<'PY'
import json
import sys

before_path, after_path, output = sys.argv[1:]
with open(before_path, encoding="utf-8") as handle:
    before = json.load(handle)
with open(after_path, encoding="utf-8") as handle:
    after = json.load(handle)
names = sorted(set(before["opcodes"]) | set(after["opcodes"]))
delta = {
    name: after["opcodes"].get(name, 0) - before["opcodes"].get(name, 0)
    for name in names
    if after["opcodes"].get(name, 0) != before["opcodes"].get(name, 0)
}
bslots = before["issue_slots"]
aslots = after["issue_slots"]
payload = {
    "before_issue_slots": bslots,
    "after_issue_slots": aslots,
    "delta_issue_slots": aslots - bslots,
    "delta_pct": None if not bslots else (aslots / bslots - 1.0) * 100.0,
    "opcode_delta": delta,
}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(payload, sort_keys=True))
PY

echo "wrote $outdir"
