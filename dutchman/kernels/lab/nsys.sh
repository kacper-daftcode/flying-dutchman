#!/bin/bash
# Canonical launch-train trace for one kernel-campaign command.
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$2" != "--" ]; then
  echo "usage: $0 OUTPUT_BASENAME -- COMMAND [ARGS...]"
  exit 2
fi

output=$1
shift 2

mkdir -p "$(dirname "$output")"
exec nsys profile \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --output "$output" \
  "$@"
