#!/bin/bash
# Canonical Nsight Compute sections for one kernel-campaign command.
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$2" != "--" ]; then
  echo "usage: $0 OUTPUT_BASENAME -- COMMAND [ARGS...]"
  exit 2
fi

output=$1
shift 2

mkdir -p "$(dirname "$output")"
exec ncu \
  --force-overwrite \
  --target-processes all \
  --replay-mode kernel \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --section LaunchStats \
  --export "$output" \
  "$@"
