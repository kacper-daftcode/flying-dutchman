#!/bin/bash
# Qwen3.8-2.4T build lane: for each assigned layer -> fetch that layer's
# EXPERT shards (dedicated, never shared across layers) -> wait for its
# capture files -> base pack -> delta pack -> delete the shards.
#
#   LAYERS='0-11' NAME=q-qwen38-build bash qwen38_lane.sh
#
# Requires: the build container (run_qwen38_container.sh) running, the
# capture rig producing /capture files (may run concurrently — the lane
# waits), shard-map.json next to the window dir.
set -euo pipefail

LAYERS=${LAYERS:?e.g. LAYERS='0-11'}
NAME=${NAME:-q-qwen38-build}
BASE=${BASE:-/workspace/qwen38-24t}
WINDOW=$BASE/window
CAPTURE=${CAPTURE:-$BASE/capture}
REPO=${REPO:-Qwen/Qwen3.8-2.4T-A95B-FP8}
KEEP_SHARDS=${KEEP_SHARDS:-0}

expand_layers() {  # '0-3,7' -> '0 1 2 3 7'
  echo "$1" | tr ',' '\n' | while read -r part; do
    if [[ "$part" == *-* ]]; then
      seq "${part%-*}" "${part#*-}"
    else
      echo "$part"
    fi
  done
}

shards_of() {  # layer -> expert shard names
  python3 - "$1" << 'EOF'
import json, sys
m = json.load(open("/workspace/qwen38-24t/shard-map.json"))
print("\n".join(m["layers_expert"][sys.argv[1]]))
EOF
}

for L in $(expand_layers "$LAYERS"); do
  LL=$(printf '%02d' "$L")
  if [ -f "$BASE/packs-done/l$LL" ]; then
    echo "[lane] L$LL already done, skip"; continue
  fi

  mapfile -t SHARDS < <(shards_of "$L")
  missing=()
  for s in "${SHARDS[@]}"; do
    [ -f "$WINDOW/$s" ] || missing+=("$s")
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    echo "[lane] L$LL fetching ${#missing[@]} shard(s)"
    hf download "$REPO" "${missing[@]}" --local-dir "$WINDOW" > /dev/null
  fi

  while [ ! -f "$CAPTURE/x_layer$LL.pt" ]; do
    echo "[lane] L$LL waiting for capture"; sleep 120
  done

  docker exec "$NAME" python3 /fd/fd/tools/rigs/build_qwen38_base_pack.py \
    --layers "$L" --out /outbase
  docker exec "$NAME" python3 /fd/fd/tools/rigs/build_qwen38_delta_pack.py \
    --layer "$L" --base-w2k 1 --kd13 2 --kd2 3

  test -f "$(docker exec "$NAME" bash -c "ls /outbase/exl3-l$LL.manifest.json")" 2>/dev/null || \
    docker exec "$NAME" test -f "/outbase/exl3-l$LL.manifest.json"
  docker exec "$NAME" test -f "/out/exl3-delta-l$LL.manifest.json"

  mkdir -p "$BASE/packs-done" && touch "$BASE/packs-done/l$LL"
  if [ "$KEEP_SHARDS" != "1" ]; then
    for s in "${SHARDS[@]}"; do rm -f "$WINDOW/$s"; done
    echo "[lane] L$LL shards released"
  fi
done
echo "[lane] LAYERS=$LAYERS complete"
