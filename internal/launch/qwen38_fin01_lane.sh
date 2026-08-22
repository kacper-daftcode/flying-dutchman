#!/bin/bash
# fin-01 build lane N: layers N, N+8, N+16, ... (interleaved so all 8
# lanes start on already-captured layers). Per layer: wait for capture
# -> disk throttle -> fetch the layer's dedicated expert shards -> base
# pack -> delta pack -> release shards -> marker. The rtx-side mover
# pulls finished pairs and deletes them here.
#   LANE=0 bash qwen38_fin01_lane.sh
set -euo pipefail

LANE=${LANE:?0..7}
RIG=/root/q38rig
WINDOW=$RIG/window
CAPTURE=$RIG/capture
DONE=$RIG/packs-done
REPO=Qwen/Qwen3.8-2.4T-A95B-FP8
HF=$RIG/hfenv/bin/hf
NAME=q38-lane$LANE
MIN_FREE_GB=${MIN_FREE_GB:-80}

mkdir -p "$DONE"

shards_of() {
  python3 - "$1" << 'EOF'
import json, sys
m = json.load(open("/root/q38rig/shard-map.json"))
print("\n".join(m["layers_expert"][sys.argv[1]]))
EOF
}

free_gb() { df --output=avail -BG / | tail -1 | tr -dc '0-9'; }

for ((L=LANE; L<92; L+=8)); do
  LL=$(printf '%02d' "$L")
  [ -f "$DONE/l$LL" ] && { echo "[lane$LANE] L$LL done, skip"; continue; }

  while [ ! -f "$CAPTURE/x_layer$LL.pt" ]; do
    echo "[lane$LANE] L$LL waiting for capture"; sleep 180
  done

  while [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
    echo "[lane$LANE] L$LL disk throttle ($(free_gb))G free"; sleep 120
  done

  mapfile -t SHARDS < <(shards_of "$L")
  missing=()
  for s in "${SHARDS[@]}"; do [ -f "$WINDOW/$s" ] || missing+=("$s"); done
  if [ "${#missing[@]}" -gt 0 ]; then
    echo "[lane$LANE] L$LL fetching ${#missing[@]} shard(s)"
    for attempt in 1 2 3; do
      "$HF" download "$REPO" "${missing[@]}" --local-dir "$WINDOW" \
        > /dev/null 2>&1 && break
      echo "[lane$LANE] L$LL download retry $attempt"; sleep 30
    done
  fi

  docker exec "$NAME" python3 /fd/fd/tools/rigs/build_qwen38_base_pack.py \
    --layers "$L" --out /outbase
  docker exec "$NAME" python3 /fd/fd/tools/rigs/build_qwen38_delta_pack.py \
    --layer "$L" --base-w2k 1 --kd13 2 --kd2 3

  docker exec "$NAME" test -f "/outbase/exl3-l$LL.manifest.json"
  docker exec "$NAME" test -f "/out/exl3-delta-l$LL.manifest.json"

  for s in "${SHARDS[@]}"; do rm -f "$WINDOW/$s"; done
  touch "$DONE/l$LL"
  echo "[lane$LANE] L$LL COMPLETE"
done
echo "[lane$LANE] ALL LAYERS DONE"
