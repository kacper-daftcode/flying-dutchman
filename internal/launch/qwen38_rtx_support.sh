#!/bin/bash
# rtx-side support loops for the fin-01 Qwen3.8-2.4T campaign:
#   capture-sync: pushes fresh H/x capture files to fin-01 while the
#                 capture runs here (stops after mapping.json lands);
#   mover:        pulls finished (base, delta) pack pairs, verifies the
#                 SHA binding, deletes them on fin-01 (disk discipline),
#                 stops at 92+92 manifests local.
#   bash qwen38_rtx_support.sh capture-sync | mover
set -euo pipefail

FIN=root@135.181.8.206
KEY=~/.ssh/id_ed25519_x_k3host_20260808
SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new"
CAP=/workspace/qwen38-24t/capture
PACKS=/workspace/moet-serve-qwen38/exl3-packs-qwen38
RCAP=/root/q38rig/capture
RPACKS=/workspace/q38-packs

case "${1:?capture-sync|mover}" in
capture-sync)
  while :; do
    rsync -a -e "$SSH" \
      --include='H_layer*.pt' --include='x_layer*.pt' \
      --include='mapping.json' --include='stats.json' \
      --include='capture-manifest.json' --exclude='*' \
      "$CAP/" "$FIN:$RCAP/" 2>/dev/null || true
    if $SSH "$FIN" "test -f $RCAP/mapping.json" 2>/dev/null; then
      echo "[capture-sync] mapping.json on fin-01 — full capture synced, exit"
      break
    fi
    sleep 180
  done
  ;;
mover)
  mkdir -p "$PACKS/delta"
  while :; do
    for LL in $($SSH "$FIN" "ls $RPACKS/delta/*.manifest.json 2>/dev/null" \
                | sed 's/.*-l\([0-9]*\)\.manifest.json/\1/'); do
      [ -f "$PACKS/delta/exl3-delta-l$LL.manifest.json" ] && continue
      echo "[mover] pulling layer $LL"
      rsync -a -e "$SSH" \
        "$FIN:$RPACKS/exl3-l$LL.safetensors" \
        "$FIN:$RPACKS/exl3-l$LL.manifest.json" "$PACKS/" || continue
      rsync -a -e "$SSH" \
        "$FIN:$RPACKS/delta/exl3-delta-l$LL.safetensors" \
        "$FIN:$RPACKS/delta/exl3-delta-l$LL.manifest.json" \
        "$PACKS/delta/" || continue
      want_base=$(python3 -c "import json;print(json.load(open('$PACKS/delta/exl3-delta-l$LL.manifest.json'))['base_pack_sha256'])")
      want_delta=$(python3 -c "import json;print(json.load(open('$PACKS/delta/exl3-delta-l$LL.manifest.json'))['file_sha256'])")
      got_base=$(sha256sum "$PACKS/exl3-l$LL.safetensors" | cut -d' ' -f1)
      got_delta=$(sha256sum "$PACKS/delta/exl3-delta-l$LL.safetensors" | cut -d' ' -f1)
      if [ "$want_base" != "$got_base" ] || [ "$want_delta" != "$got_delta" ]; then
        echo "[mover] SHA MISMATCH layer $LL — keeping remote, removing local"
        rm -f "$PACKS/delta/exl3-delta-l$LL".* "$PACKS/exl3-l$LL".*
        continue
      fi
      $SSH "$FIN" "rm -f $RPACKS/exl3-l$LL.safetensors $RPACKS/exl3-l$LL.manifest.json \
        $RPACKS/delta/exl3-delta-l$LL.safetensors $RPACKS/delta/exl3-delta-l$LL.manifest.json && \
        touch $RPACKS/.moved-l$LL"
      echo "[mover] layer $LL verified (SHA-bind OK) + released on fin-01"
    done
    n=$(ls "$PACKS"/delta/*.manifest.json 2>/dev/null | wc -l)
    if [ "$n" -ge 92 ]; then
      echo "[mover] 92 delta manifests local — campaign transfer complete"
      break
    fi
    sleep 300
  done
  ;;
esac
