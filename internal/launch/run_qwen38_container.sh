#!/bin/bash
# Qwen3.8-2.4T pack-build container (sleeper; work via docker exec).
# Mounts the SHARD WINDOW as /model (host lane driver downloads/deletes
# expert shards around builder calls), qwen38 capture as /capture, packs
# as /out. Same validated v024 image + JIT header fix as run_container.sh.
set -euo pipefail

NAME=${NAME:-q-qwen38-build}
GPU=${GPU:-1}
IMAGE=vllm-moet-sm120:v024-db13b2e9c
WINDOW=${WINDOW:-/workspace/qwen38-24t/window}
CAPTURE=${CAPTURE:-/workspace/qwen38-24t/capture}
BASEPACK=${BASEPACK:-/workspace/moet-serve-qwen38/exl3-packs-qwen38}
OUT=${OUT:-/workspace/moet-serve-qwen38/exl3-packs-qwen38}
DELTAOUT=${DELTAOUT:-$OUT/delta}

mkdir -p "$OUT" "$DELTAOUT"

# check-and-hold (protocol rule 0)
n=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
if [ "$n" != "0" ]; then
  echo "ABORT: GPU $GPU has $n compute process(es)"; nvidia-smi -i "$GPU"; exit 1
fi
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "ABORT: container $NAME already exists"; exit 1
fi

set -x
docker run -d --init --name "$NAME" --gpus "\"device=$GPU\"" \
  --shm-size 16g \
  -v /workspace/flying-dutchman:/fd:ro \
  -v "$WINDOW":/model:ro \
  -v "$CAPTURE":/capture:ro \
  -v "$BASEPACK":/basepack:ro \
  -v "$OUT":/outbase \
  -v "$DELTAOUT":/out \
  -v /workspace/vllm-moet/internal/exl3-sr-poc:/poc \
  -e PYTHONPATH=/fd/fd/tools:/fd/fd/tools/rigs \
  -e EXL3_REPO=/fd \
  -e FD_SHA="$(git -C /workspace/flying-dutchman rev-parse HEAD)" \
  -e MOET_IMAGE="$IMAGE" \
  -e MAX_JOBS=32 \
  -e TORCH_CUDA_ARCH_LIST=12.0 \
  --entrypoint bash "$IMAGE" \
  -c "cp /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusparse*.h \
        /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusolver*.h \
        /usr/local/cuda/include/ && sleep infinity"
set +x
sleep 5
docker ps --format '{{.Names}}\t{{.Status}}' | grep "$NAME"
