#!/bin/bash
# EXL3-SR toolchain container (origin: [M] 2026-07-30; fork-canonical
# since [R] 2026-08-03 — previously this launcher still pointed
# PYTHONPATH at the FROZEN internal/exl3-sr-poc copies instead of the
# fork). Long-lived sleeper; work happens via docker exec. Image = the
# validated v024 serving image; the cusparse/cusolver header copy is
# the known JIT-build fix (AGENDA footgun; same as j-exl3-smoke).
#
# Tools run from the fork mount (/fd); /poc stays mounted RW as the
# results home (sr_poc RESULTS=/poc/results).
set -euo pipefail

NAME=${NAME:-m-exl3-sr-poc}
GPU=${GPU:-5}
IMAGE=vllm-moet-sm120:v024-db13b2e9c
MODEL=${MODEL:-/workspace/ds4flash-official}
CAPTURE=${CAPTURE:-/root/workspace/exl3-ab/capture}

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
  -v "$MODEL":/model:ro \
  -v "$CAPTURE":/capture:ro \
  -v /workspace/vllm-moet/internal/exl3-sr-poc:/poc \
  -e PYTHONPATH=/fd/dutchman/tools/srpoc \
  -e EXL3_REPO=/fd \
  -e MAX_JOBS=32 \
  -e TORCH_CUDA_ARCH_LIST=12.0 \
  --entrypoint bash "$IMAGE" \
  -c "cp /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusparse*.h \
        /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusolver*.h \
        /usr/local/cuda/include/ && sleep infinity"
set +x
sleep 5
docker ps --format '{{.Names}}\t{{.Status}}' | grep "$NAME"
nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv
