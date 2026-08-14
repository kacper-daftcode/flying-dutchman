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
# capture-0731 is what the shipped 0731 packs were built from ([P] 2026-08-02);
# the pre-0731 capture/ (Jul 28, old checkpoint) stays only for archaeology —
# pointing tools at it silently changes every Hessian (C2 cell, [Y] 2026-08-07).
CAPTURE=${CAPTURE:-/workspace/exl3-ab/capture-0731}
WT=${WT:-/workspace/vllm-wt-exl3-delta}
BASEPACK=${BASEPACK:-/root/moet-serve-0731/exl3-packs-ds4}
DELTAPACK=${DELTAPACK:-/root/moet-serve-0731/exl3-sr-delta-0731}
KERNEL_LAB=${KERNEL_LAB:-0}

LAB_MOUNTS=()
if [ "$KERNEL_LAB" = "1" ]; then
  for path in "$WT" "$BASEPACK" "$DELTAPACK"; do
    if [ ! -d "$path" ]; then
      echo "ABORT: kernel-lab mount does not exist: $path"; exit 1
    fi
  done
  LAB_MOUNTS=(
    -v "$WT":/wt:ro
    -v "$BASEPACK":/basepack:ro
    -v "$DELTAPACK":/delta-pack:ro
  )
fi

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
  "${LAB_MOUNTS[@]}" \
  -v /workspace/vllm-moet/internal/exl3-sr-poc:/poc \
  -e PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs \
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
