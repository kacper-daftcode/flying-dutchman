#!/bin/bash
# fin-01 bootstrap: 8 build-lane sleeper containers (GPU 0-7) for the
# Qwen3.8-2.4T campaign. K3-campaign pattern: v024 image already on the
# host, FD tree at /root/q38rig/fd (no .git - FD_SHA baked via env file).
set -euo pipefail

RIG=/root/q38rig
IMAGE=vllm-moet-sm120:v024-db13b2e9c
FD_SHA=$(cat $RIG/FD_SHA)

for N in 0 1 2 3 4 5 6 7; do
  NAME=q38-lane$N
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "$NAME exists, skip"; continue
  fi
  docker run -d --init --name "$NAME" --gpus "\"device=$N\"" \
    --shm-size 16g \
    -v $RIG/fd:/fd:ro \
    -v $RIG/window:/model:ro \
    -v $RIG/capture:/capture:ro \
    -v /workspace/q38-packs:/basepack:ro \
    -v /workspace/q38-packs:/outbase \
    -v /workspace/q38-packs/delta:/out \
    -e PYTHONPATH=/fd/fd/tools:/fd/fd/tools/rigs \
    -e EXL3_REPO=/fd \
    -e FD_SHA="$FD_SHA" \
    -e MOET_IMAGE="$IMAGE" \
    -e MAX_JOBS=24 \
    -e TORCH_CUDA_ARCH_LIST=12.0 \
    --entrypoint bash "$IMAGE" \
    -c "cp /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusparse*.h \
          /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusolver*.h \
          /usr/local/cuda/include/ && sleep infinity"
done
docker ps --format '{{.Names}}\t{{.Status}}' | grep q38-lane
