#!/bin/bash
# EXL3-SR PoC container ([M], 2026-07-30). Long-lived sleeper on GPU 5;
# work happens via docker exec. Image = the validated v024 serving image;
# the cusparse/cusolver header copy is the known JIT-build fix (AGENDA
# footgun; same as j-exl3-smoke/launch.sh).
set -euo pipefail

NAME=${NAME:-m-exl3-sr-poc}
GPU=${GPU:-5}
IMAGE=vllm-moet-sm120:v024-db13b2e9c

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
  -v /root/workspace/exllamav3:/exllamav3:ro \
  -v /workspace/ds4flash-official:/model:ro \
  -v /root/workspace/exl3-ab/capture:/capture:ro \
  -v /root/workspace/vllm-moet/internal/exl3-sr-poc:/poc \
  -e PYTHONPATH=/poc \
  -e EXL3_REPO=/exllamav3 \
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
