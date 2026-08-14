#!/bin/bash
# Qwen3.6 NVFP4-vs-EXL3 grid container ([R], 2026-08-03). Long-lived
# sleeper; work via docker exec. Same image + JIT header fix as
# run_container.sh (v024 serving image, cusparse/cusolver copy).
set -euo pipefail

NAME=${NAME:-r-qwen36-grid}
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
  -v /workspace/flying-dutchman:/fd:ro \
  -v /root/models/qwen36-35b-a3b:/model:ro \
  -v /root/models/qwen36-35b-a3b-nvfp4:/nvfp4:ro \
  -v /root/qwen36-capture:/capture:ro \
  -v /workspace/vllm-moet/internal/exl3-sr-poc:/poc \
  -e PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/internal/rigs \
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
