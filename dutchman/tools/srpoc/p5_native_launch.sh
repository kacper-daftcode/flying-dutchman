#!/bin/bash
# P5 reference serve — NATIVE exact lane, byte-for-byte the b-exact-fallback
# anchor config (reconstructed from 5090x1-exact-*.container-inspect.json),
# on a PRO6000 instead of the 5090. Used ONLY to score shared texts with
# prompt_logprobs (prefill); no generation.
set -euo pipefail

NAME=${NAME:-m-p5-native}
PORT=${PORT:-8791}
GPU=${GPU:-9}
WT=/workspace/vllm-wt-exact-fallback
VU=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils

n=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
if [ "$n" != "0" ]; then echo "ABORT: GPU $GPU busy"; exit 1; fi
avail=$(free -g | awk '/^Mem:/{print $7}')
if [ "$avail" -lt 260 ]; then echo "ABORT: ${avail} GiB RAM (<260; FP4 store pins ~138)"; exit 1; fi
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then echo "ABORT: $NAME exists"; exit 1; fi

set -x
docker run -d --init --name "$NAME" --gpus "\"device=$GPU\"" \
  --network host --ipc host --shm-size 64g \
  --security-opt label=disable --memory 420g --memory-swap 480g \
  -v "$WT/vllm/model_executor/layers/quantization/utils/moe_w2_cubit.py":"$VU/moe_w2_cubit.py":ro \
  -v "$WT/vllm/model_executor/layers/quantization/utils/moe_w2_delta.py":"$VU/moe_w2_delta.py":ro \
  -v /workspace/vllm-moet/kernels/cubins-sm120:/cubit-share:ro \
  -v /workspace/moet-serve:/serve-tau \
  -v /workspace/ds4flash-official:/model:ro \
  -e VLLM_MOE_W2=1 \
  -e VLLM_MOE_W2_STORE_DIR=/serve-tau/packs-ds4 \
  -e VLLM_MOE_W2_PLANES_CACHE=/serve-tau/planes-ds4-tp1 \
  -e VLLM_MOE_W2_CUBIT_DIR=/cubit-share \
  -e VLLM_MOE_W2_EXACT_LAYERWISE=1 \
  -e VLLM_MOE_W2_BASE_CACHE_GB=0.1 \
  -e VLLM_MOE_W2_DELTA_GB=3.3 \
  -e VLLM_MOE_W2_DELTA_SPLIT=0 \
  -e VLLM_MOE_W2_PREFILL_FP4=ensure \
  -e VLLM_MOE_W2_PREFILL_T=16 \
  -e VLLM_MOE_W2_SWIGLU_CLAMP=1 \
  -e VLLM_MOE_W2_SWIGLU_CLAMP_FP32=1 \
  -e VLLM_MOE_W2_FUSED_UNPERMUTE=0 \
  -e VLLM_MOE_W2_REPLAY_MODE=strict \
  -e VLLM_MOE_W2_EXACT_LOG_EVERY=43 \
  -e VLLM_MOE_W2_GATE=0 \
  --entrypoint python3 \
  vllm-moet-sm120:v024-db13b2e9c \
  -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name deepseek-v4-flash --trust-remote-code \
  --kv-cache-dtype fp8 --block-size 256 --max-model-len 32768 \
  --gpu-memory-utilization 0.95 --max-num-batched-tokens 256 --max-num-seqs 1 \
  --tokenizer-mode deepseek_v4 --no-scheduler-reserve-full-isl \
  --enforce-eager --port "$PORT"
set +x
sleep 10
docker ps --format '{{.Names}}\t{{.Status}}' | grep "$NAME"
