#!/usr/bin/env bash
# Start vLLM for Qwen3-32B.
# Usage: bash scripts_bash/vllm_server_qwen3-32b.bash [GPU_IDS]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_IDS="${1:-0,1,2,3}"
TP_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-4}"
MODEL="${VLLM_MODEL:-${ROOT_DIR}/cache/huggingface/Qwen3-32B}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8003}"
SERVED_NAME="${VLLM_SERVED_MODEL_NAME:-qwen3-32b}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
echo "Starting vLLM: model=${MODEL} port=${PORT} served_name=${SERVED_NAME} tp=${TP_SIZE} gpus=${GPU_IDS}"

vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${SERVED_NAME}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype half \
  --max-model-len 8192 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
