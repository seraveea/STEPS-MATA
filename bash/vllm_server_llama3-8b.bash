#!/usr/bin/env bash
# Start vLLM for Llama3-8B-Instruct.
# Usage: bash scripts_bash/vllm_server_llama3-8b.bash [GPU_IDS]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_IDS="${1:-0,1}"
TP_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-2}"
MODEL="${VLLM_MODEL:-${ROOT_DIR}/cache/huggingface/Meta-Llama-3-8B-Instruct_hf}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
SERVED_NAME="${VLLM_SERVED_MODEL_NAME:-meta-llama-3-8b-instruct}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
echo "Starting vLLM: model=${MODEL} port=${PORT} served_name=${SERVED_NAME} tp=${TP_SIZE} gpus=${GPU_IDS}"

vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${SERVED_NAME}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype half \
  --max-model-len 8192
