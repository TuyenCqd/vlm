#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- configurable ---
CONTAINER_NAME="${CONTAINER_NAME:-vision-guard-qwen3.5-2b}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.20.0}"
MODEL_PATH="${MODEL_PATH:-/mnt/sdh1/tienpq/projects/qwen/models/Qwen3.5-2B}"
PORT="${PORT:-9113}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen35-2b}"
# Unset / empty → --gpus all
GPU_ID="${GPU_ID:-2}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-80768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MM_PROCESSOR_KWARGS="${MM_PROCESSOR_KWARGS:-{\"size\":{\"shortest_edge\":131072,\"longest_edge\":25165824}}}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: model path not found: ${MODEL_PATH}" >&2
  exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container '${CONTAINER_NAME}' already exists — removing it first."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

GPU_ARGS=(--gpus all)
if [[ -n "${GPU_ID}" ]]; then
  # Docker parses --gpus as CSV. A comma list must be quoted, or
  # "device=0,1" is read as both a count and a device id.
  if [[ "${GPU_ID}" == *","* ]]; then
    GPU_ARGS=(--gpus "\"device=${GPU_ID}\"")
  else
    GPU_ARGS=(--gpus "device=${GPU_ID}")
  fi
fi

echo "Starting ${CONTAINER_NAME}"
echo "  image   : ${IMAGE}"
echo "  model   : ${MODEL_PATH}"
echo "  served  : ${SERVED_MODEL_NAME}"
echo "  port    : ${PORT}"
echo "  gpu     : ${GPU_ID:-all}"

docker run -d \
  --name "${CONTAINER_NAME}" \
  --runtime nvidia \
  --network host \
  --restart on-failure:2 \
  "${GPU_ARGS[@]}" \
  -v "${MODEL_PATH}:/models:ro" \
  "${IMAGE}" \
  /models \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --mm-processor-kwargs "${MM_PROCESSOR_KWARGS}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"

echo "Started. OpenAI API: http://127.0.0.1:${PORT}/v1"
echo "Stop with: ${SCRIPT_DIR}/stop.sh"
