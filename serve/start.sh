#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- configurable ---
CONTAINER_NAME="${CONTAINER_NAME:-vision-guard-qwen3-vl-2b}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.20.0}"
# MODEL_PATH="${MODEL_PATH:-/mnt/sdh1/tienpq/projects/qwen/models/qwen3-vl-4b}"
# ADAPTER_PATH="${ADAPTER_PATH:-/mnt/sdg/anhlvt/vision-guard/trainning/outputs/lora-qwen3vl-4b-v6}"
# MODEL_PATH="${MODEL_PATH:-/mnt/sdh1/tienpq/projects/qwen/models/Qwen3.5-2B}"
# ADAPTER_PATH="${ADAPTER_PATH:-/mnt/sdg/anhlvt/vision-guard/trainning/outputs/lora-qwen3vl-2b-tailgate-v1}"
MODEL_PATH="${MODEL_PATH:-/mnt/sdh1/tienpq/projects/qwen/models/Qwen3-VL-2B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-/mnt/sdh1/tienpq/projects/vision-guard/trainning/outputs/lora-qwen3vl-2b-phantom-punching-v1}"

PORT="${PORT:-9114}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-vl-2b}"
# Single adapter (used when ADAPTERS is unset). Requests that use LORA_NAME
# hit this adapter. The base weights stay available as BASE_SERVED_NAME.
LORA_NAME="${LORA_NAME:-${SERVED_MODEL_NAME}}"
BASE_SERVED_NAME="${BASE_SERVED_NAME:-${SERVED_MODEL_NAME}-base}"
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"
# Multiple LoRAs on the same base. Space-separated name=host_path.
# Overrides ADAPTER_PATH / LORA_NAME. Paths must not contain spaces.
# Example:
#   ADAPTERS="phantom-punching-v1=/mnt/.../lora-qwen3vl-2b-phantom-punching-v1 phantom-punching-v2=/mnt/.../v2 phantom-punching-v3=/mnt/.../v3" \
#   GPU_ID=1 ./start.sh
ADAPTERS="${ADAPTERS:-}"
# Empty → one resident slot per adapter listed above.
MAX_LORAS="${MAX_LORAS:-}"
# Optional: e.g. GPU_ID=1 ./start.sh  → pin to GPU 1
# Unset / empty → --gpus all
GPU_ID="${GPU_ID:-2}"

# Host directory of clips the API may read via file:// URLs. Empty skips the mount.
MEDIA_PATH="${MEDIA_PATH:-}"

# Match trainning/main.py MAX_SEQ_LENGTH. All LoRAs on this base share it.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
MM_PROCESSOR_KWARGS="${MM_PROCESSOR_KWARGS:-{\"size\":{\"shortest_edge\":131072,\"longest_edge\":25165824}}}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: model path not found: ${MODEL_PATH}" >&2
  exit 1
fi

ADAPTER_MOUNTS=()
LORA_MODULE_SPECS=()
LORA_HOST_PATHS=()
declare -A SEEN_LORA_NAMES=()

add_adapter() {
  local name="$1"
  local host_path="$2"
  if [[ ! "${name}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "ERROR: invalid LoRA name '${name}' (use letters, digits, '.', '_' or '-')" >&2
    exit 1
  fi
  if [[ -n "${SEEN_LORA_NAMES[${name}]:-}" ]]; then
    echo "ERROR: duplicate LoRA name '${name}'" >&2
    exit 1
  fi
  if [[ ! -f "${host_path}/adapter_config.json" || ! -f "${host_path}/adapter_model.safetensors" ]]; then
    echo "ERROR: LoRA adapter not found: ${host_path}" >&2
    exit 1
  fi
  SEEN_LORA_NAMES["${name}"]=1
  ADAPTER_MOUNTS+=(-v "${host_path}:/adapters/${name}:ro")
  LORA_MODULE_SPECS+=("${name}=/adapters/${name}")
  LORA_HOST_PATHS+=("${host_path}")
}

if [[ -n "${ADAPTERS}" ]]; then
  read -r -a ADAPTER_PAIRS <<< "${ADAPTERS}"
  for pair in "${ADAPTER_PAIRS[@]}"; do
    if [[ "${pair}" != *=* ]]; then
      echo "ERROR: ADAPTERS entry must be name=path, got: ${pair}" >&2
      exit 1
    fi
    add_adapter "${pair%%=*}" "${pair#*=}"
  done
else
  add_adapter "${LORA_NAME}" "${ADAPTER_PATH}"
fi

if [[ -z "${MAX_LORAS}" ]]; then
  MAX_LORAS="${#LORA_MODULE_SPECS[@]}"
fi
if [[ "${MAX_LORAS}" -lt ${#LORA_MODULE_SPECS[@]} ]]; then
  echo "ERROR: MAX_LORAS (${MAX_LORAS}) is smaller than the number of adapters (${#LORA_MODULE_SPECS[@]})" >&2
  exit 1
fi

MEDIA_RUN_ARGS=()
MEDIA_CMD_ARGS=()
if [[ -n "${MEDIA_PATH}" ]]; then
  if [[ ! -d "${MEDIA_PATH}" ]]; then
    echo "ERROR: media path not found: ${MEDIA_PATH}" >&2
    exit 1
  fi
  MEDIA_RUN_ARGS=(-v "${MEDIA_PATH}:${MEDIA_PATH}:ro")
  MEDIA_CMD_ARGS=(--allowed-local-media-path "${MEDIA_PATH}")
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
echo "  base    : ${BASE_SERVED_NAME}"
echo "  loras   : ${#LORA_MODULE_SPECS[@]} (max-loras ${MAX_LORAS})"
for i in "${!LORA_MODULE_SPECS[@]}"; do
  spec="${LORA_MODULE_SPECS[$i]}"
  echo "    ${spec%%=*}  <=  ${LORA_HOST_PATHS[$i]}"
done
echo "  port    : ${PORT}"
echo "  gpu     : ${GPU_ID:-all}"
echo "  media   : ${MEDIA_PATH:-<none>}"

docker run -d \
  --name "${CONTAINER_NAME}" \
  --runtime nvidia \
  --network host \
  --restart on-failure:2 \
  "${GPU_ARGS[@]}" \
  -v "${MODEL_PATH}:/models:ro" \
  "${ADAPTER_MOUNTS[@]}" \
  "${MEDIA_RUN_ARGS[@]}" \
  "${IMAGE}" \
  /models \
  --enforce-eager \
  --enable-lora \
  --max-lora-rank "${MAX_LORA_RANK}" \
  --max-loras "${MAX_LORAS}" \
  --lora-modules "${LORA_MODULE_SPECS[@]}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --mm-processor-kwargs "${MM_PROCESSOR_KWARGS}" \
  --served-model-name "${BASE_SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  "${MEDIA_CMD_ARGS[@]}"

echo "Started. OpenAI API: http://127.0.0.1:${PORT}/v1"
echo "Stop with: ${SCRIPT_DIR}/stop.sh"
