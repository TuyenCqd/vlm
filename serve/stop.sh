#!/usr/bin/env bash
set -euo pipefail

# CONTAINER_NAME="${CONTAINER_NAME:-vision-guard-qwen3.5-2b}"
CONTAINER_NAME="${CONTAINER_NAME:-vision-guard-qwen3-vl-2b}"


if ! docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container '${CONTAINER_NAME}' not found — nothing to stop."
  exit 0
fi

echo "Stopping ${CONTAINER_NAME}..."
docker stop "${CONTAINER_NAME}" >/dev/null
docker rm "${CONTAINER_NAME}" >/dev/null
echo "Stopped and removed '${CONTAINER_NAME}'."
