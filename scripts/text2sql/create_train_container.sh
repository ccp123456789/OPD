#!/bin/bash
# Create a dedicated OPD Text-to-SQL training container.
#
# Usage:
#   GPUS="0,1,2,3,4,5,6,7" bash scripts/text2sql/create_train_container.sh
#
# Optional overrides:
#   CONTAINER_NAME=opd-text2sql
#   IMAGE=docker.1ms.run/verlai/verl:vllm020.dev1
#   MODEL_ROOT=/data/models

set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-opd-text2sql}"
IMAGE="${IMAGE:-docker.1ms.run/verlai/verl:vllm020.dev1}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
HOST_NAME="$(hostname)"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} already exists."
    echo "  Remove: docker rm -f ${CONTAINER_NAME}"
    echo "  Start:  docker start ${CONTAINER_NAME}"
    echo "  Enter:  docker exec -it ${CONTAINER_NAME} bash"
    exit 0
fi

docker create \
    --runtime=nvidia \
    --gpus "\"device=${GPUS}\"" \
    --net=host \
    --shm-size=64g \
    --cap-add=SYS_ADMIN \
    -v "${PROJECT_ROOT}:/workspace/OPD" \
    -v "${DATA_ROOT}:/data" \
    -v "${MODEL_ROOT}:/models" \
    --add-host "${HOST_NAME}:127.0.0.1" \
    -w /workspace/OPD \
    --name "${CONTAINER_NAME}" \
    "${IMAGE}" \
    sleep infinity

echo ""
echo "Container created: ${CONTAINER_NAME}"
echo "Image:  ${IMAGE}"
echo "Mount:  ${PROJECT_ROOT} -> /workspace/OPD"
echo "Mount:  ${DATA_ROOT} -> /data"
echo "Mount:  ${MODEL_ROOT} -> /models"
echo ""
echo "Next:"
echo "  docker start ${CONTAINER_NAME}"
echo "  docker exec -it ${CONTAINER_NAME} bash"
echo "  bash scripts/text2sql/setup_container_env.sh"
