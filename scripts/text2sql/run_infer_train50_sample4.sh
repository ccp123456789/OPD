#!/bin/bash
# Run train[:50] × n=4 sampling for 3B / 7B / SkyRL-SQL-7B via vLLM.
#
# Usage (inside opd-text2sql):
#   bash scripts/text2sql/run_infer_train50_sample4.sh
#   bash scripts/text2sql/run_infer_train50_sample4.sh --detach
#   bash scripts/text2sql/run_infer_train50_sample4.sh --only qwen25coder3b

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DETACH=0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --detach) DETACH=1; shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

OUT_DIR="${OUT_DIR:-runs/text2sql/infer_train50_sample4}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${REPO_ROOT}/runs/text2sql/logs"
mkdir -p "${LOG_DIR}" "${OUT_DIR}"
LOG_FILE="${LOG_DIR}/infer_train50_sample4_${STAMP}.log"

CMD=(
  python scripts/text2sql/infer_train50_sample4.py
  --output-dir "${OUT_DIR}"
  --limit 50
  --n 4
  --temperature 0.7
  --top-p 0.95
  --tensor-parallel-size "${TP:-2}"
  --gpu-memory-utilization "${GPU_UTIL:-0.85}"
  "${EXTRA[@]}"
)

echo "log: ${LOG_FILE}"
echo "cmd: ${CMD[*]}"

export PYTHONUNBUFFERED=1
if [[ "${DETACH}" -eq 1 ]]; then
  nohup "${CMD[@]}" >"${LOG_FILE}" 2>&1 &
  echo $! >"${LOG_FILE}.pid"
  echo "Started pid=$!"
else
  "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
fi
