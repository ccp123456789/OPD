#!/bin/bash
# Launch Text-to-SQL OPD training with Qwen2.5-Coder-7B-Instruct as student.
#
# Task purpose:
#   Distill SkyRL-SQL-7B into Qwen2.5-Coder-7B-Instruct via on-policy distillation
#   (OPD) on single-turn SkySQL direct_v1 Text-to-SQL. Teacher provides
#   token-level Top-16 rewards; SQL execution score is diagnostic only (no grad).
#   Student is trained with LoRA (rank=32) to fit hybrid vLLM+FSDP on 32GB GPUs.
#
# Default config:
#   Method:   opd + LoRA rank/alpha=32
#   Student:  Qwen2.5-Coder-7B-Instruct
#   Teacher:  SkyRL-SQL-7B  (host: /data/models/SkyRL-SQL-7B → /models/SkyRL-SQL-7B)
#   Data:     data/skysql/direct_v1/train.parquet  (653 samples)
#   Budget:   main  (batch 32, rollout n=4, 100 steps, save every 20)
#   Hardware: 8x RTX 5090  (student 4 GPUs + teacher 4 GPUs)
#   LR:       3e-6 (LoRA)
#
# Usage (inside opd-text2sql, repo root = /workspace/OPD):
#   bash scripts/text2sql/run_opd_main.sh                 # formal main
#   bash scripts/text2sql/run_opd_main.sh --smoke         # 2-step smoke
#   bash scripts/text2sql/run_opd_main.sh --detach        # background
#   bash scripts/text2sql/run_opd_main.sh --dry-run       # resolve only
#
# Usage (from host):
#   docker exec -it opd-text2sql bash /workspace/OPD/scripts/text2sql/run_opd_main.sh
#   docker exec -d  opd-text2sql bash /workspace/OPD/scripts/text2sql/run_opd_main.sh --detach

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

STUDENT_PATH="${STUDENT_PATH:-/models/Qwen/Qwen2.5-Coder-7B-Instruct}"
TEACHER_PATH="${TEACHER_PATH:-/models/SkyRL-SQL-7B}"
MODEL_CONFIG="${MODEL_CONFIG:-qwen25coder7b_skyrlsql7b}"
METHOD="${METHOD:-opd}"
BUDGET="${BUDGET:-main}"
HARDWARE="${HARDWARE:-rtx5090x8}"
SEED="${SEED:-42}"
TAG="${TAG:-}"
DETACH=0
DRY_RUN=0
SKIP_CHECKS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --detach) DETACH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-checks) SKIP_CHECKS=1; shift ;;
    --smoke) BUDGET=smoke; shift ;;
    --main) BUDGET=main; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --model) MODEL_CONFIG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -d "${STUDENT_PATH}" || ! -f "${STUDENT_PATH}/config.json" ]]; then
  echo "ERROR: student model missing: ${STUDENT_PATH}" >&2
  exit 1
fi
if [[ ! -d "${TEACHER_PATH}" || ! -f "${TEACHER_PATH}/config.json" ]]; then
  echo "ERROR: teacher model missing: ${TEACHER_PATH}" >&2
  exit 1
fi
if [[ ! -f data/skysql/direct_v1/train.parquet ]]; then
  echo "ERROR: training data missing: data/skysql/direct_v1/train.parquet" >&2
  exit 1
fi

if [[ "${SKIP_CHECKS}" -eq 0 ]]; then
  echo "=== GPU environment check ==="
  python scripts/text2sql/check_gpu_environment.py \
    --min-gpus 8 \
    --required-name "RTX 5090" \
    --required-capability 12.0 \
    --json-out runs/text2sql/environment.json

  echo "=== Model compatibility check ==="
  python scripts/text2sql/check_model_compatibility.py \
    --student "${STUDENT_PATH}" \
    --teacher "${TEACHER_PATH}" \
    --local-files-only \
    --data data/skysql/direct_v1/train.parquet \
    --data data/skysql/direct_v1/test_spider_dev.parquet \
    --max-prompt-tokens 8192 \
    --max-response-tokens 1024 \
    --max-total-tokens 9216 \
    --report runs/text2sql/model_compatibility.json \
    >/tmp/opd_model_compat.json
  python - <<'PY'
import json
report = json.load(open("/tmp/opd_model_compat.json"))
if not report.get("passed"):
    raise SystemExit("Model compatibility check failed; see runs/text2sql/model_compatibility.json")
print("compatibility: passed")
PY
fi

OVERRIDES=(
  "model.student.path=${STUDENT_PATH}"
  "model.student.source=local"
  "model.teacher.path=${TEACHER_PATH}"
  "model.teacher.source=local"
)
if [[ -n "${TAG}" ]]; then
  OVERRIDES+=("run.tag=${TAG}")
fi

LAUNCH_ARGS=(
  experiments/text2sql/launch.py
  --method "${METHOD}"
  --budget "${BUDGET}"
  --model "${MODEL_CONFIG}"
  --hardware "${HARDWARE}"
  --seed "${SEED}"
)
if [[ "${DRY_RUN}" -eq 0 ]]; then
  LAUNCH_ARGS+=(--run)
fi
LAUNCH_ARGS+=("${OVERRIDES[@]}")

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${REPO_ROOT}/runs/text2sql/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/opd_${BUDGET}_seed${SEED}_${STAMP}.log"

echo "=== OPD ${BUDGET} launch ==="
echo "repo:     ${REPO_ROOT}"
echo "model:    ${MODEL_CONFIG}"
echo "student:  ${STUDENT_PATH}"
echo "teacher:  ${TEACHER_PATH}"
echo "seed:     ${SEED}"
echo "tag:      ${TAG:-<none>}"
echo "log:      ${LOG_FILE}"
echo "command:  python ${LAUNCH_ARGS[*]}"
echo

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export HYDRA_FULL_ERROR=1

if [[ "${DETACH}" -eq 1 ]]; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "ERROR: --detach cannot be combined with --dry-run" >&2
    exit 1
  fi
  nohup python "${LAUNCH_ARGS[@]}" >"${LOG_FILE}" 2>&1 &
  PID=$!
  echo "${PID}" >"${LOG_FILE}.pid"
  echo "Started in background: pid=${PID}"
  echo "Tail logs with:  tail -f ${LOG_FILE}"
else
  # Foreground: also tee to the log file for later inspection.
  python "${LAUNCH_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
fi
