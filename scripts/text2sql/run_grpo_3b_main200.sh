#!/bin/bash
# Execution-GRPO (RL) on Qwen2.5-Coder-3B-Instruct
#
# Task purpose:
#   Single-turn Text-to-SQL RL with safe SQLite execution reward (GRPO).
#   Student: Qwen2.5-Coder-3B-Instruct (full FT; method/grpo_exec.yaml, no LoRA)
#   No Teacher. Reward = SQL EX from text2sql_execution.compute_score.
#
# Default config:
#   Method:   grpo_exec
#   Budget:   main200  (batch 32, rollout n=4, 200 steps, save every 20)
#   Hardware: 8x RTX 5090  (standalone student on all 8 GPUs)
#   LR:       1e-6 (full FT)
#
# Container mounts (/data/models → /models):
#   Student: /models/Qwen/Qwen2.5-Coder-3B-Instruct
#
# Usage (inside opd-text2sql, repo root = /workspace/OPD):
#   bash scripts/text2sql/run_grpo_3b_main200.sh --dry-run
#   bash scripts/text2sql/run_grpo_3b_main200.sh --detach
#   bash scripts/text2sql/run_grpo_3b_main200.sh --resume --detach
#   bash scripts/text2sql/run_grpo_3b_main200.sh --smoke
#
# Continue to 500 steps after main200 finishes:
#   bash scripts/text2sql/run_grpo_3b_main500.sh --resume --detach
#
# Usage (from host):
#   docker exec -it opd-text2sql bash /workspace/OPD/scripts/text2sql/run_grpo_3b_main200.sh --dry-run
#   docker exec -d  opd-text2sql bash /workspace/OPD/scripts/text2sql/run_grpo_3b_main200.sh --detach

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

STUDENT_PATH="${STUDENT_PATH:-/models/Qwen/Qwen2.5-Coder-3B-Instruct}"
MODEL_CONFIG="${MODEL_CONFIG:-qwen25coder3b}"
METHOD="${METHOD:-grpo_exec}"
BUDGET="${BUDGET:-main200}"
HARDWARE="${HARDWARE:-rtx5090x8}"
SEED="${SEED:-42}"
TAG="${TAG:-}"
DETACH=0
DRY_RUN=0
SKIP_CHECKS=0
RESUME=0
RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"
REUSE_OUTPUT_DIR="${REUSE_OUTPUT_DIR:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --detach) DETACH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-checks) SKIP_CHECKS=1; shift ;;
    --resume) RESUME=1; shift ;;
    --resume-from)
      RESUME=1
      RESUME_FROM_PATH="$2"
      shift 2
      ;;
    --reuse-dir)
      REUSE_OUTPUT_DIR="$2"
      shift 2
      ;;
    --smoke) BUDGET=smoke; shift ;;
    --main200) BUDGET=main200; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --model) MODEL_CONFIG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,27p' "$0"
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
fi

OVERRIDES=(
  "model.student.path=${STUDENT_PATH}"
  "model.student.source=local"
)
if [[ -n "${TAG}" ]]; then
  OVERRIDES+=("run.tag=${TAG}")
fi
if [[ "${RESUME}" -eq 1 ]]; then
  if [[ -n "${RESUME_FROM_PATH}" ]]; then
    OVERRIDES+=("run.resume_mode=resume_path")
    OVERRIDES+=("run.resume_from_path=${RESUME_FROM_PATH}")
  else
    OVERRIDES+=("run.resume_mode=auto")
  fi
  if [[ -n "${REUSE_OUTPUT_DIR}" ]]; then
    OVERRIDES+=("run.reuse_output_dir=${REUSE_OUTPUT_DIR}")
  fi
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
LOG_FILE="${LOG_DIR}/grpo_${BUDGET}_coder3b_seed${SEED}_${STAMP}.log"

echo "=== GRPO ${BUDGET} launch (3B student, execution reward) ==="
echo "repo:     ${REPO_ROOT}"
echo "model:    ${MODEL_CONFIG}"
echo "student:  ${STUDENT_PATH}"
echo "budget:   ${BUDGET}  (expect 200 steps / save every 20 if main200)"
echo "method:   ${METHOD}  (no teacher; 8 GPUs for student)"
echo "seed:     ${SEED}"
echo "tag:      ${TAG:-<none>}"
echo "resume:   ${RESUME}  path=${RESUME_FROM_PATH:-<auto-latest>}"
echo "log:      ${LOG_FILE}"
echo "command:  python ${LAUNCH_ARGS[*]}"
echo

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export HYDRA_FULL_ERROR=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"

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
  python "${LAUNCH_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
fi
