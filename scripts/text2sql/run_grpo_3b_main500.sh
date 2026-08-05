#!/bin/bash
# Execution-GRPO (RL) on Qwen2.5-Coder-3B — extend to 500 steps
#
# Typical use: continue the completed main200 run to 500 optimizer steps.
#
#   Student: Qwen2.5-Coder-3B-Instruct (full FT, no LoRA)
#   Method:  grpo_exec (SQLite execution reward, no Teacher)
#   Budget:  main500 (500 steps, save every 50, warmup 50)
#
# Default resume target (main200 run, seed 42):
#   runs/text2sql/direct_v1/qwen25coder3b/grpo_exec/main200/seed-0042__cfg-8c6fca60
#
# Usage (inside opd-text2sql, repo root = /workspace/OPD):
#   # Continue main200 → 500 (loads latest ckpt, usually global_step_200)
#   bash scripts/text2sql/run_grpo_3b_main500.sh --dry-run
#   bash scripts/text2sql/run_grpo_3b_main500.sh --resume --detach
#
#   # Resume from a specific checkpoint directory
#   bash scripts/text2sql/run_grpo_3b_main500.sh --resume --resume-from \
#     runs/text2sql/.../checkpoints/global_step_200 --detach
#
#   # Fresh 500-step run (no reuse; new output dir under .../main500/...)
#   bash scripts/text2sql/run_grpo_3b_main500.sh --fresh --detach
#
#   bash scripts/text2sql/run_grpo_3b_main500.sh --smoke

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

STUDENT_PATH="${STUDENT_PATH:-/models/Qwen/Qwen2.5-Coder-3B-Instruct}"
MODEL_CONFIG="${MODEL_CONFIG:-qwen25coder3b}"
METHOD="${METHOD:-grpo_exec}"
BUDGET="${BUDGET:-main500}"
HARDWARE="${HARDWARE:-rtx5090x8}"
SEED="${SEED:-42}"
TAG="${TAG:-}"
DETACH=0
DRY_RUN=0
SKIP_CHECKS=0
RESUME=0
FRESH=0
RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"
# Default: extend the main200 GRPO run that used seed 42 / cfg-8c6fca60.
REUSE_OUTPUT_DIR="${REUSE_OUTPUT_DIR:-runs/text2sql/direct_v1/qwen25coder3b/grpo_exec/main200/seed-0042__cfg-8c6fca60}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --detach) DETACH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-checks) SKIP_CHECKS=1; shift ;;
    --resume) RESUME=1; shift ;;
    --fresh) FRESH=1; RESUME=0; REUSE_OUTPUT_DIR=""; shift ;;
    --resume-from)
      RESUME=1
      RESUME_FROM_PATH="$2"
      shift 2
      ;;
    --reuse-dir)
      REUSE_OUTPUT_DIR="$2"
      shift 2
      ;;
    --smoke) BUDGET=smoke; FRESH=1; REUSE_OUTPUT_DIR=""; shift ;;
    --main500) BUDGET=main500; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --model) MODEL_CONFIG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,26p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "${FRESH}" -eq 0 && "${RESUME}" -eq 0 ]]; then
  echo "NOTE: default is --resume into main200 run dir; pass --fresh for a new main500 directory." >&2
  RESUME=1
fi

if [[ ! -d "${STUDENT_PATH}" || ! -f "${STUDENT_PATH}/config.json" ]]; then
  echo "ERROR: student model missing: ${STUDENT_PATH}" >&2
  exit 1
fi
if [[ ! -f data/skysql/direct_v1/train.parquet ]]; then
  echo "ERROR: training data missing: data/skysql/direct_v1/train.parquet" >&2
  exit 1
fi

if [[ "${RESUME}" -eq 1 && -n "${REUSE_OUTPUT_DIR}" && ! -d "${REUSE_OUTPUT_DIR}/checkpoints" ]]; then
  echo "ERROR: resume reuse dir missing checkpoints: ${REUSE_OUTPUT_DIR}/checkpoints" >&2
  echo "Set REUSE_OUTPUT_DIR or use --fresh." >&2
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

echo "=== GRPO ${BUDGET} launch (3B, execution reward) ==="
echo "repo:       ${REPO_ROOT}"
echo "model:      ${MODEL_CONFIG}"
echo "student:    ${STUDENT_PATH}"
echo "budget:     ${BUDGET}  (total_steps=500, save_freq=50)"
echo "method:     ${METHOD}  (8 GPUs, no teacher)"
echo "seed:       ${SEED}"
echo "tag:        ${TAG:-<none>}"
echo "fresh:      ${FRESH}"
echo "resume:     ${RESUME}  from=${RESUME_FROM_PATH:-<auto-latest>}"
echo "reuse_dir:  ${REUSE_OUTPUT_DIR:-<new run under .../main500/...>}"
echo "log:        ${LOG_FILE}"
echo "command:    python ${LAUNCH_ARGS[*]}"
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
