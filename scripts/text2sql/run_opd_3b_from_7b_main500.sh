#!/bin/bash
# Experiment 3: OPD distill Qwen2.5-Coder-7B-Instruct → Qwen2.5-Coder-3B-Instruct
#
# Task purpose:
#   On-policy distillation (OPD) on SkySQL direct_v1 Text-to-SQL.
#   Student: Qwen2.5-Coder-3B-Instruct
#   Teacher: Qwen2.5-Coder-7B-Instruct
#   Teacher provides token-level Top-16 rewards; SQL EX is diagnostic only.
#   Student uses LoRA (rank=32) from method/opd.yaml.
#
# Default config:
#   Method:   opd + LoRA rank/alpha=32
#   Budget:   main500  (batch 32, rollout n=4, 500 steps, save every 50)
#   Hardware: 8x RTX 5090  (student 4 GPUs + teacher 4 GPUs)
#   LR:       3e-6 (LoRA)
#
# Host paths:
#   Student: /data/models/Qwen/Qwen2.5-Coder-3B-Instruct
#   Teacher: /data/models/Qwen/Qwen2.5-Coder-7B-Instruct
# Container mounts (/data/models → /models):
#   Student: /models/Qwen/Qwen2.5-Coder-3B-Instruct
#   Teacher: /models/Qwen/Qwen2.5-Coder-7B-Instruct
#
# Usage (inside opd-text2sql, repo root = /workspace/OPD):
#   bash scripts/text2sql/run_opd_3b_from_7b_main500.sh --dry-run
#   bash scripts/text2sql/run_opd_3b_from_7b_main500.sh --detach
#   bash scripts/text2sql/run_opd_3b_from_7b_main500.sh --resume --detach
#   bash scripts/text2sql/run_opd_3b_from_7b_main500.sh --smoke
#
# Usage (from host):
#   docker exec -it opd-text2sql bash /workspace/OPD/scripts/text2sql/run_opd_3b_from_7b_main500.sh --dry-run
#   docker exec -d  opd-text2sql bash /workspace/OPD/scripts/text2sql/run_opd_3b_from_7b_main500.sh --resume --detach

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

STUDENT_PATH="${STUDENT_PATH:-/models/Qwen/Qwen2.5-Coder-3B-Instruct}"
TEACHER_PATH="${TEACHER_PATH:-/models/Qwen/Qwen2.5-Coder-7B-Instruct}"
MODEL_CONFIG="${MODEL_CONFIG:-qwen25coder3b_qwen25coder7b}"
METHOD="${METHOD:-opd}"
BUDGET="${BUDGET:-main500}"
HARDWARE="${HARDWARE:-rtx5090x8}"
SEED="${SEED:-42}"
TAG="${TAG:-}"
DETACH=0
DRY_RUN=0
SKIP_CHECKS=0
RESUME=0
RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"
# Default: continue the crashed main500 run that still holds ckpt@150.
REUSE_OUTPUT_DIR="${REUSE_OUTPUT_DIR:-runs/text2sql/direct_v1/qwen25coder3b_qwen25coder7b/opd/main500/seed-0042__cfg-3fd1503a}"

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
    --main500) BUDGET=main500; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --model) MODEL_CONFIG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,42p' "$0"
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
  # 3B/7B share tokenizer; config.vocab_size padding differs (151936 vs 152064).
  python scripts/text2sql/check_model_compatibility.py \
    --student "${STUDENT_PATH}" \
    --teacher "${TEACHER_PATH}" \
    --local-files-only \
    --allow-config-vocab-mismatch \
    --data data/skysql/direct_v1/train.parquet \
    --data data/skysql/direct_v1/test_spider_dev.parquet \
    --max-prompt-tokens 8192 \
    --max-response-tokens 1024 \
    --max-total-tokens 9216 \
    --report runs/text2sql/model_compatibility_3b7b.json \
    >/tmp/opd_model_compat_3b7b.json
  python - <<'PY'
import json
report = json.load(open("/tmp/opd_model_compat_3b7b.json"))
if not report.get("passed"):
    raise SystemExit("Model compatibility check failed; see runs/text2sql/model_compatibility_3b7b.json")
compat = report.get("compatibility", {})
mc = compat.get("model_config", {})
if not mc.get("vocab_size_equal", True):
    print(
        "compatibility: passed (tokenizer exact; "
        f"config.vocab_size student={mc.get('student', {}).get('vocab_size')} "
        f"teacher={mc.get('teacher', {}).get('vocab_size')} allowed)"
    )
else:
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
if [[ "${RESUME}" -eq 1 ]]; then
  if [[ -n "${RESUME_FROM_PATH}" ]]; then
    OVERRIDES+=("run.resume_mode=resume_path")
    OVERRIDES+=("run.resume_from_path=${RESUME_FROM_PATH}")
  else
    # Load checkpoints/latest_checkpointed_iteration.txt (e.g. global_step_150).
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
LOG_FILE="${LOG_DIR}/opd_${BUDGET}_coder3b_from7b_seed${SEED}_${STAMP}.log"

echo "=== OPD ${BUDGET} launch (3B student ← 7B teacher) ==="
echo "repo:     ${REPO_ROOT}"
echo "model:    ${MODEL_CONFIG}"
echo "student:  ${STUDENT_PATH}"
echo "teacher:  ${TEACHER_PATH}"
echo "budget:   ${BUDGET}  (expect 500 steps / save every 50 if main500)"
echo "seed:     ${SEED}"
echo "tag:      ${TAG:-<none>}"
echo "resume:   ${RESUME}  path=${RESUME_FROM_PATH:-<auto-latest>}"
echo "log:      ${LOG_FILE}"
echo "command:  python ${LAUNCH_ARGS[*]}"
echo

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export HYDRA_FULL_ERROR=1
# Extra belt-and-suspenders for NCCL stalls (PG timeout also set in ppo.py to 1800s).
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
