#!/usr/bin/env bash
# Text-to-SQL ROPD with local Qwen3-30B-A3B judge (same stack as single-turn local ROPD).
#
# Roles:
#   Student:      Qwen2.5-Coder-3B-Instruct  (GPUs 0-3)
#   Teacher /
#   Rubricator /
#   Verifier:     Qwen3-30B-A3B-Instruct-2507 via local vLLM  (GPUs 4-7)
#
# Defaults match the previous direct_v1 local-judge main, but protocol defaults
# to agent_v1 (multi-turn SkySQL agent). Use --protocol direct_v1 for single-turn.
#
# Prerequisites:
#   1) Inside container opd-text2sql (repo = /workspace/OPD)
#   2) Judge already up, or start it first:
#        bash scripts/text2sql/start_ropd_local_judge.sh --detach
#
# Usage:
#   bash scripts/text2sql/run_ropd_local_vllm.sh smoke              # dry-run resolve
#   bash scripts/text2sql/run_ropd_local_vllm.sh smoke --run
#   bash scripts/text2sql/run_ropd_local_vllm.sh main --run
#   bash scripts/text2sql/run_ropd_local_vllm.sh main --run --detach
#   bash scripts/text2sql/run_ropd_local_vllm.sh main --run --protocol direct_v1
#
# Extra launch.py overrides may be appended after -- :
#   bash scripts/text2sql/run_ropd_local_vllm.sh smoke --run -- training.global_batch_size=8

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$PROJECT_ROOT/.env.ropd" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env.ropd"
    set +a
fi

BUDGET="${1:-smoke}"
shift || true

PROTOCOL="${PROTOCOL:-agent_v1}"
MODEL_CONFIG="${MODEL_CONFIG:-qwen25coder3b}"
HARDWARE="${HARDWARE:-rtx5090x8}"
SEED="${SEED:-42}"
STUDENT_PATH="${STUDENT_PATH:-/models/Qwen/Qwen2.5-Coder-3B-Instruct}"
JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME:-Qwen3-30B-A3B-Instruct-2507}"
JUDGE_MODEL_PATH="${ROPD_JUDGE_MODEL_PATH:-/models/Qwen/Qwen3-30B-A3B-Instruct-2507}"
ACTOR_GPUS="${ROPD_ACTOR_CUDA_VISIBLE_DEVICES:-0,1,2,3}"
TEACHER_ANSWER_COUNT="${ROPD_TEACHER_ANSWER_COUNT:-4}"
MAX_CONCURRENCY="${ROPD_MAX_CONCURRENCY:-4}"
TAG="${TAG:-}"
RUN=0
DETACH=0
SKIP_JUDGE_CHECK=0
EXTRA_OVERRIDES=()

case "$BUDGET" in
    smoke|main|main200|main500) ;;
    -h|--help)
        sed -n '2,28p' "$0"
        exit 0
        ;;
    *)
        printf 'Unsupported budget: %s\n' "$BUDGET" >&2
        exit 2
        ;;
esac

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run) RUN=1; shift ;;
        --detach) DETACH=1; shift ;;
        --skip-judge-check) SKIP_JUDGE_CHECK=1; shift ;;
        --protocol)
            PROTOCOL="$2"
            shift 2
            ;;
        --model)
            MODEL_CONFIG="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --tag)
            TAG="$2"
            shift 2
            ;;
        --)
            shift
            EXTRA_OVERRIDES+=("$@")
            break
            ;;
        -h|--help)
            sed -n '2,28p' "$0"
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            printf 'Pass launch overrides after --\n' >&2
            exit 2
            ;;
    esac
done

case "$PROTOCOL" in
    direct_v1|agent_v1) ;;
    *)
        printf 'Unsupported protocol: %s\n' "$PROTOCOL" >&2
        exit 2
        ;;
esac

if [[ "$DETACH" -eq 1 && "$RUN" -eq 0 ]]; then
    printf 'ERROR: --detach requires --run\n' >&2
    exit 1
fi

if [[ ! -d "$STUDENT_PATH" || ! -f "$STUDENT_PATH/config.json" ]]; then
    printf 'ERROR: student model missing: %s\n' "$STUDENT_PATH" >&2
    exit 1
fi
if [[ ! -d "$JUDGE_MODEL_PATH" || ! -f "$JUDGE_MODEL_PATH/config.json" ]]; then
    printf 'ERROR: judge model missing: %s\n' "$JUDGE_MODEL_PATH" >&2
    exit 1
fi

train_parquet="data/skysql/${PROTOCOL}/train.parquet"
if [[ ! -f "$train_parquet" ]]; then
    printf 'ERROR: training data missing: %s\n' "$train_parquet" >&2
    exit 1
fi

export ROPD_VLLM_BASE_URL="${ROPD_VLLM_BASE_URL:-http://127.0.0.1:18080/v1}"
export ROPD_VLLM_API_KEY="${ROPD_VLLM_API_KEY:-EMPTY}"

if [[ -z "$TAG" ]]; then
    if [[ "$PROTOCOL" == "agent_v1" ]]; then
        TAG="agent-local-qwen3-30b"
    else
        TAG="local-qwen3-30b"
    fi
fi

if [[ "$RUN" -eq 1 && "$SKIP_JUDGE_CHECK" -eq 0 ]]; then
    if ! curl -fsS --max-time 5 "${ROPD_VLLM_BASE_URL}/models" >/dev/null; then
        printf 'ERROR: local judge not reachable at %s/models\n' "$ROPD_VLLM_BASE_URL" >&2
        printf 'Start it first:\n' >&2
        printf '  bash scripts/text2sql/start_ropd_local_judge.sh --detach\n' >&2
        exit 1
    fi
fi

LAUNCH_ARGS=(
    experiments/text2sql/launch.py
    --method ropd
    --protocol "$PROTOCOL"
    --budget "$BUDGET"
    --model "$MODEL_CONFIG"
    --hardware "$HARDWARE"
    --seed "$SEED"
)
if [[ "$RUN" -eq 1 ]]; then
    LAUNCH_ARGS+=(--run)
fi

LAUNCH_ARGS+=(
    "model.student.path=${STUDENT_PATH}"
    "model.student.source=local"
    "ropd.judge_profile=local_vllm"
    "ropd.teacher_provider=openai_compatible"
    "ropd.teacher_model=${JUDGE_MODEL_NAME}"
    "ropd.rubricator_model=${JUDGE_MODEL_NAME}"
    "ropd.verifier_model=${JUDGE_MODEL_NAME}"
    "ropd.teacher_answer_count=${TEACHER_ANSWER_COUNT}"
    "ropd.max_concurrency=${MAX_CONCURRENCY}"
    "hardware.ropd_actor_cuda_visible_devices=${ACTOR_GPUS}"
    "run.tag=${TAG}"
)
if [[ ${#EXTRA_OVERRIDES[@]} -gt 0 ]]; then
    LAUNCH_ARGS+=("${EXTRA_OVERRIDES[@]}")
fi

stamp="$(date +%Y%m%d_%H%M%S)"
log_dir="$PROJECT_ROOT/runs/text2sql/logs"
mkdir -p "$log_dir"
log_path="$log_dir/${stamp}__ropd__${PROTOCOL}__${BUDGET}__${TAG}.log"

printf '=== ROPD %s / %s ===\n' "$PROTOCOL" "$BUDGET"
printf 'student:     %s\n' "$STUDENT_PATH"
printf 'judge:       %s @ %s\n' "$JUDGE_MODEL_NAME" "$ROPD_VLLM_BASE_URL"
printf 'actor gpus:  %s\n' "$ACTOR_GPUS"
printf 'tag:         %s\n' "$TAG"
printf 'seed:        %s\n' "$SEED"
printf 'log:         %s\n' "$log_path"
printf 'command:     python %s\n' "${LAUNCH_ARGS[*]}"
printf '\n'

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export HYDRA_FULL_ERROR=1

if [[ "$DETACH" -eq 1 ]]; then
    if pgrep -af "[e]xperiments/text2sql/launch.py.*--method ropd.*--budget ${BUDGET}" >/dev/null; then
        printf 'A ROPD %s launch.py appears already active.\n' "$BUDGET" >&2
        exit 1
    fi
    nohup python "${LAUNCH_ARGS[@]}" >"$log_path" 2>&1 </dev/null &
    training_pid=$!
    printf '%s\n' "$training_pid" >"${log_path}.pid"
    sleep 1
    if ! kill -0 "$training_pid" 2>/dev/null; then
        printf 'ROPD process exited during startup. Check %s\n' "$log_path" >&2
        exit 1
    fi
    printf 'Started in background: pid=%s\n' "$training_pid"
    printf 'Follow: tail -f %q\n' "$log_path"
else
    if [[ "$RUN" -eq 1 ]]; then
        python "${LAUNCH_ARGS[@]}" 2>&1 | tee "$log_path"
    else
        python "${LAUNCH_ARGS[@]}"
    fi
fi
