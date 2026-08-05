#!/usr/bin/env bash
# Start the local ROPD judge (Qwen3-30B-A3B) on GPUs 4-7.
#
# Mirrors the single-turn local-judge setup used on ccp-remote1:
#   Student trains on 0-3; this process owns 4-7 via vLLM OpenAI server.
#
# Usage (inside opd-text2sql, repo root = /workspace/OPD):
#   bash scripts/text2sql/start_ropd_local_judge.sh           # foreground
#   bash scripts/text2sql/start_ropd_local_judge.sh --detach  # background
#   bash scripts/text2sql/start_ropd_local_judge.sh --dry-run
#
# Env overrides:
#   ROPD_JUDGE_MODEL_PATH / ROPD_JUDGE_SERVED_MODEL_NAME / ROPD_JUDGE_PORT ...

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

DETACH=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --detach) DETACH=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,16p' "$0"
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

if [[ -f "$PROJECT_ROOT/.env.ropd" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env.ropd"
    set +a
fi

# Defaults match the previously successful smoke/main local-judge launches on
# RTX 5090 x8 (max-model-len 98304 OOMs during KV init on 32GB cards).
export ROPD_JUDGE_CUDA_VISIBLE_DEVICES="${ROPD_JUDGE_CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export ROPD_JUDGE_TENSOR_PARALLEL_SIZE="${ROPD_JUDGE_TENSOR_PARALLEL_SIZE:-4}"
export ROPD_JUDGE_ENFORCE_EAGER="${ROPD_JUDGE_ENFORCE_EAGER:-true}"
export ROPD_JUDGE_MODEL_PATH="${ROPD_JUDGE_MODEL_PATH:-/models/Qwen/Qwen3-30B-A3B-Instruct-2507}"
export ROPD_JUDGE_SERVED_MODEL_NAME="${ROPD_JUDGE_SERVED_MODEL_NAME:-Qwen3-30B-A3B-Instruct-2507}"
export ROPD_JUDGE_HOST="${ROPD_JUDGE_HOST:-127.0.0.1}"
export ROPD_JUDGE_PORT="${ROPD_JUDGE_PORT:-18080}"
export ROPD_JUDGE_DTYPE="${ROPD_JUDGE_DTYPE:-bfloat16}"
export ROPD_JUDGE_MAX_MODEL_LEN="${ROPD_JUDGE_MAX_MODEL_LEN:-32768}"
export ROPD_JUDGE_MAX_NUM_BATCHED_TOKENS="${ROPD_JUDGE_MAX_NUM_BATCHED_TOKENS:-32768}"
export ROPD_JUDGE_GPU_MEMORY_UTILIZATION="${ROPD_JUDGE_GPU_MEMORY_UTILIZATION:-0.85}"

if [[ ! -d "$ROPD_JUDGE_MODEL_PATH" || ! -f "$ROPD_JUDGE_MODEL_PATH/config.json" ]]; then
    printf 'ERROR: judge model missing: %s\n' "$ROPD_JUDGE_MODEL_PATH" >&2
    exit 1
fi

base_url="http://${ROPD_JUDGE_HOST}:${ROPD_JUDGE_PORT}/v1"
if curl -fsS --max-time 2 "${base_url}/models" >/dev/null 2>&1; then
    printf 'Judge already reachable at %s\n' "$base_url"
    curl -fsS --max-time 2 "${base_url}/models"
    printf '\n'
    exit 0
fi

if pgrep -af '[v]llm.entrypoints.openai.api_server.*18080' >/dev/null 2>&1 \
    || pgrep -af "[v]llm.entrypoints.openai.api_server.*${ROPD_JUDGE_PORT}" >/dev/null 2>&1; then
    printf 'A vLLM OpenAI server on port %s appears to be starting; wait for /v1/models.\n' \
        "$ROPD_JUDGE_PORT" >&2
    exit 1
fi

log_dir="$PROJECT_ROOT/runs/text2sql/logs"
mkdir -p "$log_dir"
stamp="$(date +%Y%m%d_%H%M%S)"
log_path="$log_dir/${stamp}__ropd_judge__qwen3-30b-a3b.log"

printf 'Starting ROPD local judge\n'
printf '  model:   %s\n' "$ROPD_JUDGE_MODEL_PATH"
printf '  served:  %s\n' "$ROPD_JUDGE_SERVED_MODEL_NAME"
printf '  gpus:    %s (TP=%s, enforce_eager=%s)\n' \
    "$ROPD_JUDGE_CUDA_VISIBLE_DEVICES" \
    "$ROPD_JUDGE_TENSOR_PARALLEL_SIZE" \
    "$ROPD_JUDGE_ENFORCE_EAGER"
printf '  url:     %s\n' "$base_url"
printf '  log:     %s\n' "$log_path"

if [[ "$DRY_RUN" -eq 1 ]]; then
    ROPD_DRYRUN=true bash "$PROJECT_ROOT/training/launch_ropd_judge_vllm.sh"
    exit 0
fi

if [[ "$DETACH" -eq 1 ]]; then
    nohup bash "$PROJECT_ROOT/training/launch_ropd_judge_vllm.sh" \
        >"$log_path" 2>&1 </dev/null &
    judge_pid=$!
    printf '%s\n' "$judge_pid" >"${log_path}.pid"
    printf 'Started judge in background: pid=%s\n' "$judge_pid"
    printf 'Follow: tail -f %q\n' "$log_path"
    printf 'Health: curl -sS %s/models\n' "$base_url"
else
    exec bash "$PROJECT_ROOT/training/launch_ropd_judge_vllm.sh"
fi
