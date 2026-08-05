#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -f .env.ropd ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env.ropd
    set +a
fi

: "${DASHSCOPE_API_KEY:?Set DASHSCOPE_API_KEY in .env.ropd or the environment}"

# Keep qwen-plus in non-thinking mode for predictable latency and billing.
export ROPD_DASHSCOPE_ENABLE_THINKING=false

budget="${1:-smoke}"
execute_arg="${2:-}"
case "$budget" in
    smoke|main|main200|main500) ;;
    *)
        printf 'Unsupported budget: %s\n' "$budget" >&2
        exit 2
        ;;
esac

run_args=()
case "$execute_arg" in
    "") ;;
    --run) run_args=(--run) ;;
    *)
        printf 'Second argument must be --run when execution is requested.\n' >&2
        exit 2
        ;;
esac

exec python experiments/text2sql/launch.py \
    --method ropd \
    --budget "$budget" \
    --model qwen25coder3b \
    --hardware rtx5090x8 \
    "${run_args[@]}" \
    ropd.judge_profile=dashscope \
    ropd.teacher_provider=openai_compatible \
    ropd.teacher_model=qwen-plus \
    ropd.rubricator_model=qwen-plus \
    ropd.verifier_model=qwen-plus \
    ropd.teacher_answer_count=4 \
    ropd.max_concurrency=4 \
    hardware.ropd_actor_cuda_visible_devices=0,1,2,4 \
    run.tag=dashscope-qwen-plus
