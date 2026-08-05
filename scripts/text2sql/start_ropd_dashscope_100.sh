#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if pgrep -af '[e]xperiments/text2sql/launch.py.*--method ropd.*--budget main' >/dev/null; then
    printf 'A 100-step ROPD main run is already active in this container.\n' >&2
    exit 1
fi

timestamp="$(date +%Y%m%d_%H%M%S)"
log_name="${timestamp}__ropd__main__dashscope-qwen-plus.log"
log_dir="$PROJECT_ROOT/runs/text2sql/logs"
log_path="$log_dir/$log_name"
pid_path="$log_path.pid"

mkdir -p "$log_dir"

nohup "$SCRIPT_DIR/run_ropd_dashscope.sh" main --run \
    >"$log_path" 2>&1 </dev/null &
training_pid=$!
printf '%s\n' "$training_pid" >"$pid_path"

sleep 1
if ! kill -0 "$training_pid" 2>/dev/null; then
    printf 'ROPD process exited during startup. Check %s\n' "$log_path" >&2
    exit 1
fi

printf 'Started 100-step ROPD training in this container background.\n'
printf 'PID: %s\n' "$training_pid"
printf 'Student GPUs: 0,1,2,4\n'
printf 'Log: %s\n' "$log_path"
printf 'Follow: tail -f %q\n' "$log_path"
