#!/usr/bin/env bash
# Background helper: start 100-step ROPD main with local Qwen3-30B judge.
#
# Usage (inside opd-text2sql):
#   # 1) ensure judge is up
#   bash scripts/text2sql/start_ropd_local_judge.sh --detach
#   # 2) start agent_v1 main (default)
#   bash scripts/text2sql/start_ropd_local_vllm_main.sh
#   # or single-turn:
#   bash scripts/text2sql/start_ropd_local_vllm_main.sh --protocol direct_v1

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_ropd_local_vllm.sh" main --run --detach "$@"
