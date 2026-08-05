#!/usr/bin/env bash
# Train the ROPD algorithm from the OPD repository.
#
# Usage:
#   cp .env.ropd.example .env.ropd
#   bash training/train_ropd.sh [Hydra overrides...]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

is_true() {
    local value="${1:-}"
    value="$(printf '%s' "$value" | tr '[:upper:]' '[:lower:]')"
    [[ "$value" == "1" || "$value" == "true" || "$value" == "yes" || "$value" == "on" ]]
}

if ! is_true "${ROPD_SKIP_REPO_DOTENV:-false}" && [[ -f "$PROJECT_ROOT/.env.ropd" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env.ropd"
    set +a
fi

export PYTHONPATH="$PROJECT_ROOT/verl${PYTHONPATH:+:$PYTHONPATH}"
export ROPD_TEACHER_PROVIDER="${ROPD_TEACHER_PROVIDER:-openai_compatible}"
export EXPERIMENT="${EXPERIMENT:-ropd}"

cmd=(
    python3 -m verl.trainer.main_ppo
    --config-name ropd
)
cmd+=("$@")

echo "Algorithm: ROPD (rubric reward + GRPO)"
echo "Config: verl/verl/trainer/config/ropd.yaml"
echo "Teacher provider: $ROPD_TEACHER_PROVIDER"
echo "Command: ${cmd[*]}"

if is_true "${ROPD_DRYRUN:-false}"; then
    exit 0
fi

exec "${cmd[@]}"
