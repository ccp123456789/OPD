#!/bin/bash
# Run INSIDE opd-text2sql: install OPD verl (editable) and pin training deps.
#
# Usage (inside container):
#   bash scripts/text2sql/setup_container_env.sh

set -euo pipefail

OPD_ROOT="${OPD_ROOT:-/workspace/OPD}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-4.57.3}"

if [[ ! -d "${OPD_ROOT}/verl" ]]; then
    echo "ERROR: ${OPD_ROOT}/verl not found. Create the container with create_train_container.sh first."
    exit 1
fi

cd "${OPD_ROOT}"

echo "=== Fix hostname for torchrun (avoid c10d IPv6 hang) ==="
HOST_NAME="$(hostname)"
if ! getent hosts "${HOST_NAME}" >/dev/null 2>&1; then
    echo "127.0.0.1 ${HOST_NAME}" >> /etc/hosts
    echo "Added /etc/hosts entry: 127.0.0.1 ${HOST_NAME}"
else
    echo "Hostname resolves: ${HOST_NAME}"
fi

echo ""
echo "=== Install OPD verl (editable) ==="
pip install --no-deps -e "${OPD_ROOT}/verl"
python3 -c "import verl; print('verl', verl.__version__, verl.__file__)"

echo ""
echo "=== Pin deps for verl 0.7 + OPD ==="
pip install "transformers==${TRANSFORMERS_VERSION}" math_verify pyyaml
python3 -c "import transformers, math_verify; print('transformers', transformers.__version__); print('math_verify ok')"

echo ""
echo "=== Validate Text-to-SQL reward + GPU stack ==="
python3 - <<'PY'
from pathlib import Path
import torch
import verl
from verl.utils.reward_score import text2sql_execution

reward = Path(text2sql_execution.__file__)
assert reward.is_file(), reward
print("text2sql_execution:", reward)
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpus", torch.cuda.device_count(), "arch", torch.cuda.get_arch_list() if torch.cuda.is_available() else [])
if torch.cuda.is_available():
    print("gpu0", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY

python3 scripts/text2sql/check_gpu_environment.py \
  --min-gpus 8 \
  --required-name "RTX 5090" \
  --required-capability 12.0 \
  --json-out runs/text2sql/environment.json

echo ""
echo "=== Expected local models (not downloaded by this script) ==="
for path in \
    /models/Qwen/Qwen2.5-Coder-7B-Instruct \
    /models/OmniSQL-7B
do
    if [[ -d "${path}" && -f "${path}/config.json" ]]; then
        echo "FOUND ${path}"
    else
        echo "MISSING ${path}"
    fi
done

echo ""
cat <<'EOF'
Environment ready for dry-run:
  python experiments/text2sql/launch.py --method gold_sft --budget smoke
  python experiments/text2sql/launch.py --method opd --budget smoke
  python experiments/text2sql/launch.py --method grpo_exec --budget smoke

After models are local:
  python scripts/text2sql/check_model_compatibility.py \
    --student /models/Qwen/Qwen2.5-Coder-7B-Instruct \
    --teacher /models/OmniSQL-7B \
    --local-files-only \
    --data data/skysql/direct_v1/train.parquet \
    --data data/skysql/direct_v1/test_spider_dev.parquet \
    --max-prompt-tokens 8192 \
    --max-response-tokens 1024 \
    --max-total-tokens 9216 \
    --report runs/text2sql/model_compatibility.json
EOF
