#!/usr/bin/env bash
# Run sequentially so both arms use the same GPU, model seed and batch.
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
[[ -x "$ENV_DIR/py310/bin/python" ]] || { echo "Run bash setup.sh first"; exit 1; }
mode="${1:-preflight}"
seed="${2:-42}"
batch="${3:-8}"
epochs="${4:-}"
[[ "$mode" == train || "$mode" == preflight ]] || { echo "Expected train or preflight"; exit 1; }
[[ "$seed" =~ ^[0-9]+$ && "$batch" =~ ^(2|4|8|16)$ && "$epochs" =~ ^([1-9]|10)?$ ]] || exit 2
mkdir -p experiments
exec 9>experiments/.gpu.lock
flock -n 9 || { echo "Another pair is already running"; exit 1; }
output="experiments/pair-$mode-seed$seed-bs$batch-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$output"
echo "Logs in $KIT/$output"
for arm in A0 A0_blind; do
    python -u run.py "$mode" --arm "$arm" --seed "$seed" --batch-size "$batch" ${epochs:+--epochs "$epochs"} 2>&1 | tee "$output/$arm.log"
done
if [[ "$mode" == train ]]; then
    python compare.py "$output"
fi
