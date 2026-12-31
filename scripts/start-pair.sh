#!/usr/bin/env bash
# Launch from the dedicated EC2 host. Training runs as ubuntu and survives SSM disconnects.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root/gpu_kit"
if [[ "${1:-}" == --check ]]; then
    sha256sum --quiet -c SHA256SUMS
    [[ -x "$root/py310/bin/python" && -x "$root/py310/bin/nvcc" ]]
    for f in "$root"/A0{,_blind}-final.log; do
        grep -q 'max_parameter_change' "$f"
    done
    echo "Kit and GPU preflight records verified."
    exit 0
fi
seed="${1:-42}"
[[ "$seed" =~ ^[0-9]{1,9}$ ]] || { echo "Expected an integer seed"; exit 2; }
[[ "$EUID" -eq 0 ]] || { echo "Run this launcher via sudo so systemd can manage the job as ubuntu."; exit 1; }
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "GPU is already in use. No training process launched."
    exit 1
fi
exec systemd-run --unit="biopathnet-$seed" --uid=ubuntu --working-directory="$root/gpu_kit" \
    --setenv="BPR_ENV=$root" --collect /bin/bash "$root/gpu_kit/pair.sh" train "$seed" 8
