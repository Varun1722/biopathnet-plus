#!/usr/bin/env bash
# Recreate the project-local L40S toolchain on a Linux x86-64 machine with a working driver.
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Expected Linux x86-64"; exit 1; }
nvidia-smi --query-gpu=name,memory.free --format=csv
sha256sum --quiet -c SHA256SUMS
[[ "$ENV_DIR" = /* && "$ENV_DIR" != "/" ]] || { echo "Use a dedicated absolute BPR_ENV directory"; exit 1; }
mkdir -p "$ENV_DIR"
cd "$ENV_DIR"
if [[ ! -x bin/micromamba ]]; then
    curl -fsSL --retry 3 https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.3.2-0.tar.bz2 -o micromamba.tar.bz2
    echo "5512233cdd8564a671626081026dc861537a963baa06706baab08fac6f3bb9d2  micromamba.tar.bz2" | sha256sum -c -
    tar -xjf micromamba.tar.bz2 bin/micromamba
fi
if [[ ! -x py310/bin/python ]]; then
    bin/micromamba --no-rc create -y -p "$ENV_DIR/py310" -f "$KIT/conda-linux-64.lock"
fi
[[ "$(command -v python)" = "$ENV_DIR/py310/bin/python" ]]
nvcc --version | grep 'release 11.8'
python -m pip install --no-cache-dir --only-binary=:all: -r "$KIT/requirements.lock" \
    -f 'https://download.pytorch.org/whl/cu118/torch/' -f 'https://data.pyg.org/whl/torch-2.0.1+cu118.html'
python -m pip check
for package in torchdrug BioPathNet; do
    tar -xzf "$KIT/vendor/$package.tar.gz"
done
python -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0))'
sed -e "s#path: data/mock#path: $PWD/BioPathNet/data/mock#" -e "s#output_dir: experiments/#output_dir: $PWD/toy/#" \
    BioPathNet/config/mock/mockdata_run.yaml > mock.yaml
python -u BioPathNet/script/run.py -s 42 -c "$PWD/mock.yaml" --gpus '[0]' > smoke.log 2>&1 || { tail -n 35 smoke.log; exit 1; }
echo "SETUP OK. CUDA toy run completed. Log at $PWD/smoke.log"
