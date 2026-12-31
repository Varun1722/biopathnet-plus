#!/usr/bin/env bash
# Source in a subshell so these variables never affect another research environment.
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${BPR_ENV:-$KIT/.runtime}"
export PATH="$ENV_DIR/py310/bin:$PATH" PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export CC="$ENV_DIR/py310/bin/x86_64-conda-linux-gnu-gcc" CXX="$ENV_DIR/py310/bin/x86_64-conda-linux-gnu-g++"
export CUDA_HOME="$ENV_DIR/py310" LD_LIBRARY_PATH="$ENV_DIR/py310/lib" MAMBA_ROOT_PREFIX="$ENV_DIR/mamba"
export PYTHONPATH="$ENV_DIR/torchdrug:$ENV_DIR/BioPathNet" MAX_JOBS=2 TORCH_EXTENSIONS_DIR="$ENV_DIR/ext"
export TORCH_CUDA_ARCH_LIST=8.9 OUTDATED_IGNORE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
