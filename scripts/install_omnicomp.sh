#!/usr/bin/env bash
# Run in a new Python 3.10 environment on a CUDA 12.1 build host with a visible GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.1}"
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS="${MAX_JOBS:-4}"

python - <<'PY'
import platform
import sys

if sys.version_info[:2] != (3, 10) or platform.system() != "Linux" or platform.machine() != "x86_64":
    sys.exit("Use Python 3.10 on Linux x86_64 for the pinned Kaolin wheel.")
PY
if ! "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12\.1,'; then
    echo "Set CUDA_HOME to the CUDA 12.1 toolkit directory containing bin/nvcc." >&2
    exit 1
fi

python -m pip install 'pip==25.2' 'setuptools==75.8.0' 'wheel==0.45.1'
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python - <<'PY'
import sys
import torch

if torch.version.cuda != "12.1" or not torch.cuda.is_available():
    sys.exit("Expected a visible CUDA GPU and PyTorch built for CUDA 12.1.")
PY
python -m pip install -r requirements-omnicomp.txt
python -m pip install --no-build-isolation flash-attn==2.8.3
snowflake="git+https://github.com/AllenXiangX/SnowflakeNet.git@0880ba1e1bf1c135d276aa0044f0acd38c44d94e"
python -m pip install --no-build-isolation \
    "chamfer_3D @ ${snowflake}#subdirectory=loss_functions/Chamfer3D" \
    "emd @ ${snowflake}#subdirectory=loss_functions/emd"
python - <<'PY'
import torch
import chamfer_3D
import emd
import flash_attn
import open3d
import spconv.pytorch
from trellis.pipelines import TrellisTextTo3DPipeline

print("Omni-Comp3D imports passed on", torch.cuda.get_device_name(0))
PY
