#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
envdir="$(dirname "$PWD")/envs/cybersec-infer"
mkdir -p reports/deployment
if [ ! -x "$envdir/bin/python" ]; then
  "${PYTHON_BIN:-python3}" -m venv "$envdir"
fi
"$envdir/bin/python" -m pip install uv
"$envdir/bin/python" -m uv pip install --python "$envdir/bin/python" 'vllm==0.17.1' 'torch==2.10.0'
"$envdir/bin/python" -m pip freeze > reports/deployment/inference-environment.txt
"$envdir/bin/python" -c 'import torch,vllm; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(vllm.__version__,torch.__version__,torch.cuda.get_device_name(0))'
