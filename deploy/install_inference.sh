#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cybersec-rag
export UV_NO_CACHE=1 UV_LINK_MODE=copy UV_HTTP_TIMEOUT=30 UV_HTTP_RETRIES=1
envdir=/root/autodl-tmp/envs/cybersec-infer
"$envdir/bin/uv" pip install -v --python "$envdir/bin/python" --index-url https://mirrors.aliyun.com/pypi/simple 'vllm==0.17.1'
"$envdir/bin/python" -m pip freeze > reports/deployment/inference-environment.txt
"$envdir/bin/python" -c 'import torch,vllm; print("vllm",vllm.__version__); print("torch",torch.__version__,"cuda",torch.version.cuda); print("gpu",torch.cuda.get_device_name(0)); print("bf16",torch.cuda.is_bf16_supported())'
date -u +%FT%TZ > reports/deployment/install.done
