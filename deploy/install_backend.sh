#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cybersec-rag
envdir=/root/autodl-tmp/envs/cybersec-api
export UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=2 UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy
export UV_CACHE_DIR=/root/.cache/uv-cybersec-api
if [ ! -x "$envdir/bin/python" ]; then
  /root/miniconda3/bin/python -m venv "$envdir"
fi
/root/autodl-tmp/envs/cybersec-infer/bin/uv pip install --python "$envdir/bin/python" --index-url https://mirrors.aliyun.com/pypi/simple -r requirements.txt
"$envdir/bin/python" -m pip freeze > reports/deployment/api-environment.txt
date -u +%FT%TZ > reports/deployment/api-install.done
