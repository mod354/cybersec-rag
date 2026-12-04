#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
envdir="$(dirname "$PWD")/envs/cybersec-api"
mkdir -p reports/deployment
if [ ! -x "$envdir/bin/python" ]; then
  "${PYTHON_BIN:-python3}" -m venv "$envdir"
fi
"$envdir/bin/python" -m pip install -r requirements.txt
"$envdir/bin/python" -m pip freeze > reports/deployment/api-environment.txt
