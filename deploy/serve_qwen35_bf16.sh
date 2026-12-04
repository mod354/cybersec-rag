#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/deployment
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log_dir="reports/deployment/${stamp}"
mkdir -p "$log_dir"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-cache}"
command -v vllm >/dev/null || { echo 'Activate the vLLM environment first.' >&2; exit 1; }
nvidia-smi > "$log_dir/gpu-before.txt"
python -m pip freeze > "$log_dir/requirements.txt"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; assert torch.cuda.is_bf16_supported(), "BF16 unsupported"; print(torch.cuda.get_device_name(0))'
# Continuous device-level measurements include other processes; retain gpu-before.txt.
nvidia-smi --query-gpu=timestamp,index,name,memory.total,memory.used,utilization.gpu --format=csv -l 1 > "$log_dir/gpu-memory.csv" &
monitor_pid=$!
warmup_flag="reports/deployment/model-warming.flag"
touch "$warmup_flag"
python deploy/warmup_model.py --flag "$warmup_flag" --report "$log_dir/warmup.json" > "$log_dir/warmup.log" 2>&1 &
warmup_pid=$!
trap 'kill "$monitor_pid" "$warmup_pid" 2>/dev/null || true' EXIT
args=(serve "${MODEL_PATH:-Qwen/Qwen3.5-9B}"
  --served-model-name "${LLM_MODEL:-Qwen/Qwen3.5-9B}"
  --revision "${MODEL_REVISION:-main}"
  --host 127.0.0.1 --port 8000
  --dtype bfloat16
  --language-model-only
  --max-model-len "${LLM_CONTEXT_TOKENS:-34816}"
  --max-num-seqs 4
  --max-num-batched-tokens 4096
  --enable-chunked-prefill
  --gpu-memory-utilization 0.90
  --generation-config vllm
  --reasoning-parser qwen3)
# Same BF16 model, no torch.compile; capture decode batches of one, two and four.
if [[ "${INFERENCE_PROFILE:-cuda_graph}" == "eager" ]]; then
  args+=(--enforce-eager)
elif [[ "${INFERENCE_PROFILE:-cuda_graph}" == "cuda_graph" ]]; then
  args+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}')
else
  echo 'INFERENCE_PROFILE must be cuda_graph or eager' >&2; exit 1
fi
printf '%q ' vllm "${args[@]}" > "$log_dir/command.txt"
printf '\n' >> "$log_dir/command.txt"
# No quantization or CPU-offload fallback. An OOM returns a failure with logs.
vllm "${args[@]}" 2>&1 | tee "$log_dir/server.log"
