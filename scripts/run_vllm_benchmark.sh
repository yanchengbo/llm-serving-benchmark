#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"

python src/vllm_client_benchmark.py \
  --base-url "$BASE_URL" \
  --model "$MODEL_NAME" \
  --concurrency 1 2 4 \
  --num-requests 16 \
  --prompt-words 64 \
  --max-tokens 64 \
  --output results/vllm_requests.csv \
  --summary-output results/vllm_summary.csv
