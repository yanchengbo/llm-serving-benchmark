#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python src/mini_server.py \
  --model "${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --scheduler "${SCHEDULER_POLICY:-fifo}" \
  --max-batch-size "${MAX_BATCH_SIZE:-4}" \
  --batch-wait-timeout-ms "${BATCH_WAIT_TIMEOUT_MS:-10}" \
  --port "${PORT:-8000}"
