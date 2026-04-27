#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python src/benchmark_concurrency.py \
  --concurrency 1 2 4 \
  --num-requests 16 \
  --prompt-words 64 \
  --max-new-tokens 64 \
  --output results/concurrency_requests.csv \
  --summary-output results/concurrency_summary.csv
