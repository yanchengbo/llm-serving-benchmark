#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DEFAULT_OUTPUT_PATH="results/mini_server_benchmark.csv"
DEFAULT_SUMMARY_OUTPUT_PATH="results/mini_server_benchmark_summary.csv"

# When we are appending comparison runs, keep them in dedicated files so they
# do not collide with older one-off benchmark CSVs that may use a previous schema.
if [[ -n "${APPEND_RESULTS:-}" && -z "${OUTPUT_PATH:-}" ]]; then
  DEFAULT_OUTPUT_PATH="results/mini_server_compare.csv"
fi

if [[ -n "${APPEND_RESULTS:-}" && -z "${SUMMARY_OUTPUT_PATH:-}" ]]; then
  DEFAULT_SUMMARY_OUTPUT_PATH="results/mini_server_compare_summary.csv"
fi

python src/mini_client_benchmark.py \
  --url "${MINI_SERVER_URL:-http://127.0.0.1:8000/generate}" \
  --concurrency ${CONCURRENCY_LEVELS:-1 2 4} \
  --num-requests "${NUM_REQUESTS:-16}" \
  --prompt-words "${PROMPT_WORDS:-64}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-64}" \
  --output "${OUTPUT_PATH:-$DEFAULT_OUTPUT_PATH}" \
  --summary-output "${SUMMARY_OUTPUT_PATH:-$DEFAULT_SUMMARY_OUTPUT_PATH}" \
  ${APPEND_RESULTS:-}
