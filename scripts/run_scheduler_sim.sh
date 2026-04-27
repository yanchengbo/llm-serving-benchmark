#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python src/scheduler_sim.py \
  --num-requests 64 \
  --output results/scheduler_summary.csv \
  --detail-output results/scheduler_requests.csv
