#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python src/benchmark_offline.py \
  --mode output_len \
  --repeats 3 \
  --output results/output_length_ablation.csv
