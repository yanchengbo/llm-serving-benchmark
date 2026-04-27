#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python src/benchmark_offline.py \
  --mode input_len \
  --repeats 3 \
  --output results/input_length_ablation.csv
