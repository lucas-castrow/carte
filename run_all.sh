#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

DATASETS=(
  ANP_MONTHLY
  NN5_WEEKLY_DATASET
  M4_WEEKLY_DATASET
  ETTH1
  ETTH2
  ETTM1
  ETTM2
)

for dataset in "${DATASETS[@]}"; do
  python run.py --dataset "$dataset" "$@"
done
