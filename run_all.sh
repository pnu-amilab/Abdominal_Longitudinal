#!/usr/bin/env bash
# Train all six models (three seeds where the model is stochastic), then evaluate.
# Usage: bash run_all.sh <data bundle dir> [output dir]
set -euo pipefail
DATA=${1:?usage: bash run_all.sh <data bundle dir> [output dir]}
OUT=${2:-outputs}
SEEDS="20260807 20260808 20260809"

python train.py --model locf --data "$DATA" --out "$OUT"
python train.py --model lr   --data "$DATA" --out "$OUT"
for s in $SEEDS; do
  for m in xgboost lightgbm; do
    python train.py --model $m --seed $s --data "$DATA" --out "$OUT"
  done
done
for s in $SEEDS; do
  for m in gat gcn; do
    python train.py --model $m --seed $s --data "$DATA" --out "$OUT" --device cuda:0
  done
done
python evaluate.py --data "$DATA" --pred-dir "$OUT" --save "$OUT/results"
