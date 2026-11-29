#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/PatchTST_supervised:$PWD/scripts"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs/pr24_event2stage_future_stage1

for track in raw smooth13; do
  for seed in 2019 2020 2021 2022 2023; do
    printf '%s %s\n' "$track" "$seed"
  done
done | xargs -n 2 -P 4 bash -c '
  track="$1"
  seed="$2"
  cd /output/PR24-MULTITASK-EXTREMA
  python3 -u scripts/train_forecast_stage1_event_final.py \
    --track "$track" \
    --seed "$seed" \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 0.0003 \
    --horizon 168 \
    >>"logs/pr24_event2stage_future_stage1/${track}_seed${seed}.log" 2>&1
' _
