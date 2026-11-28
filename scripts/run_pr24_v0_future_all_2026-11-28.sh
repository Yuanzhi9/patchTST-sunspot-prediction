#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs/pr24_multitask_v0_future

for track in raw smooth13; do
  for variant in base all4; do
    for seed in 2019 2020 2021 2022 2023; do
      printf '%s %s %s\n' "$track" "$variant" "$seed"
    done
  done
done | xargs -n 3 -P 4 bash -c '
  track="$1"
  variant="$2"
  seed="$3"
  cd /output/PR24-MULTITASK-EXTREMA
  log="logs/pr24_multitask_v0_future/${track}_${variant}_seed${seed}.log"
  python3 -u scripts/train_forecast_pr24_multitask_final.py \
    --track "$track" \
    --variant "$variant" \
    --seed "$seed" \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 0.0003 \
    --horizon 168 \
    --block_size 24 \
    >>"$log" 2>&1
' _
