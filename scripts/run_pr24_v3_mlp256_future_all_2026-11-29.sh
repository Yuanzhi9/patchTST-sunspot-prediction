#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs/pr24_multitask_v3_mlp256_future

for track in raw smooth13; do
  for seed in 2019 2020 2021 2022 2023; do
    printf '%s %s\n' "$track" "$seed"
  done
done | xargs -n 2 -P 4 bash -c '
  track="$1"
  seed="$2"
  cd /output/PR24-MULTITASK-EXTREMA
  out_dir="analysis/pr24_multitask_future_v3_mlp256_candidates/${track}_all4"
  log="logs/pr24_multitask_v3_mlp256_future/${track}_seed${seed}.log"
  if [[ -s "$out_dir/forecast_seed${seed}.csv" ]]; then
    echo "skip existing ${track} seed${seed}"
    exit 0
  fi
  python3 -u scripts/train_forecast_pr24_multitask_final.py \
    --track "$track" \
    --variant all4 \
    --seed "$seed" \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 0.0003 \
    --horizon 168 \
    --block_size 24 \
    --mt_head_hidden 256 \
    --experiment_tag REALFUTURE-PR24-V3-MLP256 \
    --out_dir "$out_dir" \
    >>"$log" 2>&1
' _
