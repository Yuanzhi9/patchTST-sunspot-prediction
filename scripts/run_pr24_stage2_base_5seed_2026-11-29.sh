#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs/pr24_stage2_base

for seed in 2019 2020 2021 2022 2023; do
  for fold in 1 2 3 4 5; do
    printf '%s %s\n' "$seed" "$fold"
  done
done | xargs -n 2 -P 4 bash -c '
  seed="$1"
  fold="$2"
  cd /output/PR24-MULTITASK-EXTREMA
  marker="B26M-MT-BASE-A1_F${fold}_seed${seed}"
  result=$(find results -maxdepth 1 -type d -name "*_${marker}" -print -quit)
  if [[ -n "$result" && -s "$result/pred.npy" && -s "$result/true.npy" ]]; then
    exit 0
  fi
  python3 -u run_cv5_multitask.py \
    --cv_fold "$fold" \
    --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 \
    --patience 100 --random_seed "$seed" \
    --mt_mode none --mt_aux_weight 0 \
    --des B26M-MT-BASE-A1 --use_gpu 1 \
    >>"logs/pr24_stage2_base/seed${seed}_F${fold}.log" 2>&1
' _
