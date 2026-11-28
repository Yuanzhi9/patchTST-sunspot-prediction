#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

des="B26M-F-P36-SEED2021"
mkdir -p logs/pr24_multitask_v0

for fold in 1 2 3 4 5; do
  printf '%s\n' "$fold"
done | xargs -n 1 -P 4 bash -c '
  fold="$1"
  cd /output/PR24-MULTITASK-EXTREMA
  python3 -u run_base_cv5.py \
    --cv_file configs/cv5_folds_2026-10.json \
    --cv_fold "$fold" \
    --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 \
    --train_epochs 50 --patience 100 \
    --batch_size 32 --learning_rate 0.0003 --random_seed 2021 \
    --des B26M-F-P36-SEED2021 --use_gpu 1 \
    >>"logs/pr24_multitask_v0/raw_baseline_seed2021_F${fold}.log" 2>&1
' _

python3 scripts/eval_cv5.py \
  --des "$des" \
  --seed 2021 \
  --out_dir analysis/B26M-F-P36-SEED2021_seed2021 \
  >logs/pr24_multitask_v0/raw_baseline_seed2021_eval.log 2>&1
