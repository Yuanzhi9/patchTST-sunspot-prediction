#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs/pr24_multitask_v2_screen

for weight in 0.05 0.1; do
  for fold in 1 2 3 4; do
    printf '%s %s\n' "$weight" "$fold"
  done
done | xargs -n 2 -P 4 bash -c '
  weight="$1"
  fold="$2"
  label="$(printf "%.3f" "$weight" | tr -d ".")"
  des="B26M-V2-CW${label}-RAW"
  python3 -u run_cv5_multitask.py \
    --cv_fold "$fold" \
    --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 \
    --patience 100 --random_seed 2021 \
    --mt_mode all4 --mt_aux_weight 0.1 --mt_weighting fixed \
    --mt_consistency_weight "$weight" \
    --event_target_kind raw \
    --event_labels analysis/pr24_multitask_extrema/v0_labels/raw_cv5/event_labels_all_windows.csv \
    --cv_file configs/cv5_folds_2026-10.json \
    --data_path sunspot_with_cycle_monthly_2026-10.csv \
    --des "$des" --use_gpu 1 \
    >>"logs/pr24_multitask_v2_screen/${des}_F${fold}.log" 2>&1
' _

for weight in 0.05 0.1; do
  label="$(printf "%.3f" "$weight" | tr -d ".")"
  des="B26M-V2-CW${label}-RAW"
  python3 scripts/eval_cv5.py \
    --des "$des" --seed 2021 \
    --out_dir "analysis/pr24_multitask_v2_screen/${des}_seed2021" \
    >"logs/pr24_multitask_v2_screen/${des}_eval.log" 2>&1
done
