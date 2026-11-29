#!/usr/bin/env bash
set -euo pipefail
cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p logs/pr24_stage1
for track in raw smooth13; do
  for fold in 1 2 3 4; do printf '%s %s\n' "$track" "$fold"; done
done | xargs -n 2 -P 4 bash -c '
  track="$1"; fold="$2"
  if [ "$track" = raw ]; then
    tid=RAW; data=sunspot_with_cycle_monthly_2026-10.csv; cv=configs/cv5_folds_2026-10.json
  else
    tid=S13; data=sunspot_with_cycle_smoothed13_2026-04.csv; cv=configs/cv5_folds_a0_smoothed13_2026-04.json
  fi
  labels="analysis/pr24_multitask_extrema/v0_labels/${track}_cv5/event_labels_all_windows.csv"
  python3 -u run_stage1_event.py \
    --cv_fold "$fold" --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 --patience 100 \
    --random_seed 2021 --stage1_head_hidden 64 --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" \
    --des "B26M-STAGE1-${tid}" --use_gpu 1 \
    >>"logs/pr24_stage1/${track}_F${fold}.log" 2>&1
' _
for track in raw smooth13; do
  if [ "$track" = raw ]; then tid=RAW; else tid=S13; fi
  python3 scripts/eval_stage1_events.py --des "B26M-STAGE1-${tid}" --seed 2021 --track "$track" --out_dir "analysis/pr24_stage1_screen/$track" >"logs/pr24_stage1/${track}_eval.log" 2>&1
done
