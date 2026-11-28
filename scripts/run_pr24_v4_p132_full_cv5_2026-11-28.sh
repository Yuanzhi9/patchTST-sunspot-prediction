#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs/pr24_multitask_v4_full

for track in raw smooth13; do
  for variant in base all4; do
    for seed in 2019 2020 2021 2022 2023; do
      for fold in 1 2 3 4 5; do
        printf '%s %s %s %s\n' "$track" "$variant" "$seed" "$fold"
      done
    done
  done
done | xargs -n 4 -P 4 bash -c '
  track="$1"; variant="$2"; seed="$3"; fold="$4"
  if [ "$track" = raw ]; then
    track_id=RAW; data=sunspot_with_cycle_monthly_2026-10.csv; cv=configs/cv5_folds_2026-10.json
  else
    track_id=S13; data=sunspot_with_cycle_smoothed13_2026-04.csv; cv=configs/cv5_folds_a0_smoothed13_2026-04.json
  fi
  labels="analysis/pr24_multitask_extrema/v4_labels/${track}_cv5/event_labels_all_windows.csv"
  if [ "$variant" = base ]; then mode=none; weight=0; label=BASE; else mode=all4; weight=0.1; label=ALL4; fi
  des="B26M-V4-P132-${label}-${track_id}"
  marker="${des}_F${fold}_seed${seed}"
  if find results -maxdepth 1 -type d -name "*_${marker}" -print -quit | grep -q .; then exit 0; fi
  python3 -u run_cv5_multitask.py \
    --cv_fold "$fold" --seq_len 132 --pred_len 132 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 --patience 100 \
    --random_seed "$seed" --mt_mode "$mode" --mt_aux_weight "$weight" --mt_weighting fixed \
    --mt_consistency_weight 0 --mt_head_hidden 0 --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" \
    --des "$des" --use_gpu 1 \
    >>"logs/pr24_multitask_v4_full/${track}_${variant}_seed${seed}_F${fold}.log" 2>&1
' _

for track in raw smooth13; do
  if [ "$track" = raw ]; then track_id=RAW; else track_id=S13; fi
  for variant in base all4; do
    if [ "$variant" = base ]; then label=BASE; else label=ALL4; fi
    des="B26M-V4-P132-${label}-${track_id}"
    for seed in 2019 2020 2021 2022 2023; do
      out="analysis/pr24_multitask_v4_full/cv5/${track}/${variant}/seed${seed}"
      python3 scripts/eval_p132_cv5.py --des "$des" --seed "$seed" --out_dir "$out" \
        >"logs/pr24_multitask_v4_full/${track}_${variant}_seed${seed}_eval.log" 2>&1
      if [ "$variant" = all4 ]; then
        python3 scripts/eval_pr24_multitask_aux.py --des "$des" --seed "$seed" --out_dir "$out" \
          >"logs/pr24_multitask_v4_full/${track}_${variant}_seed${seed}_aux_eval.log" 2>&1
      fi
    done
  done
done
