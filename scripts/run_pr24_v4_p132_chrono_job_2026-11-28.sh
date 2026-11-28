#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
  printf 'usage: %s <raw|smooth13> <variant> <target_cycle> <seed>\n' "$0" >&2
  exit 2
fi

track="$1"
variant="$2"
target_cycle="$3"
seed="$4"
cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [ "$track" = raw ]; then
  track_id=RAW
  data=sunspot_with_cycle_monthly_2026-10.csv
else
  track_id=S13
  data=sunspot_with_cycle_smoothed13_2026-04.csv
fi
labels="analysis/pr24_multitask_extrema/v4_labels/${track}_target_SC${target_cycle}/event_labels_all_windows.csv"
cv="configs/chrono_target_SC${target_cycle}_${track}.json"
if [ "$variant" = base ]; then mode=none; weight=0; label=BASE; else mode=all4; weight=0.1; label=ALL4; fi
des="B26M-V4-P132-${label}-${track_id}-TSC${target_cycle}"
marker="${des}_F1_seed${seed}"
log="logs/pr24_multitask_v4_full/${track}_${variant}_TSC${target_cycle}_seed${seed}.log"

mapfile -t result_dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#result_dirs[@]}" -gt 1 ]; then printf 'ambiguous result for %s\n' "$marker" >&2; exit 1; fi
if [ "${#result_dirs[@]}" -eq 0 ]; then
  python3 -u run_cv5_multitask.py \
    --cv_fold 1 --seq_len 132 --pred_len 132 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 --patience 100 \
    --random_seed "$seed" --mt_mode "$mode" --mt_aux_weight "$weight" --mt_weighting fixed \
    --mt_consistency_weight 0 --mt_head_hidden 0 --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" \
    --des "$des" --use_gpu 1 \
    >>"$log" 2>&1
fi
mapfile -t result_dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#result_dirs[@]}" -ne 1 ]; then printf 'expected one result for %s\n' "$marker" >&2; exit 1; fi
out_dir="analysis/pr24_multitask_v4_full/chrono/${track}/${variant}/TSC${target_cycle}/seed${seed}"
mkdir -p "$out_dir"
python3 scripts/eval_p132_cv5.py --des "$des" --seed "$seed" --out_dir "$out_dir" >"${out_dir}/eval.log" 2>&1
if [ "$variant" = all4 ]; then
  python3 scripts/eval_pr24_multitask_aux.py --des "$des" --seed "$seed" --out_dir "$out_dir" >"${out_dir}/aux_eval.log" 2>&1
fi
