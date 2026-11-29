#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then printf 'usage: %s <track> <target> <seed>\n' "$0" >&2; exit 2; fi
track="$1"; target="$2"; seed="$3"
cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
if [ "$track" = raw ]; then tid=RAW; data=sunspot_with_cycle_monthly_2026-10.csv; else tid=S13; data=sunspot_with_cycle_smoothed13_2026-04.csv; fi
labels="analysis/pr24_multitask_extrema/v0_labels/${track}_target_SC${target}/event_labels_all_windows.csv"
cv="configs/chrono_target_SC${target}_${track}.json"
des="B26M-STAGE1-${tid}-TSC${target}"
marker="${des}_F1_seed${seed}"
mapfile -t dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#dirs[@]}" -gt 1 ]; then printf 'ambiguous result\n' >&2; exit 1; fi
if [ "${#dirs[@]}" -eq 0 ]; then
  python3 -u run_stage1_event.py \
    --cv_fold 1 --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 --patience 100 \
    --random_seed "$seed" --stage1_head_hidden 64 --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" \
    --des "$des" --use_gpu 1 \
    >>"logs/pr24_stage1_full/${track}_TSC${target}_seed${seed}.log" 2>&1
fi
mapfile -t dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#dirs[@]}" -ne 1 ]; then printf 'expected one result\n' >&2; exit 1; fi
out="analysis/pr24_stage1_full/chrono/${track}/TSC${target}/seed${seed}"
mkdir -p "$out"
python3 scripts/eval_stage1_events.py --des "$des" --seed "$seed" --track "$track" --out_dir "$out" >"${out}/eval.log" 2>&1
