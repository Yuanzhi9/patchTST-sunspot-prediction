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
des="B26M-V2-CW0050-${tid}-TSC${target}"
marker="${des}_F1_seed${seed}"
mapfile -t dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#dirs[@]}" -gt 1 ]; then printf 'ambiguous result\n' >&2; exit 1; fi
if [ "${#dirs[@]}" -eq 0 ]; then
  python3 -u run_cv5_multitask.py \
    --cv_fold 1 --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 --patience 100 \
    --random_seed "$seed" --mt_mode all4 --mt_aux_weight 0.1 --mt_weighting fixed \
    --mt_consistency_weight 0.05 --mt_head_hidden 0 --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" --des "$des" --use_gpu 1 \
    >>"logs/pr24_multitask_v2_full/${track}_TSC${target}_seed${seed}.log" 2>&1
fi
mapfile -t dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#dirs[@]}" -ne 1 ]; then printf 'expected one result\n' >&2; exit 1; fi
result_dir="${dirs[0]}"
out="analysis/pr24_multitask_v2_full/chrono/${track}/TSC${target}/seed${seed}"
mkdir -p "$out"
python3 scripts/eval_cv5.py --des "$des" --seed "$seed" --out_dir "$out" >"${out}/eval.log" 2>&1
python3 scripts/stitch_p24_update_curve.py --result_dir "$result_dir" --out_csv "${out}/p24_update_curve.csv" >"${out}/stitch.log" 2>&1
python3 scripts/rollout_p24_multitask_cycle.py --result_dir "$result_dir" --data_csv "PatchTST_supervised/dataset/${data}" --horizon 132 --block_size 24 --out_csv "${out}/p24_recursive_curve.csv" --blocks_csv "${out}/p24_recursive_blocks.csv" >"${out}/rollout.log" 2>&1
extra=(); if [ "$track" = smooth13 ]; then extra+=(--already_smoothed); fi
python3 scripts/eval_cycle_extrema.py --curve "${out}/p24_update_curve.csv" --out "${out}/update_extrema.json" "${extra[@]}" >"${out}/update_extrema.log" 2>&1
python3 scripts/eval_cycle_extrema.py --curve "${out}/p24_recursive_curve.csv" --out "${out}/recursive_extrema.json" "${extra[@]}" >"${out}/recursive_extrema.log" 2>&1
python3 scripts/eval_pr24_multitask_aux.py --des "$des" --seed "$seed" --out_dir "$out" >"${out}/aux_eval.log" 2>&1
