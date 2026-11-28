#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  printf 'usage: %s <raw|smooth13> <target_cycle> <seed>\n' "$0" >&2
  exit 2
fi

track="$1"
target_cycle="$2"
seed="$3"
cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [ "$track" = raw ]; then
  data=sunspot_with_cycle_monthly_2026-10.csv
  track_id=RAW
else
  data=sunspot_with_cycle_smoothed13_2026-04.csv
  track_id=S13
fi
labels="analysis/pr24_multitask_extrema/v0_labels/${track}_target_SC${target_cycle}/event_labels_all_windows.csv"
cv="configs/chrono_target_SC${target_cycle}_${track}.json"
des="B26M-V3-MLP256-${track_id}-TSC${target_cycle}"
marker="${des}_F1_seed${seed}"
log="logs/pr24_multitask_v3_full/${track}_TSC${target_cycle}_seed${seed}.log"

mapfile -t result_dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#result_dirs[@]}" -gt 1 ]; then
  printf 'ambiguous result directories for %s\n' "$marker" >&2
  exit 1
fi
if [ "${#result_dirs[@]}" -eq 0 ]; then
  python3 -u run_cv5_multitask.py \
    --cv_fold 1 --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 \
    --patience 100 --random_seed "$seed" \
    --mt_mode all4 --mt_aux_weight 0.1 --mt_weighting fixed \
    --mt_consistency_weight 0 --mt_head_hidden 256 \
    --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" \
    --des "$des" --use_gpu 1 \
    >>"$log" 2>&1
fi

mapfile -t result_dirs < <(find results -maxdepth 1 -type d -name "*_${marker}" -print | sort)
if [ "${#result_dirs[@]}" -ne 1 ]; then
  printf 'expected one result for %s, found %s\n' "$marker" "${#result_dirs[@]}" >&2
  exit 1
fi
result_dir="${result_dirs[0]}"
mapfile -t configs < <(find configs -maxdepth 1 -type f -name "${des}_mtall4_F1_seed${seed}_*.json" -print | sort)
if [ "${#configs[@]}" -ne 1 ]; then
  printf 'expected one config for %s, found %s\n' "$marker" "${#configs[@]}" >&2
  exit 1
fi

out_dir="analysis/pr24_multitask_v3_full/chrono/${track}/TSC${target_cycle}/seed${seed}"
mkdir -p "$out_dir"
python3 - "$result_dir" "${configs[0]}" "$cv" "$labels" "$out_dir/run_audit.json" <<'PY'
import json
import sys
from pathlib import Path

result_dir, config_path, cv_path, labels_path, out_path = sys.argv[1:]
meta = json.loads((Path(result_dir) / "cv_window_meta.json").read_text(encoding="utf-8"))
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
spec = json.loads(Path(cv_path).read_text(encoding="utf-8"))
checks = {
    "setting": meta["setting"] == config["setting"],
    "outer": all(
        meta["fold_spec"]["outer_val"][key] == spec["folds"][0]["outer_val"][key]
        for key in ("start", "end", "start_date", "end_date")
    ),
    "head_hidden": int(meta["mt_head_hidden"]) == 256,
    "target_kind": meta["event_target_kind"] == config["params"]["event_target_kind"],
    "labels": config["params"]["event_labels"] == labels_path,
}
Path(out_path).write_text(json.dumps({"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}, indent=2) + "\n", encoding="utf-8")
if not all(checks.values()):
    raise SystemExit(f"audit failed: {checks}")
PY

python3 scripts/eval_cv5.py --des "$des" --seed "$seed" --out_dir "$out_dir" >"${out_dir}/eval.log" 2>&1
python3 scripts/stitch_p24_update_curve.py --result_dir "$result_dir" --out_csv "${out_dir}/p24_update_curve.csv" >"${out_dir}/stitch.log" 2>&1
python3 scripts/rollout_p24_multitask_cycle.py \
  --result_dir "$result_dir" \
  --data_csv "PatchTST_supervised/dataset/${data}" \
  --horizon 132 --block_size 24 \
  --out_csv "${out_dir}/p24_recursive_curve.csv" \
  --blocks_csv "${out_dir}/p24_recursive_blocks.csv" \
  >"${out_dir}/rollout.log" 2>&1

extra=()
if [ "$track" = smooth13 ]; then extra+=(--already_smoothed); fi
python3 scripts/eval_cycle_extrema.py --curve "${out_dir}/p24_update_curve.csv" --out "${out_dir}/update_extrema.json" "${extra[@]}" >"${out_dir}/update_extrema.log" 2>&1
python3 scripts/eval_cycle_extrema.py --curve "${out_dir}/p24_recursive_curve.csv" --out "${out_dir}/recursive_extrema.json" "${extra[@]}" >"${out_dir}/recursive_extrema.log" 2>&1
python3 scripts/eval_pr24_multitask_aux.py --des "$des" --seed "$seed" --out_dir "$out_dir" >"${out_dir}/aux_eval.log" 2>&1
