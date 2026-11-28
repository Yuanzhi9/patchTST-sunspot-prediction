#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
  printf 'usage: %s <raw|smooth13> <21|22|24> <base|all4> <seed>\n' "$0" >&2
  exit 2
fi

track="$1"
target_cycle="$2"
variant="$3"
seed="$4"
cd /output/PR24-MULTITASK-EXTREMA
export PYTHONPATH="$PWD/PatchTST_supervised"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [ "$track" = "raw" ]; then
  data="sunspot_with_cycle_monthly_2026-10.csv"
  labels="analysis/pr24_multitask_extrema/v0_labels/raw_target_SC${target_cycle}/event_labels_all_windows.csv"
  track_id="RAW"
else
  data="sunspot_with_cycle_smoothed13_2026-04.csv"
  labels="analysis/pr24_multitask_extrema/v0_labels/smooth13_target_SC${target_cycle}/event_labels_all_windows.csv"
  track_id="S13"
fi
cv="configs/chrono_target_SC${target_cycle}_${track}.json"

if [ "$variant" = "base" ]; then
  mode="none"
  weight="0"
  des="B26M-V0-BASE-${track_id}-TSC${target_cycle}"
else
  mode="all4"
  weight="0.1"
  des="B26M-V0-ALL4-${track_id}-TSC${target_cycle}"
fi
marker="${des}_F1_seed${seed}"
log="logs/pr24_multitask_v0/${des}_seed${seed}.log"
mkdir -p logs/pr24_multitask_v0

mapfile -t result_dirs < <(
  find results -maxdepth 1 -type d -name "*_${marker}" -print | sort
)
if [ "${#result_dirs[@]}" -gt 1 ]; then
  printf 'ambiguous result directories for %s: %s\n' \
    "$marker" "${result_dirs[*]}" >&2
  exit 1
fi
if [ "${#result_dirs[@]}" -eq 0 ] || [ ! -f "${result_dirs[0]}/pred.npy" ]; then
  PYTHONPATH="$PWD/PatchTST_supervised" python3 -u run_cv5_multitask.py \
    --cv_fold 1 \
    --seq_len 132 --pred_len 24 --patch_len 36 --stride 18 \
    --d_model 128 --n_heads 8 --e_layers 2 --d_ff 2048 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0.0 \
    --batch_size 32 --learning_rate 0.0003 --train_epochs 50 \
    --patience 100 --random_seed "$seed" \
    --mt_mode "$mode" --mt_aux_weight "$weight" --mt_weighting fixed \
    --event_target_kind "$track" \
    --event_labels "$labels" --cv_file "$cv" --data_path "$data" \
    --des "$des" --use_gpu 1 \
    >>"$log" 2>&1
fi

mapfile -t result_dirs < <(
  find results -maxdepth 1 -type d -name "*_${marker}" -print | sort
)
if [ "${#result_dirs[@]}" -ne 1 ]; then
  printf 'expected one result for %s, found %s\n' "$marker" "${#result_dirs[@]}" >&2
  exit 1
fi
result_dir="${result_dirs[0]}"

mapfile -t config_files < <(
  find configs -maxdepth 1 -type f \
    -name "${des}_mt${mode}_F1_seed${seed}_*.json" -print | sort
)
if [ "${#config_files[@]}" -ne 1 ]; then
  printf 'expected one config for %s, found %s\n' "$marker" "${#config_files[@]}" >&2
  exit 1
fi

out_dir="analysis/pr24_multitask_v0_chrono/${track}/TSC${target_cycle}/${variant}_seed${seed}"
mkdir -p "$out_dir"
data_path="PatchTST_supervised/dataset/${data}"
python3 - "$result_dir" "${config_files[0]}" "$cv" "$labels" "$data_path" \
  "$track" "$mode" "$weight" "$seed" "$out_dir/run_audit.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

result_dir, config_path, cv_path, labels, data, track, mode, weight, seed, out_path = (
    sys.argv[1:]
)
meta = json.loads((Path(result_dir) / "cv_window_meta.json").read_text(encoding="utf-8"))
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
spec = json.loads(Path(cv_path).read_text(encoding="utf-8"))
params = config["params"]

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

checks = {
    "setting_matches_config": meta["setting"] == config["setting"],
    "outer_val_matches_config": all(
        meta["fold_spec"]["outer_val"][key] == spec["folds"][0]["outer_val"][key]
        for key in ("start", "end", "start_date", "end_date")
    ),
    "target_cycle_matches": spec["target_cycle"] == int(
        Path(cv_path).stem.split("_SC")[-1].split("_")[0]
    ),
    "event_target_kind_matches": meta["event_target_kind"] == track,
    "mt_mode_matches": meta["mt_mode"] == mode and params["mt_mode"] == mode,
    "mt_weighting_matches": meta["mt_weighting"] == params["mt_weighting"] == "fixed",
    "mt_weight_matches": abs(meta["mt_aux_weight"] - float(weight)) < 1e-12
    and abs(params["mt_aux_weight"] - float(weight)) < 1e-12,
    "seed_matches": int(params["random_seed"]) == int(seed),
    "cv_file_matches": params["cv_file"] == cv_path,
    "labels_match": params["event_labels"] == labels,
    "data_file_matches": Path(config["data_file"]).name == Path(data).name,
    "cv_hash_matches": config["cv_sha256"] == sha256(cv_path),
    "labels_hash_matches": config["event_labels_sha256"] == sha256(labels),
    "data_hash_matches": config["data_sha256"] == sha256(data),
}
payload = {
    "status": "PASS" if all(checks.values()) else "FAIL",
    "result_dir": result_dir,
    "config": config_path,
    "checks": checks,
}
Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
if not all(checks.values()):
    failed = [name for name, passed in checks.items() if not passed]
    raise SystemExit(f"run audit failed: {failed}")
PY

python3 scripts/eval_cv5.py \
  --des "$des" \
  --seed "$seed" \
  --out_dir "$out_dir" \
  >"${out_dir}/eval.log" 2>&1
python3 scripts/stitch_p24_update_curve.py \
  --result_dir "$result_dir" \
  --out_csv "${out_dir}/p24_update_curve.csv" \
  >"${out_dir}/stitch.log" 2>&1
python3 scripts/rollout_p24_multitask_cycle.py \
  --result_dir "$result_dir" \
  --data_csv "PatchTST_supervised/dataset/${data}" \
  --horizon 132 \
  --block_size 24 \
  --out_csv "${out_dir}/p24_recursive_curve.csv" \
  --blocks_csv "${out_dir}/p24_recursive_blocks.csv" \
  >"${out_dir}/rollout.log" 2>&1

extra=()
if [ "$track" = "smooth13" ]; then
  extra+=(--already_smoothed)
fi
python3 scripts/eval_cycle_extrema.py \
  --curve "${out_dir}/p24_update_curve.csv" \
  --out "${out_dir}/update_extrema.json" \
  "${extra[@]}" \
  >"${out_dir}/update_extrema.log" 2>&1
python3 scripts/eval_cycle_extrema.py \
  --curve "${out_dir}/p24_recursive_curve.csv" \
  --out "${out_dir}/recursive_extrema.json" \
  "${extra[@]}" \
  >"${out_dir}/recursive_extrema.log" 2>&1

if [ "$variant" = "all4" ]; then
  python3 scripts/eval_pr24_multitask_aux.py \
    --des "$des" \
    --seed "$seed" \
    --out_dir "$out_dir" \
    >"${out_dir}/aux_eval.log" 2>&1
fi
