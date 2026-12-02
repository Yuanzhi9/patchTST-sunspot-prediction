#!/usr/bin/env bash
set -euo pipefail

root=/output/PR24-MULTITASK-EXTREMA
out="${root}/sc26_ab_2026-12-02"
data="${root}/PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv"

mkdir -p \
  "${out}/checkpoints" \
  "${out}/configs" \
  "${out}/logs" \
  "${out}/v0" \
  "${out}/r1b" \
  "${out}/curves" \
  "${out}/figures"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

run_v0() {
  local seed="$1"
  python3 -u "${root}/scripts/train_forecast_pr24_multitask_final.py" \
    --seed "${seed}" \
    --track raw \
    --variant all4 \
    --data_csv "${data}" \
    --out_dir "${out}/v0" \
    --checkpoint_root "${out}/checkpoints" \
    --config_root "${out}/configs" \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 3e-4 \
    --horizon 168 \
    --block_size 24 \
    --mt_head_hidden 0 \
    --experiment_tag SC26-AB-V0-RAW \
    >"${out}/logs/v0_seed${seed}.log" 2>&1
  test -s "${out}/v0/forecast_seed${seed}.csv"
}

export root out data
export -f run_v0

printf '%s\n' 2019 2020 2021 2022 2023 \
  | xargs -n 1 -P 5 bash -c 'run_v0 "$1"' _

SC26_AB_ROOT="${out}" python3 -u \
  "${root}/scripts/build_sc26_ab_2026-12-02.py" \
  >"${out}/logs/build.log" 2>&1
