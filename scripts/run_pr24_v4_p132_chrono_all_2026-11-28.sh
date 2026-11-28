#!/usr/bin/env bash
set -euo pipefail

cd /output/PR24-MULTITASK-EXTREMA
for track in raw smooth13; do
  for variant in base all4; do
    for target_cycle in 21 22 24; do
      for seed in 2019 2020 2021 2022 2023; do
        printf '%s %s %s %s\n' "$track" "$variant" "$target_cycle" "$seed"
      done
    done
  done
done | xargs -n 4 -P 4 bash scripts/run_pr24_v4_p132_chrono_job_2026-11-28.sh
