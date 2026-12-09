#!/usr/bin/env bash
set -euo pipefail

workers="${1:-5}"
epochs="${2:-50}"
root="${3:-/output/PR24-MULTITASK-EXTREMA/analysis/GATE_SEED_STABILITY_2026-12-09/train}"

cd /output/PR24-MULTITASK-EXTREMA
export STABILITY_EPOCHS="$epochs"
export STABILITY_ROOT="$root"

{
  for track in raw smooth13; do
    for cycle in 24 25; do
      for seed in 2024 2025 2026 2027 2028; do
        printf 'SC2425 %s %s %s\n' "$track" "$cycle" "$seed"
      done
    done
  done
  for track in raw smooth13; do
    for seed in 2024 2025 2026 2027 2028; do
      printf 'SC26 %s ignore %s\n' "$track" "$seed"
    done
  done
} | xargs -n 4 -P "$workers" bash -c '
  protocol="$1"
  track="$2"
  cycle="$3"
  seed="$4"
  if [ "$protocol" = "SC2425" ]; then
    bash scripts/run_sc2425_valfreeze_job_2026-12-08.sh \
      "$track" "$cycle" all4 "$seed" "$STABILITY_EPOCHS" "$STABILITY_ROOT"
  else
    bash scripts/run_sc26_deployfreeze_job_2026-12-08.sh \
      "$track" all4 "$seed" "$STABILITY_EPOCHS" "$STABILITY_ROOT"
  fi
' _
