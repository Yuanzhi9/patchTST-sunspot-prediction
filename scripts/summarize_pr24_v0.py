"""Summarize PR24 V0 CV5 and target-cycle holdout experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGET_CYCLES = (21, 22, 24)


def cv5_summary() -> None:
    out = ROOT / "analysis/pr24_multitask_v0_cv5"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for track, baseline_pattern in (
        ("raw", "B26M-F-P36-SEED{seed}_seed{seed}"),
        ("smooth13", "B26M-A0SMOOTH13-1749-2026-04_seed{seed}"),
    ):
        for seed in SEEDS:
            candidate_path = out / track / f"seed{seed}" / "cv5_aggregate.json"
            baseline_path = ROOT / "analysis" / baseline_pattern.format(seed=seed) / "cv5_aggregate.json"
            if not candidate_path.exists() or not baseline_path.exists():
                continue
            candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "track": track,
                    "seed": seed,
                    "baseline_full_MAE": baseline["full_MAE_mean"],
                    "baseline_block24_MAE": baseline["block24_MAE_mean"],
                    "all4_full_MAE": candidate["full_MAE_mean"],
                    "all4_block24_MAE": candidate["block24_MAE_mean"],
                    "full_delta_pct": (
                        candidate["full_MAE_mean"] / baseline["full_MAE_mean"] - 1
                    )
                    * 100,
                    "block24_delta_pct": (
                        candidate["block24_MAE_mean"]
                        / baseline["block24_MAE_mean"]
                        - 1
                    )
                    * 100,
                }
            )
    detail = pd.DataFrame(rows)
    detail.to_csv(out / "cv5_seed_comparison.csv", index=False)

    aggregate = []
    for track, group in detail.groupby("track"):
        aggregate.append(
            {
                "track": track,
                "seeds": int(len(group)),
                "baseline_full_mean": float(group["baseline_full_MAE"].mean()),
                "all4_full_mean": float(group["all4_full_MAE"].mean()),
                "baseline_block24_mean": float(group["baseline_block24_MAE"].mean()),
                "all4_block24_mean": float(group["all4_block24_MAE"].mean()),
                "full_improved_seeds": int((group["full_delta_pct"] < 0).sum()),
                "block24_improved_seeds": int((group["block24_delta_pct"] < 0).sum()),
            }
        )
    aggregate = pd.DataFrame(aggregate)
    aggregate.to_csv(out / "cv5_aggregate_comparison.csv", index=False)
    print(detail.to_string(index=False))
    print(aggregate.to_string(index=False))


def chrono_summary() -> None:
    base = ROOT / "analysis/pr24_multitask_v0_chrono"
    rows = []
    for track in ("raw", "smooth13"):
        for target_cycle in TARGET_CYCLES:
            for variant in ("base", "all4"):
                for seed in SEEDS:
                    folder = base / track / f"TSC{target_cycle}" / f"{variant}_seed{seed}"
                    for method, filename in (
                        ("update", "update_extrema.json"),
                        ("recursive", "recursive_extrema.json"),
                    ):
                        path = folder / filename
                        if not path.exists():
                            continue
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        peak = payload["smoothed"]["peak"]
                        trough = payload["smoothed"]["trough"]
                        raw = payload["raw_metrics"]
                        rows.append(
                            {
                                "track": track,
                                "target_cycle": target_cycle,
                                "variant": variant,
                                "seed": seed,
                                "method": method,
                                "curve_MAE": raw["mae"],
                                "peak_amplitude_error": peak["amplitude_error"],
                                "peak_abs_time_error": abs(peak["time_error_months"]),
                                "trough_amplitude_error": trough["amplitude_error"],
                                "trough_abs_time_error": abs(trough["time_error_months"]),
                                "amplitude_ratio": payload["smoothed"]["amplitude_ratio"],
                            }
                        )
    detail = pd.DataFrame(rows)
    detail.to_csv(base / "chrono_seed_detail.csv", index=False)
    numeric = [
        "curve_MAE",
        "peak_amplitude_error",
        "peak_abs_time_error",
        "trough_amplitude_error",
        "trough_abs_time_error",
        "amplitude_ratio",
    ]
    aggregate = (
        detail.groupby(["track", "target_cycle", "variant", "method"], as_index=False)
        .agg(
            **{f"{column}_mean": (column, "mean") for column in numeric},
            **{f"{column}_std": (column, "std") for column in numeric},
            seeds=("seed", "nunique"),
        )
        .sort_values(["track", "target_cycle", "variant", "method"])
    )
    aggregate.to_csv(base / "chrono_aggregate.csv", index=False)

    comparisons = []
    for keys, group in aggregate.groupby(["track", "target_cycle", "method"]):
        track, target_cycle, method = keys
        by_variant = group.set_index("variant")
        if not {"base", "all4"}.issubset(by_variant.index):
            continue
        comparisons.append(
            {
                "track": track,
                "target_cycle": target_cycle,
                "method": method,
                "base_curve_MAE": by_variant.loc["base", "curve_MAE_mean"],
                "all4_curve_MAE": by_variant.loc["all4", "curve_MAE_mean"],
                "curve_delta_pct": (
                    by_variant.loc["all4", "curve_MAE_mean"]
                    / by_variant.loc["base", "curve_MAE_mean"]
                    - 1
                )
                * 100,
                "base_peak_abs_time": by_variant.loc[
                    "base", "peak_abs_time_error_mean"
                ],
                "all4_peak_abs_time": by_variant.loc[
                    "all4", "peak_abs_time_error_mean"
                ],
                "base_peak_amp_error": by_variant.loc[
                    "base", "peak_amplitude_error_mean"
                ],
                "all4_peak_amp_error": by_variant.loc[
                    "all4", "peak_amplitude_error_mean"
                ],
            }
        )
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(base / "chrono_all4_vs_base.csv", index=False)
    print(aggregate.to_string(index=False))
    print(comparison.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--cv5-only", action="store_true")
    scope.add_argument("--chrono-only", action="store_true")
    args = parser.parse_args()
    if not args.chrono_only:
        cv5_summary()
    if not args.cv5_only:
        chrono_summary()


if __name__ == "__main__":
    main()
