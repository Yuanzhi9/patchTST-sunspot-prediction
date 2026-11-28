"""Summarize and audit the full PR132 base/all4 CV5 and chrono matrix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v4_full"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
TRACKS = ("raw", "smooth13")
VARIANTS = ("base", "all4")


def main() -> None:
    errors: list[str] = []
    cv5_rows = []
    chrono_rows = []
    cv5_result_count = 0
    chrono_result_count = 0
    for track in TRACKS:
        track_id = "RAW" if track == "raw" else "S13"
        for variant in VARIANTS:
            label = "BASE" if variant == "base" else "ALL4"
            des = f"B26M-V4-P132-{label}-{track_id}"
            for seed in SEEDS:
                result_dirs = sorted((ROOT / "results").glob(f"*_{des}_F*_seed{seed}"))
                configs = sorted((ROOT / "configs").glob(f"{des}_mt*_F*_seed{seed}_*.json"))
                if len(result_dirs) != 5 or len(configs) != 5:
                    errors.append(f"{des} seed{seed}: results={len(result_dirs)} configs={len(configs)}")
                    continue
                cv5_result_count += len(result_dirs)
                aggregate = json.loads(
                    (OUT / f"cv5/{track}/{variant}/seed{seed}/cv5_aggregate.json").read_text(
                        encoding="utf-8"
                    )
                )
                cv5_rows.append(
                    {
                        "track": track,
                        "variant": variant,
                        "seed": seed,
                        "full_MAE": aggregate["full_MAE"]["mean"],
                        "direct_cycle_MAE": aggregate["cycle_MAE"]["mean"],
                        "peak_amp": aggregate["peak_abs_amp"]["mean"],
                        "peak_time": aggregate["peak_abs_time"]["mean"],
                        "trough_amp": aggregate["trough_abs_amp"]["mean"],
                        "trough_time": aggregate["trough_abs_time"]["mean"],
                    }
                )
        for variant in VARIANTS:
            label = "BASE" if variant == "base" else "ALL4"
            for target in TARGETS:
                des = f"B26M-V4-P132-{label}-{track_id}-TSC{target}"
                for seed in SEEDS:
                    result_dirs = sorted((ROOT / "results").glob(f"*_{des}_F1_seed{seed}"))
                    configs = sorted((ROOT / "configs").glob(f"{des}_mt*_F1_seed{seed}_*.json"))
                    if len(result_dirs) != 1 or len(configs) != 1:
                        errors.append(f"{des} seed{seed}: results={len(result_dirs)} configs={len(configs)}")
                        continue
                    chrono_result_count += 1
                    aggregate = json.loads(
                        (
                            OUT
                            / f"chrono/{track}/{variant}/TSC{target}/seed{seed}/cv5_aggregate.json"
                        ).read_text(encoding="utf-8")
                    )
                    chrono_rows.append(
                        {
                            "track": track,
                            "variant": variant,
                            "target_cycle": target,
                            "seed": seed,
                            "direct_cycle_MAE": aggregate["cycle_MAE"]["mean"],
                            "full_MAE": aggregate["full_MAE"]["mean"],
                            "peak_amp": aggregate["peak_abs_amp"]["mean"],
                            "peak_time": aggregate["peak_abs_time"]["mean"],
                            "trough_amp": aggregate["trough_abs_amp"]["mean"],
                            "trough_time": aggregate["trough_abs_time"]["mean"],
                        }
                    )
    cv5_detail = pd.DataFrame(cv5_rows)
    cv5_detail.to_csv(OUT / "cv5_seed_detail.csv", index=False)
    cv5_summary = cv5_detail.groupby(["track", "variant"], as_index=False).agg(
        seeds=("seed", "nunique"),
        full_MAE_mean=("full_MAE", "mean"),
        direct_cycle_MAE_mean=("direct_cycle_MAE", "mean"),
        peak_amp_mean=("peak_amp", "mean"),
        peak_time_mean=("peak_time", "mean"),
        trough_amp_mean=("trough_amp", "mean"),
        trough_time_mean=("trough_time", "mean"),
    )
    cv5_summary.to_csv(OUT / "cv5_aggregate_comparison.csv", index=False)
    cv5_pivot = cv5_detail.pivot_table(
        index=["track", "seed"], columns="variant", values=["full_MAE", "direct_cycle_MAE"]
    )
    wins_rows = []
    for (metric, variant), values in cv5_pivot.items():
        if variant != "all4":
            continue
        base = cv5_pivot[(metric, "base")]
        wins_rows.append(
            {
                "metric": metric,
                "all4_improved_seeds": int((values < base).sum()),
                "pairs": int(values.notna().sum()),
            }
        )
    pd.DataFrame(wins_rows).to_csv(OUT / "cv5_seed_wins.csv", index=False)

    chrono_detail = pd.DataFrame(chrono_rows)
    chrono_detail.to_csv(OUT / "chrono_seed_detail.csv", index=False)
    chrono_summary = chrono_detail.groupby(
        ["track", "variant", "target_cycle"], as_index=False
    ).agg(
        seeds=("seed", "nunique"),
        direct_cycle_MAE_mean=("direct_cycle_MAE", "mean"),
        full_MAE_mean=("full_MAE", "mean"),
        peak_amp_mean=("peak_amp", "mean"),
        peak_time_mean=("peak_time", "mean"),
        trough_amp_mean=("trough_amp", "mean"),
        trough_time_mean=("trough_time", "mean"),
    )
    chrono_summary.to_csv(OUT / "chrono_aggregate_comparison.csv", index=False)
    comparisons = []
    for (track, target), group in chrono_summary.groupby(["track", "target_cycle"]):
        indexed = group.set_index("variant")
        if not {"base", "all4"}.issubset(indexed.index):
            continue
        comparisons.append(
            {
                "track": track,
                "target_cycle": target,
                "base_cycle_MAE": indexed.loc["base", "direct_cycle_MAE_mean"],
                "all4_cycle_MAE": indexed.loc["all4", "direct_cycle_MAE_mean"],
                "cycle_delta_pct": (
                    indexed.loc["all4", "direct_cycle_MAE_mean"]
                    / indexed.loc["base", "direct_cycle_MAE_mean"]
                    - 1
                )
                * 100,
                "base_peak_amp": indexed.loc["base", "peak_amp_mean"],
                "all4_peak_amp": indexed.loc["all4", "peak_amp_mean"],
                "base_peak_time": indexed.loc["base", "peak_time_mean"],
                "all4_peak_time": indexed.loc["all4", "peak_time_mean"],
            }
        )
    pd.DataFrame(comparisons).to_csv(OUT / "chrono_all4_vs_base.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "cv5_expected_runs": 100,
        "cv5_result_dirs": cv5_result_count,
        "chrono_expected_runs": 60,
        "chrono_result_dirs": chrono_result_count,
        "default_configuration": "not_selected",
        "figures_png": len(list((OUT / "figures").glob("*.png"))),
        "figures_pdf": len(list((OUT / "figures").glob("*.pdf"))),
        "errors": errors,
    }
    if payload["figures_png"] != 6 or payload["figures_pdf"] != 6:
        errors.append("expected six PNG and six PDF PR132 figures")
        payload["status"] = "FAIL"
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(cv5_summary.to_string(index=False))
    print(pd.DataFrame(wins_rows).to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
