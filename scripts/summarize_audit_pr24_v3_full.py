"""Summarize and audit the exploratory five-seed MLP-256 topology expansion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v3_full"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
TRACKS = ("raw", "smooth13")
HEAD_HIDDEN = 256


def main() -> None:
    errors: list[str] = []
    cv5_rows = []
    chrono_rows = []
    cv5_results = []
    chrono_results = []

    for track in TRACKS:
        des = f"B26M-V3-MLP256-{'RAW' if track == 'raw' else 'S13'}"
        for seed in SEEDS:
            result_dirs = sorted((ROOT / "results").glob(f"*_{des}_F*_seed{seed}"))
            configs = sorted((ROOT / "configs").glob(f"{des}_mtall4_F*_seed{seed}_*.json"))
            if len(result_dirs) != 5 or len(configs) != 5:
                errors.append(f"{des} seed{seed}: results={len(result_dirs)} configs={len(configs)}")
                continue
            cv5_results.extend(result_dirs)
            aggregate = json.loads(
                (OUT / f"cv5/{track}/seed{seed}/cv5_aggregate.json").read_text(
                    encoding="utf-8"
                )
            )
            baseline = json.loads(
                (
                    ROOT
                    / f"analysis/pr24_multitask_v0_cv5/{track}/seed{seed}/cv5_aggregate.json"
                ).read_text(encoding="utf-8")
            )
            cv5_rows.append(
                {
                    "track": track,
                    "seed": seed,
                    "baseline_full_MAE": baseline["full_MAE_mean"],
                    "candidate_full_MAE": aggregate["full_MAE_mean"],
                    "full_delta_pct": (aggregate["full_MAE_mean"] / baseline["full_MAE_mean"] - 1) * 100,
                    "baseline_block24_MAE": baseline["block24_MAE_mean"],
                    "candidate_block24_MAE": aggregate["block24_MAE_mean"],
                    "block24_delta_pct": (
                        aggregate["block24_MAE_mean"] / baseline["block24_MAE_mean"] - 1
                    ) * 100,
                }
            )

        for target in TARGETS:
            des = f"B26M-V3-MLP256-{'RAW' if track == 'raw' else 'S13'}-TSC{target}"
            for seed in SEEDS:
                result_dirs = sorted((ROOT / "results").glob(f"*_{des}_F1_seed{seed}"))
                configs = sorted((ROOT / "configs").glob(f"{des}_mtall4_F1_seed{seed}_*.json"))
                if len(result_dirs) != 1 or len(configs) != 1:
                    errors.append(f"{des} seed{seed}: results={len(result_dirs)} configs={len(configs)}")
                    continue
                chrono_results.append(result_dirs[0])
                for method in ("update", "recursive"):
                    path = (
                        OUT
                        / f"chrono/{track}/TSC{target}/seed{seed}/{method}_extrema.json"
                    )
                    baseline_path = (
                        ROOT
                        / f"analysis/pr24_multitask_v0_chrono/{track}/TSC{target}/all4_seed{seed}/{method}_extrema.json"
                    )
                    candidate = json.loads(path.read_text(encoding="utf-8"))
                    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                    chrono_rows.append(
                        {
                            "track": track,
                            "target_cycle": target,
                            "seed": seed,
                            "method": method,
                            "baseline_curve_MAE": baseline["raw_metrics"]["mae"],
                            "candidate_curve_MAE": candidate["raw_metrics"]["mae"],
                            "curve_delta_pct": (
                                candidate["raw_metrics"]["mae"]
                                / baseline["raw_metrics"]["mae"]
                                - 1
                            )
                            * 100,
                            "baseline_peak_amp_error": baseline["smoothed"]["peak"]["amplitude_error"],
                            "candidate_peak_amp_error": candidate["smoothed"]["peak"]["amplitude_error"],
                            "baseline_peak_abs_time": abs(baseline["smoothed"]["peak"]["time_error_months"]),
                            "candidate_peak_abs_time": abs(candidate["smoothed"]["peak"]["time_error_months"]),
                        }
                    )

    cv5_detail = pd.DataFrame(cv5_rows)
    cv5_detail.to_csv(OUT / "cv5_seed_comparison.csv", index=False)
    cv5_summary = (
        cv5_detail.groupby("track", as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            baseline_full_mean=("baseline_full_MAE", "mean"),
            candidate_full_mean=("candidate_full_MAE", "mean"),
            baseline_block24_mean=("baseline_block24_MAE", "mean"),
            candidate_block24_mean=("candidate_block24_MAE", "mean"),
            full_improved_seeds=("full_delta_pct", lambda values: int((values < 0).sum())),
            block24_improved_seeds=("block24_delta_pct", lambda values: int((values < 0).sum())),
        )
    )
    cv5_summary.to_csv(OUT / "cv5_aggregate_comparison.csv", index=False)

    chrono_detail = pd.DataFrame(chrono_rows)
    chrono_detail.to_csv(OUT / "chrono_seed_detail.csv", index=False)
    chrono_summary = (
        chrono_detail.groupby(["track", "target_cycle", "method"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            baseline_curve_MAE=("baseline_curve_MAE", "mean"),
            candidate_curve_MAE=("candidate_curve_MAE", "mean"),
            curve_delta_pct=("curve_delta_pct", "mean"),
            baseline_peak_amp_error=("baseline_peak_amp_error", lambda values: np.mean(np.abs(values))),
            candidate_peak_amp_error=("candidate_peak_amp_error", lambda values: np.mean(np.abs(values))),
            baseline_peak_time=("baseline_peak_abs_time", "mean"),
            candidate_peak_time=("candidate_peak_abs_time", "mean"),
        )
    )
    chrono_summary.to_csv(OUT / "chrono_aggregate_comparison.csv", index=False)

    payload = {
        "status": "PASS" if not errors else "FAIL",
        "cv5_expected_runs": 50,
        "cv5_result_dirs": len(cv5_results),
        "chrono_expected_runs": 30,
        "chrono_result_dirs": len(chrono_results),
        "head_hidden": HEAD_HIDDEN,
        "default_configuration": "not_selected",
        "label": "exploratory beyond original cross-track gate",
        "figures_png": len(list((OUT / "figures").glob("*.png"))),
        "figures_pdf": len(list((OUT / "figures").glob("*.pdf"))),
        "errors": errors,
    }
    if payload["figures_png"] != 12 or payload["figures_pdf"] != 12:
        errors.append("expected 12 PNG and 12 PDF curve figures")
        payload["status"] = "FAIL"
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(cv5_summary.to_string(index=False))
    print(chrono_summary.to_string(index=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
