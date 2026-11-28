"""Summarize and audit the full V2 consistency expansion."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v2_full"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
TRACKS = ("raw", "smooth13")


def main() -> None:
    errors = []
    cv5_rows = []
    chrono_rows = []
    cv5_count = 0
    chrono_count = 0
    for track in TRACKS:
        tid = "RAW" if track == "raw" else "S13"
        des = f"B26M-V2-CW0050-{tid}"
        for seed in SEEDS:
            dirs = sorted((ROOT / "results").glob(f"*_{des}_F*_seed{seed}"))
            configs = sorted((ROOT / "configs").glob(f"{des}_mtall4_F*_seed{seed}_*.json"))
            if len(dirs) != 5 or len(configs) != 5:
                errors.append(f"{des} seed{seed}: results={len(dirs)} configs={len(configs)}")
                continue
            cv5_count += 5
            candidate = json.loads(
                (OUT / f"cv5/{track}/seed{seed}/cv5_aggregate.json").read_text(encoding="utf-8")
            )
            baseline = json.loads(
                (ROOT / f"analysis/pr24_multitask_v0_cv5/{track}/seed{seed}/cv5_aggregate.json").read_text(encoding="utf-8")
            )
            cv5_rows.append(
                {
                    "track": track,
                    "seed": seed,
                    "baseline_full": baseline["full_MAE_mean"],
                    "candidate_full": candidate["full_MAE_mean"],
                    "full_delta_pct": (candidate["full_MAE_mean"] / baseline["full_MAE_mean"] - 1) * 100,
                    "baseline_block24": baseline["block24_MAE_mean"],
                    "candidate_block24": candidate["block24_MAE_mean"],
                    "block24_delta_pct": (candidate["block24_MAE_mean"] / baseline["block24_MAE_mean"] - 1) * 100,
                }
            )
        for target in TARGETS:
            des = f"B26M-V2-CW0050-{tid}-TSC{target}"
            for seed in SEEDS:
                dirs = sorted((ROOT / "results").glob(f"*_{des}_F1_seed{seed}"))
                configs = sorted((ROOT / "configs").glob(f"{des}_mtall4_F1_seed{seed}_*.json"))
                if len(dirs) != 1 or len(configs) != 1:
                    errors.append(f"{des} seed{seed}: results={len(dirs)} configs={len(configs)}")
                    continue
                chrono_count += 1
                for method in ("update", "recursive"):
                    cand = json.loads(
                        (OUT / f"chrono/{track}/TSC{target}/seed{seed}/{method}_extrema.json").read_text(encoding="utf-8")
                    )
                    base = json.loads(
                        (ROOT / f"analysis/pr24_multitask_v0_chrono/{track}/TSC{target}/all4_seed{seed}/{method}_extrema.json").read_text(encoding="utf-8")
                    )
                    chrono_rows.append(
                        {
                            "track": track,
                            "target_cycle": target,
                            "seed": seed,
                            "method": method,
                            "baseline_mae": base["raw_metrics"]["mae"],
                            "candidate_mae": cand["raw_metrics"]["mae"],
                            "mae_delta_pct": (cand["raw_metrics"]["mae"] / base["raw_metrics"]["mae"] - 1) * 100,
                            "baseline_peak_time": abs(base["smoothed"]["peak"]["time_error_months"]),
                            "candidate_peak_time": abs(cand["smoothed"]["peak"]["time_error_months"]),
                            "baseline_peak_amp": abs(base["smoothed"]["peak"]["amplitude_error"]),
                            "candidate_peak_amp": abs(cand["smoothed"]["peak"]["amplitude_error"]),
                        }
                    )
    cv5_detail = pd.DataFrame(cv5_rows)
    cv5_detail.to_csv(OUT / "cv5_seed_comparison.csv", index=False)
    cv5_summary = cv5_detail.groupby("track", as_index=False).agg(
        seeds=("seed", "nunique"),
        baseline_full=("baseline_full", "mean"),
        candidate_full=("candidate_full", "mean"),
        baseline_block24=("baseline_block24", "mean"),
        candidate_block24=("candidate_block24", "mean"),
        full_improved_seeds=("full_delta_pct", lambda values: int((values < 0).sum())),
        block24_improved_seeds=("block24_delta_pct", lambda values: int((values < 0).sum())),
    )
    cv5_summary.to_csv(OUT / "cv5_aggregate_comparison.csv", index=False)
    chrono_detail = pd.DataFrame(chrono_rows)
    chrono_detail.to_csv(OUT / "chrono_seed_detail.csv", index=False)
    chrono_summary = chrono_detail.groupby(["track", "target_cycle", "method"], as_index=False).agg(
        seeds=("seed", "nunique"),
        baseline_mae=("baseline_mae", "mean"),
        candidate_mae=("candidate_mae", "mean"),
        mae_delta_pct=("mae_delta_pct", "mean"),
        baseline_peak_time=("baseline_peak_time", "mean"),
        candidate_peak_time=("candidate_peak_time", "mean"),
        baseline_peak_amp=("baseline_peak_amp", "mean"),
        candidate_peak_amp=("candidate_peak_amp", "mean"),
    )
    chrono_summary.to_csv(OUT / "chrono_aggregate_comparison.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "cv5_expected_runs": 50,
        "cv5_result_dirs": cv5_count,
        "chrono_expected_runs": 30,
        "chrono_result_dirs": chrono_count,
        "default_configuration": "not_selected",
        "figures_png": len(list((OUT / "figures").glob("*.png"))),
        "figures_pdf": len(list((OUT / "figures").glob("*.pdf"))),
        "errors": errors,
    }
    if payload["figures_png"] != 12 or payload["figures_pdf"] != 12:
        errors.append("expected 12 PNG and 12 PDF V2 figures")
        payload["status"] = "FAIL"
    (OUT / "audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(cv5_summary.to_string(index=False))
    print(chrono_summary.to_string(index=False))
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
