"""Audit and summarize the PR132 base/all4 CV5 screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v4_p132"
FOLDS = (1, 2, 3, 4)
TRACKS = ("raw", "smooth13")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []
    rows = []
    checked = 0
    for track in TRACKS:
        track_id = "RAW" if track == "raw" else "S13"
        data = ROOT / (
            "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv"
            if track == "raw"
            else "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv"
        )
        cv = ROOT / (
            "configs/cv5_folds_2026-10.json"
            if track == "raw"
            else "configs/cv5_folds_a0_smoothed13_2026-04.json"
        )
        labels = ROOT / f"analysis/pr24_multitask_extrema/v4_labels/{track}_cv5/event_labels_all_windows.csv"
        aggregate = {}
        for variant in ("base", "all4"):
            des = f"B26M-V4-P132-{'BASE' if variant == 'base' else 'ALL4'}-{track_id}"
            result_dirs = []
            configs = []
            for fold in FOLDS:
                result_dirs.extend(
                    sorted((ROOT / "results").glob(f"*_{des}_F{fold}_seed2021"))
                )
                configs.extend(
                    sorted(
                        (ROOT / "configs").glob(
                            f"{des}_mt*_F{fold}_seed2021_*.json"
                        )
                    )
                )
            if len(result_dirs) != 4 or len(configs) != 4:
                errors.append(f"{des}: results={len(result_dirs)} configs={len(configs)}")
                continue
            for result_dir in result_dirs:
                meta = json.loads((result_dir / "cv_window_meta.json").read_text(encoding="utf-8"))
                if int(meta["pred_len"]) != 132 or int(meta["fold"]) not in FOLDS:
                    errors.append(f"{result_dir.name}: pred_len/fold mismatch")
                checked += 1
            for config_path in configs:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if config["data_sha256"] != sha256(data):
                    errors.append(f"{config_path.name}: data hash mismatch")
                if config["cv_sha256"] != sha256(cv):
                    errors.append(f"{config_path.name}: cv hash mismatch")
                if config["event_labels_sha256"] != sha256(labels):
                    errors.append(f"{config_path.name}: label hash mismatch")
            aggregate[variant] = json.loads(
                (OUT / track / variant / "cv5_aggregate.json").read_text(encoding="utf-8")
            )
        if set(aggregate) != {"base", "all4"}:
            continue
        base = aggregate["base"]
        all4 = aggregate["all4"]
        rows.append(
            {
                "track": track,
                "base_full_MAE": base["full_MAE"]["mean"],
                "all4_full_MAE": all4["full_MAE"]["mean"],
                "full_delta_pct": (all4["full_MAE"]["mean"] / base["full_MAE"]["mean"] - 1) * 100,
                "base_cycle_MAE": base["cycle_MAE"]["mean"],
                "all4_cycle_MAE": all4["cycle_MAE"]["mean"],
                "cycle_delta_pct": (all4["cycle_MAE"]["mean"] / base["cycle_MAE"]["mean"] - 1) * 100,
                "base_peak_amp": base["peak_abs_amp"]["mean"],
                "all4_peak_amp": all4["peak_abs_amp"]["mean"],
                "base_peak_time": base["peak_abs_time"]["mean"],
                "all4_peak_time": all4["peak_abs_time"]["mean"],
                "base_trough_amp": base["trough_abs_amp"]["mean"],
                "all4_trough_amp": all4["trough_abs_amp"]["mean"],
                "base_trough_time": base["trough_abs_time"]["mean"],
                "all4_trough_time": all4["trough_abs_time"]["mean"],
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "comparison_summary.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 16,
        "checked_runs": checked,
        "default_configuration": "not_selected",
        "conclusion": "mixed_screen_requires_five_seed_expansion",
        "errors": errors,
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
