"""Audit PR24 V3 auxiliary-head topology screens."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v3_topology"
FOLDS = (1, 2, 3, 4)
SEED = 2021
CANDIDATES = {
    "B26M-V3-MLP128-RAW": ("raw", 128),
    "B26M-V3-MLP256-RAW": ("raw", 256),
    "B26M-V3-MLP256-S13": ("smooth13", 256),
}
BASELINES = {
    "raw": {
        "curve": ROOT / "analysis/pr24_multitask_v0_cv5/raw/seed2021/cv5_summary.csv",
        "aux": ROOT / "analysis/pr24_multitask_v0_cv5/raw/seed2021/aux_detail.csv",
        "amp_column": "next_peak_raw",
        "data": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
        "cv": ROOT / "configs/cv5_folds_2026-10.json",
        "labels": ROOT / "analysis/pr24_multitask_extrema/v0_labels/raw_cv5/event_labels_all_windows.csv",
    },
    "smooth13": {
        "curve": ROOT / "analysis/pr24_multitask_v0_cv5/smooth13/seed2021/cv5_summary.csv",
        "aux": ROOT / "analysis/pr24_multitask_v0_cv5/smooth13/seed2021/aux_detail.csv",
        "amp_column": "next_peak_smooth13",
        "data": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
        "cv": ROOT / "configs/cv5_folds_a0_smoothed13_2026-04.json",
        "labels": ROOT / "analysis/pr24_multitask_extrema/v0_labels/smooth13_cv5/event_labels_all_windows.csv",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []
    rows = []
    for des, (track, hidden) in CANDIDATES.items():
        result_dirs = []
        configs = []
        for fold in FOLDS:
            result_dirs.extend(
                sorted((ROOT / "results").glob(f"*_{des}_F{fold}_seed{SEED}"))
            )
            configs.extend(
                sorted(
                    (ROOT / "configs").glob(
                        f"{des}_mtall4_F{fold}_seed{SEED}_*.json"
                    )
                )
            )
        if len(result_dirs) != 4 or len(configs) != 4:
            errors.append(f"{des}: results={len(result_dirs)} configs={len(configs)}")
            continue
        for result_dir in result_dirs:
            meta = json.loads((result_dir / "cv_window_meta.json").read_text(encoding="utf-8"))
            if int(meta["fold"]) not in FOLDS or int(meta["mt_head_hidden"]) != hidden:
                errors.append(f"{result_dir.name}: fold/head-hidden mismatch")
        for config_path in configs:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            params = config["params"]
            if params["des"] != des or int(params["mt_head_hidden"]) != hidden:
                errors.append(f"{config_path.name}: config mismatch")
            baseline = BASELINES[track]
            if config["data_sha256"] != sha256(baseline["data"]):
                errors.append(f"{config_path.name}: data hash mismatch")
            if config["cv_sha256"] != sha256(baseline["cv"]):
                errors.append(f"{config_path.name}: cv hash mismatch")
            if config["event_labels_sha256"] != sha256(baseline["labels"]):
                errors.append(f"{config_path.name}: label hash mismatch")
        candidate_curve = json.loads(
            (OUT / f"{des}_seed{SEED}" / "cv5_aggregate.json").read_text(encoding="utf-8")
        )
        candidate_aux = json.loads(
            (OUT / f"{des}_seed{SEED}" / "aux_aggregate.json").read_text(encoding="utf-8")
        )
        aux = {item["column"]: item["mae_mean"] for item in candidate_aux["summary"]}
        baseline_curve = pd.read_csv(BASELINES[track]["curve"])
        baseline_curve = baseline_curve.loc[baseline_curve["fold"].isin(FOLDS)]
        baseline_aux = pd.read_csv(BASELINES[track]["aux"])
        baseline_aux = baseline_aux.loc[baseline_aux["fold"].isin(FOLDS)]
        baseline_aux = baseline_aux.groupby("column")["mae"].mean()
        full_delta = (candidate_curve["full_MAE_mean"] / baseline_curve["full_MAE"].mean() - 1) * 100
        block_delta = (
            candidate_curve["block24_MAE_mean"] / baseline_curve["block24_MAE"].mean() - 1
        ) * 100
        peak_time_delta = (
            aux["months_to_next_peak"] / baseline_aux["months_to_next_peak"] - 1
        ) * 100
        trough_time_delta = (
            aux["months_to_next_trough"] / baseline_aux["months_to_next_trough"] - 1
        ) * 100
        amp_delta = (
            aux[BASELINES[track]["amp_column"]]
            / baseline_aux[BASELINES[track]["amp_column"]]
            - 1
        ) * 100
        cycle_delta = (aux["cycle_length"] / baseline_aux["cycle_length"] - 1) * 100
        gate = {
            "curve_within_1pct": full_delta <= 1.0 and block_delta <= 1.0,
            "peak_time_improved_2pct": peak_time_delta <= -2.0,
            "trough_time_improved_2pct": trough_time_delta <= -2.0,
            "peak_amp_not_worse_2pct": amp_delta <= 2.0,
            "cycle_length_not_worse_5pct": cycle_delta <= 5.0,
        }
        rows.append(
            {
                "candidate": des,
                "track": track,
                "hidden": hidden,
                "full_delta_pct": full_delta,
                "block24_delta_pct": block_delta,
                "peak_time_delta_pct": peak_time_delta,
                "trough_time_delta_pct": trough_time_delta,
                "peak_amp_delta_pct": amp_delta,
                "cycle_length_delta_pct": cycle_delta,
                **gate,
                "passed_track_gate": all(gate.values()),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["passed_track_gate", "full_delta_pct"], ascending=[False, True])
    summary.to_csv(OUT / "topology_summary.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 12,
        "checked_runs": int(len(summary) * 4),
        "default_configuration": "not_selected",
        "raw_mlp256_passed": bool(
            summary.loc[
                summary["candidate"] == "B26M-V3-MLP256-RAW", "passed_track_gate"
            ].any()
        ),
        "smooth13_mlp256_passed": bool(
            summary.loc[
                summary["candidate"] == "B26M-V3-MLP256-S13", "passed_track_gate"
            ].any()
        ),
        "decision": "stop_cross_track_expansion",
        "figures_png": int((OUT / "v3_topology_metric_deltas.png").exists()),
        "figures_pdf": int((OUT / "v3_topology_metric_deltas.pdf").exists()),
        "errors": errors,
    }
    if not payload["figures_png"] or not payload["figures_pdf"]:
        errors.append("missing V3 topology PNG/PDF summary figure")
        payload["status"] = "FAIL"
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
