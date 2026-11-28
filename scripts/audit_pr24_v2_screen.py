"""Audit and summarize the PR24 V2 curve-event consistency screen."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v2_screen"
WEIGHTS = {"0050": 0.05, "0100": 0.1}
FOLDS = (1, 2, 3, 4)
SEED = 2021


def main() -> None:
    errors: list[str] = []
    rows = []
    baseline_detail = pd.read_csv(
        ROOT / "analysis/pr24_multitask_v0_cv5/raw/seed2021/cv5_summary.csv"
    )
    baseline_detail = baseline_detail.loc[baseline_detail["fold"].isin(FOLDS)]
    baseline = {
        "full_MAE": float(baseline_detail["full_MAE"].mean()),
        "block24_MAE": float(baseline_detail["block24_MAE"].mean()),
    }
    baseline_aux = pd.read_csv(
        ROOT / "analysis/pr24_multitask_v0_cv5/raw/seed2021/aux_detail.csv"
    )
    baseline_aux = baseline_aux.loc[baseline_aux["fold"].isin(FOLDS)]
    baseline_aux_summary = baseline_aux.groupby("column").agg(
        mae=("mae", "mean"),
        hit6=("within_6m", "mean"),
    )
    for label, weight in WEIGHTS.items():
        des = f"B26M-V2-CW{label}-RAW"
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
            if int(meta["fold"]) not in FOLDS:
                errors.append(f"{result_dir.name}: unexpected fold")
            if meta["event_target_kind"] != "raw":
                errors.append(f"{result_dir.name}: target kind mismatch")
            if abs(float(meta["mt_consistency_weight"]) - weight) > 1e-12:
                errors.append(f"{result_dir.name}: consistency weight mismatch")
            if "mt_consistency_weight" not in meta:
                errors.append(f"{result_dir.name}: missing consistency metadata")
        for config_path in configs:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            params = config["params"]
            if params["des"] != des or abs(params["mt_consistency_weight"] - weight) > 1e-12:
                errors.append(f"{config_path.name}: config identity mismatch")
        aggregate_path = OUT / f"{des}_seed{SEED}" / "cv5_aggregate.json"
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        if aggregate["folds_found"] != 4:
            errors.append(f"{des}: evaluation does not cover four folds")
        aux_path = OUT / f"{des}_seed{SEED}" / "aux_aggregate.json"
        aux = json.loads(aux_path.read_text(encoding="utf-8"))
        aux_by_column = {item["column"]: item for item in aux["summary"]}
        rows.append(
            {
                "candidate": des,
                "consistency_weight": weight,
                "folds": 4,
                "baseline_full_MAE": baseline["full_MAE"],
                "candidate_full_MAE": aggregate["full_MAE_mean"],
                "full_delta_pct": (aggregate["full_MAE_mean"] / baseline["full_MAE"] - 1) * 100,
                "baseline_block24_MAE": baseline["block24_MAE"],
                "candidate_block24_MAE": aggregate["block24_MAE_mean"],
                "block24_delta_pct": (
                    aggregate["block24_MAE_mean"] / baseline["block24_MAE"] - 1
                )
                * 100,
                "peak_amplitude_MAE": aux_by_column["next_peak_raw"]["mae_mean"],
                "baseline_peak_amplitude_MAE": baseline_aux_summary.loc[
                    "next_peak_raw", "mae"
                ],
                "peak_time_MAE": aux_by_column["months_to_next_peak"]["mae_mean"],
                "baseline_peak_time_MAE": baseline_aux_summary.loc[
                    "months_to_next_peak", "mae"
                ],
                "trough_time_MAE": aux_by_column["months_to_next_trough"]["mae_mean"],
                "baseline_trough_time_MAE": baseline_aux_summary.loc[
                    "months_to_next_trough", "mae"
                ],
                "cycle_length_MAE": aux_by_column["cycle_length"]["mae_mean"],
                "baseline_cycle_length_MAE": baseline_aux_summary.loc[
                    "cycle_length", "mae"
                ],
            }
        )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["all_curve_metrics_improved"] = (
            (summary["full_delta_pct"] < 0) & (summary["block24_delta_pct"] < 0)
        )
        summary["all_aux_metrics_not_worse"] = (
            (summary["peak_amplitude_MAE"] <= summary["baseline_peak_amplitude_MAE"])
            & (summary["peak_time_MAE"] <= summary["baseline_peak_time_MAE"])
            & (summary["trough_time_MAE"] <= summary["baseline_trough_time_MAE"])
            & (summary["cycle_length_MAE"] <= summary["baseline_cycle_length_MAE"])
        )
        summary["passed_screen"] = (
            summary["all_curve_metrics_improved"] & summary["all_aux_metrics_not_worse"]
        )
    summary.to_csv(OUT / "screen_summary.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 8,
        "checked_runs": int(len(summary) * 4),
        "weights": list(WEIGHTS.values()),
        "fold_scope": list(FOLDS),
        "seed": SEED,
        "passed_candidates": int(summary["passed_screen"].sum()) if not summary.empty else 0,
        "default_configuration": "not_selected",
        "decision": (
            "stop_before_five_seed"
            if summary.empty or not summary["passed_screen"].any()
            else "expand_to_five_seed"
        ),
        "errors": errors,
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
