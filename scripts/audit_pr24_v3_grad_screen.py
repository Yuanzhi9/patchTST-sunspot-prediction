"""Audit V3 PCGrad and GradNorm-proxy screens."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v3_grad"
MODES = {"pcgrad": "B26M-V3-PCGRAD-RAW", "gradnorm_proxy": "B26M-V3-GRADNORM_PROXY-RAW"}
FOLDS = (1, 2, 3, 4)


def main() -> None:
    errors = []
    baseline_curve = pd.read_csv(
        ROOT / "analysis/pr24_multitask_v0_cv5/raw/seed2021/cv5_summary.csv"
    )
    baseline_curve = baseline_curve.loc[baseline_curve["fold"].isin(FOLDS)]
    baseline_aux = pd.read_csv(
        ROOT / "analysis/pr24_multitask_v0_cv5/raw/seed2021/aux_detail.csv"
    )
    baseline_aux = baseline_aux.loc[baseline_aux["fold"].isin(FOLDS)].groupby("column")["mae"].mean()
    rows = []
    checked = 0
    for mode, des in MODES.items():
        dirs = sorted((ROOT / "results").glob(f"*_{des}_F*_seed2021"))
        configs = sorted((ROOT / "configs").glob(f"{des}_mtall4_F*_seed2021_*.json"))
        if len(dirs) != 4 or len(configs) != 4:
            errors.append(f"{des}: results={len(dirs)} configs={len(configs)}")
            continue
        checked += len(dirs)
        curve = json.loads((OUT / mode / "cv5_aggregate.json").read_text(encoding="utf-8"))
        aux = json.loads((OUT / mode / "aux_aggregate.json").read_text(encoding="utf-8"))
        aux = {item["column"]: item["mae_mean"] for item in aux["summary"]}
        full_delta = (curve["full_MAE_mean"] / baseline_curve["full_MAE"].mean() - 1) * 100
        block_delta = (curve["block24_MAE_mean"] / baseline_curve["block24_MAE"].mean() - 1) * 100
        peak_time_delta = (aux["months_to_next_peak"] / baseline_aux["months_to_next_peak"] - 1) * 100
        trough_time_delta = (aux["months_to_next_trough"] / baseline_aux["months_to_next_trough"] - 1) * 100
        peak_amp_delta = (aux["next_peak_raw"] / baseline_aux["next_peak_raw"] - 1) * 100
        cycle_delta = (aux["cycle_length"] / baseline_aux["cycle_length"] - 1) * 100
        gate = {
            "curve_within_1pct": full_delta <= 1 and block_delta <= 1,
            "peak_time_improved_2pct": peak_time_delta <= -2,
            "trough_time_improved_2pct": trough_time_delta <= -2,
            "peak_amp_not_worse_2pct": peak_amp_delta <= 2,
            "cycle_length_not_worse_5pct": cycle_delta <= 5,
        }
        rows.append(
            {
                "mode": mode,
                "full_delta_pct": full_delta,
                "block24_delta_pct": block_delta,
                "peak_time_delta_pct": peak_time_delta,
                "trough_time_delta_pct": trough_time_delta,
                "peak_amp_delta_pct": peak_amp_delta,
                "cycle_length_delta_pct": cycle_delta,
                **gate,
                "passed": all(gate.values()),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 8,
        "checked_runs": checked,
        "default_configuration": "not_selected",
        "passed_modes": int(summary["passed"].sum()) if not summary.empty else 0,
        "figures_png": int((OUT / "v3_grad_metric_deltas.png").exists()),
        "figures_pdf": int((OUT / "v3_grad_metric_deltas.pdf").exists()),
        "errors": errors,
    }
    if not payload["figures_png"] or not payload["figures_pdf"]:
        errors.append("missing V3 gradient PNG/PDF summary figure")
        payload["status"] = "FAIL"
    (OUT / "audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
