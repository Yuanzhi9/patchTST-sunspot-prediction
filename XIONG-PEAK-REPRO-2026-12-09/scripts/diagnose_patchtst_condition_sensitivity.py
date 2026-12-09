#!/usr/bin/env python3
"""Diagnose frozen-model sensitivity to the four SC25 precursor conditions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_patchtst_sc25 import (
    CONDITION_COLUMNS,
    FEATURE_PATHS,
    PatchTSTConditioned,
    build_training_arrays,
    standardize_arrays,
)


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "XPR25-R1-2026-12-09" / "runs"
RESULTS = ROOT / "results"


def latest_full_run(arm: str) -> Path:
    matches = sorted(RUNS.glob(f"*_{arm}_full"))
    if not matches:
        raise FileNotFoundError(f"no full run for {arm}")
    return matches[-1]


def inverse_prediction(model, x, condition, target_mean, target_std):
    with torch.no_grad():
        standardized = model(x, condition)[0].cpu().numpy()
    log_prediction = standardized * target_std + target_mean
    return np.clip(np.expm1(log_prediction), 0.0, None)


def main() -> int:
    arm_data = {
        arm: build_training_arrays(path) for arm, path in FEATURE_PATHS.items()
    }
    arm_norm = {
        arm: standardize_arrays(data) for arm, data in arm_data.items()
    }
    sc25_raw = {
        arm: data["c_forecast"][0].astype(float)
        for arm, data in arm_data.items()
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for arm in ("paper", "causal"):
        other = "causal" if arm == "paper" else "paper"
        run_root = latest_full_run(arm)
        data = arm_data[arm]
        normalized, scalers = arm_norm[arm]
        x = torch.tensor(
            normalized["x_forecast"], dtype=torch.float32, device=device
        )
        own_z = normalized["c_forecast"][0].astype(float)
        cond_mean = np.asarray(scalers["condition_mean"])
        cond_std = np.asarray(scalers["condition_std"])
        cross_z = (sc25_raw[other] - cond_mean) / cond_std

        for seed in (11, 22, 33, 44, 55):
            checkpoint = run_root / f"seed{seed}" / "model_state_dict.pt"
            model = PatchTSTConditioned().to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()

            scenarios = {
                "own_conditions": own_z,
                "training_mean_conditions": np.zeros_like(own_z),
                "other_arm_conditions": cross_z,
            }
            for index, name in enumerate(CONDITION_COLUMNS):
                mixed = own_z.copy()
                mixed[index] = cross_z[index]
                scenarios[f"replace_{name}"] = mixed

            for scenario, condition in scenarios.items():
                condition_tensor = torch.tensor(
                    condition[None, :], dtype=torch.float32, device=device
                )
                prediction = inverse_prediction(
                    model,
                    x,
                    condition_tensor,
                    scalers["target_mean"],
                    scalers["target_std"],
                )
                peak_index = int(np.argmax(prediction))
                rows.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "scenario": scenario,
                        "peak": float(prediction[peak_index]),
                        "peak_index": peak_index,
                        "curve_mean": float(prediction.mean()),
                        "own_condition": own_z.tolist(),
                        "tested_condition": condition.tolist(),
                    }
                )

    detail = pd.DataFrame(rows)
    detail.to_csv(RESULTS / "patchtst_condition_sensitivity_by_seed.csv", index=False)
    summary = (
        detail.groupby(["arm", "scenario"], as_index=False)
        .agg(
            peak_median=("peak", "median"),
            peak_min=("peak", "min"),
            peak_max=("peak", "max"),
            curve_mean_median=("curve_mean", "median"),
        )
        .sort_values(["arm", "scenario"])
    )
    summary.to_csv(RESULTS / "patchtst_condition_sensitivity_summary.csv", index=False)
    payload = {
        "status": "PASS",
        "feature_order": CONDITION_COLUMNS,
        "paper_sc25_condition": sc25_raw["paper"].tolist(),
        "causal_sc25_condition": sc25_raw["causal"].tolist(),
        "summary": summary.to_dict(orient="records"),
    }
    (RESULTS / "patchtst_condition_sensitivity.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
