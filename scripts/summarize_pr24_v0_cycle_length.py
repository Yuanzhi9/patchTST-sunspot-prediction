"""Compare the V0 cycle-length head with a training-fold median baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2019, 2020, 2021, 2022, 2023)


def metrics(model: np.ndarray, true: np.ndarray, baseline: float) -> dict:
    return {
        "n": len(true),
        "model_MAE": float(np.mean(np.abs(model - true))),
        "baseline_MAE": float(np.mean(np.abs(true - baseline))),
        "model_hit_6m": float(np.mean(np.abs(model - true) <= 6)),
        "baseline_hit_6m": float(np.mean(np.abs(true - baseline) <= 6)),
        "model_bias": float(np.mean(model - true)),
    }


def evaluate(result_dir: Path, labels_path: Path, scope: str, track: str, target_cycle: int | None) -> dict:
    labels = pd.read_csv(labels_path)
    train = labels[(labels["flag"] == "train") & labels["cycle_length_mask"]]
    baseline = float(train["cycle_length"].median())
    true = np.load(result_dir / "aux_true.npy")
    pred = np.load(result_dir / "aux_pred.npy")
    mask = np.load(result_dir / "aux_mask.npy")
    valid = mask[:, 3].astype(bool)
    row = {
        "scope": scope,
        "track": track,
        "target_cycle": "CV5" if target_cycle is None else str(target_cycle),
        "fold": int(json.loads((result_dir / "cv_window_meta.json").read_text(encoding="utf-8"))["fold"]),
        **metrics(pred[valid, 3] * 12.0, true[valid, 3] * 12.0, baseline),
    }
    row["seed"] = int(result_dir.name.rsplit("seed", 1)[-1])
    return row


def main() -> None:
    rows = []
    for track, track_id in (("raw", "RAW"), ("smooth13", "S13")):
        labels = ROOT / f"analysis/pr24_multitask_extrema/v0_labels/{track}_cv5/event_labels_all_windows.csv"
        for seed in SEEDS:
            for result_dir in sorted((ROOT / "results").glob(f"*_B26M-V0-ALL4-{track_id}_F*_seed{seed}")):
                rows.append(evaluate(result_dir, labels, "CV5", track, None))
        for target_cycle in (21, 22, 24):
            labels = ROOT / f"analysis/pr24_multitask_extrema/v0_labels/{track}_target_SC{target_cycle}/event_labels_all_windows.csv"
            des = f"B26M-V0-ALL4-{track_id}-TSC{target_cycle}"
            for seed in SEEDS:
                result_dirs = sorted((ROOT / "results").glob(f"*_{des}_F*_seed{seed}"))
                if len(result_dirs) != 1:
                    raise RuntimeError(f"expected one result for {des} seed{seed}")
                rows.append(evaluate(result_dirs[0], labels, "chrono", track, target_cycle))

    detail = pd.DataFrame(rows)
    out = ROOT / "analysis/pr24_multitask_v0_cycle_length"
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "detail.csv", index=False)
    summary = (
        detail.groupby(["scope", "track", "target_cycle"], dropna=False, as_index=False)
        .agg(
            runs=("model_MAE", "size"),
            models=("seed", "nunique"),
            folds=("fold", "nunique"),
            model_MAE_mean=("model_MAE", "mean"),
            model_MAE_std=("model_MAE", "std"),
            baseline_MAE_mean=("baseline_MAE", "mean"),
            model_hit_6m_mean=("model_hit_6m", "mean"),
            baseline_hit_6m_mean=("baseline_hit_6m", "mean"),
            model_bias_mean=("model_bias", "mean"),
        )
        .sort_values(["scope", "track", "target_cycle"])
    )
    summary["MAE_delta_pct"] = (
        summary["model_MAE_mean"] / summary["baseline_MAE_mean"] - 1
    ) * 100
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
