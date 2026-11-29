"""Evaluate Stage-1 peak/trough event model against fold-local event baselines."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = {
    "raw": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
    "smooth13": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
}
TASK_NAMES = [
    "peak_amplitude",
    "peak_time",
    "trough_amplitude",
    "trough_time",
]


def physical(values, column, meta):
    values = values.astype(float)
    if column in (0, 2):
        return values * float(meta["scaler_scale"][-1]) + float(meta["scaler_mean"][-1])
    return values * 12.0


def training_targets(track: str, labels_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    data = pd.read_csv(DATA[track], parse_dates=["date"]).set_index("date")["ssn"]
    result = labels.copy()
    for column, date_column in (
        ("next_peak_amplitude", "next_peak_date"),
        ("next_trough_amplitude", "next_trough_date"),
    ):
        dates = pd.to_datetime(result[date_column], errors="coerce")
        result[column] = data.reindex(dates).to_numpy(dtype=float)
    return result


def evaluate_one(result_dir: Path, track: str) -> tuple[list[dict], dict]:
    meta = json.loads((result_dir / "cv_window_meta.json").read_text(encoding="utf-8"))
    pred = np.load(result_dir / "event_pred.npy")
    true = np.load(result_dir / "event_true.npy")
    mask = np.load(result_dir / "event_mask.npy")
    labels = training_targets(track, ROOT / meta["event_labels_path"])
    train = labels[(labels["fold"] == meta["fold"]) & (labels["flag"] == "train")]
    medians = [
        float(train["next_peak_amplitude"].median()),
        float(train["months_to_next_peak"].median()),
        float(train["next_trough_amplitude"].median()),
        float(train["months_to_next_trough"].median()),
    ]
    rows = []
    for column, task in enumerate(TASK_NAMES):
        valid = mask[:, column].astype(bool)
        p = physical(pred[valid, column], column, meta)
        t = physical(true[valid, column], column, meta)
        b = np.full_like(t, medians[column], dtype=float)
        error = p - t
        baseline_error = b - t
        row = {
            "fold": int(meta["fold"]),
            "task": task,
            "n": int(valid.sum()),
            "model_mae": float(np.mean(np.abs(error))),
            "median_mae": float(np.mean(np.abs(baseline_error))),
            "model_rmse": float(np.sqrt(np.mean(error**2))),
            "median_rmse": float(np.sqrt(np.mean(baseline_error**2))),
            "bias": float(np.mean(error)),
            "delta_pct": float(
                (np.mean(np.abs(error)) / np.mean(np.abs(baseline_error)) - 1) * 100
            ),
        }
        if task.endswith("_time"):
            row["within_6m"] = float(np.mean(np.abs(error) <= 6))
            row["baseline_within_6m"] = float(
                np.mean(np.abs(baseline_error) <= 6)
            )
        rows.append(row)
    return rows, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--des", required=True)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--track", choices=["raw", "smooth13"], required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    pattern = f"results/*_{args.des}_F*_seed{args.seed}/"
    dirs = [
        Path(path)
        for path in sorted(glob.glob(pattern))
        if Path(path, "event_pred.npy").exists()
    ]
    if not dirs:
        raise SystemExit(f"no Stage1 result directories: {pattern}")
    rows = []
    for directory in dirs:
        current, _ = evaluate_one(directory, args.track)
        rows.extend(current)
    detail = pd.DataFrame(rows).sort_values(["task", "fold"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "event_detail.csv", index=False)
    summary = (
        detail.groupby("task", as_index=False)
        .agg(
            folds=("fold", "nunique"),
            valid_samples=("n", "sum"),
            model_mae=("model_mae", "mean"),
            median_mae=("median_mae", "mean"),
            model_rmse=("model_rmse", "mean"),
            median_rmse=("median_rmse", "mean"),
            bias=("bias", "mean"),
            delta_pct=("delta_pct", "mean"),
            within_6m=("within_6m", "mean"),
            baseline_within_6m=("baseline_within_6m", "mean"),
        )
        .sort_values("task")
    )
    summary.to_csv(out / "event_summary.csv", index=False)
    (out / "event_aggregate.json").write_text(
        json.dumps(
            {
                "des": args.des,
                "seed": args.seed,
                "track": args.track,
                "folds_found": len(dirs),
                "summary": summary.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
