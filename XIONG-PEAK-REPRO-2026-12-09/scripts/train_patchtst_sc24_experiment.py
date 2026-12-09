#!/usr/bin/env python3
"""Train fresh SC24 PatchTST models using smoothed-SSN inputs."""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_patchtst_sc25 import CONDITION_COLUMNS, PatchTSTConditioned


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "XPR24-R1-SMOOTH-2026-12-09"
EXPERIMENT_DIR = ROOT / "experiments" / EXPERIMENT_ID
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
FEATURE_PATHS = {
    "paper": ROOT / "data" / "xiong_2021_paper_precursors_12_25.csv",
    "causal_ramaswamy": (
        ROOT / "data" / "xiong_2021_causal_ramaswamy_precursors_12_25.csv"
    ),
}
ORIGIN = pd.Timestamp("2009-01-01")
EVALUATION_END = pd.Timestamp("2019-10-01")
FORECAST_START = pd.Timestamp("2009-02-01")
FORECAST_END = pd.Timestamp("2020-01-01")
HISTORY_MONTHS = 132
HORIZON = 132


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_arrays(arm: str):
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    raw_history = ssn.loc[ssn["date"] <= ORIGIN].copy().reset_index(drop=True)
    raw_history["causal_gaussian"] = gaussian_filter1d(
        raw_history["ssn_raw"].to_numpy(dtype=float),
        sigma=3.6,
        mode="reflect",
        truncate=4.0,
    )
    history = raw_history.set_index("date")

    if arm == "seq_only_smooth":
        condition_rows = pd.read_csv(
            FEATURE_PATHS["paper"], parse_dates=["origin_date"]
        )
    else:
        condition_rows = pd.read_csv(
            FEATURE_PATHS[arm], parse_dates=["origin_date"]
        )
    condition_rows = condition_rows.loc[
        condition_rows["target_cycle"] <= 24
    ].copy()
    train_rows = condition_rows.loc[condition_rows["target_cycle"] < 24]
    forecast_row = condition_rows.loc[condition_rows["target_cycle"] == 24].iloc[0]

    inputs, conditions, targets, masks, cycles = [], [], [], [], []
    for row in train_rows.itertuples(index=False):
        origin = pd.Timestamp(row.origin_date)
        input_dates = pd.date_range(
            end=origin, periods=HISTORY_MONTHS, freq="MS"
        )
        target_dates = pd.date_range(
            start=origin + pd.DateOffset(months=1), periods=HORIZON, freq="MS"
        )
        if input_dates.max() > ORIGIN:
            raise RuntimeError("training input exceeds SC24 origin")
        x = history.loc[input_dates, "causal_gaussian"].to_numpy(dtype=np.float32)
        target_frame = history.reindex(target_dates)
        y = target_frame["ssn_gaussian"].to_numpy(dtype=np.float32)
        mask = ~np.isnan(y)
        inputs.append(np.log1p(x))
        targets.append(np.where(mask, np.log1p(y), 0.0).astype(np.float32))
        masks.append(mask.astype(np.float32))
        if arm == "seq_only_smooth":
            conditions.append(np.zeros(len(CONDITION_COLUMNS), dtype=np.float32))
        else:
            conditions.append(
                np.asarray(
                    [getattr(row, name) for name in CONDITION_COLUMNS],
                    dtype=np.float32,
                )
            )
        cycles.append(int(row.target_cycle))

    x_dates = pd.date_range(end=ORIGIN, periods=HISTORY_MONTHS, freq="MS")
    x_forecast = np.log1p(
        history.loc[x_dates, "causal_gaussian"].to_numpy(dtype=np.float32)
    )[None, ...]
    if arm == "seq_only_smooth":
        c_forecast = np.zeros((1, len(CONDITION_COLUMNS)), dtype=np.float32)
    else:
        c_forecast = np.asarray(
            [forecast_row[name] for name in CONDITION_COLUMNS],
            dtype=np.float32,
        )[None, :]

    return {
        "x_train": np.stack(inputs),
        "c_train": np.stack(conditions),
        "y_train": np.stack(targets),
        "m_train": np.stack(masks),
        "cycles": cycles,
        "x_forecast": x_forecast,
        "c_forecast": c_forecast,
        "forecast_dates": pd.date_range(
            start=FORECAST_START, end=FORECAST_END, freq="MS"
        ),
        "input_dates": x_dates,
    }


def standardize(data):
    mask = data["m_train"].astype(bool)
    x_mean = float(data["x_train"].mean())
    x_std = float(data["x_train"].std())
    y_mean = float(data["y_train"][mask].mean())
    y_std = float(data["y_train"][mask].std())
    c_mean = data["c_train"].mean(axis=0)
    c_std = data["c_train"].std(axis=0)
    c_std[c_std == 0] = 1.0
    scalers = {
        "input_mean": x_mean,
        "input_std": x_std,
        "target_mean": y_mean,
        "target_std": y_std,
        "condition_mean": c_mean.tolist(),
        "condition_std": c_std.tolist(),
    }
    normalized = {
        "x_train": (data["x_train"] - x_mean) / x_std,
        "c_train": (data["c_train"] - c_mean) / c_std,
        "y_train": (data["y_train"] - y_mean) / y_std,
        "x_forecast": (data["x_forecast"] - x_mean) / x_std,
        "c_forecast": (data["c_forecast"] - c_mean) / c_std,
    }
    return normalized, scalers


def run_seed(arm: str, seed: int, epochs: int, run_root: Path):
    seed_everything(seed)
    conditioned = arm != "seq_only_smooth"
    data = build_arrays(arm)
    normalized, scalers = standardize(data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tensor(name):
        return torch.tensor(normalized[name], dtype=torch.float32, device=device)

    x_train, c_train, y_train = tensor("x_train"), tensor("c_train"), tensor("y_train")
    x_forecast, c_forecast = tensor("x_forecast"), tensor("c_forecast")
    mask = torch.tensor(data["m_train"], dtype=torch.float32, device=device)
    model = PatchTSTConditioned(conditioned=conditioned).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = DataLoader(
        TensorDataset(x_train, c_train, y_train, mask),
        batch_size=len(x_train),
        shuffle=True,
    )
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for bx, bc, by, bm in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx, bc) if conditioned else model(bx)
            curve_loss = (((pred - by) ** 2) * bm).sum() / bm.sum()
            target_peak = (by * bm).max(dim=1).values
            pred_peak = (pred * bm).max(dim=1).values
            peak_loss = ((pred_peak - target_peak) ** 2).mean()
            smooth_loss = (pred[:, 1:] - pred[:, :-1]).pow(2).mean()
            loss = curve_loss + 0.25 * peak_loss + 0.01 * smooth_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": epoch_loss / len(loader)})
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            print(f"{arm} seed={seed} epoch={epoch} loss={history[-1]['train_loss']:.6f}", flush=True)

    model.eval()
    with torch.no_grad():
        prediction = (
            model(x_forecast, c_forecast)[0]
            if conditioned
            else model(x_forecast)[0]
        ).cpu().numpy()
    log_pred = prediction * scalers["target_std"] + scalers["target_mean"]
    values = np.clip(np.expm1(log_pred), 0.0, None)

    run_root.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(
        {
            "arm": arm,
            "seed": seed,
            "date": data["forecast_dates"],
            "months_from_origin": np.arange(1, HORIZON + 1),
            "ssn_predicted_smoothed": values,
        }
    ).to_csv(run_root / "predictions.csv", index=False)
    pd.DataFrame(history).to_csv(run_root / "train_history.csv", index=False)
    torch.save(model.state_dict(), run_root / "model_state_dict.pt")
    peak_i = int(values.argmax())
    metrics = {
        "arm": arm,
        "seed": seed,
        "status": "PASS",
        "duration_seconds": time.time() - started,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "final_train_loss": history[-1]["train_loss"],
        "predicted_peak": float(values[peak_i]),
        "predicted_peak_date": str(pd.Timestamp(data["forecast_dates"][peak_i]).date()),
        "predictions_sha256": sha256(run_root / "predictions.csv"),
        "scalers": scalers,
        "condition_features": CONDITION_COLUMNS if conditioned else [],
    }
    (run_root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["paper", "causal_ramaswamy", "seq_only_smooth"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--epochs", type=int, default=1500)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = EXPERIMENT_DIR / "runs" / f"{stamp}_{args.arm}_full"
    root.mkdir(parents=True, exist_ok=False)
    metrics = [
        run_seed(args.arm, seed, args.epochs, root / f"seed{seed}")
        for seed in args.seeds
    ]
    frames = [pd.read_csv(root / f"seed{seed}" / "predictions.csv", parse_dates=["date"]) for seed in args.seeds]
    matrix = np.vstack([f["ssn_predicted_smoothed"].to_numpy(float) for f in frames])
    ensemble = frames[0][["arm", "date", "months_from_origin"]].copy()
    ensemble["seed"] = "median"
    ensemble["ssn_predicted_smoothed"] = np.median(matrix, axis=0)
    ensemble["ensemble_min"] = matrix.min(0)
    ensemble["ensemble_max"] = matrix.max(0)
    ensemble.to_csv(root / "ensemble_predictions.csv", index=False)
    (root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"run_root": str(root), "metrics": metrics}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
