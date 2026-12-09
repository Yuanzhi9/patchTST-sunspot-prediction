#!/usr/bin/env python3
"""Train a smooth-SSN-only PatchTST scenario forecast for SC26."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_patchtst_sc25 import PatchTSTConditioned, seed_everything


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "XPR26-R1-SMOOTH-2026-12-09"
EXPERIMENT_DIR = ROOT / "experiments" / EXPERIMENT_ID
SMOOTH_PATH = Path(
    "/output/BASE-2026-11-M-P132/PatchTST_supervised/dataset/"
    "sunspot_with_cycle_smoothed13_2026-04.csv"
)
ORIGIN = pd.Timestamp("2026-04-01")
FORECAST_START = pd.Timestamp("2026-05-01")
FORECAST_END = pd.Timestamp("2046-04-01")
INPUT_MONTHS = 132
HORIZON = 240


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_arrays():
    smooth = pd.read_csv(SMOOTH_PATH, parse_dates=["date"]).sort_values("date")
    smooth = smooth.loc[smooth["ssn"] >= 0].reset_index(drop=True)
    if smooth["date"].max() != ORIGIN:
        raise RuntimeError(f"smoothed data must end at {ORIGIN.date()}")
    values = smooth.set_index("date")["ssn"]

    cycle_features = pd.read_csv(
        ROOT / "data" / "cycle_features_11_24.csv",
        parse_dates=["gaussian_peak_date"],
    )
    inputs, targets, masks, origins = [], [], [], []
    for row in cycle_features.itertuples(index=False):
        origin = pd.Timestamp(row.gaussian_peak_date) + pd.DateOffset(months=18)
        if origin >= ORIGIN:
            continue
        input_dates = pd.date_range(
            end=origin, periods=INPUT_MONTHS, freq="MS"
        )
        target_dates = pd.date_range(
            start=origin + pd.DateOffset(months=1), periods=HORIZON, freq="MS"
        )
        x = values.loc[input_dates].to_numpy(dtype=np.float32)
        target_frame = values.reindex(target_dates)
        y = target_frame.to_numpy(dtype=np.float32)
        mask = ~np.isnan(y)
        inputs.append(np.log1p(x))
        targets.append(np.where(mask, np.log1p(y), 0.0).astype(np.float32))
        masks.append(mask.astype(np.float32))
        origins.append(
            {
                "cycle": int(row.cycle),
                "peak_date": str(pd.Timestamp(row.gaussian_peak_date).date()),
                "origin_date": str(origin.date()),
            }
        )

    forecast_dates = pd.date_range(end=ORIGIN, periods=INPUT_MONTHS, freq="MS")
    x_forecast = np.log1p(
        values.loc[forecast_dates].to_numpy(dtype=np.float32)
    )[None, ...]
    return {
        "x_train": np.stack(inputs),
        "y_train": np.stack(targets),
        "m_train": np.stack(masks),
        "x_forecast": x_forecast,
        "forecast_dates": pd.date_range(
            start=FORECAST_START, end=FORECAST_END, freq="MS"
        ),
        "input_dates": forecast_dates,
        "origins": origins,
        "observed": smooth[["date", "ssn"]].copy(),
    }


def standardize(data):
    mask = data["m_train"].astype(bool)
    x_mean = float(data["x_train"].mean())
    x_std = float(data["x_train"].std())
    y_mean = float(data["y_train"][mask].mean())
    y_std = float(data["y_train"][mask].std())
    return (
        {
            "x_train": (data["x_train"] - x_mean) / x_std,
            "y_train": (data["y_train"] - y_mean) / y_std,
            "x_forecast": (data["x_forecast"] - x_mean) / x_std,
        },
        {
            "input_mean": x_mean,
            "input_std": x_std,
            "target_mean": y_mean,
            "target_std": y_std,
        },
    )


def run_seed(seed: int, epochs: int, run_root: Path, data, normalized, scalers):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = torch.tensor(normalized["x_train"], dtype=torch.float32, device=device)
    y_train = torch.tensor(normalized["y_train"], dtype=torch.float32, device=device)
    mask = torch.tensor(data["m_train"], dtype=torch.float32, device=device)
    x_forecast = torch.tensor(
        normalized["x_forecast"], dtype=torch.float32, device=device
    )
    model = PatchTSTConditioned(
        conditioned=False, horizon=HORIZON
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = DataLoader(
        TensorDataset(x_train, y_train, mask),
        batch_size=len(x_train),
        shuffle=True,
    )
    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for bx, by, bm in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            curve_loss = (((pred - by) ** 2) * bm).sum() / bm.sum()
            target_peak = (by * bm).max(1).values
            pred_peak = (pred * bm).max(1).values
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
            print(
                f"seed={seed} epoch={epoch} loss={history[-1]['train_loss']:.6f}",
                flush=True,
            )
    model.eval()
    with torch.no_grad():
        pred = model(x_forecast)[0].cpu().numpy()
    pred = np.clip(
        np.expm1(pred * scalers["target_std"] + scalers["target_mean"]),
        0.0,
        None,
    )
    run_root.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(
        {
            "seed": seed,
            "date": data["forecast_dates"],
            "ssn_predicted_smoothed": pred,
        }
    ).to_csv(run_root / "predictions.csv", index=False)
    pd.DataFrame(history).to_csv(run_root / "train_history.csv", index=False)
    torch.save(model.state_dict(), run_root / "model_state_dict.pt")
    return {
        "seed": seed,
        "duration_seconds": time.time() - start,
        "final_train_loss": history[-1]["train_loss"],
        "prediction_sha256": sha256(run_root / "predictions.csv"),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--epochs", type=int, default=1500)
    args = parser.parse_args()
    data = build_arrays()
    normalized, scalers = standardize(data)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = EXPERIMENT_DIR / "runs" / f"{stamp}_seq_only_smooth_full"
    root.mkdir(parents=True, exist_ok=False)
    metrics = [
        run_seed(seed, args.epochs, root / f"seed{seed}", data, normalized, scalers)
        for seed in args.seeds
    ]
    frames = [
        pd.read_csv(root / f"seed{seed}" / "predictions.csv", parse_dates=["date"])
        for seed in args.seeds
    ]
    matrix = np.vstack(
        [frame["ssn_predicted_smoothed"].to_numpy(float) for frame in frames]
    )
    ensemble = frames[0][["date"]].copy()
    ensemble["ssn_predicted_smoothed"] = np.median(matrix, axis=0)
    ensemble["ensemble_min"] = matrix.min(axis=0)
    ensemble["ensemble_max"] = matrix.max(axis=0)
    ensemble.to_csv(root / "ensemble_predictions.csv", index=False)
    metadata = {
        "experiment_id": EXPERIMENT_ID,
        "origin": str(ORIGIN.date()),
        "forecast_start": str(FORECAST_START.date()),
        "forecast_end": str(FORECAST_END.date()),
        "training_origins": data["origins"],
        "seeds": args.seeds,
        "epochs": args.epochs,
        "scalers": scalers,
        "source_path": str(SMOOTH_PATH),
        "source_sha256": sha256(SMOOTH_PATH),
        "seeds_metrics": metrics,
    }
    (root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"run_root": str(root), **metadata}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
