"""Train all-history Stage 1 event models and forecast the next extrema."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PatchTST_supervised"))
from models.PatchTSTEventOnly import Model  # noqa: E402

from train_forecast_pr24_multitask_final import (  # noqa: E402
    DATA,
    FEATURES,
    SMOOTH_DATA,
    event_targets,
    set_seed,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_args() -> SimpleNamespace:
    return SimpleNamespace(
        enc_in=3,
        seq_len=132,
        pred_len=24,
        e_layers=2,
        n_heads=8,
        d_model=128,
        d_ff=2048,
        dropout=0.2,
        fc_dropout=0.2,
        head_dropout=0.0,
        individual=0,
        patch_len=36,
        stride=18,
        padding_patch="end",
        revin=1,
        affine=0,
        subtract_last=0,
        decomposition=0,
        kernel_size=25,
        activation="gelu",
        stage1_head_hidden=64,
    )


def event_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for column in range(4):
        valid = mask[:, column].bool()
        if valid.any():
            losses.append(
                F.smooth_l1_loss(
                    prediction[valid, column],
                    target[valid, column],
                    beta=0.5,
                )
            )
    return torch.stack(losses).mean() if losses else prediction.sum() * 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["raw", "smooth13"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--horizon", type=int, default=168)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    data_path = DATA if args.track == "raw" else SMOOTH_DATA
    frame = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date")
    expected_end = "2026-10" if args.track == "raw" else "2026-04"
    if frame["date"].iloc[-1].strftime("%Y-%m") != expected_end:
        raise ValueError(f"{args.track}: unexpected data endpoint")
    if frame["ssn"].isna().any():
        raise ValueError("target contains missing values")

    scaler = StandardScaler()
    data_z = scaler.fit_transform(frame[list(FEATURES)].to_numpy(dtype=float))
    cfg = model_args()
    starts = list(range(cfg.seq_len, len(data_z) - cfg.pred_len + 1))
    x = np.stack([data_z[start - cfg.seq_len : start] for start in starts])
    aux, masks = event_targets(
        frame["date"],
        starts,
        scaler,
        frame.set_index("date")["ssn"],
        args.track,
    )
    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(aux, dtype=torch.float32),
        torch.tensor(masks, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=generator,
    )

    set_seed(args.seed)
    model = Model(cfg).float().cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        steps_per_epoch=len(loader),
        pct_start=0.3,
        epochs=args.epochs,
        max_lr=args.learning_rate,
    )
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch_x, event_y, event_mask in loader:
            batch_x = batch_x.cuda()
            event_y = event_y.cuda()
            event_mask = event_mask.cuda()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = event_loss(prediction, event_y, event_mask)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "event_loss": float(np.mean(losses))})
        print(
            f"{args.track} seed={args.seed} epoch={epoch + 1}/{args.epochs} "
            f"loss={history[-1]['event_loss']:.8f}",
            flush=True,
        )

    tag = "RAW" if args.track == "raw" else "S13"
    setting = f"EVENT2STAGE-STAGE1-FUTURE-{tag}_seed{args.seed}"
    checkpoint_dir = ROOT / "checkpoints" / setting
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(checkpoint_dir / "train_history.csv", index=False)
    torch.save(
        {
            "seed": args.seed,
            "setting": setting,
            "track": args.track,
            "model_args": vars(cfg),
            "model_state_dict": model.state_dict(),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "n_windows": len(dataset),
        },
        checkpoint_dir / "full_checkpoint.pth",
    )

    mean = float(scaler.mean_[-1])
    scale = float(scaler.scale_[-1])
    window = data_z[-cfg.seq_len :]
    with torch.no_grad():
        event_prediction = (
            model(torch.tensor(window, dtype=torch.float32).unsqueeze(0).cuda())[0]
            .cpu()
            .numpy()
        )
    physical = {
        "track": args.track,
        "seed": args.seed,
        "origin_date": frame["date"].iloc[-1].strftime("%Y-%m"),
        "peak_amplitude": float(event_prediction[0] * scale + mean),
        "peak_time_months": float(event_prediction[1] * 12.0),
        "trough_amplitude": float(event_prediction[2] * scale + mean),
        "trough_time_months": float(event_prediction[3] * 12.0),
        "horizon_months": args.horizon,
    }
    output_dir = (
        ROOT
        / "analysis/pr24_event2stage_future/stage1_event_candidates"
        / f"{args.track}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([physical]).to_csv(
        output_dir / f"event_forecast_seed{args.seed}.csv", index=False
    )
    np.save(output_dir / f"event_prediction_seed{args.seed}.npy", event_prediction)

    config = {
        "experiment_id": f"EVENT2STAGE-STAGE1-FUTURE-{args.track}",
        "setting": setting,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "track": args.track,
        "data_file": str(data_path.relative_to(ROOT)),
        "data_sha256": sha256(data_path),
        "last_date": frame["date"].iloc[-1].strftime("%Y-%m-%d"),
        "model_args": vars(cfg),
        "event_columns": [
            "peak_amplitude",
            "months_to_next_peak",
            "trough_amplitude",
            "months_to_next_trough",
        ],
        "training_protocol": "all-history fixed-epoch event-only retrain",
        "n_windows": len(dataset),
        "horizon": args.horizon,
    }
    config_dir = ROOT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / f"{setting}_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(physical, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
