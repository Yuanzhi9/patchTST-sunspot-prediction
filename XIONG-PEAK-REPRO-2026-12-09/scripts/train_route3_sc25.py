#!/usr/bin/env python3
"""Train one formal SC25 route-3 arm/seed on the available GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_patchtst_sc25 import PatchTSTConditioned


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "XPR-R3-SC25-SLOPE-2026-12-09"
EXPERIMENT_DIR = ROOT / "experiments" / EXPERIMENT_ID
CONFIG_PATH = EXPERIMENT_DIR / "config.json"
DATASET_PATH = (
    ROOT
    / "data"
    / "route3_sc25_slope_2026-12-09"
    / "route3_sc25_input_windows.csv"
)
AUDIT_PATH = ROOT / "results" / "route3_sc25_dataset_audit.json"
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
SHARED_MODEL_PATH = ROOT / "scripts" / "train_patchtst_sc25.py"
HISTORY_MONTHS = 132
HORIZON = 132
ARM_CHANNELS = {
    "r3_0_ssn": ["ssn_smoothed"],
    "r3_1_ssn_slope": ["ssn_smoothed", "slope_per_month"],
}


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


def configure_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Theformal route-3 experiment requires CUDA")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(0)


def load_arrays(arm: str) -> dict[str, object]:
    channels = ARM_CHANNELS[arm]
    windows = pd.read_csv(DATASET_PATH, parse_dates=["origin_date", "date"])
    ssn = (
        pd.read_csv(SSN_PATH, parse_dates=["date"])
        .sort_values("date")
        .set_index("date")
    )
    train_x = []
    train_y = []
    train_mask = []
    train_cycles = []
    forecast_x = None
    for (split, target_cycle), group in windows.groupby(
        ["split", "target_cycle"], sort=True
    ):
        group = group.sort_values("index")
        if len(group) != HISTORY_MONTHS:
            raise RuntimeError(f"SC{target_cycle} window length mismatch")
        if not np.array_equal(group["index"], np.arange(HISTORY_MONTHS)):
            raise RuntimeError(f"SC{target_cycle} non-contiguous window")
        origin = pd.Timestamp(group["origin_date"].iloc[0])
        if pd.Timestamp(group["date"].iloc[-1]) != origin:
            raise RuntimeError(f"SC{target_cycle} origin mismatch")
        x = group[channels].to_numpy(dtype=np.float32)
        if split == "train":
            target_dates = pd.date_range(
                start=origin + pd.DateOffset(months=1),
                periods=HORIZON,
                freq="MS",
            )
            y = ssn.reindex(target_dates)["ssn_gaussian"].to_numpy(
                dtype=np.float32
            )
            mask = ~np.isnan(y)
            train_x.append(x)
            train_y.append(np.where(mask, y, 0.0).astype(np.float32))
            train_mask.append(mask.astype(np.float32))
            train_cycles.append(int(target_cycle))
        elif split == "forecast":
            forecast_x = x
        else:
            raise RuntimeError(f"unknown split {split}")

    if len(train_cycles) != 13 or forecast_x is None:
        raise RuntimeError("expected 13 training windows and one SC25 forecast")
    forecast_dates = pd.date_range(
        start="2019-12-01", end="2030-11-01", freq="MS"
    )
    if len(forecast_dates) != HORIZON:
        raise RuntimeError("SC25 forecast horizon mismatch")
    input_dates = pd.date_range(
        end="2019-11-01", periods=HISTORY_MONTHS, freq="MS"
    )
    return {
        "channels": channels,
        "x_train": np.stack(train_x),
        "y_train": np.stack(train_y),
        "m_train": np.stack(train_mask),
        "cycles": train_cycles,
        "x_forecast": forecast_x[None, ...],
        "forecast_dates": forecast_dates,
        "input_dates": input_dates,
    }


def standardize(data: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    x_train = data["x_train"]
    y_train = data["y_train"]
    mask = data["m_train"].astype(bool)
    x_mean = x_train.mean(axis=(0, 1), keepdims=True)
    x_std = x_train.std(axis=(0, 1), keepdims=True)
    x_std[x_std == 0] = 1.0
    y_mean = float(y_train[mask].mean())
    y_std = float(y_train[mask].std())
    scalers = {
        "input_channels": data["channels"],
        "input_mean": x_mean.reshape(-1).tolist(),
        "input_std": x_std.reshape(-1).tolist(),
        "target_mean": y_mean,
        "target_std": y_std,
    }
    normalized = {
        "x_train": (x_train - x_mean) / x_std,
        "y_train": (y_train - y_mean) / y_std,
        "x_forecast": (data["x_forecast"] - x_mean) / x_std,
    }
    return normalized, scalers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(ARM_CHANNELS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    for required in (CONFIG_PATH, DATASET_PATH, AUDIT_PATH, SSN_PATH):
        if not required.is_file():
            raise FileNotFoundError(required)
    configure_gpu()
    seed_everything(args.seed)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = "smoke" if args.smoke else "full"
    run_root = (
        EXPERIMENT_DIR
        / "runs"
        / f"{stamp}_{args.arm}_seed{args.seed}_{suffix}"
    )
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
    environment = [
        f"python={platform.python_version()}",
        f"torch={torch.__version__}",
        f"cuda={torch.version.cuda}",
        f"cudnn={torch.backends.cudnn.version()}",
        f"gpu={torch.cuda.get_device_name(0)}",
        f"capability={torch.cuda.get_device_capability(0)}",
        "matmul_precision=high",
        "allow_tf32=true",
        "autocast=bfloat16",
    ]
    (run_root / "environment.txt").write_text(
        "\n".join(environment) + "\n", encoding="utf-8"
    )
    code_paths = [Path(__file__), SHARED_MODEL_PATH, CONFIG_PATH, AUDIT_PATH]
    (run_root / "code_manifest.sha256").write_text(
        "\n".join(
            f"{sha256(path)}  {path.relative_to(ROOT)}" for path in code_paths
        )
        + "\n",
        encoding="utf-8",
    )
    (run_root / "data_manifest.sha256").write_text(
        "\n".join(
            [
                f"{sha256(DATASET_PATH)}  {DATASET_PATH.relative_to(ROOT)}",
                f"{sha256(SSN_PATH)}  {SSN_PATH.relative_to(ROOT)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    data = load_arrays(args.arm)
    normalized, scalers = standardize(data)
    device = torch.device("cuda:0")

    def tensor(name: str) -> torch.Tensor:
        return torch.tensor(normalized[name], dtype=torch.float32, device=device)

    x_train = tensor("x_train")
    y_train = tensor("y_train")
    x_forecast = tensor("x_forecast")
    mask = torch.tensor(data["m_train"], dtype=torch.float32, device=device)
    model = PatchTSTConditioned(
        conditioned=False,
        in_channels=len(data["channels"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-3,
        weight_decay=1e-4,
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    history_rows = []
    started = time.time()
    train_log_path = run_root / "train.log"
    with train_log_path.open("w", encoding="utf-8") as train_log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = model(x_train)
                loss = (((prediction - y_train) ** 2) * mask).sum() / mask.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            mean_loss = float(loss.item())
            history_rows.append({"epoch": epoch, "train_loss": mean_loss})
            if epoch == 1 or epoch % 100 == 0 or epoch == args.epochs:
                line = (
                    f"arm={args.arm} seed={args.seed} epoch={epoch} "
                    f"mse={mean_loss:.6f}"
                )
                print(line, flush=True)
                train_log.write(line + "\n")
                train_log.flush()

    model.eval()
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        standardized_prediction = model(x_forecast)[0].float().cpu().numpy()
    predicted = (
        standardized_prediction * scalers["target_std"] + scalers["target_mean"]
    )
    predicted = np.clip(predicted, 0.0, None)
    if not np.isfinite(predicted).all():
        raise RuntimeError("prediction contains NaN or Inf")

    predictions = pd.DataFrame(
        {
            "model": f"PatchTST_{args.arm}",
            "experiment_id": EXPERIMENT_ID,
            "arm": args.arm,
            "seed": args.seed,
            "date": data["forecast_dates"],
            "months_from_origin": np.arange(1, HORIZON + 1),
            "ssn_predicted_smoothed": predicted,
        }
    )
    predictions.to_csv(run_root / "predictions.csv", index=False)
    pd.DataFrame(history_rows).to_csv(run_root / "train_history.csv", index=False)
    torch.save(model.state_dict(), run_root / "model_state_dict.pt")

    peak_i = int(np.argmax(predicted))
    metrics = {
        "status": "PASS",
        "experiment_id": EXPERIMENT_ID,
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "smoke": args.smoke,
        "duration_seconds": time.time() - started,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "final_train_mse": float(history_rows[-1]["train_loss"]),
        "predicted_peak": float(predicted[peak_i]),
        "predicted_peak_date": str(
            pd.Timestamp(data["forecast_dates"][peak_i]).date()
        ),
        "predicted_min": float(predicted.min()),
        "predicted_max": float(predicted.max()),
        "predictions_sha256": sha256(run_root / "predictions.csv"),
    }
    (run_root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_root / "predictions.sha256").write_text(
        f"{metrics['predictions_sha256']}  predictions.csv\n",
        encoding="utf-8",
    )
    frozen_config = {
        "experiment_id": EXPERIMENT_ID,
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "smoke": args.smoke,
        "architecture": {
            "seq_len": HISTORY_MONTHS,
            "horizon": HORIZON,
            "patch_len": 11,
            "stride": 11,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "in_channels": len(data["channels"]),
        },
        "input_channels": data["channels"],
        "training_cycles": data["cycles"],
        "forecast_origin": str(data["input_dates"][-1].date()),
        "forecast_start": str(data["forecast_dates"][0].date()),
        "forecast_end": str(data["forecast_dates"][-1].date()),
        "input_transform": "none",
        "target_transform": "none",
        "loss": "masked_mse",
        "peak_loss_weight": 0.0,
        "smooth_loss_weight": 0.0,
        "route4_applied": False,
        "scalers": scalers,
    }
    (run_root / "config.json").write_text(
        json.dumps(frozen_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_root / "summary.md").write_text(
        "\n".join(
            [
                f"# SC25 Route 3 {args.arm} seed {args.seed}",
                "",
                f"- status: PASS",
                f"- input channels: {', '.join(data['channels'])}",
                f"- final training MSE: {metrics['final_train_mse']:.6f}",
                f"- predicted peak: {metrics['predicted_peak']:.4f}",
                f"- predicted peak date: {metrics['predicted_peak_date']}",
                f"- duration seconds: {metrics['duration_seconds']:.2f}",
                f"- route 4 applied: false",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"run_root": str(run_root), "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
