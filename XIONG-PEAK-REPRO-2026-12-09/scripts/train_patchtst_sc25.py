#!/usr/bin/env python3
"""Train the two direct SC25 PatchTST branches without cycle validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.ndimage import gaussian_filter1d


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ID = "XPR25-R1-2026-12-09"
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
FEATURE_PATHS = {
    "paper": ROOT / "data" / "xiong_2021_paper_precursors_12_25.csv",
    "causal": ROOT / "data" / "xiong_2021_causal_precursors_12_25.csv",
    "causal_reflect": (
        ROOT / "data" / "xiong_2021_causal_reflect_precursors_12_25.csv"
    ),
    "causal_ramaswamy": (
        ROOT / "data" / "xiong_2021_causal_ramaswamy_precursors_12_25.csv"
    ),
    "seq_only_smooth": (
        ROOT / "data" / "xiong_2021_paper_precursors_12_25.csv"
    ),
}
ORIGIN = pd.Timestamp("2019-11-01")
FORECAST_START = pd.Timestamp("2019-12-01")
FORECAST_END = pd.Timestamp("2030-11-01")
HISTORY_MONTHS = 132
HORIZON = 132
CONDITION_COLUMNS = [
    "aa_max_prev",
    "skewness_prev",
    "ri_max_prev",
    "ri_min_target",
]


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


class PatchTSTConditioned(nn.Module):
    def __init__(
        self,
        seq_len: int = HISTORY_MONTHS,
        horizon: int = HORIZON,
        patch_len: int = 11,
        stride: int = 11,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        in_channels: int = 1,
        cond_dim: int = 4,
        conditioned: bool = True,
    ) -> None:
        super().__init__()
        if (seq_len - patch_len) % stride:
            raise ValueError("patch settings must cover the sequence exactly")
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        self.patch_len = patch_len
        self.stride = stride
        self.in_channels = in_channels
        self.patch_count = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len * in_channels, d_model)
        self.position = nn.Parameter(torch.zeros(1, self.patch_count, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cond_mlp = None
        if conditioned:
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, 2 * d_model),
            )
        self.head = nn.Linear(self.patch_count * d_model, horizon)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.ndim == 2:
            if self.in_channels != 1:
                raise ValueError("2D input requires in_channels=1")
            x = x.unsqueeze(-1)
        elif x.ndim != 3:
            raise ValueError("input must be [batch, time] or [batch, time, channel]")
        if x.shape[-1] != self.in_channels:
            raise ValueError("input channel count does not match in_channels")
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patches = patches.reshape(x.shape[0], self.patch_count, -1)
        z = self.patch_embed(patches) + self.position
        z = self.encoder(z)
        if self.cond_mlp is not None:
            if cond is None:
                raise ValueError("conditioned model requires cond")
            gamma_beta = self.cond_mlp(cond).view(x.shape[0], 2, z.shape[-1])
            gamma = gamma_beta[:, 0].unsqueeze(1)
            beta = gamma_beta[:, 1].unsqueeze(1)
            z = z * (1.0 + gamma) + beta
        return self.head(z.flatten(start_dim=1))


def build_training_arrays(feature_path: Path):
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    history = ssn.loc[ssn["date"] <= ORIGIN].copy()
    if history["date"].duplicated().any():
        raise RuntimeError("duplicate historical SSN months")

    features = pd.read_csv(feature_path, parse_dates=["origin_date"])
    train_features = features.loc[features["target_cycle"] < 25].copy()
    forecast_features = features.loc[features["target_cycle"] == 25].copy()
    if len(train_features) != 13 or len(forecast_features) != 1:
        raise RuntimeError("expected 13 training cycles and one SC25 forecast row")

    inputs, conditions, targets, masks, cycles = [], [], [], [], []
    history_index = history.set_index("date")
    for row in train_features.itertuples(index=False):
        origin = pd.Timestamp(row.origin_date)
        input_dates = pd.date_range(
            end=origin, periods=HISTORY_MONTHS, freq="MS"
        )
        target_dates = pd.date_range(
            start=origin + pd.DateOffset(months=1), periods=HORIZON, freq="MS"
        )
        if input_dates.min() < history["date"].min():
            raise RuntimeError(f"SC{row.target_cycle}: insufficient input history")
        x = history_index.loc[input_dates, "ssn_raw"].to_numpy(dtype=np.float32)
        target_frame = history_index.reindex(target_dates)
        y = target_frame["ssn_gaussian"].to_numpy(dtype=np.float32)
        mask = ~np.isnan(y)
        y_safe = np.where(mask, np.log1p(y), 0.0).astype(np.float32)
        cond = np.asarray(
            [getattr(row, name) for name in CONDITION_COLUMNS],
            dtype=np.float32,
        )
        inputs.append(np.log1p(x))
        conditions.append(cond)
        targets.append(y_safe)
        masks.append(mask.astype(np.float32))
        cycles.append(int(row.target_cycle))

    x_train = np.stack(inputs)
    c_train = np.stack(conditions)
    y_train = np.stack(targets)
    m_train = np.stack(masks)

    forecast = forecast_features.iloc[0]
    x_dates = pd.date_range(end=ORIGIN, periods=HISTORY_MONTHS, freq="MS")
    x_forecast = np.log1p(
        history_index.loc[x_dates, "ssn_raw"].to_numpy(dtype=np.float32)
    )[None, ...]
    c_forecast = np.asarray(
        [forecast[name] for name in CONDITION_COLUMNS], dtype=np.float32
    )[None, :]

    return {
        "x_train": x_train,
        "c_train": c_train,
        "y_train": y_train,
        "m_train": m_train,
        "cycles": cycles,
        "x_forecast": x_forecast,
        "c_forecast": c_forecast,
        "forecast_dates": pd.date_range(
            start=FORECAST_START, end=FORECAST_END, freq="MS"
        ),
        "input_dates": pd.date_range(
            end=ORIGIN, periods=HISTORY_MONTHS, freq="MS"
        ),
    }


def build_sequence_only_arrays():
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    history_raw = ssn.loc[ssn["date"] <= ORIGIN].copy().reset_index(drop=True)
    history_raw["causal_gaussian"] = gaussian_filter1d(
        history_raw["ssn_raw"].to_numpy(dtype=float),
        sigma=3.6,
        mode="reflect",
        truncate=4.0,
    )
    history = history_raw.set_index("date")
    cycle_rows = pd.read_csv(
        FEATURE_PATHS["paper"], parse_dates=["origin_date"]
    )
    train_rows = cycle_rows.loc[cycle_rows["target_cycle"] < 25]

    inputs, targets, masks, cycles = [], [], [], []
    for row in train_rows.itertuples(index=False):
        origin = pd.Timestamp(row.origin_date)
        input_dates = pd.date_range(
            end=origin, periods=HISTORY_MONTHS, freq="MS"
        )
        target_dates = pd.date_range(
            start=origin + pd.DateOffset(months=1), periods=HORIZON, freq="MS"
        )
        x = history.loc[input_dates, "causal_gaussian"].to_numpy(dtype=np.float32)
        target_frame = history.reindex(target_dates)
        y = target_frame["ssn_gaussian"].to_numpy(dtype=np.float32)
        mask = ~np.isnan(y)
        inputs.append(np.log1p(x))
        targets.append(np.where(mask, np.log1p(y), 0.0).astype(np.float32))
        masks.append(mask.astype(np.float32))
        cycles.append(int(row.target_cycle))

    x_dates = pd.date_range(end=ORIGIN, periods=HISTORY_MONTHS, freq="MS")
    x_forecast = np.log1p(
        history.loc[x_dates, "causal_gaussian"].to_numpy(dtype=np.float32)
    )[None, ...]
    return {
        "x_train": np.stack(inputs),
        "c_train": np.zeros((len(inputs), len(CONDITION_COLUMNS)), dtype=np.float32),
        "y_train": np.stack(targets),
        "m_train": np.stack(masks),
        "cycles": cycles,
        "x_forecast": x_forecast,
        "c_forecast": np.zeros((1, len(CONDITION_COLUMNS)), dtype=np.float32),
        "forecast_dates": pd.date_range(
            start=FORECAST_START, end=FORECAST_END, freq="MS"
        ),
        "input_dates": x_dates,
    }


def standardize_arrays(data: dict[str, object]):
    x_train = data["x_train"]
    c_train = data["c_train"]
    y_train = data["y_train"]
    mask = data["m_train"].astype(bool)

    x_mean = float(x_train.mean())
    x_std = float(x_train.std())
    y_mean = float(y_train[mask].mean())
    y_std = float(y_train[mask].std())
    c_mean = c_train.mean(axis=0)
    c_std = c_train.std(axis=0)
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
        "x_train": (x_train - x_mean) / x_std,
        "c_train": (c_train - c_mean) / c_std,
        "y_train": (y_train - y_mean) / y_std,
        "x_forecast": (data["x_forecast"] - x_mean) / x_std,
        "c_forecast": (data["c_forecast"] - c_mean) / c_std,
    }
    return normalized, scalers


def train_one_seed(
    arm: str,
    seed: int,
    epochs: int,
    run_root: Path,
    smoke: bool,
    experiment_id: str,
) -> dict[str, object]:
    seed_everything(seed)
    feature_path = FEATURE_PATHS[arm]
    conditioned = arm != "seq_only_smooth"
    data = (
        build_training_arrays(feature_path)
        if conditioned
        else build_sequence_only_arrays()
    )
    normalized, scalers = standardize_arrays(data)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = torch.tensor(normalized["x_train"], dtype=torch.float32, device=device)
    c_train = torch.tensor(normalized["c_train"], dtype=torch.float32, device=device)
    y_train = torch.tensor(normalized["y_train"], dtype=torch.float32, device=device)
    mask = torch.tensor(data["m_train"], dtype=torch.float32, device=device)
    x_forecast = torch.tensor(
        normalized["x_forecast"], dtype=torch.float32, device=device
    )
    c_forecast = torch.tensor(
        normalized["c_forecast"], dtype=torch.float32, device=device
    )

    model = PatchTSTConditioned(conditioned=conditioned).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    dataset = TensorDataset(x_train, c_train, y_train, mask)
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=True)
    history_rows = []
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_c, batch_y, batch_m in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = (
                model(batch_x, batch_c) if conditioned else model(batch_x)
            )
            reconstruction = (((prediction - batch_y) ** 2) * batch_m).sum() / (
                batch_m.sum()
            )
            target_peak = (batch_y * batch_m).max(dim=1).values
            prediction_peak = (prediction * batch_m).max(dim=1).values
            peak_loss = ((prediction_peak - target_peak) ** 2).mean()
            smooth_loss = (prediction[:, 1:] - prediction[:, :-1]).pow(2).mean()
            loss = reconstruction + 0.25 * peak_loss + 0.01 * smooth_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        scheduler.step()
        mean_loss = epoch_loss / len(loader)
        history_rows.append({"epoch": epoch, "train_loss": mean_loss})
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            print(
                f"{arm} seed={seed} epoch={epoch} loss={mean_loss:.6f}",
                flush=True,
            )

    model.eval()
    with torch.no_grad():
        standardized_prediction = (
            model(x_forecast, c_forecast)[0]
            if conditioned
            else model(x_forecast)[0]
        ).cpu().numpy()
    predicted_log = standardized_prediction * scalers["target_std"] + scalers[
        "target_mean"
    ]
    predicted_smooth = np.clip(np.expm1(predicted_log), 0.0, None)

    predictions = pd.DataFrame(
        {
            "model": f"PatchTST_{arm}",
            "arm": arm,
            "seed": seed,
            "date": data["forecast_dates"],
            "months_from_origin": np.arange(1, HORIZON + 1),
            "ssn_predicted_smoothed": predicted_smooth,
        }
    )
    run_root.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(run_root / "predictions.csv", index=False)
    pd.DataFrame(history_rows).to_csv(run_root / "train_history.csv", index=False)
    torch.save(model.state_dict(), run_root / "model_state_dict.pt")

    peak_index = int(np.argmax(predicted_smooth))
    run_config = {
        "experiment_id": experiment_id,
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "smoke": smoke,
        "optimizer": "AdamW",
        "learning_rate": 2e-3,
        "weight_decay": 1e-4,
        "architecture": {
            "seq_len": HISTORY_MONTHS,
            "horizon": HORIZON,
            "patch_len": 11,
            "stride": 11,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
        },
        "training_cycles": data["cycles"],
        "condition_features": CONDITION_COLUMNS if conditioned else [],
        "target_series": "ssn_gaussian",
        "input_series": "ssn_raw",
        "forecast_origin": str(ORIGIN.date()),
        "forecast_start": str(FORECAST_START.date()),
        "forecast_end": str(FORECAST_END.date()),
        "scalers": scalers,
    }
    (run_root / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = {
        "status": "PASS",
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "duration_seconds": time.time() - started,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "final_train_loss": float(history_rows[-1]["train_loss"]),
        "predicted_peak": float(predicted_smooth[peak_index]),
        "predicted_peak_date": str(
            pd.Timestamp(data["forecast_dates"][peak_index]).date()
        ),
        "predicted_min": float(predicted_smooth.min()),
        "predicted_max": float(predicted_smooth.max()),
        "predictions_sha256": sha256(run_root / "predictions.csv"),
    }
    (run_root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_root / "summary.md").write_text(
        "\n".join(
            [
                f"# PatchTST {arm} seed {seed}",
                "",
                f"- status: PASS",
                f"- final training loss: {metrics['final_train_loss']:.6f}",
                f"- predicted peak: {metrics['predicted_peak']:.4f}",
                f"- predicted peak date: {metrics['predicted_peak_date']}",
                f"- duration seconds: {metrics['duration_seconds']:.2f}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        choices=[
            "paper",
            "causal",
            "causal_reflect",
            "causal_ramaswamy",
            "seq_only_smooth",
        ],
        required=True,
    )
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    experiment_dir = ROOT / "experiments" / args.experiment_id
    config_path = experiment_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = "smoke" if args.smoke else "full"
    arm_root = experiment_dir / "runs" / f"{stamp}_{args.arm}_{suffix}"
    arm_root.mkdir(parents=True, exist_ok=False)

    all_metrics = []
    for seed in args.seeds:
        run_root = arm_root / f"seed{seed}"
        metrics = train_one_seed(
            arm=args.arm,
            seed=seed,
            epochs=args.epochs,
            run_root=run_root,
            smoke=args.smoke,
            experiment_id=args.experiment_id,
        )
        all_metrics.append(metrics)

    prediction_frames = [
        pd.read_csv(arm_root / f"seed{seed}" / "predictions.csv")
        for seed in args.seeds
    ]
    prediction_stack = np.stack(
        [frame["ssn_predicted_smoothed"].to_numpy() for frame in prediction_frames]
    )
    ensemble = prediction_frames[0][
        ["model", "arm", "date", "months_from_origin"]
    ].copy()
    ensemble["model"] = f"PatchTST_{args.arm}_median"
    ensemble["seed"] = "median"
    ensemble["ssn_predicted_smoothed"] = np.median(prediction_stack, axis=0)
    ensemble["ensemble_q10"] = np.quantile(prediction_stack, 0.1, axis=0)
    ensemble["ensemble_q90"] = np.quantile(prediction_stack, 0.9, axis=0)
    ensemble.to_csv(arm_root / "ensemble_predictions.csv", index=False)

    manifest = {
        "experiment_id": args.experiment_id,
        "arm": args.arm,
        "smoke": args.smoke,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "code": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (Path(__file__), config_path)
        },
        "data": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (SSN_PATH, FEATURE_PATHS[args.arm])
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (arm_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (arm_root / "metrics.json").write_text(
        json.dumps(all_metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    code_snapshot = arm_root / "code_snapshot"
    code_snapshot.mkdir()
    shutil.copy2(Path(__file__), code_snapshot / Path(__file__).name)
    shutil.copy2(config_path, code_snapshot / config_path.name)
    print(json.dumps({"arm_root": str(arm_root), "metrics": all_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
