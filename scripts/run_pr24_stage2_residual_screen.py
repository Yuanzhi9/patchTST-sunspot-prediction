"""Train a low-dimensional event-conditioned residual for Stage 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PatchTST_supervised"))
sys.path.insert(0, str(ROOT / "scripts"))

from data_provider.cv5_event_data import build_cv5_event_data  # noqa: E402
from exp.exp_main import _load_checkpoint  # noqa: E402
from models import PatchTSTEventOnly, PatchTSTMultiTask  # noqa: E402

from evaluate_pr24_stage2_event_screen import (  # noqa: E402
    local_event_correction,
    physical_curve,
    physical_events,
    window_metrics,
)


OUT = ROOT / "analysis/pr24_stage2_residual_screen"
SEEDS = (2019, 2020, 2021, 2022, 2023)
FOLDS = (1, 2, 3, 4, 5)
TRACKS = {
    "raw": {
        "id": "RAW",
        "base_des": "B26M-V0-ALL4-RAW",
    },
    "smooth13": {
        "id": "S13",
        "base_des": "B26M-V0-ALL4-S13",
    },
}
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_summary(summary: pd.DataFrame) -> None:
    candidates = (
        "Stage2 analytic",
        "Stage2 ridge",
        "Stage2 ridge peak",
        "Stage2 ridge peak gated",
        "Stage2 ridge oracle",
        "Stage2 ridge peak oracle",
        "Stage2 ridge peak gated oracle",
    )
    for track in TRACKS:
        frame = summary.loc[summary["track"] == track].set_index("candidate").loc[list(candidates)]
        y = np.arange(len(candidates))
        height = 0.24
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        ax.barh(
            y - height,
            frame["full_mae_delta_pct"],
            height=height,
            color="#4C78A8",
            label="Full cycle",
        )
        ax.barh(
            y,
            frame["peak_region_mae_delta_pct"],
            height=height,
            color="#D55E00",
            label="Peak +/- 3 months",
        )
        ax.barh(
            y + height,
            frame["trough_region_mae_delta_pct"],
            height=height,
            color="#009E73",
            label="Trough +/- 3 months",
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y, candidates)
        ax.invert_yaxis()
        ax.set_xlabel("MAE change vs V0 all4 base (%)")
        ax.grid(axis="x", color="#DDDDDD", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            frameon=False,
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            borderaxespad=0,
        )
        ax.set_title(
            f"Stage 2 learned residual screen - {track}",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        fig.text(
            0.01,
            0.01,
            "Negative is better. Stage2 ridge uses predicted events; oracle row is an upper bound.",
            fontsize=7,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        save_figure(fig, OUT / f"stage2_residual_delta_{track}")


def find_config(des: str, fold: int, seed: int) -> Path:
    paths = sorted((ROOT / "configs").glob(f"{des}_*F{fold}_*.json"))
    matches = []
    for path in paths:
        config = json.loads(path.read_text(encoding="utf-8"))
        if int(config["params"].get("random_seed", -1)) == seed:
            matches.append(path)
    if len(matches) != 1:
        raise RuntimeError(f"{des}/F{fold}/seed{seed}: configs={len(matches)}")
    return matches[0]


def find_result(des: str, fold: int, seed: int) -> Path:
    paths = sorted(ROOT.glob(f"results/*_{des}_F{fold}_seed{seed}"))
    if len(paths) != 1:
        raise RuntimeError(f"{des}/F{fold}/seed{seed}: results={len(paths)}")
    return paths[0]


def load_model(config: dict, model_cls, device: torch.device):
    args = SimpleNamespace(**config["params"])
    model = model_cls.Model(args).float().to(device)
    checkpoint = _load_checkpoint(
        str(ROOT / "checkpoints" / config["setting"] / "full_checkpoint.pth")
    )
    state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
    model.load_state_dict(state)
    model.eval()
    return model


def collect_split(
    bundle,
    flag: str,
    base_model,
    event_model,
    mean: float,
    scale: float,
    device: torch.device,
) -> dict[str, np.ndarray]:
    _, loader = bundle[flag]
    base_curves = []
    true_curves = []
    true_events = []
    pred_events = []
    masks = []
    with torch.no_grad():
        for batch_x, batch_y, _, _, event_y, event_mask in loader:
            batch_x = batch_x.float().to(device)
            base_curve, _ = base_model(batch_x)
            base_curve = base_curve[:, -24:, -1:]
            true_curve = batch_y[:, -24:, -1:]
            event_prediction = event_model(batch_x)
            base_curves.append(base_curve.cpu().numpy())
            true_curves.append(true_curve.numpy())
            true_events.append(event_y.numpy())
            pred_events.append(event_prediction.cpu().numpy())
            masks.append(event_mask.numpy())
    base_z = np.concatenate(base_curves)
    true_z = np.concatenate(true_curves)
    return {
        "base": physical_curve(base_z, mean, scale),
        "truth": physical_curve(true_z, mean, scale),
        "true_events": physical_events(np.concatenate(true_events), mean, scale),
        "pred_events": physical_events(np.concatenate(pred_events), mean, scale),
        "masks": np.concatenate(masks) > 0,
    }


def basis_values(
    event: np.ndarray,
    mask: np.ndarray,
    use_trough: bool = True,
) -> np.ndarray:
    positions = np.arange(1.0, 25.0)
    columns = []
    time_indices = (1, 3) if use_trough else (1,)
    for time_index in time_indices:
        if not bool(mask[time_index]) or not 1.0 <= event[time_index] <= 24.0:
            columns.append(np.zeros_like(positions))
        else:
            columns.append(
                np.exp(-0.5 * ((positions - event[time_index]) / 3.5) ** 2)
            )
    return np.stack(columns, axis=1)


def coefficient_targets(
    base_curve: np.ndarray,
    truth: np.ndarray,
    events: np.ndarray,
    masks: np.ndarray,
    use_trough: bool = True,
) -> np.ndarray:
    rows = []
    for current, target, event, mask in zip(base_curve, truth, events, masks):
        basis = basis_values(event, mask, use_trough=use_trough)
        if not np.any(basis):
            rows.append([0.0] * basis.shape[1])
            continue
        coefficients, *_ = np.linalg.lstsq(basis, target - current, rcond=None)
        rows.append(np.clip(coefficients, -100.0, 100.0))
    return np.asarray(rows)


def event_features(
    base_curve: np.ndarray,
    events: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    rows = []
    for current, event, mask in zip(base_curve, events, masks):
        rows.append(
            [
                event[0] / 100.0,
                event[1] / 24.0,
                event[2] / 100.0,
                event[3] / 24.0,
                float(mask[1]),
                float(mask[3]),
                float(np.mean(current)) / 100.0,
                float(np.max(current)) / 100.0,
                float(np.min(current)) / 100.0,
                float(current[-1]) / 100.0,
            ]
        )
    return np.asarray(rows)


def apply_learned(
    base_curve: np.ndarray,
    events: np.ndarray,
    masks: np.ndarray,
    coefficients: np.ndarray,
    use_trough: bool = True,
    gate_shift: float | None = None,
) -> np.ndarray:
    result = []
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim == 1:
        coefficients = coefficients[:, None]
    for current, event, mask, coefficient in zip(
        base_curve, events, masks, coefficients
    ):
        coefficient = coefficient.copy()
        if gate_shift is not None:
            peak_position = float(np.argmax(current) + 1)
            if (
                not bool(mask[1])
                or not 1.0 <= float(event[1]) <= 24.0
                or abs(float(event[1]) - peak_position) > gate_shift
            ):
                coefficient[0] = 0.0
            if use_trough and coefficient.size > 1:
                trough_position = float(np.argmin(current) + 1)
                if (
                    not bool(mask[3])
                    or not 1.0 <= float(event[3]) <= 24.0
                    or abs(float(event[3]) - trough_position) > 8.0
                ):
                    coefficient[1] = 0.0
        corrected = current + basis_values(
            event, mask, use_trough=use_trough
        ) @ coefficient
        result.append(np.clip(corrected, 0.0, None))
    return np.stack(result)


def fit_coefficient_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_data: dict[str, np.ndarray],
    use_trough: bool,
    gate_shift: float | None,
) -> tuple[Ridge, StandardScaler, float]:
    feature_scaler = StandardScaler().fit(train_x)
    train_x_scaled = feature_scaler.transform(train_x)
    val_x_scaled = feature_scaler.transform(val_x)
    best_alpha = None
    best_score = np.inf
    for alpha in ALPHAS:
        candidate_model = Ridge(alpha=alpha)
        candidate_model.fit(train_x_scaled, train_y)
        corrected = apply_learned(
            val_data["base"],
            val_data["pred_events"],
            val_data["masks"],
            candidate_model.predict(val_x_scaled),
            use_trough=use_trough,
            gate_shift=gate_shift,
        )
        score = float(np.mean(np.abs(corrected - val_data["truth"])))
        if score < best_score:
            best_alpha = alpha
            best_score = score
    model = Ridge(alpha=best_alpha)
    model.fit(train_x_scaled, train_y)
    return model, feature_scaler, float(best_alpha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    args = parser.parse_args()
    seeds = tuple(args.seed) if args.seed else SEEDS
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    selected_alphas = []
    for track, info in TRACKS.items():
        for seed in seeds:
            for fold in args.folds:
                stage1_config_path = find_config(
                    f"B26M-STAGE1-{info['id']}", fold, seed
                )
                stage1_config = json.loads(
                    stage1_config_path.read_text(encoding="utf-8")
                )
                base_config_path = find_config(info["base_des"], fold, seed)
                base_config = json.loads(
                    base_config_path.read_text(encoding="utf-8")
                )
                stage1_args = SimpleNamespace(**stage1_config["params"])
                stage1_args.event_layout = "stage1"
                bundle = build_cv5_event_data(stage1_args)
                base_model = load_model(base_config, PatchTSTMultiTask, device)
                event_model = load_model(stage1_config, PatchTSTEventOnly, device)
                meta = bundle["test"][0].metadata()
                mean = float(meta["scaler_mean"][-1])
                scale = float(meta["scaler_scale"][-1])
                data = {
                    flag: collect_split(
                        bundle, flag, base_model, event_model, mean, scale, device
                    )
                    for flag in ("train", "val", "test")
                }
                saved_events = physical_events(
                    np.load(
                        find_result(
                            f"B26M-STAGE1-{info['id']}", fold, seed
                        )
                        / "event_pred.npy"
                    ),
                    mean,
                    scale,
                )
                if not np.allclose(
                    saved_events, data["test"]["pred_events"], atol=1e-5
                ):
                    errors.append(f"{track}/seed{seed}/F{fold}: Stage1 event mismatch")
                train_x = event_features(
                    data["train"]["base"],
                    data["train"]["true_events"],
                    data["train"]["masks"],
                )
                val_x = event_features(
                    data["val"]["base"],
                    data["val"]["pred_events"],
                    data["val"]["masks"],
                )
                test_x = event_features(
                    data["test"]["base"],
                    data["test"]["pred_events"],
                    data["test"]["masks"],
                )
                oracle_x = event_features(
                    data["test"]["base"],
                    data["test"]["true_events"],
                    data["test"]["masks"],
                )
                predictions = {
                    "PR24 base": data["test"]["base"],
                    "Stage2 analytic": local_event_correction(
                        data["test"]["base"],
                        data["test"]["pred_events"],
                        data["test"]["masks"],
                        True,
                    )[0],
                }
                for suffix, use_trough, gate_shift in (
                    ("", True, None),
                    (" peak", False, None),
                    (" peak gated", False, 6.0),
                ):
                    train_y = coefficient_targets(
                        data["train"]["base"],
                        data["train"]["truth"],
                        data["train"]["true_events"],
                        data["train"]["masks"],
                        use_trough=use_trough,
                    )
                    model, feature_scaler, best_alpha = fit_coefficient_model(
                        train_x,
                        train_y,
                        val_x,
                        data["val"],
                        use_trough,
                        gate_shift,
                    )
                    predictions[f"Stage2 ridge{suffix}"] = apply_learned(
                        data["test"]["base"],
                        data["test"]["pred_events"],
                        data["test"]["masks"],
                        model.predict(feature_scaler.transform(test_x)),
                        use_trough=use_trough,
                        gate_shift=gate_shift,
                    )
                    predictions[f"Stage2 ridge{suffix} oracle"] = apply_learned(
                        data["test"]["base"],
                        data["test"]["true_events"],
                        data["test"]["masks"],
                        model.predict(feature_scaler.transform(oracle_x)),
                        use_trough=use_trough,
                        gate_shift=gate_shift,
                    )
                    selected_alphas.append(
                        {
                            "track": track,
                            "seed": seed,
                            "fold": fold,
                            "variant": suffix.strip() or "peak_trough",
                            "alpha": best_alpha,
                        }
                    )
                for candidate, prediction in predictions.items():
                    rows.append(
                        {
                            "track": track,
                            "seed": seed,
                            "fold": fold,
                            "candidate": candidate,
                            **window_metrics(prediction, data["test"]["truth"]),
                        }
                    )
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "detail.csv", index=False)
    summary = (
        detail.groupby(["track", "candidate"], as_index=False)
        .agg(
            folds=("fold", "nunique"),
            seeds=("seed", "nunique"),
            full_mae=("full_mae", "mean"),
            full_rmse=("full_rmse", "mean"),
            peak_time_mae=("peak_time_mae", "mean"),
            peak_amplitude_mae=("peak_amplitude_mae", "mean"),
            peak_region_mae=("peak_region_mae", "mean"),
            peak_region_rmse=("peak_region_rmse", "mean"),
            trough_time_mae=("trough_time_mae", "mean"),
            trough_amplitude_mae=("trough_amplitude_mae", "mean"),
            trough_region_mae=("trough_region_mae", "mean"),
            trough_region_rmse=("trough_region_rmse", "mean"),
        )
        .sort_values(["track", "candidate"])
    )
    baseline = summary.loc[summary["candidate"] == "PR24 base"].set_index("track")
    for column in ("full_mae", "peak_region_mae", "trough_region_mae"):
        summary[f"{column}_delta_pct"] = summary.apply(
            lambda row: (row[column] / baseline.loc[row["track"], column] - 1.0)
            * 100.0,
            axis=1,
        )
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(selected_alphas).to_csv(OUT / "selected_alpha.csv", index=False)
    plot_summary(summary)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "seeds": list(seeds),
        "folds": args.folds,
        "tracks": list(TRACKS),
        "expected_rows": len(TRACKS) * len(seeds) * len(args.folds) * 8,
        "checked_rows": len(detail),
        "figures_png": 2,
        "figures_pdf": 2,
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
