"""Screen event-conditioned local corrections for the two-stage PR24 route."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_stage2_event_screen"
SEEDS = (2019, 2020, 2021, 2022, 2023)
FOLDS = (1, 2, 3, 4, 5)
TRACKS = {
    "raw": {
        "id": "RAW",
        "base_glob": "results/*_B26M-MT-BASE-A1_F{fold}_seed{seed}",
    },
    "smooth13": {
        "id": "S13",
        "base_glob": "results/*_B26M-A0SMOOTH13-1749-2026-04_F{fold}_seed{seed}",
    },
}
CANDIDATES = (
    "PR24 base",
    "V0 all4",
    "S2 time",
    "S2 time + soft amplitude",
    "S2 peak only",
    "V0 all4 + S2 time",
    "V0 all4 + S2 time + soft amplitude",
    "V0 all4 + S2 peak only",
    "Oracle time",
    "Oracle time + soft amplitude",
    "Oracle peak only",
    "V0 all4 + oracle time + soft amplitude",
)
DEPLOY_PLOT = (
    "V0 all4",
    "S2 time",
    "S2 time + soft amplitude",
    "S2 peak only",
    "V0 all4 + S2 time",
    "V0 all4 + S2 time + soft amplitude",
    "V0 all4 + S2 peak only",
)


def one(glob_pattern: str, label: str) -> Path:
    paths = sorted(ROOT.glob(glob_pattern))
    if len(paths) != 1:
        raise RuntimeError(f"{label}: expected one path, found {len(paths)}")
    return paths[0]


def physical_curve(pred_z: np.ndarray, mean: float, scale: float) -> np.ndarray:
    values = pred_z[..., 0] * scale + mean
    return np.clip(values, 0.0, None)


def physical_events(events: np.ndarray, mean: float, scale: float) -> np.ndarray:
    values = events.astype(float).copy()
    values[:, 0] = values[:, 0] * scale + mean
    values[:, 1] *= 12.0
    values[:, 2] = values[:, 2] * scale + mean
    values[:, 3] *= 12.0
    return values


def local_event_correction(
    base_curve: np.ndarray,
    events: np.ndarray,
    masks: np.ndarray,
    use_amplitude: bool,
    use_trough: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    curves = []
    activated = []
    positions = np.arange(1, base_curve.shape[1] + 1, dtype=float)
    for curve, event, mask in zip(base_curve, events, masks):
        result = curve.astype(float).copy()
        used = False
        displacement = np.zeros_like(positions)
        components = (
            (0, 1, "peak", 6.0, 4.0),
            (2, 3, "trough", 8.0, 4.5),
        )
        for value_index, time_index, kind, max_shift, width in components:
            if kind == "trough" and not use_trough:
                continue
            if not bool(mask[time_index]):
                continue
            target_month = float(event[time_index])
            if not 1.0 <= target_month <= float(curve.size):
                continue
            native_index = int(
                np.argmax(curve) if kind == "peak" else np.argmin(curve)
            )
            native_month = float(native_index + 1)
            shift = target_month - native_month
            if abs(shift) > max_shift:
                continue
            displacement += 0.75 * shift * np.exp(
                -0.5 * ((positions - target_month) / width) ** 2
            )
            used = True
        if np.any(displacement):
            result = np.interp(
                positions - displacement,
                positions,
                result,
                left=float(result[0]),
                right=float(result[-1]),
            )
        if use_amplitude:
            amplitude_components = (
                (0, 1, 0.25, 2.5),
                (2, 3, 0.10, 2.5),
            )
            for value_index, time_index, shrink, width in amplitude_components:
                if time_index == 3 and not use_trough:
                    continue
                if not bool(mask[time_index]):
                    continue
                target_month = float(event[time_index])
                if not 1.0 <= target_month <= float(curve.size):
                    continue
                target_index = min(
                    int(round(target_month)) - 1,
                    int(curve.size) - 1,
                )
                delta = shrink * (
                    float(event[value_index]) - float(result[target_index])
                )
                if abs(delta) > 1e-12:
                    result += delta * np.exp(
                        -0.5 * ((positions - target_month) / width) ** 2
                    )
                    used = True
        curves.append(np.clip(result, 0.0, None))
        activated.append(used)
    return np.stack(curves), np.asarray(activated, dtype=bool)


def window_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    abs_error = np.abs(pred - truth)
    squared_error = (pred - truth) ** 2
    rows: dict[str, float] = {
        "full_mae": float(abs_error.mean()),
        "full_rmse": float(np.sqrt(squared_error.mean())),
    }
    peak_indices = []
    trough_indices = []
    for index, curve in enumerate(truth):
        peak = int(np.argmax(curve))
        trough = int(np.argmin(curve))
        edge = max(float(curve[0]), float(curve[-1]))
        if 2 <= peak <= curve.size - 3 and float(curve[peak]) - edge >= 0.5:
            peak_indices.append(index)
        lower_edge = min(float(curve[0]), float(curve[-1]))
        if (
            2 <= trough <= curve.size - 3
            and lower_edge - float(curve[trough]) >= 0.5
        ):
            trough_indices.append(index)
    for name, indices, mode in (
        ("peak", peak_indices, "max"),
        ("trough", trough_indices, "min"),
    ):
        rows[f"{name}_windows"] = float(len(indices))
        if not indices:
            rows[f"{name}_time_mae"] = np.nan
            rows[f"{name}_amplitude_mae"] = np.nan
            rows[f"{name}_region_mae"] = np.nan
            rows[f"{name}_region_rmse"] = np.nan
            continue
        time_errors = []
        amplitude_errors = []
        region_errors = []
        region_squared_errors = []
        for index in indices:
            true_curve = truth[index]
            pred_curve = pred[index]
            true_index = int(
                np.argmax(true_curve) if mode == "max" else np.argmin(true_curve)
            )
            pred_index = int(
                np.argmax(pred_curve) if mode == "max" else np.argmin(pred_curve)
            )
            time_errors.append(abs(pred_index - true_index))
            amplitude_errors.append(
                abs(float(pred_curve[pred_index]) - float(true_curve[true_index]))
            )
            left = max(0, true_index - 3)
            right = min(true_curve.size, true_index + 4)
            region_errors.append(
                float(np.mean(np.abs(pred_curve[left:right] - true_curve[left:right])))
            )
            region_squared_errors.append(
                float(
                    np.mean(
                        (pred_curve[left:right] - true_curve[left:right]) ** 2
                    )
                )
            )
        rows[f"{name}_time_mae"] = float(np.mean(time_errors))
        rows[f"{name}_amplitude_mae"] = float(np.mean(amplitude_errors))
        rows[f"{name}_region_mae"] = float(np.mean(region_errors))
        rows[f"{name}_region_rmse"] = float(
            np.sqrt(np.mean(region_squared_errors))
        )
    return rows


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_summary(summary: pd.DataFrame) -> None:
    for track in TRACKS:
        frame = summary.loc[summary["track"] == track].set_index("candidate").loc[list(CANDIDATES)]
        colors = [
            "#555555",
            "#0072B2",
            "#009E73",
            "#D55E00",
            "#007A5A",
            "#56B4E9",
            "#CC79A7",
            "#6A51A3",
            "#BBBBBB",
            "#999999",
            "#777777",
            "#E69F00",
        ]
        fig, ax = plt.subplots(figsize=(11.5, 5.0))
        indices = np.arange(len(CANDIDATES))
        ax.bar(indices, frame["full_mae"], color=colors, alpha=0.88)
        ax.set_xticks(indices, CANDIDATES, rotation=32, ha="right", fontsize=7.5)
        ax.set_ylabel("Full 24-month MAE")
        ax.grid(axis="y", color="#DDDDDD", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(
            f"Stage 2 event-conditioned screen - {track}",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        for index, value in enumerate(frame["full_mae"]):
            ax.text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
        fig.text(
            0.01,
            0.01,
            "All candidates use only out-of-fold test events; oracle rows are non-deployable upper bounds.",
            fontsize=7,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        save_figure(fig, OUT / f"stage2_full_mae_{track}")


def plot_delta_summary(
    summary: pd.DataFrame,
    track: str,
    prefix: str,
    output_dir: Path = OUT,
) -> None:
    frame = summary.loc[summary["track"] == track].set_index("candidate").loc[list(DEPLOY_PLOT)]
    y = np.arange(len(DEPLOY_PLOT))
    height = 0.24
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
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
    ax.set_yticks(y, DEPLOY_PLOT)
    ax.invert_yaxis()
    ax.set_xlabel("MAE change vs PR24 base (%)")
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
        f"Stage 2 relative change - {track}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "Negative is better. Oracle rows are omitted; event inputs are out-of-fold predictions.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save_figure(fig, output_dir / f"{prefix}_{track}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    for track, info in TRACKS.items():
        for seed in SEEDS:
            for fold in FOLDS:
                stage1 = one(
                    f"results/*_B26M-STAGE1-{info['id']}_F{fold}_seed{seed}",
                    f"{track} seed{seed} fold{fold} Stage1",
                )
                base = one(
                    info["base_glob"].format(fold=fold, seed=seed),
                    f"{track} seed{seed} fold{fold} base",
                )
                all4 = one(
                    f"results/*_B26M-V0-ALL4-{info['id']}_F{fold}_seed{seed}",
                    f"{track} seed{seed} fold{fold} all4",
                )
                meta = json.loads(
                    (stage1 / "cv_window_meta.json").read_text(encoding="utf-8")
                )
                for name, directory in (("base", base), ("all4", all4)):
                    other_meta = json.loads(
                        (directory / "cv_window_meta.json").read_text(encoding="utf-8")
                    )
                    if other_meta["window_target_starts"] != meta["window_target_starts"]:
                        errors.append(
                            f"{track}/seed{seed}/fold{fold}: {name} window alignment"
                        )
                mean = float(meta["scaler_mean"][-1])
                scale = float(meta["scaler_scale"][-1])
                truth = np.load(base / "true.npy")
                if not np.allclose(truth, np.load(all4 / "true.npy")):
                    errors.append(f"{track}/seed{seed}/fold{fold}: all4 truth mismatch")
                truth_phys = physical_curve(truth, mean, scale)
                base_phys = physical_curve(np.load(base / "pred.npy"), mean, scale)
                all4_phys = physical_curve(np.load(all4 / "pred.npy"), mean, scale)
                event_pred = physical_events(
                    np.load(stage1 / "event_pred.npy"), mean, scale
                )
                event_true = physical_events(
                    np.load(stage1 / "event_true.npy"), mean, scale
                )
                masks = np.load(stage1 / "event_mask.npy") > 0
                if not (
                    base_phys.shape == all4_phys.shape == truth_phys.shape
                    and event_pred.shape[0] == truth_phys.shape[0]
                ):
                    errors.append(
                        f"{track}/seed{seed}/fold{fold}: window count/shape mismatch"
                    )
                    continue
                curves = {
                    "PR24 base": (base_phys, np.zeros(len(base_phys), dtype=bool)),
                    "V0 all4": (all4_phys, np.zeros(len(base_phys), dtype=bool)),
                }
                curves["S2 time"] = local_event_correction(
                    base_phys, event_pred, masks, False
                )
                curves["S2 time + soft amplitude"] = local_event_correction(
                    base_phys, event_pred, masks, True
                )
                curves["S2 peak only"] = local_event_correction(
                    base_phys, event_pred, masks, True, use_trough=False
                )
                curves["V0 all4 + S2 time"] = local_event_correction(
                    all4_phys, event_pred, masks, False
                )
                curves["V0 all4 + S2 time + soft amplitude"] = local_event_correction(
                    all4_phys, event_pred, masks, True
                )
                curves["V0 all4 + S2 peak only"] = local_event_correction(
                    all4_phys, event_pred, masks, True, use_trough=False
                )
                curves["Oracle time"] = local_event_correction(
                    base_phys, event_true, masks, False
                )
                curves["Oracle time + soft amplitude"] = local_event_correction(
                    base_phys, event_true, masks, True
                )
                curves["Oracle peak only"] = local_event_correction(
                    base_phys, event_true, masks, True, use_trough=False
                )
                curves["V0 all4 + oracle time + soft amplitude"] = (
                    local_event_correction(all4_phys, event_true, masks, True)
                )
                for label, (prediction, activated) in curves.items():
                    metrics = window_metrics(prediction, truth_phys)
                    rows.append(
                        {
                            "track": track,
                            "seed": seed,
                            "fold": fold,
                            "candidate": label,
                            "windows": len(prediction),
                            "activation_rate": float(np.mean(activated)),
                            **metrics,
                        }
                    )
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "candidate_detail.csv", index=False)
    summary = (
        detail.groupby(["track", "candidate"], as_index=False)
        .agg(
            folds=("fold", "nunique"),
            seeds=("seed", "nunique"),
            full_mae=("full_mae", "mean"),
            full_rmse=("full_rmse", "mean"),
            activation_rate=("activation_rate", "mean"),
            peak_windows=("peak_windows", "mean"),
            peak_time_mae=("peak_time_mae", "mean"),
            peak_amplitude_mae=("peak_amplitude_mae", "mean"),
            peak_region_mae=("peak_region_mae", "mean"),
            peak_region_rmse=("peak_region_rmse", "mean"),
            trough_windows=("trough_windows", "mean"),
            trough_time_mae=("trough_time_mae", "mean"),
            trough_amplitude_mae=("trough_amplitude_mae", "mean"),
            trough_region_mae=("trough_region_mae", "mean"),
            trough_region_rmse=("trough_region_rmse", "mean"),
        )
    )
    baseline = summary.loc[summary["candidate"] == "PR24 base"].set_index("track")
    for column in ("full_mae", "peak_region_mae", "trough_region_mae"):
        summary[f"{column}_delta_pct"] = summary.apply(
            lambda row: (row[column] / baseline.loc[row["track"], column] - 1.0)
            * 100.0,
            axis=1,
        )
    summary = summary.sort_values(["track", "candidate"])
    summary.to_csv(OUT / "candidate_summary.csv", index=False)
    plot_summary(summary)
    for track in TRACKS:
        plot_delta_summary(summary, track, "stage2_delta_vs_PR24_base")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "seeds": list(SEEDS),
        "folds": list(FOLDS),
        "tracks": list(TRACKS),
        "expected_candidate_rows": 600,
        "checked_candidate_rows": len(detail),
        "figures_png": 4,
        "figures_pdf": 4,
        "deployable_candidates": [
            "PR24 base",
            "V0 all4",
            "S2 time",
            "S2 time + soft amplitude",
            "S2 peak only",
            "V0 all4 + S2 time",
            "V0 all4 + S2 time + soft amplitude",
            "V0 all4 + S2 peak only",
        ],
        "oracle_upper_bounds": [
            "Oracle time",
            "Oracle time + soft amplitude",
            "Oracle peak only",
            "V0 all4 + oracle time + soft amplitude",
        ],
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
