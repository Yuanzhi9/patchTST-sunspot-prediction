"""Summarize and audit the PR24 event-only Stage 1 experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_stage1_full"
V0_CV5 = ROOT / "analysis/pr24_multitask_v0_cv5"
V0_CHRONO = ROOT / "analysis/pr24_multitask_v0_chrono"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
FOLDS = (1, 2, 3, 4, 5)
TRACKS = {
    "raw": {
        "id": "RAW",
        "data": "sunspot_with_cycle_monthly_2026-10.csv",
        "kind": "raw",
    },
    "smooth13": {
        "id": "S13",
        "data": "sunspot_with_cycle_smoothed13_2026-04.csv",
        "kind": "smooth13",
    },
}
TASKS = ("peak_amplitude", "peak_time", "trough_amplitude", "trough_time")
TASK_LABELS = {
    "peak_amplitude": "Peak amplitude",
    "peak_time": "Peak time",
    "trough_amplitude": "Trough amplitude",
    "trough_time": "Trough time",
}
V0_COLUMNS = {
    "raw": {
        "peak_amplitude": "next_peak_raw",
        "peak_time": "months_to_next_peak",
        "trough_time": "months_to_next_trough",
    },
    "smooth13": {
        "peak_amplitude": "next_peak_smooth13",
        "peak_time": "months_to_next_peak",
        "trough_time": "months_to_next_trough",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def load_v0_cv5(track: str, task: str, seed: int) -> float:
    column = V0_COLUMNS[track].get(task)
    if column is None:
        return np.nan
    path = V0_CV5 / track / f"seed{seed}" / "aux_summary.csv"
    frame = pd.read_csv(path)
    return float(frame.loc[frame["column"] == column, "mae_mean"].iloc[0])


def load_v0_chrono(track: str, target: int, task: str, seed: int) -> float:
    column = V0_COLUMNS[track].get(task)
    if column is None:
        return np.nan
    path = (
        V0_CHRONO
        / track
        / f"TSC{target}"
        / f"all4_seed{seed}"
        / "aux_summary.csv"
    )
    frame = pd.read_csv(path)
    return float(frame.loc[frame["column"] == column, "mae_mean"].iloc[0])


def audit_runs(errors: list[str]) -> tuple[int, int]:
    checked_cv5 = 0
    checked_chrono = 0
    for track, track_info in TRACKS.items():
        data = ROOT / "PatchTST_supervised/dataset" / track_info["data"]
        for seed in SEEDS:
            for fold in FOLDS:
                marker = f"B26M-STAGE1-{track_info['id']}_F{fold}_seed{seed}"
                results = sorted((ROOT / "results").glob(f"*_{marker}"))
                configs = sorted(
                    (ROOT / "configs").glob(
                        f"B26M-STAGE1-{track_info['id']}_stage1_F{fold}_seed{seed}_*.json"
                    )
                )
                if len(results) != 1 or len(configs) != 1:
                    errors.append(f"CV5 {track}/seed{seed}/fold{fold}: result/config count")
                    continue
                config = json.loads(configs[0].read_text(encoding="utf-8"))
                params = config["params"]
                if (
                    params["model"] != "PatchTSTEventOnly"
                    or params["event_layout"] != "stage1"
                    or int(params["stage1_head_hidden"]) != 64
                    or int(params["pred_len"]) != 24
                ):
                    errors.append(f"{configs[0].name}: stage1 config mismatch")
                if config["data_sha256"] != sha256(data):
                    errors.append(f"{configs[0].name}: data hash mismatch")
                checked_cv5 += 1

        for target in TARGETS:
            labels = (
                ROOT
                / f"analysis/pr24_multitask_extrema/v0_labels/{track}_target_SC{target}/event_labels_all_windows.csv"
            )
            cv = ROOT / f"configs/chrono_target_SC{target}_{track}.json"
            for seed in SEEDS:
                marker = (
                    f"B26M-STAGE1-{track_info['id']}-TSC{target}_F1_seed{seed}"
                )
                results = sorted((ROOT / "results").glob(f"*_{marker}"))
                configs = sorted(
                    (ROOT / "configs").glob(
                        f"B26M-STAGE1-{track_info['id']}-TSC{target}_stage1_F1_seed{seed}_*.json"
                    )
                )
                eval_dir = OUT / "chrono" / track / f"TSC{target}" / f"seed{seed}"
                if (
                    len(results) != 1
                    or len(configs) != 1
                    or not (eval_dir / "event_summary.csv").exists()
                ):
                    errors.append(
                        f"chrono {track}/SC{target}/seed{seed}: result/config/eval count"
                    )
                    continue
                config = json.loads(configs[0].read_text(encoding="utf-8"))
                params = config["params"]
                if (
                    params["model"] != "PatchTSTEventOnly"
                    or params["event_layout"] != "stage1"
                    or int(params["stage1_head_hidden"]) != 64
                    or params["event_target_kind"] != track_info["kind"]
                ):
                    errors.append(f"{configs[0].name}: chrono config mismatch")
                if config["data_sha256"] != sha256(data):
                    errors.append(f"{configs[0].name}: data hash mismatch")
                if config["event_labels_sha256"] != sha256(labels):
                    errors.append(f"{configs[0].name}: label hash mismatch")
                if config["cv_sha256"] != sha256(cv):
                    errors.append(f"{configs[0].name}: CV hash mismatch")
                pred = np.load(results[0] / "event_pred.npy")
                truth = np.load(results[0] / "event_true.npy")
                mask = np.load(results[0] / "event_mask.npy")
                if pred.shape != truth.shape or pred.shape != mask.shape or pred.ndim != 2:
                    errors.append(f"{results[0].name}: event array shape mismatch")
                checked_chrono += 1
    return checked_cv5, checked_chrono


def make_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv5_rows = []
    chrono_rows = []
    for track in TRACKS:
        for seed in SEEDS:
            path = OUT / "cv5" / track / f"seed{seed}" / "event_summary.csv"
            frame = pd.read_csv(path)
            frame["track"] = track
            frame["seed"] = seed
            frame["v0_all4_mae"] = [
                load_v0_cv5(track, task, seed) for task in frame["task"]
            ]
            cv5_rows.append(frame)
        for target in TARGETS:
            for seed in SEEDS:
                path = (
                    OUT
                    / "chrono"
                    / track
                    / f"TSC{target}"
                    / f"seed{seed}"
                    / "event_summary.csv"
                )
                frame = pd.read_csv(path)
                frame["track"] = track
                frame["target_cycle"] = target
                frame["target_code"] = f"SC{target}"
                frame["seed"] = seed
                frame["v0_all4_mae"] = [
                    load_v0_chrono(track, target, task, seed)
                    for task in frame["task"]
                ]
                chrono_rows.append(frame)

    cv5_detail = pd.concat(cv5_rows, ignore_index=True)
    chrono_detail = pd.concat(chrono_rows, ignore_index=True)
    for frame in (cv5_detail, chrono_detail):
        frame["delta_vs_v0_all4_pct"] = (
            frame["model_mae"] / frame["v0_all4_mae"] - 1.0
        ) * 100.0

    cv5_summary = (
        cv5_detail.groupby(["track", "task"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            model_mae=("model_mae", "mean"),
            model_mae_std=("model_mae", "std"),
            median_mae=("median_mae", "mean"),
            model_rmse=("model_rmse", "mean"),
            median_rmse=("median_rmse", "mean"),
            delta_vs_median_pct=("delta_pct", "mean"),
            delta_vs_median_min_pct=("delta_pct", "min"),
            delta_vs_median_max_pct=("delta_pct", "max"),
            v0_all4_mae=("v0_all4_mae", "mean"),
            delta_vs_v0_all4_pct=("delta_vs_v0_all4_pct", "mean"),
            within_6m=("within_6m", "mean"),
            median_within_6m=("baseline_within_6m", "mean"),
        )
        .sort_values(["track", "task"])
    )
    chrono_by_target = (
        chrono_detail.groupby(["track", "target_code", "task"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            model_mae=("model_mae", "mean"),
            median_mae=("median_mae", "mean"),
            model_rmse=("model_rmse", "mean"),
            median_rmse=("median_rmse", "mean"),
            delta_vs_median_pct=("delta_pct", "mean"),
            v0_all4_mae=("v0_all4_mae", "mean"),
            delta_vs_v0_all4_pct=("delta_vs_v0_all4_pct", "mean"),
            within_6m=("within_6m", "mean"),
            median_within_6m=("baseline_within_6m", "mean"),
        )
        .sort_values(["track", "target_code", "task"])
    )
    cv5_detail.to_csv(OUT / "cv5_detail_all_seeds.csv", index=False)
    chrono_detail.to_csv(OUT / "chrono_detail_all_seeds.csv", index=False)
    cv5_summary.to_csv(OUT / "cv5_summary.csv", index=False)
    chrono_by_target.to_csv(OUT / "chrono_by_target.csv", index=False)
    chrono_aggregate = (
        chrono_detail.groupby(["track", "task"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            targets=("target_code", "nunique"),
            model_mae=("model_mae", "mean"),
            median_mae=("median_mae", "mean"),
            model_rmse=("model_rmse", "mean"),
            median_rmse=("median_rmse", "mean"),
            delta_vs_median_pct=("delta_pct", "mean"),
            v0_all4_mae=("v0_all4_mae", "mean"),
            delta_vs_v0_all4_pct=("delta_vs_v0_all4_pct", "mean"),
            within_6m=("within_6m", "mean"),
            median_within_6m=("baseline_within_6m", "mean"),
        )
        .sort_values(["track", "task"])
    )
    chrono_aggregate.to_csv(OUT / "chrono_aggregate.csv", index=False)
    return cv5_summary, chrono_by_target, chrono_aggregate


def plot_cv5(cv5: pd.DataFrame) -> None:
    for track in TRACKS:
        frame = cv5.loc[cv5["track"] == track].set_index("task").loc[list(TASKS)]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        colors = ["#0072B2" if value <= 0 else "#D55E00" for value in frame["delta_vs_median_pct"]]
        ax.barh(
            np.arange(len(TASKS)),
            frame["delta_vs_median_pct"],
            color=colors,
            alpha=0.88,
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(np.arange(len(TASKS)), [TASK_LABELS[task] for task in TASKS])
        ax.set_xlabel("MAE change vs fold-local median (%)")
        ax.set_xlim(
            float(frame["delta_vs_median_pct"].min()) - 10.0,
            max(6.0, float(frame["delta_vs_median_pct"].max()) + 6.0),
        )
        ax.grid(axis="x", color="#DDDDDD", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(
            f"Stage 1 event-only CV5 - {track} target",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        for index, value in enumerate(frame["delta_vs_median_pct"]):
            ax.text(
                value + (1.5 if value >= 0 else -1.5),
                index,
                f"{value:.1f}%",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=8,
            )
        fig.text(
            0.01,
            0.01,
            "Negative is better. Five seeds and all five CV5 folds.",
            fontsize=7,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        save_figure(fig, OUT / f"stage1_cv5_event_delta_vs_median_{track}")


def plot_heatmap(
    data: pd.DataFrame,
    value_column: str,
    title: str,
    stem: str,
    vmin: float,
    vmax: float,
) -> None:
    columns = [f"SC{target}" for target in TARGETS]
    matrix = np.full((len(TASKS), len(columns)), np.nan)
    for row, task in enumerate(TASKS):
        for col, target in enumerate(columns):
            subset = data.loc[
                (data["task"] == task) & (data["target_code"] == target),
                value_column,
            ]
            if not subset.empty and pd.notna(subset.iloc[0]):
                matrix[row, col] = float(subset.iloc[0])
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    image = ax.imshow(matrix, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(columns)), columns)
    ax.set_yticks(np.arange(len(TASKS)), [TASK_LABELS[task] for task in TASKS])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            label = "N/A" if np.isnan(value) else f"{value:.1f}%"
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    colorbar.set_label("MAE change (%)")
    fig.text(
        0.01,
        0.01,
        "Negative is better. Each cell averages five training seeds.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save_figure(fig, OUT / stem)


def plot_chrono(chrono: pd.DataFrame) -> None:
    for track in TRACKS:
        frame = chrono.loc[chrono["track"] == track]
        plot_heatmap(
            frame,
            "delta_vs_median_pct",
            f"Stage 1 chrono event MAE vs climate median - {track}",
            f"stage1_chrono_event_delta_vs_median_{track}",
            -90,
            60,
        )
        plot_heatmap(
            frame,
            "delta_vs_v0_all4_pct",
            f"Stage 1 event-only vs V0 all4 event heads - {track}",
            f"stage1_chrono_event_delta_vs_v0_all4_{track}",
            -60,
            60,
        )


def main() -> None:
    errors: list[str] = []
    checked_cv5, checked_chrono = audit_runs(errors)
    cv5, chrono, chrono_aggregate = make_tables()
    plot_cv5(cv5)
    plot_chrono(chrono)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "cv5_expected_runs": 50,
        "cv5_checked_runs": checked_cv5,
        "chrono_expected_runs": 30,
        "chrono_checked_runs": checked_chrono,
        "figures_png": 6,
        "figures_pdf": 6,
        "stage1_only_event_outputs": True,
        "errors": errors,
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(cv5.to_string(index=False))
    print()
    print(chrono_aggregate.to_string(index=False))
    print()
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
