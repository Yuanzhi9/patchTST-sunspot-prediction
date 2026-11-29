"""Evaluate the Stage 2 event-conditioned screen on chronological holdouts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_pr24_stage2_event_screen import (
    CANDIDATES,
    FOLDS,
    OUT as SCREEN_OUT,
    ROOT,
    SEEDS,
    TRACKS,
    local_event_correction,
    one,
    physical_curve,
    physical_events,
    plot_delta_summary,
    save_figure,
    window_metrics,
)


OUT = ROOT / "analysis/pr24_stage2_event_chrono"
TARGETS = (21, 22, 24)


def plot_summary(summary: pd.DataFrame, track: str) -> None:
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
    ax.set_ylabel("Full-cycle MAE")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"Stage 2 chronological screen - {track}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    for index, value in enumerate(frame["full_mae"]):
        ax.text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    fig.text(
        0.01,
        0.01,
        "SC21/22/24 chronological holdouts, five seeds per target. Oracle rows are upper bounds.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, OUT / f"stage2_chrono_full_mae_{track}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    for track, info in TRACKS.items():
        for target in TARGETS:
            for seed in SEEDS:
                stage1 = one(
                    f"results/*_B26M-STAGE1-{info['id']}-TSC{target}_F1_seed{seed}",
                    f"{track} SC{target} seed{seed} Stage1",
                )
                base = one(
                    f"results/*_B26M-V0-BASE-{info['id']}-TSC{target}_F1_seed{seed}",
                    f"{track} SC{target} seed{seed} base",
                )
                all4 = one(
                    f"results/*_B26M-V0-ALL4-{info['id']}-TSC{target}_F1_seed{seed}",
                    f"{track} SC{target} seed{seed} all4",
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
                            f"{track}/SC{target}/seed{seed}: {name} window alignment"
                        )
                mean = float(meta["scaler_mean"][-1])
                scale = float(meta["scaler_scale"][-1])
                truth = np.load(base / "true.npy")
                if not np.allclose(truth, np.load(all4 / "true.npy")):
                    errors.append(f"{track}/SC{target}/seed{seed}: truth mismatch")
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
                        f"{track}/SC{target}/seed{seed}: window shape mismatch"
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
                    rows.append(
                        {
                            "track": track,
                            "target_cycle": target,
                            "seed": seed,
                            "candidate": label,
                            "windows": len(prediction),
                            "activation_rate": float(np.mean(activated)),
                            **window_metrics(prediction, truth_phys),
                        }
                    )
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "candidate_detail.csv", index=False)
    summary = (
        detail.groupby(["track", "candidate"], as_index=False)
        .agg(
            targets=("target_cycle", "nunique"),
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
        .sort_values(["track", "candidate"])
    )
    baseline = summary.loc[summary["candidate"] == "PR24 base"].set_index("track")
    for column in ("full_mae", "peak_region_mae", "trough_region_mae"):
        summary[f"{column}_delta_pct"] = summary.apply(
            lambda row: (row[column] / baseline.loc[row["track"], column] - 1.0)
            * 100.0,
            axis=1,
        )
    summary.to_csv(OUT / "candidate_summary.csv", index=False)
    for track in TRACKS:
        plot_summary(summary, track)
        plot_delta_summary(
            summary,
            track,
            "stage2_chrono_delta_vs_PR24_base",
            output_dir=OUT,
        )
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "seeds": list(SEEDS),
        "targets": [f"SC{target}" for target in TARGETS],
        "tracks": list(TRACKS),
        "expected_candidate_rows": 360,
        "checked_candidate_rows": len(detail),
        "figures_png": 4,
        "figures_pdf": 4,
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
