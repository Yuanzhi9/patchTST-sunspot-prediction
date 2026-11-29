"""Evaluate the learned Stage 2 residual on chronological cycle holdouts."""

from __future__ import annotations

import json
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

from run_pr24_stage2_residual_screen import (
    ALPHAS,
    ROOT as SCREEN_ROOT,
    SEEDS,
    TRACKS,
    apply_learned,
    coefficient_targets,
    collect_split,
    event_features,
    find_config,
    find_result,
    load_model,
)
from evaluate_pr24_stage2_event_screen import (
    local_event_correction,
    physical_events,
    save_figure,
    window_metrics,
)
from data_provider.cv5_event_data import build_cv5_event_data
from models import PatchTSTEventOnly, PatchTSTMultiTask


OUT = SCREEN_ROOT / "analysis/pr24_stage2_residual_chrono"
TARGETS = (21, 22, 24)
CANDIDATES = (
    "Stage2 analytic",
    "Stage2 ridge",
    "Stage2 ridge peak",
    "Stage2 ridge peak gated",
    "Stage2 ridge oracle",
    "Stage2 ridge peak oracle",
    "Stage2 ridge peak gated oracle",
)


def plot_summary(summary: pd.DataFrame) -> None:
    for track in TRACKS:
        frame = summary.loc[summary["track"] == track].set_index("candidate").loc[list(CANDIDATES)]
        y = np.arange(len(CANDIDATES))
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
        ax.set_yticks(y, CANDIDATES)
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
            f"Stage 2 learned residual chrono - {track}",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        fig.text(
            0.01,
            0.01,
            "SC21/22/24 chronological holdouts. Oracle row is a non-deployable upper bound.",
            fontsize=7,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        save_figure(fig, OUT / f"stage2_residual_chrono_delta_{track}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    rows = []
    selected_alphas = []
    errors = []
    for track, info in TRACKS.items():
        for target in TARGETS:
            for seed in SEEDS:
                stage1_des = f"B26M-STAGE1-{info['id']}-TSC{target}"
                base_des = f"B26M-V0-ALL4-{info['id']}-TSC{target}"
                stage1_config_path = find_config(stage1_des, 1, seed)
                base_config_path = find_config(base_des, 1, seed)
                stage1_config = json.loads(
                    stage1_config_path.read_text(encoding="utf-8")
                )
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
                        find_result(stage1_des, 1, seed) / "event_pred.npy"
                    ),
                    mean,
                    scale,
                )
                if not np.allclose(
                    saved_events, data["test"]["pred_events"], atol=1e-5
                ):
                    errors.append(
                        f"{track}/SC{target}/seed{seed}: Stage1 event mismatch"
                    )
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
                    feature_scaler = StandardScaler().fit(train_x)
                    train_x_scaled = feature_scaler.transform(train_x)
                    val_x_scaled = feature_scaler.transform(val_x)
                    best_alpha = None
                    best_score = np.inf
                    for alpha in ALPHAS:
                        candidate_model = Ridge(alpha=alpha)
                        candidate_model.fit(train_x_scaled, train_y)
                        corrected = apply_learned(
                            data["val"]["base"],
                            data["val"]["pred_events"],
                            data["val"]["masks"],
                            candidate_model.predict(val_x_scaled),
                            use_trough=use_trough,
                            gate_shift=gate_shift,
                        )
                        score = float(
                            np.mean(np.abs(corrected - data["val"]["truth"]))
                        )
                        if score < best_score:
                            best_alpha = alpha
                            best_score = score
                    model = Ridge(alpha=best_alpha)
                    model.fit(train_x_scaled, train_y)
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
                            "target": f"SC{target}",
                            "seed": seed,
                            "variant": suffix.strip() or "peak_trough",
                            "alpha": best_alpha,
                        }
                    )
                for candidate, prediction in predictions.items():
                    rows.append(
                        {
                            "track": track,
                            "target": f"SC{target}",
                            "seed": seed,
                            "candidate": candidate,
                            **window_metrics(prediction, data["test"]["truth"]),
                        }
                    )
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "detail.csv", index=False)
    summary = (
        detail.groupby(["track", "candidate"], as_index=False)
        .agg(
            targets=("target", "nunique"),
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
        "seeds": list(SEEDS),
        "targets": [f"SC{target}" for target in TARGETS],
        "tracks": list(TRACKS),
        "expected_rows": len(TRACKS) * len(TARGETS) * len(SEEDS) * 8,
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
