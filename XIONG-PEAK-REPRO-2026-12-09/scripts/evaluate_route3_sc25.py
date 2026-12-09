#!/usr/bin/env python3
"""Aggregate and evaluate formal SC25 route-3 predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "XPR-R3-SC25-SLOPE-2026-12-09"
EXPERIMENT_DIR = ROOT / "experiments" / EXPERIMENT_ID
RESULT_DIR = ROOT / "results"
TRUTH_PATH = ROOT / "data" / "silso_gaussian_s36_truth_2019-11_2025-07.csv"
ARMS = ["r3_0_ssn", "r3_1_ssn_slope"]
SEEDS = [11, 22, 33, 44, 55]
EVAL_START = pd.Timestamp("2019-12-01")
EVAL_END = pd.Timestamp("2025-07-01")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax, zoom: bool = False) -> None:
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.xaxis.set_major_locator(
        mdates.YearLocator(1 if zoom else 2)
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(
        mdates.MonthLocator(bymonth=[1, 4, 7, 10])
    )
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.45)


def draw_event_table(
    ax,
    rows: list[dict[str, object]],
    note: str,
) -> None:
    ax.axis("off")
    columns = [
        "Series",
        "Peak month",
        "Peak SSN",
        "Abs. peak error",
        "Peak time error",
    ]
    x = [0.035, 0.36, 0.53, 0.71, 0.88]
    y0 = 0.93
    for xpos, label in zip(x, columns):
        ax.text(
            xpos,
            y0,
            label,
            transform=ax.transAxes,
            fontsize=6.6,
            fontweight="bold",
            va="center",
        )
    ax.plot([0, 1], [0.79, 0.79], transform=ax.transAxes, color="#666666", lw=0.65)
    for index, row in enumerate(rows):
        y = 0.68 - 0.17 * index
        if index % 2 == 1:
            ax.add_patch(
                Rectangle(
                    (0.0, y - 0.075),
                    1.0,
                    0.15,
                    transform=ax.transAxes,
                    facecolor="#F5F5F5",
                    edgecolor="none",
                    zorder=0,
                )
            )
        values = [
            row["label"],
            row["peak_month"],
            row["peak_ssn"],
            row["peak_error"],
            row["time_error"],
        ]
        ax.plot(
            [0.006, 0.027],
            [y, y],
            transform=ax.transAxes,
            color=row["color"],
            lw=2.0,
            solid_capstyle="round",
            clip_on=False,
        )
        for column_index, (xpos, value) in enumerate(zip(x, values)):
            ax.text(
                xpos,
                y,
                value,
                transform=ax.transAxes,
                fontsize=6.4,
                va="center",
                ha="center" if column_index > 0 else "left",
                color=row["color"] if column_index == 0 else "#222222",
            )
        ax.plot(
            [0, 1],
            [y - 0.075, y - 0.075],
            transform=ax.transAxes,
            color="#D7D7D7",
            lw=0.35,
            zorder=1,
        )
    ax.text(
        0.0,
        0.01,
        note,
        transform=ax.transAxes,
        fontsize=5.8,
        color="#555555",
        va="bottom",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_full_runs() -> dict[str, dict[int, Path]]:
    runs = {}
    for arm in ARMS:
        arm_runs = {}
        for seed in SEEDS:
            candidates = sorted(
                EXPERIMENT_DIR.joinpath("runs").glob(
                    f"*_{arm}_seed{seed}_full"
                )
            )
            if not candidates:
                raise FileNotFoundError(f"{arm} seed {seed}: missing full run")
            arm_runs[seed] = candidates[-1]
        runs[arm] = arm_runs
    return runs


def load_truth() -> pd.DataFrame:
    truth = pd.read_csv(TRUTH_PATH, parse_dates=["date"])
    truth = truth.rename(
        columns={"ssn_observed_gaussian_s36": "ssn_truth"}
    )[["date", "ssn_truth"]]
    return truth.loc[
        (truth["date"] >= EVAL_START) & (truth["date"] <= EVAL_END)
    ].reset_index(drop=True)


def metrics_for(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    observed_peak: float,
    observed_peak_date: pd.Timestamp,
) -> dict[str, object]:
    merged = predictions.merge(truth, on="date", how="inner")
    if len(merged) != len(truth):
        raise RuntimeError("prediction and truth evaluation dates do not match")
    error = merged["ssn_predicted_smoothed"] - merged["ssn_truth"]
    peak_index = int(predictions["ssn_predicted_smoothed"].to_numpy().argmax())
    peak = float(predictions["ssn_predicted_smoothed"].iloc[peak_index])
    peak_date = pd.Timestamp(predictions["date"].iloc[peak_index])
    peak_time_error = abs(
        (peak_date.to_period("M") - observed_peak_date.to_period("M")).n
    )
    return {
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "predicted_peak": peak,
        "predicted_peak_date": peak_date.date().isoformat(),
        "observed_peak": float(observed_peak),
        "observed_peak_date": observed_peak_date.date().isoformat(),
        "peak_abs_error": float(abs(peak - observed_peak)),
        "peak_time_error_months": int(peak_time_error),
        "evaluation_months": int(len(merged)),
    }


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    aggregate_dir = EXPERIMENT_DIR / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    runs = latest_full_runs()
    truth = load_truth()
    observed_index = int(truth["ssn_truth"].to_numpy().argmax())
    observed_peak = float(truth["ssn_truth"].iloc[observed_index])
    observed_peak_date = pd.Timestamp(truth["date"].iloc[observed_index])

    all_metrics = []
    ensembles = {}
    run_manifest = {}
    for arm, arm_runs in runs.items():
        frame_list = []
        run_manifest[arm] = {}
        for seed, run_root in arm_runs.items():
            frame = pd.read_csv(run_root / "predictions.csv", parse_dates=["date"])
            if len(frame) != 132:
                raise RuntimeError(f"{arm} seed {seed}: expected 132 predictions")
            frame_list.append(frame)
            run_manifest[arm][str(seed)] = {
                "run_root": str(run_root.relative_to(ROOT)),
                "predictions_sha256": sha256(run_root / "predictions.csv"),
            }
            all_metrics.append(
                {
                    "arm": arm,
                    "seed": seed,
                    **metrics_for(
                        frame, truth, observed_peak, observed_peak_date
                    ),
                }
            )

        matrix = np.stack(
            [
                frame["ssn_predicted_smoothed"].to_numpy(dtype=float)
                for frame in frame_list
            ]
        )
        ensemble = frame_list[0][
            ["date", "months_from_origin"]
        ].copy()
        ensemble["arm"] = arm
        ensemble["ssn_predicted_smoothed"] = np.median(matrix, axis=0)
        ensemble["ensemble_q10"] = np.quantile(matrix, 0.1, axis=0)
        ensemble["ensemble_q90"] = np.quantile(matrix, 0.9, axis=0)
        ensemble["ensemble_min"] = matrix.min(axis=0)
        ensemble["ensemble_max"] = matrix.max(axis=0)
        ensemble.to_csv(
            aggregate_dir / f"ensemble_{arm}.csv", index=False
        )
        ensembles[arm] = ensemble
        all_metrics.append(
            {
                "arm": arm,
                "seed": "median",
                **metrics_for(
                    ensemble, truth, observed_peak, observed_peak_date
                ),
            }
        )

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_path = RESULT_DIR / "route3_sc25_slope_comparison.csv"
    metrics_frame.to_csv(metrics_path, index=False)
    payload = {
        "status": "PASS",
        "experiment_id": EXPERIMENT_ID,
        "route4_applied": False,
        "evaluation": {
            "start": EVAL_START.date().isoformat(),
            "end": EVAL_END.date().isoformat(),
            "months": int(len(truth)),
            "truth_path": str(TRUTH_PATH.relative_to(ROOT)),
            "truth_sha256": sha256(TRUTH_PATH),
            "observed_peak": observed_peak,
            "observed_peak_date": observed_peak_date.date().isoformat(),
        },
        "runs": run_manifest,
        "metrics": all_metrics,
    }
    (RESULT_DIR / "route3_sc25_slope_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    configure_style()
    colors = {"r3_0_ssn": "#0072B2", "r3_1_ssn_slope": "#D55E00"}
    labels = {
        "r3_0_ssn": "PatchTST: smoothed SSN",
        "r3_1_ssn_slope": "PatchTST: smoothed SSN + slope",
    }
    linestyles = {"r3_0_ssn": (0, (5, 2)), "r3_1_ssn_slope": "solid"}
    fig = plt.figure(figsize=(12.2, 6.7))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[5.7, 0.12, 1.48],
        width_ratios=[1.55, 1],
        hspace=0.12,
        wspace=0.22,
    )
    main_ax = fig.add_subplot(grid[0, 0])
    zoom_ax = fig.add_subplot(grid[0, 1])
    legend_ax = fig.add_subplot(grid[1, :])
    table_ax = fig.add_subplot(grid[2, :])
    style_axis(main_ax)
    style_axis(zoom_ax, zoom=True)

    for arm, ensemble in ensembles.items():
        line = main_ax.plot(
            ensemble["date"],
            ensemble["ssn_predicted_smoothed"],
            color=colors[arm],
            lw=1.8,
            linestyle=linestyles[arm],
            label=labels[arm],
            zorder=5,
        )[0]
        main_ax.fill_between(
            ensemble["date"],
            ensemble["ensemble_min"],
            ensemble["ensemble_max"],
            color=colors[arm],
            alpha=0.10,
            linewidth=0,
            zorder=2,
        )
        zoom_ax.plot(
            ensemble["date"],
            ensemble["ssn_predicted_smoothed"],
            color=colors[arm],
            lw=1.65,
            linestyle=linestyles[arm],
            zorder=5,
        )
        zoom_ax.fill_between(
            ensemble["date"],
            ensemble["ensemble_min"],
            ensemble["ensemble_max"],
            color=colors[arm],
            alpha=0.10,
            linewidth=0,
            zorder=2,
        )
        peak_row = metrics_frame.loc[
            (metrics_frame["arm"] == arm) & (metrics_frame["seed"] == "median")
        ].iloc[0]
        peak_date = pd.Timestamp(peak_row["predicted_peak_date"])
        peak_value = float(peak_row["predicted_peak"])
        for axis in (main_ax, zoom_ax):
            axis.scatter(
                peak_date,
                peak_value,
                color=colors[arm],
                s=28,
                edgecolors="white",
                linewidth=0.35,
                zorder=9,
            )

    main_ax.plot(
        truth["date"],
        truth["ssn_truth"],
        color="#111111",
        lw=1.45,
        label="Gaussian observed",
        zorder=6,
    )
    main_ax.scatter(
        observed_peak_date,
        observed_peak,
        color="#111111",
        s=32,
        zorder=8,
    )
    zoom_ax.plot(
        truth["date"],
        truth["ssn_truth"],
        color="#111111",
        lw=1.3,
        label="Gaussian observed",
    )
    zoom_ax.scatter(
        observed_peak_date,
        observed_peak,
        color="#111111",
        s=32,
        zorder=8,
    )
    zoom_ax.set_xlim(
        observed_peak_date - pd.DateOffset(years=3),
        observed_peak_date + pd.DateOffset(years=3),
    )
    zoom_ax.set_ylim(bottom=0)
    zoom_ax.set_xlabel("Year", fontsize=7.7)
    main_ax.set_xlim(pd.Timestamp("2019-12-01"), pd.Timestamp("2030-11-01"))
    main_ax.set_ylim(bottom=0)
    main_ax.set_ylabel("Gaussian-smoothed SSN")
    main_ax.text(
        0.01,
        0.97,
        "Direct forecast | no peak correction",
        transform=main_ax.transAxes,
        fontsize=7.2,
        va="top",
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
    )
    fig.text(
        0.07,
        0.975,
        "SC25 route 3: observed curve and five-seed model medians",
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        fontfamily="DejaVu Sans",
    )
    fig.subplots_adjust(top=0.88, bottom=0.035, left=0.065, right=0.985)
    legend_ax.axis("off")
    handles = [
        plt.Line2D([], [], color="#111111", lw=1.45, label="Observed"),
        plt.Line2D(
            [], [], color=colors["r3_0_ssn"], lw=1.8,
            linestyle=linestyles["r3_0_ssn"], label=labels["r3_0_ssn"]
        ),
        plt.Line2D(
            [], [], color=colors["r3_1_ssn_slope"], lw=1.8,
            linestyle=linestyles["r3_1_ssn_slope"], label=labels["r3_1_ssn_slope"]
        ),
    ]
    legend_ax.legend(
        handles=handles,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=7.4,
    )
    table_rows = [
        {
            "label": "Observed",
            "peak_month": f"{observed_peak_date:%Y-%m}",
            "peak_ssn": f"{observed_peak:.1f}",
            "peak_error": "—",
            "time_error": "—",
            "color": "#111111",
        }
    ]
    for arm in ARMS:
        row = metrics_frame.loc[
            (metrics_frame["arm"] == arm) & (metrics_frame["seed"] == "median")
        ].iloc[0]
        table_rows.append(
            {
                "label": labels[arm],
                "peak_month": row["predicted_peak_date"][:7],
                "peak_ssn": f"{float(row['predicted_peak']):.1f}",
                "peak_error": f"{float(row['peak_abs_error']):.1f}",
                "time_error": f"{int(row['peak_time_error_months'])} months",
                "color": colors[arm],
            }
        )
    draw_event_table(
        table_ax,
        table_rows,
        "Shaded bands: min-max across five seeds. Curves: five-seed median. "
        "Route 4 peak correction was not applied.",
    )
    png = RESULT_DIR / "route3_sc25_slope_comparison.png"
    pdf = RESULT_DIR / "route3_sc25_slope_comparison.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf)
    plt.close(fig)

    print(
        metrics_frame.loc[metrics_frame["seed"] == "median"].to_string(index=False)
    )
    print(json.dumps({"metrics": str(metrics_path), "png": str(png)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
