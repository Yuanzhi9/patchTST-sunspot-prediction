#!/usr/bin/env python3
"""Three-way SC25 comparison using the preferred academic comparison layout."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
EXPERIMENT = ROOT / "experiments" / "XPR25-R1-SEQONLY-2026-12-09"
TRUTH_PATH = ROOT / "data" / "silso_gaussian_s36_truth_2019-11_2025-07.csv"
METRICS_PATH = OUT / "patchtst_sc25_threeway_metrics.csv"
ORIGIN = pd.Timestamp("2019-11-01")

SERIES = [
    ("paper", "Paper-anchor", "#0072B2", (0, (5, 2))),
    ("causal_ramaswamy", "Causal precursors", "#D55E00", (0, (3, 1.5, 1, 1.5))),
    ("seq_only_smooth", "Smooth SSN only", "#009E73", "solid"),
]


def configure() -> None:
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


def style(ax, zoom: bool = False) -> None:
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.xaxis.set_major_locator(mdates.YearLocator(2 if not zoom else 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.45)


def load_arm(arm: str):
    root = sorted((EXPERIMENT / "runs").glob(f"*_{arm}_full"))[-1]
    frames = [
        pd.read_csv(path, parse_dates=["date"])
        for path in sorted(root.glob("seed*/predictions.csv"))
    ]
    matrix = np.vstack(
        [frame["ssn_predicted_smoothed"].to_numpy(dtype=float) for frame in frames]
    )
    return frames[0]["date"], np.median(matrix, axis=0), matrix.min(0), matrix.max(0)


def bar_panel(ax, labels, values, colors, xlabel, title, fmt="{:.2f}"):
    bars = ax.barh(np.arange(len(labels)), values, color=colors, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(value),
            va="center",
            fontsize=8,
            color="#222222",
        )
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", color="#DDDDDD", lw=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> int:
    configure()
    truth = pd.read_csv(TRUTH_PATH, parse_dates=["date"]).sort_values("date")
    truth = truth.loc[truth["date"] >= ORIGIN]
    truth_dates = pd.DatetimeIndex(truth["date"])
    truth_values = truth["ssn_observed_gaussian_s36"].to_numpy(dtype=float)
    metrics = pd.read_csv(METRICS_PATH).set_index("arm")
    origin_value = float(truth_values[0])

    loaded = {}
    for arm, *_ in SERIES:
        dates, median, low, high = load_arm(arm)
        loaded[arm] = (
            pd.DatetimeIndex([ORIGIN, *dates]),
            np.r_[origin_value, median],
            np.r_[origin_value, low],
            np.r_[origin_value, high],
        )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15.2, 8.8),
        gridspec_kw={"width_ratios": [2.55, 1.0], "hspace": 0.34, "wspace": 0.23},
    )
    full_ax, mae_ax = axes[0]
    zoom_ax, peak_ax = axes[1]
    style(full_ax)
    style(zoom_ax, zoom=True)

    observed_line = full_ax.plot(
        truth_dates,
        truth_values,
        color="#111111",
        lw=1.55,
        label="Observed Gaussian",
        zorder=8,
    )[0]
    zoom_ax.plot(truth_dates, truth_values, color="#111111", lw=1.45, zorder=8)
    truth_peak_i = int(truth_values.argmax())
    full_ax.scatter(
        truth_dates[truth_peak_i],
        truth_values[truth_peak_i],
        color="#111111",
        s=25,
        zorder=10,
    )
    zoom_ax.scatter(
        truth_dates[truth_peak_i],
        truth_values[truth_peak_i],
        color="#111111",
        s=23,
        zorder=10,
    )

    handles = [observed_line]
    labels = ["Observed Gaussian"]
    for arm, label, color, linestyle in SERIES:
        dates, median, low, high = loaded[arm]
        line = full_ax.plot(
            dates,
            median,
            color=color,
            lw=1.7,
            linestyle=linestyle,
            label=label,
            zorder=6,
        )[0]
        full_ax.fill_between(
            dates, low, high, color=color, alpha=0.09, linewidth=0, zorder=2
        )
        zoom_ax.plot(dates, median, color=color, lw=1.65, linestyle=linestyle, zorder=6)
        zoom_ax.fill_between(
            dates, low, high, color=color, alpha=0.09, linewidth=0, zorder=2
        )
        peak_i = int(median.argmax())
        full_ax.scatter(
            dates[peak_i],
            median[peak_i],
            color=color,
            s=23,
            edgecolors="white",
            linewidth=0.35,
            zorder=9,
        )
        zoom_ax.scatter(
            dates[peak_i],
            median[peak_i],
            color=color,
            s=21,
            edgecolors="white",
            linewidth=0.35,
            zorder=9,
        )
        handles.append(line)
        labels.append(label)

    for axis in (full_ax, zoom_ax):
        axis.axvline(truth_dates[-1], color="#888888", lw=0.7, linestyle=":")
    full_ax.set_xlim(ORIGIN, pd.Timestamp("2030-11-01"))
    full_ax.set_ylim(bottom=0)
    full_ax.set_ylabel("Gaussian-smoothed SSN")
    zoom_ax.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2026-06-01"))
    zoom_ax.set_xlabel("Year")
    zoom_ax.set_ylabel("")
    full_ax.set_title(
        "Gaussian-smoothed curves", loc="left", fontsize=10.5, fontweight="bold"
    )
    zoom_ax.set_title(
        "Peak-region zoom", loc="left", fontsize=10.5, fontweight="bold"
    )

    model_labels = ["Paper-anchor", "Causal precursors", "Smooth SSN only"]
    colors = [series[2] for series in SERIES]
    mae_values = [
        float(metrics.loc[series[0], "gaussian_mae"]) for series in SERIES
    ]
    bar_panel(
        mae_ax,
        model_labels,
        mae_values,
        colors,
        "MAE (SSN)",
        "Gaussian MAE",
    )
    peak_values = [float(metrics.loc[series[0], "predicted_peak_smooth_ssn"]) for series in SERIES]
    peak_labels = ["Observed", *model_labels]
    peak_colors = ["#111111", *colors]
    peak_values = [float(truth_values.max()), *peak_values]
    bar_panel(
        peak_ax,
        peak_labels,
        peak_values,
        peak_colors,
        "Peak SSN",
        "Peak amplitude",
        fmt="{:.1f}",
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.925),
    )
    fig.suptitle(
        "SC25 direct forecast: with and without precursor parameters",
        x=0.065,
        y=0.985,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.065,
        0.018,
        "Five-seed median curves; shaded bands show seed min-max. "
        "Truth: SILSO raw monthly SSN after centered Gaussian sigma=3.6, valid through 2025-07.",
        fontsize=7.2,
        color="#555555",
    )
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.07, right=0.985)

    png = OUT / "patchtst_sc25_threeway_comparison_academic.png"
    pdf = OUT / "patchtst_sc25_threeway_comparison_academic.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
