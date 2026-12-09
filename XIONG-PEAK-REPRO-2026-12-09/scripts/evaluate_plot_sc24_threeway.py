#!/usr/bin/env python3
"""Evaluate and plot the three fresh SC24 PatchTST models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
EXPERIMENT = ROOT / "experiments" / "XPR24-R1-SMOOTH-2026-12-09"
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
ORIGIN = pd.Timestamp("2009-01-01")
EVAL_START = pd.Timestamp("2009-02-01")
EVAL_END = pd.Timestamp("2019-10-01")
ARMS = [
    ("paper", "PatchTST paper", "#0072B2", (0, (5, 2))),
    ("causal_ramaswamy", "PatchTST causal", "#D55E00", (0, (3, 1.5, 1, 1.5))),
    ("seq_only_smooth", "PatchTST smooth SSN", "#009E73", "solid"),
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
    ax.xaxis.set_major_locator(mdates.YearLocator(1 if zoom else 2))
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


def draw_table(ax, rows) -> None:
    ax.axis("off")
    headers = ["Series", "Peak month", "Peak SSN", "MAE", "RMSE", "Bias"]
    xs = [0.01, 0.40, 0.56, 0.70, 0.82, 0.94]
    for x, text in zip(xs, headers):
        ax.text(
            x,
            0.88,
            text,
            transform=ax.transAxes,
            fontsize=7.2,
            fontweight="bold",
            ha="left",
        )
    ax.plot([0, 1], [0.70, 0.70], transform=ax.transAxes, color="#A9A9A9", lw=0.55)
    ys = np.linspace(0.56, 0.05, len(rows))
    for y, (name, color, values) in zip(ys, rows):
        ax.plot([0.01, 0.03], [y, y], transform=ax.transAxes, color=color, lw=2.2)
        ax.text(
            0.045,
            y,
            name,
            transform=ax.transAxes,
            fontsize=7.0,
            ha="left",
            va="center",
        )
        for x, text in zip(xs[1:], values):
            ax.text(
                x,
                y,
                text,
                transform=ax.transAxes,
                fontsize=7.0,
                ha="left",
                va="center",
            )
    ax.text(
        0.01,
        -0.20,
        "Shaded bands: min-max across five seeds. Curves: five-seed median. "
        "Truth: Gaussian-smoothed SSN; evaluation uses SC24 months only.",
        transform=ax.transAxes,
        fontsize=5.9,
        color="#555555",
        va="top",
    )


def main() -> int:
    configure()
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    truth = ssn.loc[
        (ssn["date"] >= EVAL_START) & (ssn["date"] <= EVAL_END)
    ][["date", "ssn_gaussian"]].copy()
    origin_value = float(
        ssn.loc[ssn["date"] == ORIGIN, "ssn_gaussian"].iloc[0]
    )

    metrics_rows = []
    rows = []
    truth_peak_i = int(truth["ssn_gaussian"].to_numpy().argmax())
    rows.append(
        (
            "Observed Gaussian",
            "#111111",
            [
                f"{truth['date'].iloc[truth_peak_i]:%Y-%m}",
                f"{truth['ssn_gaussian'].iloc[truth_peak_i]:.2f}",
                "-",
                "-",
                "-",
            ],
        )
    )

    loaded = {}
    for arm, label, color, linestyle in ARMS:
        dates, median, low, high = load_arm(arm)
        loaded[arm] = (
            pd.DatetimeIndex([ORIGIN, *dates]),
            np.r_[origin_value, median],
            np.r_[origin_value, low],
            np.r_[origin_value, high],
        )
        eval_median = pd.Series(median, index=pd.DatetimeIndex(dates)).loc[
            EVAL_START:EVAL_END
        ]
        error = eval_median.to_numpy() - truth["ssn_gaussian"].to_numpy()
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error**2)))
        bias = float(np.mean(error))
        peak_i = int(median.argmax())
        rows.append(
            (
                label,
                color,
                [
                    f"{dates[peak_i]:%Y-%m}",
                    f"{median[peak_i]:.2f}",
                    f"{mae:.2f}",
                    f"{rmse:.2f}",
                    f"{bias:+.2f}",
                ],
            )
        )
        metrics_rows.append(
            {
                "arm": arm,
                "evaluation_start": EVAL_START,
                "evaluation_end": EVAL_END,
                "evaluation_months": len(eval_median),
                "mae": mae,
                "rmse": rmse,
                "bias": bias,
                "peak": float(median[peak_i]),
                "peak_date": pd.Timestamp(dates[peak_i]),
            }
        )
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(OUT / "patchtst_sc24_threeway_metrics.csv", index=False)

    fig = plt.figure(figsize=(12.2, 7.25))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[5.7, 0.38, 1.62],
        width_ratios=[1.55, 1],
        hspace=0.14,
        wspace=0.22,
    )
    ax = fig.add_subplot(gs[0, 0])
    zoom = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])
    table_ax = fig.add_subplot(gs[2, :])
    style(ax)
    style(zoom, zoom=True)

    observed_line = ax.plot(
        truth["date"],
        truth["ssn_gaussian"],
        color="#111111",
        lw=1.6,
        label="Observed Gaussian",
        zorder=8,
    )[0]
    zoom.plot(truth["date"], truth["ssn_gaussian"], color="#111111", lw=1.45, zorder=8)
    ax.scatter(
        truth["date"].iloc[truth_peak_i],
        truth["ssn_gaussian"].iloc[truth_peak_i],
        color="#111111",
        s=24,
        zorder=10,
    )
    zoom.scatter(
        truth["date"].iloc[truth_peak_i],
        truth["ssn_gaussian"].iloc[truth_peak_i],
        color="#111111",
        s=22,
        zorder=10,
    )

    handles = [observed_line]
    labels = ["Observed Gaussian"]
    for arm, label, color, linestyle in ARMS:
        dates, median, low, high = loaded[arm]
        line = ax.plot(
            dates,
            median,
            color=color,
            lw=1.8,
            linestyle=linestyle,
            label=label,
            zorder=6,
        )[0]
        ax.fill_between(dates, low, high, color=color, alpha=0.085, linewidth=0)
        zoom.plot(dates, median, color=color, lw=1.7, linestyle=linestyle, zorder=6)
        zoom.fill_between(dates, low, high, color=color, alpha=0.085, linewidth=0)
        peak_i = int(median.argmax())
        ax.scatter(dates[peak_i], median[peak_i], color=color, s=22, edgecolors="white", linewidth=0.35, zorder=9)
        zoom.scatter(dates[peak_i], median[peak_i], color=color, s=20, edgecolors="white", linewidth=0.35, zorder=9)
        handles.append(line)
        labels.append(label)

    ax.axvline(EVAL_END, color="#888888", lw=0.7, linestyle=":")
    zoom.axvline(EVAL_END, color="#888888", lw=0.7, linestyle=":")
    ax.text(
        EVAL_END + pd.DateOffset(months=1),
        18,
        "SC24 truth\ncutoff 2019-10",
        fontsize=6.8,
        color="#555555",
    )
    ax.set_xlim(ORIGIN, pd.Timestamp("2020-01-01"))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Gaussian-smoothed SSN")
    zoom.set_xlim(pd.Timestamp("2011-01-01"), pd.Timestamp("2017-06-01"))
    zoom.set_xlabel("Year")
    zoom.set_ylabel("")
    ax.set_title("")
    zoom.set_title("")
    fig.text(
        0.07,
        0.975,
        "SC24 direct forecast: precursor parameters versus smooth-SSN-only model",
        ha="left",
        va="top",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.88, bottom=0.035, left=0.065, right=0.985)
    legend_ax.axis("off")
    legend_ax.legend(
        handles,
        labels,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=7.4,
    )
    draw_table(table_ax, rows)

    png = OUT / "patchtst_sc24_threeway_academic.png"
    pdf = OUT / "patchtst_sc24_threeway_academic.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    report = {
        "status": "PASS",
        "evaluation_start": str(EVAL_START.date()),
        "evaluation_end": str(EVAL_END.date()),
        "metrics": metrics.to_dict(orient="records"),
        "figure_png": str(png.relative_to(ROOT)),
        "figure_pdf": str(pdf.relative_to(ROOT)),
    }
    (OUT / "patchtst_sc24_threeway_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
