#!/usr/bin/env python3
"""Plot V3 SC25 PatchTST comparison using the academic prototype layout."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
GAUSSIAN_TRUTH = ROOT / "data" / "silso_gaussian_s36_truth_2019-11_2025-07.csv"
XIONG = OUT / "xiong_2021_sc25_curve.csv"
LU = OUT / "xiong_2022_sc25_curve.csv"
ORIGIN = pd.Timestamp("2019-11-01")

COLORS = {
    "observed": "#111111",
    "paper": "#009E73",
    "causal": "#0072B2",
    "sequence": "#CC79A7",
    "xiong": "#777777",
    "lu": "#CC79A7",
}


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


def latest_run(experiment: Path, arm: str) -> Path:
    matches = sorted((experiment / "runs").glob(f"*_{arm}_full"))
    if not matches:
        raise FileNotFoundError(arm)
    return matches[-1]


def load_models(experiment: Path, arm: str):
    root = latest_run(experiment, arm)
    frames = [
        pd.read_csv(path, parse_dates=["date"])
        for path in sorted(root.glob("seed*/predictions.csv"))
    ]
    matrix = np.vstack(
        [frame["ssn_predicted_smoothed"].to_numpy(dtype=float) for frame in frames]
    )
    dates = frames[0]["date"]
    return dates, np.median(matrix, axis=0), matrix.min(axis=0), matrix.max(axis=0)


def peak(values: np.ndarray, dates: pd.DatetimeIndex) -> tuple[pd.Timestamp, float]:
    index = int(np.argmax(values))
    return pd.Timestamp(dates[index]), float(values[index])


def style(ax, zoom: bool = False) -> None:
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5)
    if zoom:
        ax.xaxis.set_major_locator(mdates.YearLocator(1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.45)


def draw_table(
    ax,
    rows: list[tuple[str, str, str, str, str, str]],
) -> None:
    ax.axis("off")
    headers = ["Series", "Peak month", "Peak SSN", "Gaussian MAE", "Gaussian RMSE", "Bias"]
    x_positions = [0.01, 0.43, 0.58, 0.72, 0.84, 0.95]
    header_y = 0.90
    for x, text in zip(x_positions, headers):
        ax.text(
            x,
            header_y,
            text,
            transform=ax.transAxes,
            fontsize=7.1,
            fontweight="bold",
            ha="left",
            va="center",
        )
    ax.plot([0.0, 1.0], [0.73, 0.73], transform=ax.transAxes, color="#A9A9A9", lw=0.55)
    row_y = np.linspace(0.58, 0.04, len(rows))
    for y, row in zip(row_y, rows):
        name, peak_month, peak_ssn, mae, rmse, bias = row
        color = {
            "Observed Gaussian": COLORS["observed"],
            "PatchTST paper": COLORS["paper"],
            "PatchTST causal": COLORS["causal"],
            "PatchTST smooth SSN": COLORS["sequence"],
            "Xiong et al. 2021": COLORS["xiong"],
            "Lu et al. 2022": COLORS["lu"],
        }.get(name, "#333333")
        ax.plot(
            [0.01, 0.03],
            [y, y],
            transform=ax.transAxes,
            color=color,
            lw=2.0,
            solid_capstyle="butt",
        )
        values = [name, peak_month, peak_ssn, mae, rmse, bias]
        ax.text(
            0.045,
            y,
            name,
            transform=ax.transAxes,
            fontsize=7.0,
            ha="left",
            va="center",
        )
        for x, text in zip(x_positions, values):
            if x == x_positions[0]:
                text = ""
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
        "Truth is SILSO raw monthly SSN smoothed with centered Gaussian sigma=3.6; "
        "the complete kernel is valid through 2025-07.",
        transform=ax.transAxes,
        fontsize=5.9,
        color="#555555",
        va="top",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-id", default="XPR25-R1-RAMASWAMY-2026-12-09"
    )
    parser.add_argument("--output-prefix", default="patchtst_sc25_ramaswamy")
    parser.add_argument("--three-way", action="store_true")
    args = parser.parse_args()
    experiment = ROOT / "experiments" / args.experiment_id
    configure()
    truth = pd.read_csv(GAUSSIAN_TRUTH, parse_dates=["date"]).sort_values("date")
    truth = truth.loc[truth["date"] >= ORIGIN].copy()
    truth_dates = pd.DatetimeIndex(truth["date"])
    truth_values = truth["ssn_observed_gaussian_s36"].to_numpy(dtype=float)

    paper_dates, paper_median, paper_low, paper_high = load_models(
        experiment, "paper"
    )
    causal_dates, causal_median, causal_low, causal_high = load_models(
        experiment, "causal_ramaswamy"
    )
    observed_origin = float(truth_values[0])
    paper_median = np.r_[observed_origin, paper_median]
    paper_low = np.r_[observed_origin, paper_low]
    paper_high = np.r_[observed_origin, paper_high]
    causal_median = np.r_[observed_origin, causal_median]
    causal_low = np.r_[observed_origin, causal_low]
    causal_high = np.r_[observed_origin, causal_high]
    paper_dates = pd.DatetimeIndex([ORIGIN, *paper_dates])
    causal_dates = pd.DatetimeIndex([ORIGIN, *causal_dates])

    xiong = pd.read_csv(XIONG, parse_dates=["date"])
    lu = pd.read_csv(LU, parse_dates=["date"])
    metrics = pd.read_csv(
        OUT / f"{args.output_prefix}_metrics.csv"
    ).set_index("arm")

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

    observed_peak_date, observed_peak = peak(truth_values, truth_dates)
    ax.plot(truth_dates, truth_values, color=COLORS["observed"], lw=1.5, label="Observed Gaussian")
    zoom.plot(truth_dates, truth_values, color=COLORS["observed"], lw=1.35)

    series = [
        (
            "PatchTST paper",
            paper_dates,
            paper_median,
            paper_low,
            paper_high,
            COLORS["paper"],
            (0, (5, 2)),
        ),
        (
            "PatchTST causal",
            causal_dates,
            causal_median,
            causal_low,
            causal_high,
            COLORS["causal"],
            "solid",
        ),
    ]
    if args.three_way:
        seq_dates, seq_median, seq_low, seq_high = load_models(
            experiment, "seq_only_smooth"
        )
        seq_median = np.r_[observed_origin, seq_median]
        seq_low = np.r_[observed_origin, seq_low]
        seq_high = np.r_[observed_origin, seq_high]
        seq_dates = pd.DatetimeIndex([ORIGIN, *seq_dates])
        series.append(
            (
                "PatchTST smooth SSN",
                seq_dates,
                seq_median,
                seq_low,
                seq_high,
                COLORS["sequence"],
                (0, (3, 1.5, 1, 1.5)),
            )
        )
    handles = []
    labels = []
    table_rows = [
        (
            "Observed Gaussian",
            f"{observed_peak_date:%Y-%m}",
            f"{observed_peak:.1f}",
            "-",
            "-",
            "-",
        )
    ]
    for name, dates, median, low, high, color, linestyle in series:
        line = ax.plot(
            dates,
            median,
            color=color,
            lw=1.8,
            linestyle=linestyle,
            label=name,
            zorder=5,
        )[0]
        ax.fill_between(
            dates,
            low,
            high,
            color=color,
            alpha=0.085,
            linewidth=0,
            zorder=2,
        )
        zoom.plot(dates, median, color=color, lw=1.7, linestyle=linestyle)
        zoom.fill_between(dates, low, high, color=color, alpha=0.085, linewidth=0)
        event_date, event_peak = peak(median, pd.DatetimeIndex(dates))
        ax.scatter(event_date, event_peak, color=color, s=22, edgecolors="white", linewidth=0.35, zorder=8)
        zoom.scatter(event_date, event_peak, color=color, s=20, edgecolors="white", linewidth=0.35, zorder=8)
        arm = {
            "PatchTST paper": "paper",
            "PatchTST causal": "causal_ramaswamy",
            "PatchTST smooth SSN": "seq_only_smooth",
        }[name]
        row = metrics.loc[arm]
        table_rows.append(
            (
                name,
                f"{event_date:%Y-%m}",
                f"{event_peak:.1f}",
                f"{row['gaussian_mae']:.2f}",
                f"{row['gaussian_rmse']:.2f}",
                f"{row['gaussian_bias']:+.2f}",
            )
        )
        handles.append(line)
        labels.append(name)

    for name, frame, color, linestyle, key in (
        ("Xiong et al. 2021", xiong, COLORS["xiong"], (0, (4, 2)), "xiong"),
        ("Lu et al. 2022", lu, COLORS["lu"], (0, (1.2, 1.5)), "lu"),
    ):
        line = ax.plot(
            frame["date"],
            frame["ssn_predicted"],
            color=color,
            lw=1.35,
            linestyle=linestyle,
            label=name,
            zorder=4,
        )[0]
        zoom.plot(
            frame["date"],
            frame["ssn_predicted"],
            color=color,
            lw=1.25,
            linestyle=linestyle,
            zorder=4,
        )
        event_date, event_peak = peak(
            frame["ssn_predicted"].to_numpy(dtype=float),
            pd.DatetimeIndex(frame["date"]),
        )
        table_rows.append(
            (
                name,
                f"{event_date:%Y-%m}",
                f"{event_peak:.1f}",
                "-",
                "-",
                "-",
            )
        )
        handles.append(line)
        labels.append(name)

    ax.scatter(
        observed_peak_date,
        observed_peak,
        color=COLORS["observed"],
        s=24,
        zorder=9,
    )
    zoom.scatter(
        observed_peak_date,
        observed_peak,
        color=COLORS["observed"],
        s=22,
        zorder=9,
    )
    ax.axvline(truth_dates[-1], color="#888888", lw=0.7, linestyle=":")
    zoom.axvline(truth_dates[-1], color="#888888", lw=0.7, linestyle=":")
    ax.text(
        truth_dates[-1] + pd.DateOffset(months=2),
        18,
        "Gaussian truth\ncutoff 2025-07",
        fontsize=6.8,
        color="#555555",
        va="bottom",
    )
    ax.set_xlim(ORIGIN, pd.Timestamp("2030-11-01"))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Gaussian-smoothed SSN")
    zoom.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2026-06-01"))
    zoom.set_xlabel("Year")
    zoom.set_ylabel("")
    ax.set_title("")
    zoom.set_title("")
    fig.text(
        0.07,
        0.975,
        (
            "SC25 direct forecast: paper-anchor, causal precursors, "
            "and smooth-SSN-only model"
            if args.three_way
            else "SC25 direct forecast: paper-anchor versus causal precursor inputs"
        ),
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
        ncol=6 if args.three_way else 5,
        frameon=False,
        fontsize=7.4,
    )
    draw_table(table_ax, table_rows)

    suffix = "threeway" if args.three_way else "academic"
    png = OUT / f"{args.output_prefix}_{suffix}.png"
    pdf = OUT / f"{args.output_prefix}_{suffix}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
