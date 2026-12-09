#!/usr/bin/env python3
"""Plot the SC26 smooth-SSN-only scenario forecast in multimodal layout."""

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
EXPERIMENT = ROOT / "experiments" / "XPR26-R1-SMOOTH-2026-12-09"
OBS_PATH = Path(
    "/output/BASE-2026-11-M-P132/PatchTST_supervised/dataset/"
    "sunspot_with_cycle_smoothed13_2026-04.csv"
)
ORIGIN = pd.Timestamp("2026-04-01")
COLORS = {"observed": "#111111", "forecast": "#009E73", "accent": "#D55E00"}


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


def style(ax) -> None:
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 7]))


def events(values: np.ndarray, dates: pd.DatetimeIndex):
    trough_i = int(np.argmin(values[:84]))
    peak_start = min(trough_i + 24, len(values) - 1)
    peak_end = min(trough_i + 108, len(values))
    peak_i = peak_start + int(np.argmax(values[peak_start:peak_end]))
    return trough_i, peak_i


def main() -> int:
    configure()
    root = sorted((EXPERIMENT / "runs").glob("*_seq_only_smooth_full"))[-1]
    frames = [
        pd.read_csv(path, parse_dates=["date"])
        for path in sorted(root.glob("seed*/predictions.csv"))
    ]
    matrix = np.vstack(
        [frame["ssn_predicted_smoothed"].to_numpy(float) for frame in frames]
    )
    dates = pd.DatetimeIndex(frames[0]["date"])
    median = np.median(matrix, axis=0)
    trough_i, peak_i = events(median, dates)

    per_seed = []
    for frame in frames:
        values = frame["ssn_predicted_smoothed"].to_numpy(float)
        ti, pi = events(values, pd.DatetimeIndex(frame["date"]))
        per_seed.append(
            {
                "seed": int(frame["seed"].iloc[0]),
                "trough_date": str(pd.Timestamp(frame["date"].iloc[ti]).date()),
                "trough_value": float(values[ti]),
                "peak_date": str(pd.Timestamp(frame["date"].iloc[pi]).date()),
                "peak_value": float(values[pi]),
            }
        )

    observed = pd.read_csv(OBS_PATH, parse_dates=["date"]).sort_values("date")
    observed = observed.loc[observed["ssn"] >= 0]
    historical = observed.loc[observed["date"] >= pd.Timestamp("2014-01-01")]
    annual_observed = (
        historical.assign(year=historical["date"].dt.year)
        .groupby("year")["ssn"]
        .mean()
    )
    forecast_frame = pd.DataFrame({"date": dates, "ssn": median})
    forecast_frame["year"] = forecast_frame["date"].dt.year
    annual_forecast = forecast_frame.groupby("year")["ssn"].mean()

    fig = plt.figure(figsize=(13.2, 10.2))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.65, 1.0, 0.85],
        hspace=0.38,
    )
    ax = fig.add_subplot(gs[0])
    annual_ax = fig.add_subplot(gs[1])
    event_ax = fig.add_subplot(gs[2])
    style(ax)
    style(annual_ax)

    ax.plot(
        historical["date"],
        historical["ssn"],
        color=COLORS["observed"],
        lw=1.45,
        label="Observed smoothed SSN",
    )
    ax.plot(
        dates,
        median,
        color=COLORS["forecast"],
        lw=1.9,
        label="Smooth-SSN-only forecast (median)",
    )
    ax.fill_between(
        dates,
        matrix.min(axis=0),
        matrix.max(axis=0),
        color=COLORS["forecast"],
        alpha=0.12,
        linewidth=0,
        label="Five-seed min-max",
    )
    ax.axvline(ORIGIN, color="#777777", lw=0.75, linestyle=":")
    ax.text(
        ORIGIN + pd.DateOffset(months=5),
        15,
        "Forecast origin\n2026-04",
        fontsize=6.8,
        color="#555555",
    )
    ax.scatter(
        dates[trough_i],
        median[trough_i],
        color=COLORS["accent"],
        marker="v",
        s=34,
        edgecolors="white",
        linewidth=0.35,
        zorder=8,
    )
    ax.scatter(
        dates[peak_i],
        median[peak_i],
        color=COLORS["forecast"],
        marker="o",
        s=34,
        edgecolors="white",
        linewidth=0.35,
        zorder=8,
    )
    ax.annotate(
        f"{median[trough_i]:.1f}\n{dates[trough_i]:%Y-%m}",
        (dates[trough_i], median[trough_i]),
        xytext=(6, 8),
        textcoords="offset points",
        fontsize=7,
        color=COLORS["accent"],
    )
    ax.annotate(
        f"{median[peak_i]:.1f}\n{dates[peak_i]:%Y-%m}",
        (dates[peak_i], median[peak_i]),
        xytext=(-45, 10),
        textcoords="offset points",
        fontsize=7,
        color=COLORS["forecast"],
    )
    ax.set_xlim(pd.Timestamp("2014-01-01"), pd.Timestamp("2037-04-01"))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Smoothed monthly SSN")
    ax.set_title("A. Monthly smoothed SSN and SC26 scenario forecast", loc="left", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.3, loc="upper right")

    annual_ax.plot(
        annual_observed.index,
        annual_observed.to_numpy(),
        color=COLORS["observed"],
        marker="o",
        ms=3.2,
        lw=1.3,
        label="Observed annual mean",
    )
    annual_ax.plot(
        annual_forecast.index,
        annual_forecast.to_numpy(),
        color=COLORS["forecast"],
        marker="o",
        ms=3.4,
        lw=1.7,
        label="Forecast annual mean",
    )
    annual_ax.axvline(ORIGIN.year, color="#777777", lw=0.75, linestyle=":")
    annual_ax.set_ylabel("Annual mean SSN")
    annual_ax.set_xlabel("Year")
    annual_ax.set_title("B. Annual aggregation of the same prediction", loc="left", fontsize=10.5, fontweight="bold")
    annual_ax.legend(frameon=False, fontsize=7.3, loc="upper right")

    event_ax.axis("off")
    event_ax.set_title("C. Forecast timing and amplitude", loc="left", fontsize=10.5, fontweight="bold")
    y_rows = [0.70, 0.30]
    x0, x1 = pd.Timestamp("2026-04-01"), pd.Timestamp("2037-04-01")
    event_ax.plot(
        [x0, dates[trough_i]],
        [y_rows[0], y_rows[0]],
        color=COLORS["accent"],
        lw=2.0,
        transform=event_ax.get_xaxis_transform(),
    )
    event_ax.plot(
        [x0, dates[peak_i]],
        [y_rows[1], y_rows[1]],
        color=COLORS["forecast"],
        lw=2.0,
        transform=event_ax.get_xaxis_transform(),
    )
    event_ax.scatter(
        [dates[trough_i], dates[peak_i]],
        y_rows,
        color=[COLORS["accent"], COLORS["forecast"]],
        s=46,
        transform=event_ax.get_xaxis_transform(),
        zorder=5,
    )
    event_ax.text(
        pd.Timestamp("2025-08-01"),
        y_rows[0],
        "SC25 trough",
        ha="right",
        va="center",
        fontsize=7.5,
    )
    event_ax.text(
        pd.Timestamp("2025-08-01"),
        y_rows[1],
        "SC26 peak",
        ha="right",
        va="center",
        fontsize=7.5,
    )
    event_ax.text(
        dates[trough_i] + pd.DateOffset(months=5),
        y_rows[0],
        f"{dates[trough_i]:%Y-%m} | {median[trough_i]:.1f}",
        va="center",
        fontsize=7.5,
        color=COLORS["accent"],
    )
    event_ax.text(
        dates[peak_i] + pd.DateOffset(months=5),
        y_rows[1],
        f"{dates[peak_i]:%Y-%m} | {median[peak_i]:.1f}",
        va="center",
        fontsize=7.5,
        color=COLORS["forecast"],
    )
    event_ax.set_xlim(x0, x1)
    event_ax.set_ylim(0, 1)
    event_ax.xaxis.set_major_locator(mdates.YearLocator(2))
    event_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    event_ax.tick_params(axis="x", labelsize=7.5)

    fig.suptitle(
        "SC26 scenario forecast with smooth SSN only",
        x=0.065,
        y=0.985,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.065,
        0.018,
        "Forecast origin: 2026-04. SC26 start is not yet observed; this is a scenario forecast, not a cycle-start backtest. "
        "Shaded band is the five-seed min-max envelope.",
        fontsize=7.2,
        color="#555555",
    )
    fig.subplots_adjust(top=0.91, bottom=0.07, left=0.07, right=0.985)

    png = OUT / "sc26_smooth_only_multimodal_academic.png"
    pdf = OUT / "sc26_smooth_only_multimodal_academic.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    result = {
        "status": "PASS",
        "run_root": str(root.relative_to(ROOT)),
        "origin": str(ORIGIN.date()),
        "forecast_start": str(dates[0].date()),
        "forecast_end": str(dates[-1].date()),
        "median_sc25_trough": {
            "date": str(dates[trough_i].date()),
            "value": float(median[trough_i]),
        },
        "median_sc26_peak": {
            "date": str(dates[peak_i].date()),
            "value": float(median[peak_i]),
        },
        "per_seed_events": per_seed,
        "figure_png": str(png.relative_to(ROOT)),
        "figure_pdf": str(pdf.relative_to(ROOT)),
    }
    (OUT / "sc26_smooth_only_multimodal_evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
