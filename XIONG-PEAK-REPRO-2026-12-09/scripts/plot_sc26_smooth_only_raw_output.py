#!/usr/bin/env python3
"""Plot raw direct SC26 model output with no post-hoc event definitions."""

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


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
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
    low = matrix.min(axis=0)
    high = matrix.max(axis=0)
    peak_i = int(np.argmax(median))

    observed = pd.read_csv(OBS_PATH, parse_dates=["date"]).sort_values("date")
    observed = observed.loc[observed["ssn"] >= 0]
    observed = observed.loc[observed["date"] >= pd.Timestamp("2014-01-01")]

    fig, ax = plt.subplots(figsize=(13.8, 6.2))
    ax.plot(
        observed["date"],
        observed["ssn"],
        color="#111111",
        lw=1.45,
        label="Observed smoothed SSN",
    )
    ax.plot(
        dates,
        median,
        color="#009E73",
        lw=1.9,
        label="Direct model output: five-seed median",
    )
    ax.fill_between(
        dates,
        low,
        high,
        color="#009E73",
        alpha=0.13,
        linewidth=0,
        label="Five-seed min-max",
    )
    ax.axvline(ORIGIN, color="#777777", lw=0.8, linestyle=":")
    ax.scatter(
        dates[peak_i],
        median[peak_i],
        color="#009E73",
        s=34,
        edgecolors="white",
        linewidth=0.35,
        zorder=8,
    )
    ax.annotate(
        f"Forecast peak\n{dates[peak_i]:%Y-%m}, {median[peak_i]:.2f}",
        (dates[peak_i], median[peak_i]),
        xytext=(-56, 12),
        textcoords="offset points",
        fontsize=7.2,
        color="#009E73",
    )
    ax.text(
        ORIGIN + pd.DateOffset(months=5),
        12,
        "Forecast origin\n2026-04",
        fontsize=7.2,
        color="#555555",
    )
    ax.set_xlim(pd.Timestamp("2014-01-01"), dates[-1])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Smoothed monthly sunspot number")
    ax.set_xlabel("Date")
    ax.set_title(
        "Direct 240-month SC26 forecast from smoothed SSN only",
        fontsize=12.5,
        pad=10,
    )
    ax.grid(color="#DDDDDD", lw=0.5, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(2, month=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    fig.text(
        0.065,
        0.018,
        "No aa, skewness, peak or valley parameters were used. "
        "Only the global maximum of the direct median output is annotated. "
        "No weak/medium/strong scenario classification is applied. "
        "Shaded band is the five-seed envelope.",
        fontsize=7.0,
        color="#555555",
    )
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.065, right=0.985)

    png = OUT / "sc26_smooth_only_raw_forecast.png"
    pdf = OUT / "sc26_smooth_only_raw_forecast.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    result = {
        "status": "PASS",
        "run_root": str(root.relative_to(ROOT)),
        "origin": str(ORIGIN.date()),
        "forecast_start": str(dates[0].date()),
        "forecast_end": str(dates[-1].date()),
        "forecast_months": len(dates),
        "posthoc_event_definition": "global_argmax_only",
        "scenario_classification": "none",
        "forecast_peak": {
            "date": str(dates[peak_i].date()),
            "value": float(median[peak_i]),
        },
        "figure_png": str(png.relative_to(ROOT)),
        "figure_pdf": str(pdf.relative_to(ROOT)),
    }
    (OUT / "sc26_smooth_only_raw_forecast.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
