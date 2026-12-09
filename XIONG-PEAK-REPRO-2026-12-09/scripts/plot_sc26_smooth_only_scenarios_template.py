#!/usr/bin/env python3
"""Plot SC26 weak/medium/strong scenarios using the preferred template."""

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
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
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
    q10, q50, q90 = np.quantile(matrix, [0.10, 0.50, 0.90], axis=0)
    trough_i = int(np.argmin(q50[:84]))
    trough_date = dates[trough_i]
    medium_peak_start = min(trough_i + 24, len(q50) - 1)
    medium_peak_end = min(trough_i + 108, len(q50))
    medium_peak_i = medium_peak_start + int(
        np.argmax(q50[medium_peak_start:medium_peak_end])
    )
    sc26_end_start = min(medium_peak_i + 36, len(q50) - 1)
    sc26_end_i = sc26_end_start + int(np.argmin(q50[sc26_end_start:]))

    observed = pd.read_csv(OBS_PATH, parse_dates=["date"]).sort_values("date")
    observed = observed.loc[observed["ssn"] >= 0]
    observed = observed.loc[observed["date"] >= pd.Timestamp("1998-01-01")]

    fig, ax = plt.subplots(figsize=(14.6, 6.6))
    ax.plot(
        observed["date"],
        observed["ssn"],
        color="#0072B2",
        lw=1.35,
        label="Observed smoothed SSN",
    )
    remaining_dates = dates[: trough_i + 1]
    ax.plot(
        remaining_dates,
        q50[: trough_i + 1],
        color="#E69F00",
        lw=2.1,
        linestyle="--",
        label="Cycle 25 remaining forecast",
    )
    ax.fill_between(
        remaining_dates,
        q10[: trough_i + 1],
        q90[: trough_i + 1],
        color="#A6CEE3",
        alpha=0.35,
        linewidth=0,
        label="Five-seed range",
    )
    scenario_dates = dates[trough_i : sc26_end_i + 1]
    ax.plot(
        scenario_dates,
        q50[trough_i : sc26_end_i + 1],
        color="#009E73",
        lw=2.0,
        label="Cycle 26 medium scenario",
    )
    ax.plot(
        scenario_dates,
        q90[trough_i : sc26_end_i + 1],
        color="#D73027",
        lw=1.55,
        linestyle="--",
        label="Cycle 26 strong scenario",
    )
    ax.plot(
        scenario_dates,
        q10[trough_i : sc26_end_i + 1],
        color="#8E6BBE",
        lw=1.55,
        linestyle="-.",
        label="Cycle 26 weak scenario",
    )
    ax.axvline(
        trough_date,
        color="#777777",
        lw=0.8,
        linestyle=":",
        label="Forecast Cycle 25 minimum",
    )
    ax.axvline(ORIGIN, color="#999999", lw=0.75, linestyle=":")
    ax.text(
        ORIGIN + pd.DateOffset(months=5),
        10,
        "Forecast origin\n2026-04",
        fontsize=7.2,
        color="#555555",
    )

    scenario_end = dates[sc26_end_i]
    peak_windows = []
    for label, values, color in (
        ("weak", q10, "#8E6BBE"),
        ("medium", q50, "#009E73"),
        ("strong", q90, "#D73027"),
    ):
        start = trough_i + 24
        end = min(sc26_end_i + 1, len(values))
        peak_i = start + int(np.argmax(values[start:end]))
        peak_windows.append(
            {
                "scenario": label,
                "peak_date": str(dates[peak_i].date()),
                "peak_value": float(values[peak_i]),
            }
        )
        ax.scatter(
            dates[peak_i],
            values[peak_i],
            color=color,
            s=28,
            edgecolors="white",
            linewidth=0.35,
            zorder=8,
        )
        ax.annotate(
            f"{values[peak_i]:.1f}\n{dates[peak_i]:%Y-%m}",
            (dates[peak_i], values[peak_i]),
            xytext=(5, 7),
            textcoords="offset points",
            color=color,
            fontsize=6.9,
        )

    ax.set_xlim(pd.Timestamp("1998-01-01"), scenario_end)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Smoothed monthly sunspot number")
    ax.set_xlabel("Date")
    ax.set_title(
        "Cycle 25 remaining trend and Solar Cycle 26 weak / medium / strong scenarios",
        fontsize=12.5,
        pad=10,
    )
    ax.grid(color="#DDDDDD", lw=0.5, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(5, month=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)
    fig.text(
        0.065,
        0.015,
        "Smooth-SSN-only PatchTST, five-seed quantiles. "
        f"SC25 minimum scenario: {trough_date:%Y-%m} at {q50[trough_i]:.2f}. "
        f"Forecast output ends {scenario_end:%Y-%m}; this is a scenario forecast, not observed SC26.",
        fontsize=7.0,
        color="#555555",
    )
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.065, right=0.985)

    png = OUT / "sc26_smooth_only_scenarios_template.png"
    pdf = OUT / "sc26_smooth_only_scenarios_template.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    scenario_table = pd.DataFrame(
        {
            "date": dates,
            "scenario_weak": q10,
            "scenario_medium": q50,
            "scenario_strong": q90,
        }
    )
    scenario_table.to_csv(OUT / "sc26_smooth_only_scenarios_from_2026-04.csv", index=False)
    report = {
        "status": "PASS",
        "run_root": str(root.relative_to(ROOT)),
        "origin": str(ORIGIN.date()),
        "scenario_start": str(trough_date.date()),
        "scenario_end": str(scenario_end.date()),
        "sc26_end_scenario": {
            "date": str(scenario_end.date()),
            "value": float(q50[sc26_end_i]),
        },
        "sc25_trough": {
            "date": str(trough_date.date()),
            "value": float(q50[trough_i]),
        },
        "sc26_scenarios": peak_windows,
        "figure_png": str(png.relative_to(ROOT)),
        "figure_pdf": str(pdf.relative_to(ROOT)),
    }
    (OUT / "sc26_smooth_only_scenarios_template.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
