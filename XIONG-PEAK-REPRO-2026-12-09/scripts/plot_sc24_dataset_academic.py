#!/usr/bin/env python3
"""Plot the SC24 data sample used to construct SC25 causal predictors."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
AA_PATH = ROOT / "data" / "monthly_aa_1869-01_2020-05.csv"
CONDITION_PATH = ROOT / "data" / "xiong_2021_causal_ramaswamy_precursors_12_25.csv"
START = pd.Timestamp("2009-01-01")
ORIGIN = pd.Timestamp("2019-11-01")
AA_START = pd.Timestamp("2015-11-01")
AA_END = pd.Timestamp("2019-10-01")

COLORS = {
    "observed": "#111111",
    "raw": "#A0A0A0",
    "ssn": "#0072B2",
    "aa": "#009E73",
    "target": "#D55E00",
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


def tapered_13m(values: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(values, dtype=float), (6, 6), mode="reflect")
    weights = np.r_[0.5, np.ones(11), 0.5] / 12.0
    return np.convolve(padded, weights, mode="valid")


def style(ax, monthly_minor: bool = False) -> None:
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    if monthly_minor:
        ax.tick_params(axis="x", which="minor", length=2.0, width=0.45)


def draw_table(ax) -> None:
    ax.axis("off")
    headers = ["Derived condition", "Value", "Available at", "Interpretation"]
    xs = [0.01, 0.34, 0.52, 0.70]
    for x, text in zip(xs, headers):
        ax.text(
            x,
            0.88,
            text,
            transform=ax.transAxes,
            fontsize=7.1,
            fontweight="bold",
            ha="left",
        )
    ax.plot(
        [0.0, 1.0],
        [0.70, 0.70],
        transform=ax.transAxes,
        color="#A9A9A9",
        lw=0.55,
    )
    rows = [
        (
            r"$RI_{\max}(24)$",
            "115.18",
            "2014-03",
            "Previous-cycle Gaussian peak",
            COLORS["ssn"],
        ),
        (
            r"$aa_{\max}(24)$",
            "21.54",
            "2015-12",
            "Maximum smoothed aa in final four years",
            COLORS["aa"],
        ),
        (
            r"$skewness(24)$",
            "0.1618",
            "2019-11",
            "Ramaswamy adjusted third moment",
            COLORS["target"],
        ),
        (
            r"$RI_{\min}(25)$",
            "1.4761",
            "2019-11",
            "Causal Gaussian value at SC25 origin",
            COLORS["observed"],
        ),
    ]
    ys = np.linspace(0.52, 0.04, len(rows))
    for y, (name, value, available, meaning, color) in zip(ys, rows):
        ax.plot(
            [0.01, 0.03],
            [y, y],
            transform=ax.transAxes,
            color=color,
            lw=2.2,
        )
        for x, text in zip(xs, [name, value, available, meaning]):
            ax.text(
                x + (0.045 if x == xs[0] else 0.0),
                y,
                text,
                transform=ax.transAxes,
                fontsize=7.0,
                ha="left",
                va="center",
            )


def main() -> int:
    configure()
    ssn_all = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    history = ssn_all.loc[ssn_all["date"] <= ORIGIN].copy().reset_index(drop=True)
    history["gaussian"] = gaussian_filter1d(
        history["ssn_raw"].to_numpy(dtype=float),
        sigma=3.6,
        mode="reflect",
        truncate=4.0,
    )
    ssn = history.loc[
        (history["date"] >= START) & (history["date"] <= ORIGIN)
    ].copy()
    peak_index = int(
        history.loc[
            (history["date"] >= START) & (history["date"] < ORIGIN),
            "gaussian",
        ].idxmax()
    )
    peak_date = pd.Timestamp(history.loc[peak_index, "date"])
    peak_value = float(history.loc[peak_index, "gaussian"])
    origin_value = float(history.loc[history["date"] == ORIGIN, "gaussian"].iloc[0])

    aa_all = pd.read_csv(AA_PATH, parse_dates=["date"]).sort_values("date")
    aa_all = aa_all.set_index("date")
    aa_mean = aa_all["aa_month_mean"].where(aa_all["aa_complete"])
    aa_interval = aa_mean.loc[:AA_END].dropna()
    aa_smooth_all = pd.Series(
        tapered_13m(aa_interval.to_numpy(dtype=float)),
        index=aa_interval.index,
    )
    aa_window = aa_mean.loc[AA_START:AA_END].dropna()
    aa_smooth = aa_smooth_all.loc[AA_START:AA_END]
    aa_peak_date = aa_smooth.idxmax()
    aa_peak = float(aa_smooth.max())

    conditions = pd.read_csv(CONDITION_PATH, parse_dates=["origin_date"])
    condition = conditions.loc[conditions["target_cycle"] == 25].iloc[0]
    assert np.isclose(float(condition["ri_max_prev"]), peak_value, atol=0.02)
    assert np.isclose(float(condition["aa_max_prev"]), aa_peak, atol=0.02)

    fig = plt.figure(figsize=(12.2, 6.3))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[4.6, 1.55],
        width_ratios=[1.55, 1.0],
        hspace=0.22,
        wspace=0.22,
    )
    ax_ssn = fig.add_subplot(gs[0, 0])
    ax_aa = fig.add_subplot(gs[0, 1])
    table_ax = fig.add_subplot(gs[1, :])
    style(ax_ssn)
    style(ax_aa)

    ax_ssn.plot(
        ssn["date"],
        ssn["ssn_raw"],
        color=COLORS["raw"],
        lw=0.75,
        alpha=0.8,
        label="Raw monthly SSN",
    )
    ax_ssn.plot(
        ssn["date"],
        ssn["gaussian"],
        color=COLORS["ssn"],
        lw=1.8,
        label="Causal centered Gaussian",
    )
    ax_ssn.scatter(
        peak_date,
        peak_value,
        color=COLORS["ssn"],
        s=24,
        edgecolors="white",
        linewidth=0.35,
        zorder=8,
    )
    ax_ssn.scatter(
        ORIGIN,
        origin_value,
        color=COLORS["observed"],
        s=22,
        zorder=8,
    )
    ax_ssn.axvline(ORIGIN, color="#888888", lw=0.7, linestyle=":")
    ax_ssn.text(
        ORIGIN - pd.DateOffset(months=8),
        max(ssn["ssn_raw"].max() * 0.68, 80),
        "SC25 origin\n2019-11",
        ha="right",
        fontsize=6.9,
        color="#555555",
    )
    ax_ssn.set_xlim(START, ORIGIN)
    ax_ssn.set_ylim(bottom=0)
    ax_ssn.set_ylabel("Sunspot number")
    ax_ssn.set_title("SC24 profile used as previous-cycle context", loc="left", fontsize=8.5)
    ax_ssn.legend(frameon=False, fontsize=6.8, loc="upper left")

    ax_aa.plot(
        aa_window.index,
        aa_window,
        color=COLORS["raw"],
        lw=0.8,
        marker=".",
        markersize=1.7,
        label="Monthly aa",
    )
    ax_aa.plot(
        aa_smooth.index,
        aa_smooth,
        color=COLORS["aa"],
        lw=1.8,
        label="Centered tapered 13m",
    )
    ax_aa.scatter(
        aa_peak_date,
        aa_peak,
        color=COLORS["aa"],
        s=24,
        edgecolors="white",
        linewidth=0.35,
        zorder=8,
    )
    ax_aa.set_xlim(AA_START, AA_END)
    ax_aa.set_ylim(bottom=0)
    ax_aa.set_ylabel("aa index")
    ax_aa.set_title("Final four years of SC24", loc="left", fontsize=8.5)
    ax_aa.legend(frameon=False, fontsize=6.8, loc="upper left")

    fig.text(
        0.07,
        0.965,
        "Data sample used to construct the SC25 causal precursor vector",
        ha="left",
        va="top",
        fontsize=10.8,
        fontweight="bold",
    )
    draw_table(table_ax)
    fig.subplots_adjust(top=0.87, bottom=0.055, left=0.065, right=0.985)

    png = OUT / "sc24_dataset_used_academic.png"
    pdf = OUT / "sc24_dataset_used_academic.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
