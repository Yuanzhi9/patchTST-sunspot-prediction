"""Plot a detailed SC26 peak-region audit for the active seed."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sc26_ab_2026-12-02"
FIG = OUT / "figures"
SEED = 2023

METHODS = {
    "V0": ("#35618F", "-", 2.4),
    "A_gated": ("#238B45", "-", 2.8),
    "B_gated": ("#B23A48", "-", 2.8),
    "A_free": ("#85B66F", "--", 1.8),
    "B_free": ("#D88C51", "--", 1.8),
}


def load(method: str) -> pd.DataFrame:
    return pd.read_csv(
        OUT / "curves" / f"{method}_seed{SEED}.csv",
        parse_dates=["date"],
    )


def main() -> None:
    frames = {method: load(method) for method in METHODS}
    detail = pd.read_csv(OUT / "curves" / "curve_detail.csv")
    base = frames["V0"]
    v0_peak = int(base["pred"].to_numpy().argmax())
    gated_detail = detail[
        (detail["seed"] == SEED)
        & (detail["method"] == "A_gated")
    ].iloc[0]
    event_center = int(gated_detail["event_center_index"])
    dates = base["date"].reset_index(drop=True)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13.5, 10),
        dpi=180,
        gridspec_kw={"height_ratios": (2.15, 1.0)},
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        top=0.92,
        bottom=0.08,
        hspace=0.30,
    )
    ax = axes[0]
    for method, (color, style, width) in METHODS.items():
        frame = frames[method]
        ax.plot(
            frame["date"],
            frame["pred"],
            color=color,
            ls=style,
            lw=width,
            label=method.replace("_", " "),
        )
    gated_start = dates.iloc[event_center - 24]
    gated_end = dates.iloc[event_center + 24]
    free_center = v0_peak
    free_start = dates.iloc[free_center - 24]
    free_end = dates.iloc[free_center + 24]
    ax.axvspan(
        gated_start,
        gated_end,
        color="#238B45",
        alpha=0.06,
        linewidth=0,
        label="gated support (±24 months)",
    )
    ax.axvspan(
        free_start,
        free_end,
        facecolor="none",
        edgecolor="#D88C51",
        hatch="///",
        alpha=0.25,
        linewidth=0.0,
        label="free support (±24 months)",
    )
    ax.axvline(
        dates.iloc[event_center],
        color="#333333",
        ls="--",
        lw=1.2,
        label=f"event center {dates.iloc[event_center]:%Y-%m}",
    )
    ax.axvline(
        dates.iloc[v0_peak],
        color="#35618F",
        ls=":",
        lw=1.2,
        label=f"V0 peak {dates.iloc[v0_peak]:%Y-%m}",
    )
    for method in ("A_gated", "B_gated", "A_free", "B_free"):
        frame = frames[method]
        values = frame["pred"].to_numpy(dtype=float)
        peak = int(values.argmax())
        color = METHODS[method][0]
        ax.scatter(
            frame["date"].iloc[peak],
            values[peak],
            color=color,
            s=45,
            zorder=10,
        )
        ax.annotate(
            f"{values[peak]:.1f}",
            (frame["date"].iloc[peak], values[peak]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color=color,
        )
    ax.set_xlim(pd.Timestamp("2032-01-01"), pd.Timestamp("2039-01-01"))
    ax.set_ylim(0, 235)
    ax.set_ylabel("Monthly raw SSN")
    ax.set_xlabel("Year")
    ax.grid(axis="y", color="#E3E3E3", lw=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_title(
        "Figure 5. SC26 peak-region audit, active seed 2023",
        loc="left",
        fontsize=14,
        fontweight="bold",
    )

    ax2 = axes[1]
    base_values = base["pred"].to_numpy(dtype=float)
    for method in ("A_gated", "B_gated", "A_free", "B_free"):
        frame = frames[method]
        delta = frame["pred"].to_numpy(dtype=float) - base_values
        color = METHODS[method][0]
        ax2.plot(
            frame["date"],
            delta,
            color=color,
            lw=2.0 if method.endswith("gated") else 1.5,
            ls="-" if method.endswith("gated") else "--",
            label=f"{method.replace('_', ' ')} minus V0",
        )
    ax2.axhline(0, color="#333333", lw=0.8)
    ax2.axvspan(
        gated_start,
        gated_end,
        color="#238B45",
        alpha=0.05,
        linewidth=0,
    )
    ax2.set_xlim(pd.Timestamp("2032-01-01"), pd.Timestamp("2039-01-01"))
    ax2.set_ylim(-5, 135)
    ax2.set_ylabel("Added SSN versus V0")
    ax2.set_xlabel("Year")
    ax2.grid(axis="y", color="#E3E3E3", lw=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax2.set_title(
        "Monthly increment relative to V0",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )

    fig.text(
        0.02,
        0.018,
        "R1A is additive over each 49-month support: it raises the summit and nearby "
        "shoulders together. Outside the support, curves equal V0 exactly.",
        fontsize=8,
        color="#555555",
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(
            FIG / f"fig05_sc26_ab_peak_zoom{suffix}",
            dpi=220,
            bbox_inches=None,
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
