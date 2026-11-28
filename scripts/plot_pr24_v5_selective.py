"""Plot V5 selective-deployment curves for ridge-based event templates."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "analysis/pr24_multitask_v1a_template_gate/profiles"
V5 = ROOT / "analysis/pr24_multitask_v5_selective"
OUT = V5 / "figures"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
TRACKS = ("raw", "smooth13")
VARIANTS = ("base", "all4")
SOURCE = "ridge"
COLUMN = "event_ridge_h24_g075"


def median_curve(track: str, target: int, variant: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(
        PROFILE / f"{track}_TSC{target}_{variant}_seed{seed}.csv",
        parse_dates=["date"],
    )
    detail = pd.read_csv(V5 / "detail.csv")
    row = detail.loc[
        (detail["track"] == track)
        & (detail["target_cycle"] == target)
        & (detail["upstream_variant"] == variant)
        & (detail["peak_source"] == SOURCE)
        & (detail["seed"] == seed)
    ]
    if len(row) != 1:
        raise RuntimeError(f"expected one V5 row for {track} SC{target} {variant} seed{seed}")
    final = frame[COLUMN].to_numpy() if bool(row.iloc[0]["correction_enabled"]) else frame["baseline"].to_numpy()
    values = frame[["date", "true", "baseline", COLUMN]].copy()
    values["final"] = final
    return values.drop(columns=["true"]), frame[["date", "true"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for track in TRACKS:
        for target in TARGETS:
            for variant in VARIANTS:
                frames = [median_curve(track, target, variant, seed)[0] for seed in SEEDS]
                truth = median_curve(track, target, variant, SEEDS[0])[1]
                dates = frames[0]["date"]
                baseline = np.median(
                    np.stack([frame["baseline"].to_numpy(dtype=float) for frame in frames]),
                    axis=0,
                )
                candidate = np.median(
                    np.stack([frame[COLUMN].to_numpy(dtype=float) for frame in frames]),
                    axis=0,
                )
                final = np.median(
                    np.stack([frame["final"].to_numpy(dtype=float) for frame in frames]),
                    axis=0,
                )
                fig, ax = plt.subplots(figsize=(9.4, 4.8))
                ax.plot(truth["date"], truth["true"], color="black", lw=1.4, label="Observed")
                ax.plot(dates, baseline, color="#0072B2", lw=1.5, label="Baseline median")
                ax.plot(
                    dates,
                    candidate,
                    color="#D55E00",
                    lw=1.1,
                    ls="--",
                    label="Event template median",
                )
                ax.plot(dates, final, color="#009E73", lw=1.8, label="Selective final median")
                ax.set_ylabel("Monthly raw SSN" if track == "raw" else "13-month smoothed SSN")
                ax.set_xlabel("Date")
                ax.grid(axis="y", color="#DDDDDD", lw=0.5)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.xaxis.set_major_locator(mdates.YearLocator(2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                ax.set_title(
                    f"SC{target} {track} | {variant} upstream | V5 selective deployment",
                    loc="left",
                    fontsize=10.5,
                    fontweight="bold",
                )
                ax.legend(frameon=False, fontsize=7.5, loc="upper right")
                fig.text(
                    0.01,
                    0.01,
                    "Ridge peak source, H=24, residual gate=0.75. Five-seed median.",
                    fontsize=7,
                    color="#555555",
                )
                fig.tight_layout(rect=(0, 0.035, 1, 1))
                stem = OUT / f"V5_SC{target}_{track}_{variant}_ridge_selective"
                for suffix in (".png", ".pdf"):
                    fig.savefig(
                        stem.with_suffix(suffix),
                        facecolor="white",
                        bbox_inches="tight",
                        dpi=300,
                    )
                plt.close(fig)


if __name__ == "__main__":
    main()
