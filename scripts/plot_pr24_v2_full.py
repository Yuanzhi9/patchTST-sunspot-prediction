"""Plot full V2 consistency versus V0 linear four-aux curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT / "analysis/pr24_multitask_v0_chrono"
V2 = ROOT / "analysis/pr24_multitask_v2_full/chrono"
OUT = ROOT / "analysis/pr24_multitask_v2_full/figures"
SEEDS = (2019, 2020, 2021, 2022, 2023)


def load_band(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    truth = None
    for path in paths:
        frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        frames.append(frame[["date", "pred"]].rename(columns={"pred": f"seed{len(frames)}"}))
        current = frame[["date", "true"]]
        if truth is None:
            truth = current
        elif not np.allclose(current["true"], truth["true"]):
            raise RuntimeError(f"truth mismatch: {path}")
    wide = frames[0]
    for frame in frames[1:]:
        wide = wide.merge(frame, on="date", how="inner")
    values = wide[[column for column in wide.columns if column.startswith("seed")]].to_numpy(dtype=float)
    band = pd.DataFrame(
        {
            "date": wide["date"],
            "median": np.median(values, axis=1),
            "low": np.min(values, axis=1),
            "high": np.max(values, axis=1),
        }
    )
    return band, truth


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for track in ("raw", "smooth13"):
        for target in (21, 22, 24):
            for method in ("recursive", "update"):
                v0_paths = [
                    V0 / track / f"TSC{target}" / f"all4_seed{seed}" / f"p24_{method}_curve.csv"
                    for seed in SEEDS
                ]
                v2_paths = [
                    V2 / track / f"TSC{target}" / f"seed{seed}" / f"p24_{method}_curve.csv"
                    for seed in SEEDS
                ]
                v0, truth = load_band(v0_paths)
                v2, v2_truth = load_band(v2_paths)
                if not np.allclose(truth["true"], v2_truth["true"]):
                    raise RuntimeError(f"{track} SC{target} {method}: truth mismatch")
                fig, ax = plt.subplots(figsize=(9.6, 5.0))
                ax.plot(truth["date"], truth["true"], color="black", lw=1.4, label="Observed")
                for band, color, label in (
                    (v0, "#0072B2", "V0 linear four-aux"),
                    (v2, "#D55E00", "V2 consistency w=0.05"),
                ):
                    ax.fill_between(
                        band["date"],
                        band["low"],
                        band["high"],
                        color=color,
                        alpha=0.12,
                        linewidth=0,
                        label=f"{label} seed range",
                    )
                    ax.plot(band["date"], band["median"], color=color, lw=1.7, label=f"{label} median")
                ax.set_ylabel("Monthly raw SSN" if track == "raw" else "13-month smoothed SSN")
                ax.set_xlabel("Date")
                ax.grid(axis="y", color="#DDDDDD", lw=0.5)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.xaxis.set_major_locator(mdates.YearLocator(2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                ax.set_title(
                    f"SC{target} {track} | {method} | V2 consistency full",
                    loc="left",
                    fontsize=10.5,
                    fontweight="bold",
                )
                ax.legend(frameon=False, fontsize=7.5, loc="upper right")
                fig.text(
                    0.01,
                    0.01,
                    "Five-seed median and range. Main configuration remains unselected.",
                    fontsize=7,
                    color="#555555",
                )
                fig.tight_layout(rect=(0, 0.035, 1, 1))
                stem = OUT / f"V2_SC{target}_{track}_{method}_linear_vs_consistency"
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
