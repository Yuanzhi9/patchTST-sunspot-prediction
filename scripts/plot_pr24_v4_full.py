"""Plot PR132 base/all4 five-seed chronological direct-cycle curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v4_full/figures"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
COLORS = {"base": "#0072B2", "all4": "#D55E00"}


def find_result(marker: str) -> Path:
    matches = sorted((ROOT / "results").glob(f"*_{marker}"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one result for {marker}, got {len(matches)}")
    return matches[0]


def load_band(track: str, variant: str, target: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    track_id = "RAW" if track == "raw" else "S13"
    label = "BASE" if variant == "base" else "ALL4"
    des = f"B26M-V4-P132-{label}-{track_id}-TSC{target}"
    frames = []
    truth = None
    for seed in SEEDS:
        path = find_result(f"{des}_F1_seed{seed}") / "p132_curve.csv"
        frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        frames.append(frame[["date", "pred"]].rename(columns={"pred": f"seed{seed}"}))
        current_truth = frame[["date", "true"]]
        if truth is None:
            truth = current_truth
        elif not np.allclose(current_truth["true"], truth["true"]):
            raise RuntimeError(f"truth mismatch: {path}")
    wide = frames[0]
    for frame in frames[1:]:
        wide = wide.merge(frame, on="date", how="inner")
    values = wide[[f"seed{seed}" for seed in SEEDS]].to_numpy(dtype=float)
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
        for target in TARGETS:
            base, truth = load_band(track, "base", target)
            all4, all4_truth = load_band(track, "all4", target)
            if not np.allclose(truth["true"], all4_truth["true"]):
                raise RuntimeError(f"{track} SC{target}: truth mismatch")
            fig, ax = plt.subplots(figsize=(9.6, 5.0))
            ax.plot(truth["date"], truth["true"], color="black", lw=1.4, label="Observed")
            for variant, band, label in (
                ("base", base, "PR132 curve-only"),
                ("all4", all4, "PR132 four-aux"),
            ):
                color = COLORS[variant]
                ax.fill_between(
                    band["date"],
                    band["low"],
                    band["high"],
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                    label=f"{label} seed range",
                )
                ax.plot(
                    band["date"],
                    band["median"],
                    color=color,
                    lw=1.7,
                    label=f"{label} median",
                )
            ax.set_ylabel(
                "Monthly raw SSN" if track == "raw" else "13-month smoothed SSN"
            )
            ax.set_xlabel("Date")
            ax.grid(axis="y", color="#DDDDDD", lw=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.set_title(
                f"SC{target} {track} | PR132 direct-cycle holdout",
                loc="left",
                fontsize=11,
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
            stem = OUT / f"V4_SC{target}_{track}_P132_base_vs_all4"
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
