"""Plot V1-A event-centred template and fixed-gated residual screening curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "analysis/pr24_multitask_v1a_template_gate/profiles"
OUT = ROOT / "analysis/pr24_multitask_v1a_template_gate/figures"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
TRACKS = {
    "raw": "Monthly raw SSN",
    "smooth13": "13-month smoothed SSN",
}
COLORS = {
    "base": "#0072B2",
    "all4": "#D55E00",
}


def median_profile(track: str, target: int, variant: str, column: str) -> tuple[pd.DataFrame, float]:
    frames = []
    for seed in SEEDS:
        frame = pd.read_csv(
            PROFILES / f"{track}_TSC{target}_{variant}_seed{seed}.csv",
            parse_dates=["date"],
        )
        frames.append(
            frame[["date", "true", "baseline", column]].rename(
                columns={
                    "baseline": f"baseline_seed{seed}",
                    column: f"candidate_seed{seed}",
                }
            )
        )
    wide = frames[0]
    for frame in frames[1:]:
        wide = wide.merge(frame, on=["date", "true"], how="inner")
    baseline_columns = [f"baseline_seed{seed}" for seed in SEEDS]
    candidate_columns = [f"candidate_seed{seed}" for seed in SEEDS]
    baseline_values = wide[baseline_columns].to_numpy(dtype=float)
    candidate_values = wide[candidate_columns].to_numpy(dtype=float)
    summary = pd.DataFrame(
        {
            "date": wide["date"],
            "true": wide["true"],
            "baseline_median": np.median(baseline_values, axis=1),
            "candidate_median": np.median(candidate_values, axis=1),
        }
    )
    mae = float(np.mean(np.abs(summary["candidate_median"] - summary["true"])))
    return summary, mae


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidate = "event_ridge_h24_g075"
    for track, ylabel in TRACKS.items():
        for target in TARGETS:
            fig, ax = plt.subplots(figsize=(9.6, 5.2))
            truth = None
            for variant in ("base", "all4"):
                profile, mae = median_profile(track, target, variant, candidate)
                truth = profile[["date", "true"]]
                color = COLORS[variant]
                ax.plot(
                    profile["date"],
                    profile["baseline_median"],
                    color=color,
                    lw=1.0,
                    alpha=0.5,
                    label=f"{variant} baseline",
                )
                ax.plot(
                    profile["date"],
                    profile["candidate_median"],
                    color=color,
                    lw=1.8,
                    linestyle="--",
                    label=f"{variant} event template, gate 0.75 (MAE {mae:.2f})",
                )
            # Draw truth last so it remains visible.
            ax.plot(truth["date"], truth["true"], color="black", lw=1.45, label="Observed")
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Date")
            ax.grid(axis="y", color="#DDDDDD", lw=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.set_title(
                f"SC{target} chronological holdout — {track} | V1-A template screen",
                loc="left",
                fontsize=11,
                fontweight="bold",
            )
            ax.legend(frameon=False, fontsize=7.5, loc="upper right")
            fig.text(
                0.01,
                0.01,
                "Five-seed median. Gate 0.75 is a fixed screening value, not an inferred main configuration.",
                fontsize=7,
                color="#555555",
            )
            fig.tight_layout(rect=(0, 0.035, 1, 1))
            stem = OUT / f"V1A_SC{target}_{track}_event_ridge_h24_g075"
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
