"""Plot V1-B learned-gate curves for the ridge, baseline-centred variant."""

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
V1B = ROOT / "analysis/pr24_multitask_v1b_learned_gate"
OUT = V1B / "figures"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
TRACKS = ("raw", "smooth13")
VARIANTS = ("base", "all4")


def gate_column(gate: float) -> str:
    return f"baseline_ridge_h24_g{int(gate * 100):03d}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detail = pd.read_csv(V1B / "detail.csv")
    for track in TRACKS:
        for target in TARGETS:
            for variant in VARIANTS:
                group = detail.loc[
                    (detail["track"] == track)
                    & (detail["target_cycle"] == target)
                    & (detail["variant"] == variant)
                    & (detail["amplitude_source"] == "ridge")
                    & (detail["center"] == "baseline")
                ].set_index("seed")
                if len(group) != len(SEEDS):
                    raise RuntimeError(f"incomplete V1-B group: {track} SC{target} {variant}")
                dates = None
                truth = None
                baselines = []
                learned_curves = []
                oracle_curves = []
                for seed in SEEDS:
                    frame = pd.read_csv(
                        PROFILE / f"{track}_TSC{target}_{variant}_seed{seed}.csv",
                        parse_dates=["date"],
                    )
                    dates = frame["date"]
                    truth = frame["true"]
                    baselines.append(frame["baseline"].to_numpy(dtype=float))
                    learned_curves.append(
                        frame[gate_column(float(group.loc[seed, "learned_gate"]))].to_numpy(
                            dtype=float
                        )
                    )
                    oracle_curves.append(
                        frame[gate_column(float(group.loc[seed, "oracle_gate"]))].to_numpy(
                            dtype=float
                        )
                    )
                baseline = np.median(np.stack(baselines), axis=0)
                learned = np.median(np.stack(learned_curves), axis=0)
                oracle = np.median(np.stack(oracle_curves), axis=0)
                fig, ax = plt.subplots(figsize=(9.4, 4.8))
                ax.plot(dates, truth, color="black", lw=1.4, label="Observed")
                ax.plot(dates, baseline, color="#0072B2", lw=1.5, label="Baseline median")
                ax.plot(dates, learned, color="#009E73", lw=1.8, label="Learned-gate median")
                ax.plot(
                    dates,
                    oracle,
                    color="#D55E00",
                    lw=1.1,
                    ls="--",
                    label="Oracle-gate upper bound",
                )
                ax.set_ylabel("Monthly raw SSN" if track == "raw" else "13-month smoothed SSN")
                ax.set_xlabel("Date")
                ax.grid(axis="y", color="#DDDDDD", lw=0.5)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.xaxis.set_major_locator(mdates.YearLocator(2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                ax.set_title(
                    f"SC{target} {track} | {variant} | V1-B learned residual gate",
                    loc="left",
                    fontsize=10.5,
                    fontweight="bold",
                )
                ax.legend(frameon=False, fontsize=7.5, loc="upper right")
                fig.text(
                    0.01,
                    0.01,
                    "Ridge amplitude, baseline-centred H=24. Leave-one-cycle-out gate.",
                    fontsize=7,
                    color="#555555",
                )
                fig.tight_layout(rect=(0, 0.035, 1, 1))
                stem = OUT / f"V1B_SC{target}_{track}_{variant}_ridge_baseline"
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
