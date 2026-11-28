"""Plot V3 topology and gradient-weight screening deltas."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY = ROOT / "analysis/pr24_multitask_v3_topology"
GRAD = ROOT / "analysis/pr24_multitask_v3_grad"
METRICS = [
    "full_delta_pct",
    "block24_delta_pct",
    "peak_time_delta_pct",
    "trough_time_delta_pct",
    "peak_amp_delta_pct",
    "cycle_length_delta_pct",
]
LABELS = ["Full MAE", "Block24 MAE", "Peak time", "Trough time", "Peak amp", "Cycle length"]


def plot(frame: pd.DataFrame, label_column: str, output: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(METRICS))
    width = 0.8 / len(frame)
    for index, row in frame.reset_index(drop=True).iterrows():
        offset = (index - (len(frame) - 1) / 2) * width
        ax.bar(
            x + offset,
            [row[column] for column in METRICS],
            width,
            label=row[label_column],
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Relative change vs baseline (%)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    topology = pd.read_csv(TOPOLOGY / "topology_summary.csv").copy()
    topology["label"] = topology["candidate"]
    plot(
        topology,
        "label",
        TOPOLOGY / "v3_topology_metric_deltas",
        "V3 auxiliary-head topology screen | seed2021, folds 1–4",
    )
    grad = pd.read_csv(GRAD / "summary.csv").copy()
    grad["label"] = grad["mode"]
    plot(
        grad,
        "label",
        GRAD / "v3_grad_metric_deltas",
        "V3 gradient-weight screen | raw, seed2021, folds 1–4",
    )


if __name__ == "__main__":
    main()
