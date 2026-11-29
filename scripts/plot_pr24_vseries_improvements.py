"""Plot and tabulate representative PR24 V-series local improvements."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v_series_improvements"
SEEDS = (2019, 2020, 2021, 2022, 2023)


@dataclass
class Curves:
    baseline: dict[int, pd.DataFrame]
    optimized: dict[int, pd.DataFrame]
    truth: pd.DataFrame


@dataclass
class Candidate:
    key: str
    title: str
    stage: str
    track: str
    target: int
    method: str
    baseline_mae: float
    optimized_mae: float
    note: str
    loader: Callable[[], Curves]


def read_curve(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return frame


def pair_from_paths(baseline_paths: dict[int, Path], optimized_paths: dict[int, Path]) -> Curves:
    baseline = {seed: read_curve(path) for seed, path in baseline_paths.items()}
    optimized = {seed: read_curve(path) for seed, path in optimized_paths.items()}
    truth = baseline[SEEDS[0]][["date", "true"]].copy()
    for collection in (baseline, optimized):
        for seed, frame in collection.items():
            if not np.allclose(frame["true"], truth["true"]):
                raise RuntimeError(f"truth mismatch: seed {seed}")
    return Curves(baseline, optimized, truth)


def v3_loader(track: str, target: int, method: str) -> Callable[[], Curves]:
    def load() -> Curves:
        baseline = {}
        optimized = {}
        for seed in SEEDS:
            baseline[seed] = ROOT / (
                f"analysis/pr24_multitask_v0_chrono/{track}/TSC{target}/"
                f"all4_seed{seed}/p24_{method}_curve.csv"
            )
            optimized[seed] = ROOT / (
                f"analysis/pr24_multitask_v3_full/chrono/{track}/TSC{target}/"
                f"seed{seed}/p24_{method}_curve.csv"
            )
        return pair_from_paths(baseline, optimized)
    return load


def v2_loader(track: str, target: int, method: str) -> Callable[[], Curves]:
    def load() -> Curves:
        baseline = {}
        optimized = {}
        for seed in SEEDS:
            baseline[seed] = ROOT / (
                f"analysis/pr24_multitask_v0_chrono/{track}/TSC{target}/"
                f"all4_seed{seed}/p24_{method}_curve.csv"
            )
            optimized[seed] = ROOT / (
                f"analysis/pr24_multitask_v2_full/chrono/{track}/TSC{target}/"
                f"seed{seed}/p24_{method}_curve.csv"
            )
        return pair_from_paths(baseline, optimized)
    return load


def find_result(marker: str) -> Path:
    matches = sorted((ROOT / "results").glob(f"*_{marker}"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one result for {marker}, got {len(matches)}")
    return matches[0]


def v4_loader(track: str, target: int) -> Callable[[], Curves]:
    def load() -> Curves:
        baseline = {}
        optimized = {}
        label_track = "RAW" if track == "raw" else "S13"
        for seed in SEEDS:
            base_marker = f"B26M-V4-P132-BASE-{label_track}-TSC{target}_F1_seed{seed}"
            all4_marker = f"B26M-V4-P132-ALL4-{label_track}-TSC{target}_F1_seed{seed}"
            baseline[seed] = find_result(base_marker) / "p132_curve.csv"
            optimized[seed] = find_result(all4_marker) / "p132_curve.csv"
        return pair_from_paths(baseline, optimized)
    return load


def v1b_loader(track: str, target: int, variant: str) -> Callable[[], Curves]:
    def load() -> Curves:
        details = pd.read_csv(ROOT / "analysis/pr24_multitask_v1b_learned_gate/detail.csv")
        details = details.loc[
            (details["track"] == track)
            & (details["target_cycle"] == target)
            & (details["variant"] == variant)
            & (details["amplitude_source"] == "ridge")
            & (details["center"] == "baseline")
        ].set_index("seed")
        baseline = {}
        optimized = {}
        truth = None
        for seed in SEEDS:
            frame = read_curve(
                ROOT
                / f"analysis/pr24_multitask_v1a_template_gate/profiles/"
                f"{track}_TSC{target}_{variant}_seed{seed}.csv"
            )
            baseline[seed] = frame[["date", "true", "baseline"]].rename(
                columns={"baseline": "pred"}
            )
            gate = float(details.loc[seed, "learned_gate"])
            column = f"baseline_ridge_h24_g{int(gate * 100):03d}"
            optimized[seed] = frame[["date", "true", column]].rename(
                columns={column: "pred"}
            )
            current_truth = frame[["date", "true"]]
            truth = current_truth if truth is None else truth
        return Curves(baseline, optimized, truth)
    return load


def v5_loader(track: str, target: int, variant: str, source: str) -> Callable[[], Curves]:
    def load() -> Curves:
        details = pd.read_csv(ROOT / "analysis/pr24_multitask_v5_selective/detail.csv")
        details = details.loc[
            (details["track"] == track)
            & (details["target_cycle"] == target)
            & (details["upstream_variant"] == variant)
            & (details["peak_source"] == source)
        ].set_index("seed")
        source_column = (
            "event_ridge_h24_g075"
            if source == "ridge"
            else "event_random_forest_h24_g075"
        )
        baseline = {}
        optimized = {}
        truth = None
        for seed in SEEDS:
            frame = read_curve(
                ROOT
                / f"analysis/pr24_multitask_v1a_template_gate/profiles/"
                f"{track}_TSC{target}_{variant}_seed{seed}.csv"
            )
            baseline[seed] = frame[["date", "true", "baseline"]].rename(
                columns={"baseline": "pred"}
            )
            enabled = bool(details.loc[seed, "correction_enabled"])
            selected = frame[source_column] if enabled else frame["baseline"]
            optimized[seed] = pd.DataFrame(
                {"date": frame["date"], "true": frame["true"], "pred": selected}
            )
            truth = frame[["date", "true"]] if truth is None else truth
        return Curves(baseline, optimized, truth)
    return load


def plot_candidate(candidate: Candidate) -> None:
    curves = candidate.loader()
    dates = curves.truth["date"]
    baseline_values = np.stack(
        [frame["pred"].to_numpy(dtype=float) for frame in curves.baseline.values()]
    )
    optimized_values = np.stack(
        [frame["pred"].to_numpy(dtype=float) for frame in curves.optimized.values()]
    )
    baseline_median = np.median(baseline_values, axis=0)
    optimized_median = np.median(optimized_values, axis=0)
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.plot(dates, curves.truth["true"], color="black", lw=1.45, label="Observed")
    ax.fill_between(
        dates,
        np.min(baseline_values, axis=0),
        np.max(baseline_values, axis=0),
        color="#0072B2",
        alpha=0.10,
        linewidth=0,
        label="Original seed range",
    )
    ax.plot(dates, baseline_median, color="#0072B2", lw=1.55, label="Original")
    ax.fill_between(
        dates,
        np.min(optimized_values, axis=0),
        np.max(optimized_values, axis=0),
        color="#D55E00",
        alpha=0.10,
        linewidth=0,
        label="Optimized seed range",
    )
    ax.plot(dates, optimized_median, color="#D55E00", lw=1.8, label="Optimized")
    delta = (
        candidate.optimized_mae / candidate.baseline_mae - 1.0
    ) * 100
    ax.text(
        0.02,
        0.97,
        f"Original MAE: {candidate.baseline_mae:.2f}\n"
        f"Optimized MAE: {candidate.optimized_mae:.2f}\n"
        f"Change: {delta:+.2f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#BBBBBB"},
    )
    ax.set_ylabel("Monthly raw SSN" if candidate.track == "raw" else "13-month smoothed SSN")
    ax.set_xlabel("Date")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title(
        f"{candidate.stage} | SC{candidate.target} {candidate.track} | {candidate.method}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.text(
        0.01,
        0.01,
        candidate.note,
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for suffix in (".png", ".pdf"):
        fig.savefig(
            OUT / f"{candidate.key}{suffix}",
            facecolor="white",
            bbox_inches="tight",
            dpi=300,
        )
    plt.close(fig)


def definitions() -> list[Candidate]:
    return [
        Candidate("v1b_raw_SC21_base_ridge_baseline", "V1-B learned gate", "V1-B post-hoc", "raw", 21, "recursive", 42.392217, 34.406330, "Post-hoc learned gate; R1B forecast-origin remains under review.", v1b_loader("raw", 21, "base")),
        Candidate("v1b_smooth13_SC22_base_ridge_baseline", "V1-B learned gate", "V1-B post-hoc", "smooth13", 22, "recursive", 22.895835, 19.008587, "Post-hoc learned gate; 4/5 seeds improve.", v1b_loader("smooth13", 22, "base")),
        Candidate("v3_raw_SC22_recursive", "V3 MLP-256", "V3 exploratory", "raw", 22, "recursive", 31.359989, 27.879785, "Five-seed local improvement, but CV5 five-seed mean worsened.", v3_loader("raw", 22, "recursive")),
        Candidate("v3_smooth13_SC22_recursive", "V3 MLP-256", "V3 exploratory", "smooth13", 22, "recursive", 24.802326, 22.229089, "Five-seed local improvement, but CV5 five-seed mean worsened.", v3_loader("smooth13", 22, "recursive")),
        Candidate("v3_smooth13_SC21_update", "V3 MLP-256", "V3 exploratory", "smooth13", 21, "update", 16.749419, 15.024041, "Five-seed local improvement; not a global selection.", v3_loader("smooth13", 21, "update")),
        Candidate("v3_smooth13_SC24_update", "V3 MLP-256", "V3 exploratory", "smooth13", 24, "update", 8.205785, 7.704911, "Update improves, while the same SC24 recursive case worsens.", v3_loader("smooth13", 24, "update")),
        Candidate("v4_smooth13_SC24_P132", "V4 PR132 four-aux", "V4 all4 candidate", "smooth13", 24, "direct-cycle", 23.477708, 18.816436, "Direct 132-month call; CV5 five-seed mean favors curve-only; all4 is not selected.", v4_loader("smooth13", 24)),
        Candidate("v4_raw_SC21_P132", "V4 PR132 four-aux", "V4 all4 candidate", "raw", 21, "direct-cycle", 51.108930, 48.722495, "Direct 132-month call; raw SC22/24 worsen; all4 is not selected.", v4_loader("raw", 21)),
        Candidate("v5_raw_SC21_all4_ridge_selective", "V5 selective deployment", "V5 selective", "raw", 21, "recursive", 42.593766, 41.931669, "Only 1/5 seeds met the deployment gate.", v5_loader("raw", 21, "all4", "ridge")),
        Candidate("v5_smooth13_SC21_base_ridge_selective", "V5 selective deployment", "V5 selective", "smooth13", 21, "recursive", 36.219319, 35.861525, "4/5 seeds met the gate; SC22/24 were blocked as stable double.", v5_loader("smooth13", 21, "base", "ridge")),
        Candidate("v2_raw_SC21_recursive", "V2 consistency 0.05", "V2 full", "raw", 21, "recursive", 42.593766, 42.088517, "Only raw SC21 improves consistently; CV5 five-seed mean worsened.", v2_loader("raw", 21, "recursive")),
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in definitions():
        plot_candidate(candidate)
        rows.append(
            {
                "key": candidate.key,
                "stage": candidate.stage,
                "track": candidate.track,
                "target_cycle": candidate.target,
                "method": candidate.method,
                "original_MAE": candidate.baseline_mae,
                "optimized_MAE": candidate.optimized_mae,
                "delta_pct": (candidate.optimized_mae / candidate.baseline_mae - 1) * 100,
                "note": candidate.note,
            }
        )
    summary = pd.DataFrame(rows).sort_values("delta_pct")
    summary.to_csv(OUT / "improvement_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ordered = summary.sort_values("delta_pct", ascending=False)
    colors = ordered["stage"].map(
        {
            "V1-B post-hoc": "#6A3D9A",
            "V2 full": "#1F78B4",
            "V3 exploratory": "#D95F02",
            "V4 all4 candidate": "#1B9E77",
            "V5 selective": "#E7298A",
        }
    )
    bars = ax.barh(ordered["key"], ordered["delta_pct"], color=colors)
    for bar, value in zip(bars, ordered["delta_pct"]):
        ax.text(
            value - 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}%",
            va="center",
            ha="right",
            fontsize=8,
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("MAE change versus matched original (%)")
    ax.set_title(
        "PR24 V-series local improvements | not a global model ranking",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="x", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.01,
        0.01,
        "Negative is better. Each bar compares only its matched track/target/method.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for suffix in (".png", ".pdf"):
        fig.savefig(
            OUT / f"vseries_local_improvement_ranking{suffix}",
            facecolor="white",
            bbox_inches="tight",
            dpi=300,
        )
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
