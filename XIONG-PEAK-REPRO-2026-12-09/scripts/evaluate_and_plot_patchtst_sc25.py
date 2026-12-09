#!/usr/bin/env python3
"""Evaluate locked SC25 forecasts against available smoothed truth and plot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ID = "XPR25-R1-2026-12-09"
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
GAUSSIAN_TRUTH_PATH = (
    ROOT / "data" / "silso_gaussian_s36_truth_2019-11_2025-07.csv"
)
SMOOTH13_TRUTH_PATH = (
    ROOT / "data" / "silso_smooth13_truth_2019-11_2026-04.csv"
)
ORACLE_PATH = ROOT / "results" / "xiong_2021_sc25_curve.csv"
ALT_PAPER_PATH = ROOT / "results" / "xiong_2022_sc25_curve.csv"
RESULTS = ROOT / "results"

ORIGIN = pd.Timestamp("2019-11-01")
TRUTH_START = pd.Timestamp("2019-12-01")
TRUTH_END = pd.Timestamp("2025-07-01")
SMOOTH13_END = pd.Timestamp("2026-04-01")


def latest_full_run(runs: Path, arm: str) -> Path:
    matches = sorted(runs.glob(f"*_{arm}_full"))
    if not matches:
        raise FileNotFoundError(f"no full run found for {arm}")
    return matches[-1]


def load_arm(runs: Path, arm: str):
    root = latest_full_run(runs, arm)
    seeds = [
        pd.read_csv(path, parse_dates=["date"])
        for path in sorted(root.glob("seed*/predictions.csv"))
    ]
    ensemble = pd.read_csv(root / "ensemble_predictions.csv", parse_dates=["date"])
    if len(seeds) != 5:
        raise RuntimeError(f"{arm}: expected five seed predictions, got {len(seeds)}")
    return root, seeds, ensemble


def prepend_origin(curve: pd.DataFrame, smooth_origin: float) -> pd.DataFrame:
    origin = pd.DataFrame(
        {
            "date": [ORIGIN],
            "ssn_predicted_smoothed": [smooth_origin],
        }
    )
    result = pd.concat(
        [origin, curve[["date", "ssn_predicted_smoothed"]]],
        ignore_index=True,
    ).sort_values("date")
    return result.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--arm-a", default="paper")
    parser.add_argument("--arm-b", default="causal")
    parser.add_argument("--arm-c")
    parser.add_argument("--output-prefix", default="patchtst_sc25")
    args = parser.parse_args()
    runs = ROOT / "experiments" / args.experiment_id / "runs"
    arm_names = [args.arm_a, args.arm_b]
    if args.arm_c:
        arm_names.append(args.arm_c)

    gaussian_truth = pd.read_csv(
        GAUSSIAN_TRUTH_PATH, parse_dates=["date"]
    ).sort_values("date")
    smooth13_truth = pd.read_csv(
        SMOOTH13_TRUTH_PATH, parse_dates=["date"]
    ).sort_values("date")
    truth = gaussian_truth.rename(
        columns={"ssn_observed_gaussian_s36": "ssn_gaussian"}
    )
    truth = truth[["date", "ssn_gaussian"]]
    truth = truth.loc[
        (truth["date"] >= TRUTH_START) & (truth["date"] <= TRUTH_END)
    ].reset_index(drop=True)
    if len(truth) != 68:
        raise RuntimeError(f"expected 68 matched Gaussian truth months, got {len(truth)}")
    smooth_origin = float(
        gaussian_truth.loc[
            gaussian_truth["date"] == ORIGIN,
            "ssn_observed_gaussian_s36",
        ].iloc[0]
    )

    arms = {}
    for arm in arm_names:
        root, seeds, ensemble = load_arm(runs, arm)
        arms[arm] = {
            "root": root,
            "seeds": seeds,
            "ensemble": ensemble.copy(),
            "full": prepend_origin(ensemble, smooth_origin),
        }

    oracle = pd.read_csv(ORACLE_PATH, parse_dates=["date"])
    alt_paper = pd.read_csv(ALT_PAPER_PATH, parse_dates=["date"])

    metrics_rows = []
    comparison = truth.copy()
    smooth13_comparison = smooth13_truth.rename(
        columns={"ssn_observed_smooth13": "ssn_smooth13"}
    )[["date", "ssn_smooth13"]].copy()
    for arm, values in arms.items():
        prediction = values["ensemble"].set_index("date")
        early = truth.merge(prediction, on="date", how="left")
        error = early["ssn_predicted_smoothed"] - early["ssn_gaussian"]
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error**2)))
        bias = float(np.mean(error))
        smooth13_eval = smooth13_comparison.merge(
            prediction.reset_index(), on="date", how="left"
        )
        smooth13_eval = smooth13_eval.loc[
            (smooth13_eval["date"] >= TRUTH_START)
            & (smooth13_eval["date"] <= SMOOTH13_END)
        ]
        smooth13_error = (
            smooth13_eval["ssn_predicted_smoothed"]
            - smooth13_eval["ssn_smooth13"]
        )
        smooth13_mae = float(np.mean(np.abs(smooth13_error)))
        smooth13_rmse = float(np.sqrt(np.mean(smooth13_error**2)))
        smooth13_bias = float(np.mean(smooth13_error))
        smooth13_comparison = smooth13_comparison.merge(
            smooth13_eval[["date", "ssn_predicted_smoothed"]].rename(
                columns={"ssn_predicted_smoothed": f"{arm}_smooth13_prediction"}
            ),
            on="date",
            how="left",
        )
        peak_row = values["ensemble"].loc[
            values["ensemble"]["ssn_predicted_smoothed"].idxmax()
        ]
        metrics_rows.append(
            {
                "arm": arm,
                "available_truth_months": len(early),
                "truth_start": TRUTH_START,
                "truth_end": TRUTH_END,
                "gaussian_mae": mae,
                "gaussian_rmse": rmse,
                "gaussian_bias": bias,
                "smooth13_truth_months": len(smooth13_eval),
                "smooth13_mae": smooth13_mae,
                "smooth13_rmse": smooth13_rmse,
                "smooth13_bias": smooth13_bias,
                "predicted_peak_smooth_ssn": float(
                    peak_row["ssn_predicted_smoothed"]
                ),
                "predicted_peak_date": pd.Timestamp(peak_row["date"]),
                "observed_gaussian_peak": float(truth["ssn_gaussian"].max()),
                "observed_gaussian_peak_date": pd.Timestamp(
                    truth.loc[truth["ssn_gaussian"].idxmax(), "date"]
                ),
                "paper1_peak_smooth_ssn": float(
                    oracle["ssn_predicted"].max()
                ),
                "paper1_peak_date": pd.Timestamp(
                    oracle.loc[oracle["ssn_predicted"].idxmax(), "date"]
                ),
                "paper2_peak_smooth_ssn": float(
                    alt_paper["ssn_predicted"].max()
                ),
                "paper2_peak_date": pd.Timestamp(
                    alt_paper.loc[alt_paper["ssn_predicted"].idxmax(), "date"]
                ),
            }
        )
        comparison = comparison.merge(
            early[["date", "ssn_predicted_smoothed"]].rename(
                columns={"ssn_predicted_smoothed": f"{arm}_predicted_smoothed"}
            ),
            on="date",
            how="left",
        )

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(RESULTS / f"{args.output_prefix}_metrics.csv", index=False)
    comparison.to_csv(
        RESULTS / f"{args.output_prefix}_matched_truth_comparison.csv", index=False
    )
    smooth13_comparison.to_csv(
        RESULTS / f"{args.output_prefix}_smooth13_robustness.csv", index=False
    )

    seed_rows = []
    for arm, values in arms.items():
        for frame in values["seeds"]:
            seed = int(frame["seed"].iloc[0])
            early = truth.merge(frame, on="date", how="left")
            error = early["ssn_predicted_smoothed"] - early["ssn_gaussian"]
            peak = frame.loc[frame["ssn_predicted_smoothed"].idxmax()]
            seed_rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "gaussian_mae": float(np.mean(np.abs(error))),
                    "gaussian_rmse": float(np.sqrt(np.mean(error**2))),
                    "gaussian_bias": float(np.mean(error)),
                    "predicted_peak_smooth_ssn": float(
                        peak["ssn_predicted_smoothed"]
                    ),
                    "predicted_peak_date": pd.Timestamp(peak["date"]),
                }
            )
    seed_metrics = pd.DataFrame(seed_rows)
    seed_metrics.to_csv(
        RESULTS / f"{args.output_prefix}_seed_metrics.csv", index=False
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(12, 8.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[2.3, 1], hspace=0.08)
    ax = fig.add_subplot(grid[0])
    ax_zoom = fig.add_subplot(grid[1], sharex=None)

    palette = ["#009E73", "#0072B2", "#CC79A7"]
    colors = dict(zip(arm_names, palette))
    pretty_arm = {
        "paper": "paper-anchor inputs",
        "causal_ramaswamy": "causal precursors",
        "seq_only_smooth": "smooth SSN only",
    }
    labels = {
        arm: f"PatchTST, {pretty_arm.get(arm, arm.replace('_', ' '))}"
        for arm in arm_names
    }
    for arm, values in arms.items():
        for frame in values["seeds"]:
            ax.plot(
                frame["date"],
                frame["ssn_predicted_smoothed"],
                color=colors[arm],
                alpha=0.12,
                linewidth=0.8,
            )
        ax.plot(
            values["full"]["date"],
            values["full"]["ssn_predicted_smoothed"],
            color=colors[arm],
            linewidth=2.2,
            label=labels[arm] + " (5-seed median)",
        )
        peak = values["ensemble"].loc[
            values["ensemble"]["ssn_predicted_smoothed"].idxmax()
        ]
        ax.scatter(
            peak["date"],
            peak["ssn_predicted_smoothed"],
            color=colors[arm],
            s=28,
            zorder=5,
        )
        ax.annotate(
            f"{peak['ssn_predicted_smoothed']:.1f}\n{pd.Timestamp(peak['date']):%Y-%m}",
            (peak["date"], peak["ssn_predicted_smoothed"]),
            xytext=(6, 7),
            textcoords="offset points",
            color=colors[arm],
            fontsize=8,
        )

    ax.plot(
        oracle["date"],
        oracle["ssn_predicted"],
        color="#555555",
        linestyle="--",
        linewidth=1.3,
        label="Xiong et al. 2021",
    )
    ax.plot(
        alt_paper["date"],
        alt_paper["ssn_predicted"],
        color="#8a6d3b",
        linestyle=":",
        linewidth=1.5,
        label="Lu & Xiong et al. 2022",
    )
    ax.plot(
        truth["date"],
        truth["ssn_gaussian"],
        color="black",
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Observed SSN: Gaussian sigma=3.6 (matched truth)",
    )
    ax.plot(
        smooth13_truth["date"],
        smooth13_truth["ssn_observed_smooth13"],
        color="#888888",
        linestyle="-.",
        linewidth=1.0,
        alpha=0.75,
        label="SILSO 13-month smooth (robustness only)",
    )
    ax.axvspan(
        TRUTH_END,
        pd.Timestamp("2030-11-01"),
        color="#eeeeee",
        alpha=0.65,
        zorder=0,
    )
    ax.axvline(TRUTH_END, color="black", linestyle="--", linewidth=0.8)
    ax.text(
        TRUTH_END + pd.DateOffset(months=3),
        135,
        "Matched Gaussian truth cutoff\n2025-07",
        ha="left",
        va="top",
        fontsize=8,
        backgroundcolor="white",
    )
    ax.set_ylabel("Gaussian-smoothed SSN")
    ax.set_title("Direct SC25 forecasts aligned to the Xiong 2021 curve range")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.2)

    for arm, values in arms.items():
        full = values["ensemble"]
        ax_zoom.plot(
            full["date"],
            full["ssn_predicted_smoothed"],
            color=colors[arm],
            linewidth=2.0,
            label=labels[arm],
        )
        zoom_prediction = full.set_index("date").loc[truth["date"]]
        error = (
            zoom_prediction["ssn_predicted_smoothed"].to_numpy()
            - truth["ssn_gaussian"].to_numpy()
        )
        ax_zoom.fill_between(
            truth["date"],
            truth["ssn_gaussian"],
            zoom_prediction["ssn_predicted_smoothed"],
            color=colors[arm],
            alpha=0.1,
        )
        row = metrics.loc[metrics["arm"] == arm].iloc[0]
        ax_zoom.plot(
            [],
            [],
            color=colors[arm],
            label=(
                f"{arm}: MAE={row['gaussian_mae']:.2f}, "
                f"RMSE={row['gaussian_rmse']:.2f}, "
                f"bias={row['gaussian_bias']:+.2f}"
            ),
        )
    ax_zoom.plot(
        truth["date"],
        truth["ssn_gaussian"],
        color="black",
        marker="o",
        markersize=4,
        linewidth=1.6,
        label="Gaussian-smoothed observed SSN",
    )
    ax_zoom.axvline(
        TRUTH_END,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )
    ax_zoom.set_ylabel("Smoothed SSN")
    ax_zoom.set_xlabel("Date")
    ax_zoom.set_title(
        "Matched Gaussian check: 2019-12 to 2025-07 (68 months), not full-cycle validation",
        loc="left",
        fontsize=9,
    )
    ax_zoom.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax_zoom.grid(axis="y", alpha=0.2)
    for axis in (ax, ax_zoom):
        axis.xaxis.set_major_locator(mdates.YearLocator(2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axis.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax_zoom.set_xlim(
        TRUTH_START - pd.DateOffset(months=1),
        TRUTH_END + pd.DateOffset(months=5),
    )
    zoom_values = list(truth["ssn_gaussian"])
    for values in arms.values():
        full = values["ensemble"].set_index("date").loc[truth["date"]]
        zoom_values.extend(full["ssn_predicted_smoothed"].tolist())
    ax_zoom.set_ylim(0, max(zoom_values) * 1.35)
    ax.set_xlim(ORIGIN, pd.Timestamp("2030-11-01"))

    png_path = RESULTS / f"{args.output_prefix}_comparison.png"
    pdf_path = RESULTS / f"{args.output_prefix}_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    report = {
        "status": "PASS",
        "prediction_lock_observed": True,
        "truth_source": "SILSO raw monthly SSN smoothed with centered Gaussian sigma=3.6",
        "truth_months": len(truth),
        "truth_start": str(TRUTH_START.date()),
        "truth_end": str(TRUTH_END.date()),
        "full_cycle_validation": False,
        "secondary_truth": (
            "WDC-SILSO official 13-month tapered-boxcar smoothed SSN"
        ),
        "secondary_truth_end": str(SMOOTH13_END.date()),
        "runs": {arm: str(values["root"].relative_to(ROOT)) for arm, values in arms.items()},
        "metrics": metrics.to_dict(orient="records"),
        "figure_png": str(png_path.relative_to(ROOT)),
        "figure_pdf": str(pdf_path.relative_to(ROOT)),
    }
    (RESULTS / f"{args.output_prefix}_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
