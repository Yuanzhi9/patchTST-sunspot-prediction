#!/usr/bin/env python3
"""Aggregate and evaluate formal SC25 route-3 predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "XPR-R3-SC25-SLOPE-2026-12-09"
EXPERIMENT_DIR = ROOT / "experiments" / EXPERIMENT_ID
RESULT_DIR = ROOT / "results"
TRUTH_PATH = ROOT / "data" / "silso_gaussian_s36_truth_2019-11_2025-07.csv"
ARMS = ["r3_0_ssn", "r3_1_ssn_slope"]
SEEDS = [11, 22, 33, 44, 55]
EVAL_START = pd.Timestamp("2019-12-01")
EVAL_END = pd.Timestamp("2025-07-01")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_full_runs() -> dict[str, dict[int, Path]]:
    runs = {}
    for arm in ARMS:
        arm_runs = {}
        for seed in SEEDS:
            candidates = sorted(
                EXPERIMENT_DIR.joinpath("runs").glob(
                    f"*_{arm}_seed{seed}_full"
                )
            )
            if not candidates:
                raise FileNotFoundError(f"{arm} seed {seed}: missing full run")
            arm_runs[seed] = candidates[-1]
        runs[arm] = arm_runs
    return runs


def load_truth() -> pd.DataFrame:
    truth = pd.read_csv(TRUTH_PATH, parse_dates=["date"])
    truth = truth.rename(
        columns={"ssn_observed_gaussian_s36": "ssn_truth"}
    )[["date", "ssn_truth"]]
    return truth.loc[
        (truth["date"] >= EVAL_START) & (truth["date"] <= EVAL_END)
    ].reset_index(drop=True)


def metrics_for(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    observed_peak: float,
    observed_peak_date: pd.Timestamp,
) -> dict[str, object]:
    merged = predictions.merge(truth, on="date", how="inner")
    if len(merged) != len(truth):
        raise RuntimeError("prediction and truth evaluation dates do not match")
    error = merged["ssn_predicted_smoothed"] - merged["ssn_truth"]
    peak_index = int(predictions["ssn_predicted_smoothed"].to_numpy().argmax())
    peak = float(predictions["ssn_predicted_smoothed"].iloc[peak_index])
    peak_date = pd.Timestamp(predictions["date"].iloc[peak_index])
    peak_time_error = abs(
        (peak_date.to_period("M") - observed_peak_date.to_period("M")).n
    )
    return {
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "predicted_peak": peak,
        "predicted_peak_date": peak_date.date().isoformat(),
        "observed_peak": float(observed_peak),
        "observed_peak_date": observed_peak_date.date().isoformat(),
        "peak_abs_error": float(abs(peak - observed_peak)),
        "peak_time_error_months": int(peak_time_error),
        "evaluation_months": int(len(merged)),
    }


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    aggregate_dir = EXPERIMENT_DIR / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    runs = latest_full_runs()
    truth = load_truth()
    observed_index = int(truth["ssn_truth"].to_numpy().argmax())
    observed_peak = float(truth["ssn_truth"].iloc[observed_index])
    observed_peak_date = pd.Timestamp(truth["date"].iloc[observed_index])

    all_metrics = []
    ensembles = {}
    run_manifest = {}
    for arm, arm_runs in runs.items():
        frame_list = []
        run_manifest[arm] = {}
        for seed, run_root in arm_runs.items():
            frame = pd.read_csv(run_root / "predictions.csv", parse_dates=["date"])
            if len(frame) != 132:
                raise RuntimeError(f"{arm} seed {seed}: expected 132 predictions")
            frame_list.append(frame)
            run_manifest[arm][str(seed)] = {
                "run_root": str(run_root.relative_to(ROOT)),
                "predictions_sha256": sha256(run_root / "predictions.csv"),
            }
            all_metrics.append(
                {
                    "arm": arm,
                    "seed": seed,
                    **metrics_for(
                        frame, truth, observed_peak, observed_peak_date
                    ),
                }
            )

        matrix = np.stack(
            [
                frame["ssn_predicted_smoothed"].to_numpy(dtype=float)
                for frame in frame_list
            ]
        )
        ensemble = frame_list[0][
            ["date", "months_from_origin"]
        ].copy()
        ensemble["arm"] = arm
        ensemble["ssn_predicted_smoothed"] = np.median(matrix, axis=0)
        ensemble["ensemble_q10"] = np.quantile(matrix, 0.1, axis=0)
        ensemble["ensemble_q90"] = np.quantile(matrix, 0.9, axis=0)
        ensemble["ensemble_min"] = matrix.min(axis=0)
        ensemble["ensemble_max"] = matrix.max(axis=0)
        ensemble.to_csv(
            aggregate_dir / f"ensemble_{arm}.csv", index=False
        )
        ensembles[arm] = ensemble
        all_metrics.append(
            {
                "arm": arm,
                "seed": "median",
                **metrics_for(
                    ensemble, truth, observed_peak, observed_peak_date
                ),
            }
        )

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_path = RESULT_DIR / "route3_sc25_slope_comparison.csv"
    metrics_frame.to_csv(metrics_path, index=False)
    payload = {
        "status": "PASS",
        "experiment_id": EXPERIMENT_ID,
        "route4_applied": False,
        "evaluation": {
            "start": EVAL_START.date().isoformat(),
            "end": EVAL_END.date().isoformat(),
            "months": int(len(truth)),
            "truth_path": str(TRUTH_PATH.relative_to(ROOT)),
            "truth_sha256": sha256(TRUTH_PATH),
            "observed_peak": observed_peak,
            "observed_peak_date": observed_peak_date.date().isoformat(),
        },
        "runs": run_manifest,
        "metrics": all_metrics,
    }
    (RESULT_DIR / "route3_sc25_slope_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    colors = {"r3_0_ssn": "#0072B2", "r3_1_ssn_slope": "#009E73"}
    labels = {
        "r3_0_ssn": "PatchTST: smoothed SSN",
        "r3_1_ssn_slope": "PatchTST: smoothed SSN + slope",
    }
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.5, 8.0),
        gridspec_kw={"height_ratios": [1.0, 1.2]},
        sharex=False,
    )
    for arm, ensemble in ensembles.items():
        axes[0].plot(
            ensemble["date"],
            ensemble["ssn_predicted_smoothed"],
            color=colors[arm],
            lw=2.0,
            label=labels[arm],
        )
    axes[0].plot(
        truth["date"],
        truth["ssn_truth"],
        color="#111111",
        lw=2.2,
        label="Gaussian observed",
    )
    axes[0].set_title("SC25 direct forecast")
    axes[0].set_ylabel("Smoothed SSN")
    axes[0].set_xlim(pd.Timestamp("2019-11-01"), pd.Timestamp("2030-11-01"))
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=3, loc="upper right")

    for arm, ensemble in ensembles.items():
        eval_curve = ensemble.loc[
            (ensemble["date"] >= EVAL_START) & (ensemble["date"] <= EVAL_END)
        ]
        axes[1].plot(
            eval_curve["date"],
            eval_curve["ssn_predicted_smoothed"],
            color=colors[arm],
            lw=2.0,
            label=labels[arm],
        )
    axes[1].plot(
        truth["date"],
        truth["ssn_truth"],
        color="#111111",
        lw=2.2,
        label="Gaussian observed",
    )
    axes[1].scatter(
        [observed_peak_date],
        [observed_peak],
        color="#111111",
        s=30,
        zorder=5,
    )
    axes[1].annotate(
        f"{observed_peak:.2f}\n{observed_peak_date:%Y-%m}",
        (observed_peak_date, observed_peak),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=8,
    )
    axes[1].set_title("Observed evaluation segment")
    axes[1].set_ylabel("Smoothed SSN")
    axes[1].set_xlim(EVAL_START, EVAL_END)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=3, loc="upper left")
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    png = RESULT_DIR / "route3_sc25_slope_comparison.png"
    pdf = RESULT_DIR / "route3_sc25_slope_comparison.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    print(
        metrics_frame.loc[metrics_frame["seed"] == "median"].to_string(index=False)
    )
    print(json.dumps({"metrics": str(metrics_path), "png": str(png)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
