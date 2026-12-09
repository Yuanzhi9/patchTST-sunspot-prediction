"""Build canonical new-seed paper curves and metrics for the new gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STABILITY = ROOT / "analysis/GATE_SEED_STABILITY_2026-12-09"
TRAIN = STABILITY / "train"
OUT = STABILITY / "paper_newseed"
VAL_SPECS = ROOT / "analysis/SC2425_VALFREEZE_2026-12-08/specs"

SEEDS = (2024, 2025, 2026, 2027, 2028)
TRACKS = ("raw", "smooth13")
HALF_WIDTH = 24


def raised_cosine_kernel(n: int, center: int, half_width: int) -> np.ndarray:
    distance = np.abs(np.arange(n) - center)
    kernel = np.zeros(n, dtype=float)
    inside = distance <= half_width
    kernel[inside] = 0.5 * (
        1.0 + np.cos(np.pi * distance[inside] / half_width)
    )
    return kernel


def calibrate_peak(
    baseline: np.ndarray,
    kernel: np.ndarray,
    target_peak: float,
) -> tuple[np.ndarray, float]:
    delta = 0.0
    for _ in range(50):
        corrected = np.clip(baseline + delta * kernel, 0.0, None)
        peak = int(np.argmax(corrected))
        error = target_peak - float(corrected[peak])
        if abs(error) < 1e-8:
            return corrected, delta
        sensitivity = float(kernel[peak])
        if sensitivity <= 1e-10:
            raise RuntimeError("R1A kernel has no peak sensitivity")
        delta += error / sensitivity
    raise RuntimeError("R1A calibration did not converge")


def val_window(track: str, cycle: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    spec = json.loads(
        (VAL_SPECS / f"valfreeze_SC{cycle}_{track}.json").read_text(
            encoding="utf-8"
        )
    )
    outer = spec["folds"][0]["outer_val"]
    return (
        pd.Timestamp(f"{outer['start_date']}-01"),
        pd.Timestamp(f"{outer['end_date']}-01"),
    )


def read_validation(track: str, cycle: int, model: str, seed: int) -> pd.DataFrame:
    folder = "base" if model == "baseline" else "all4"
    path = (
        TRAIN
        / "curves"
        / track
        / f"SC{cycle}"
        / folder
        / f"forecast_seed{seed}.csv"
    )
    frame = pd.read_csv(path, parse_dates=["date"])
    start, end = val_window(track, cycle)
    frame = frame[
        (frame["date"] >= start) & (frame["date"] <= end)
    ].sort_values("date").reset_index(drop=True)
    frame["pred"] = frame["pred"].clip(lower=0.0)
    return frame[["date", "true", "pred"]]


def read_deployment(track: str, model: str, seed: int) -> pd.DataFrame:
    origin = "202610" if track == "raw" else "202604"
    if model == "baseline":
        path = (
            TRAIN
            / "curves/base"
            / track
            / f"origin{origin}"
            / f"seed{seed}"
            / f"forecast_seed{seed}.csv"
        )
        frame = pd.read_csv(path, parse_dates=["date"])
        if "mode" in frame:
            frame = frame[frame["mode"] == "clip0"]
        frame["pred"] = frame["pred"].clip(lower=0.0)
        return frame[["date", "pred"]]
    path = (
        TRAIN
        / "curves/v0"
        / track
        / f"origin{origin}"
        / f"forecast_seed{seed}.csv"
    )
    frame = pd.read_csv(path, parse_dates=["date"])
    frame["pred"] = frame["pred"].clip(lower=0.0)
    return frame[["date", "pred"]]


def blocks_for(track: str, cycle: int, seed: int) -> pd.DataFrame:
    if cycle == 26:
        origin = "202610" if track == "raw" else "202604"
        path = (
            TRAIN
            / "curves/v0"
            / track
            / f"origin{origin}"
            / f"aux_blocks_seed{seed}.csv"
        )
    else:
        path = (
            TRAIN
            / "curves"
            / track
            / f"SC{cycle}"
            / "all4"
            / f"blocks_seed{seed}.csv"
        )
    return pd.read_csv(path)


def event_center(blocks: pd.DataFrame, n: int) -> int:
    column = (
        "months_to_next_peak_pred"
        if "months_to_next_peak_pred" in blocks
        else "months_to_next_peak"
    )
    return int(
        np.clip(
            round(float(blocks[column].iloc[0])),
            HALF_WIDTH,
            n - HALF_WIDTH - 1,
        )
    )


def save_curve(
    track: str,
    cycle: int,
    model: str,
    seed: int,
    frame: pd.DataFrame,
) -> None:
    path = (
        OUT
        / "curves"
        / track
        / f"SC{cycle}"
        / model
        / f"forecast_seed{seed}.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    error = pred - true
    mse = float(np.mean(error**2))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "peak_abs_error": abs(float(np.max(pred) - np.max(true))),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gate = pd.read_csv(STABILITY / "seed_set_stability.csv")
    gate = gate[gate["set"] == "NEW_2024_2028"].set_index(
        ["cycle", "track"]
    )["cycle_gate"].to_dict()
    metric_rows: list[dict[str, object]] = []
    extrema_rows: list[dict[str, object]] = []

    for cycle in (24, 25, 26):
        for track in TRACKS:
            cycle_gate = bool(gate[(cycle, track)])
            for seed in SEEDS:
                if cycle == 26:
                    baseline = read_deployment(track, "baseline", seed)
                    v0 = read_deployment(track, "v0", seed)
                    true = None
                else:
                    baseline = read_validation(track, cycle, "baseline", seed)
                    v0 = read_validation(track, cycle, "v0", seed)
                    true = baseline["true"].to_numpy(dtype=float)
                if not np.array_equal(
                    baseline["date"].to_numpy(),
                    v0["date"].to_numpy(),
                ):
                    raise RuntimeError(f"date mismatch: SC{cycle}/{track}/{seed}")

                base_values = baseline["pred"].to_numpy(dtype=float)
                v0_values = v0["pred"].to_numpy(dtype=float)
                target_peak = (
                    212.58506557993766
                    if cycle == 26 and track == "raw"
                    else 165.23739332734448
                    if cycle == 26
                    else 177.93585621004092
                    if cycle == 24 and track == "raw"
                    else 126.58386113913568
                    if cycle == 24
                    else 210.608737358737
                    if track == "raw"
                    else 144.59012543013915
                )
                event = event_center(
                    blocks_for(track, cycle, seed),
                    len(v0_values),
                )
                kernel = raised_cosine_kernel(
                    len(v0_values),
                    event,
                    HALF_WIDTH,
                )
                if cycle_gate:
                    fixed_values, delta = calibrate_peak(
                        v0_values,
                        kernel,
                        target_peak,
                    )
                else:
                    fixed_values = v0_values.copy()
                    delta = 0.0

                save_curve(
                    track,
                    cycle,
                    "baseline",
                    seed,
                    pd.DataFrame(
                        {
                            "date": baseline["date"],
                            **(
                                {"true": true}
                                if true is not None
                                else {}
                            ),
                            "pred": base_values,
                        }
                    ),
                )
                save_curve(
                    track,
                    cycle,
                    "v0",
                    seed,
                    pd.DataFrame(
                        {
                            "date": v0["date"],
                            **(
                                {"true": true}
                                if true is not None
                                else {}
                            ),
                            "pred": v0_values,
                        }
                    ),
                )
                save_curve(
                    track,
                    cycle,
                    "fixed",
                    seed,
                    pd.DataFrame(
                        {
                            "date": v0["date"],
                            **(
                                {"true": true}
                                if true is not None
                                else {}
                            ),
                            "pred": fixed_values,
                            "baseline_v0": v0_values,
                            "r1b_target_peak": target_peak,
                            "gate_active": cycle_gate,
                            "event_center": event,
                            "base_peak_index": int(np.argmax(v0_values)),
                            "r1a_delta": delta,
                        }
                    ),
                )

                if true is not None:
                    for model, values in (
                        ("PR24 baseline", base_values),
                        ("V0 all4", v0_values),
                        ("Fixed new gate", fixed_values),
                    ):
                        metric_rows.append(
                            {
                                "cycle": cycle,
                                "track": track,
                                "seed": seed,
                                "model": model,
                                **metrics(values, true),
                            }
                        )

                for model, values in (
                    ("PR24 baseline", base_values),
                    ("V0 all4", v0_values),
                    ("Fixed new gate", fixed_values),
                ):
                    peak_index = int(np.argmax(values))
                    extrema_rows.append(
                        {
                            "cycle": cycle,
                            "track": track,
                            "seed": seed,
                            "model": model,
                            "gate_active": cycle_gate,
                            "peak_date": v0["date"].iloc[peak_index].strftime(
                                "%Y-%m"
                            ),
                            "peak_value": float(values[peak_index]),
                            "trough_date": "",
                            "trough_value": np.nan,
                        }
                    )

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(OUT / "metrics_by_seed.csv", index=False)
    summary = (
        metrics_frame.groupby(["cycle", "track", "model"], as_index=False)
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            mse=("mse", "mean"),
            peak_abs_error=("peak_abs_error", "mean"),
            seeds=("seed", "count"),
        )
    )
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    pd.DataFrame(extrema_rows).to_csv(OUT / "extrema_by_seed.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
