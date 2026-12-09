"""Audit a cycle-level peak-correction gate using the five-seed V0 envelope.

The gate never uses target-cycle truth. It activates a whole cycle only when
the Ridge peak target exceeds the highest peak among the five V0 seeds by at
least tau times the observed current-cycle peak, and every seed's event peak
lies within H months of its V0 peak.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/gate_seed_envelope_2026-12-09"
CONTEXT = ROOT / "analysis/cycle_context/cycle_context_2026-10.csv"
R1B_PREDICTIONS = ROOT / "analysis/r1b_next/r1b_next_predictions.csv"
CHRONO = ROOT / "analysis/pr24_multitask_v0_chrono"
VAL = ROOT / "analysis/SC2425_VALFREEZE_2026-12-08/curves"
DEPLOY = ROOT / "analysis/SC26_DEPLOYFREEZE_2026-12-08/curves"

SEEDS = (2019, 2020, 2021, 2022, 2023)
HALF_WIDTH = 24
MAIN_TAU = 0.25
TAU_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
TRACKS = ("raw", "smooth13")
TARGET_KIND = {"raw": "raw", "smooth13": "smooth"}


@dataclass
class CurveCase:
    protocol: str
    cycle: int
    track: str
    seed: int
    dates: pd.Series
    true: np.ndarray | None
    baseline: np.ndarray
    target_peak: float
    event_center: int
    base_peak_index: int
    current_peak: float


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


def load_current_peaks() -> pd.DataFrame:
    context = pd.read_csv(CONTEXT).set_index("cycle")
    return context


def load_r1b_targets() -> pd.DataFrame:
    predictions = pd.read_csv(R1B_PREDICTIONS)
    return predictions[
        (predictions["candidate_id"] == "A2")
        & (predictions["model"] == "ridge")
        & (predictions["representation"] == "raw")
    ].copy()


def chrono_cases(context: pd.DataFrame, targets: pd.DataFrame) -> list[CurveCase]:
    cases: list[CurveCase] = []
    for cycle in (21, 22, 24):
        for track in TRACKS:
            kind = TARGET_KIND[track]
            target_row = targets[
                (targets["target_kind"] == kind)
                & (targets["target_cycle"] == cycle)
            ]
            if len(target_row) != 1:
                raise RuntimeError(f"missing R1B target: {track}/SC{cycle}")
            target_peak = float(target_row["predicted"].iloc[0])
            current_peak = float(context.loc[cycle - 1, f"current_peak_{kind}"])
            for seed in SEEDS:
                source = CHRONO / track / f"TSC{cycle}" / f"all4_seed{seed}"
                curve = pd.read_csv(source / "p24_recursive_curve.csv")
                blocks = pd.read_csv(source / "p24_recursive_blocks.csv")
                baseline = np.clip(
                    curve["pred"].to_numpy(dtype=float),
                    0.0,
                    None,
                )
                event_center = int(
                    np.clip(
                        round(float(blocks["months_to_next_peak_pred"].iloc[0])),
                        HALF_WIDTH,
                        len(baseline) - HALF_WIDTH - 1,
                    )
                )
                cases.append(
                    CurveCase(
                        protocol="CHRONO_V0_2026-11-28",
                        cycle=cycle,
                        track=track,
                        seed=seed,
                        dates=pd.to_datetime(curve["date"]),
                        true=curve["true"].to_numpy(dtype=float),
                        baseline=baseline,
                        target_peak=target_peak,
                        event_center=event_center,
                        base_peak_index=int(np.argmax(baseline)),
                        current_peak=current_peak,
                    )
                )
    return cases


def frozen_cases(
    context: pd.DataFrame,
    *,
    protocol: str,
    cycles: tuple[int, ...],
    root: Path,
    deploy: bool,
) -> list[CurveCase]:
    cases: list[CurveCase] = []
    for cycle in cycles:
        for track in TRACKS:
            kind = TARGET_KIND[track]
            current_peak = float(context.loc[cycle - 1, f"current_peak_{kind}"])
            for seed in SEEDS:
                if deploy:
                    origin = "origin202610" if track == "raw" else "origin202604"
                    path = (
                        root
                        / "current_fixed"
                        / track
                        / origin
                        / f"forecast_seed{seed}.csv"
                    )
                    curve = pd.read_csv(path)
                    baseline = np.clip(
                        curve["v0"].to_numpy(dtype=float),
                        0.0,
                        None,
                    )
                    true = None
                else:
                    path = (
                        root
                        / track
                        / f"SC{cycle}"
                        / "current_fixed"
                        / f"forecast_seed{seed}.csv"
                    )
                    curve = pd.read_csv(path)
                    baseline = np.clip(
                        curve["baseline_v0"].to_numpy(dtype=float),
                        0.0,
                        None,
                    )
                    true = curve["true"].to_numpy(dtype=float)
                cases.append(
                    CurveCase(
                        protocol=protocol,
                        cycle=cycle,
                        track=track,
                        seed=seed,
                        dates=pd.to_datetime(curve["date"]),
                        true=true,
                        baseline=baseline,
                        target_peak=float(curve["r1b_target_peak"].iloc[0]),
                        event_center=int(curve["event_center"].iloc[0]),
                        base_peak_index=int(curve["base_peak_index"].iloc[0]),
                        current_peak=current_peak,
                    )
                )
    return cases


def curve_metrics(
    pred: np.ndarray,
    true: np.ndarray,
) -> dict[str, float]:
    error = pred - true
    pred_peak = float(np.max(pred))
    true_peak = float(np.max(true))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mse": float(np.mean(error**2)),
        "bias": float(np.mean(error)),
        "peak_abs_error": abs(pred_peak - true_peak),
        "peak_signed_error": pred_peak - true_peak,
        "pred_peak": pred_peak,
        "true_peak": true_peak,
    }


def group_cases(cases: list[CurveCase]):
    grouped = sorted(
        {(case.protocol, case.cycle, case.track) for case in cases}
    )
    for protocol, cycle, track in grouped:
        yield (
            protocol,
            cycle,
            track,
            [
                case
                for case in cases
                if case.protocol == protocol
                and case.cycle == cycle
                and case.track == track
            ],
        )


def evaluate_gate(cases: list[CurveCase], tau: float) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
]:
    group_rows: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []

    for protocol, cycle, track, group in group_cases(cases):
        target_peaks = {case.target_peak for case in group}
        current_peaks = {case.current_peak for case in group}
        if len(target_peaks) != 1 or len(current_peaks) != 1:
            raise RuntimeError(f"cycle-level inputs not constant: {protocol}/{cycle}/{track}")
        target_peak = target_peaks.pop()
        current_peak = current_peaks.pop()
        envelope_peak = max(float(np.max(case.baseline)) for case in group)
        envelope_gap = target_peak - envelope_peak
        amplitude_ratio = envelope_gap / current_peak
        event_abs_gaps = [
            abs(case.event_center - case.base_peak_index) for case in group
        ]
        max_event_abs_gap = max(event_abs_gaps)
        amplitude_gate = bool(amplitude_ratio > tau)
        event_supported_all = bool(max_event_abs_gap <= HALF_WIDTH)
        cycle_gate = bool(amplitude_gate and event_supported_all)

        baseline_metrics: list[dict[str, float]] = []
        corrected_metrics: list[dict[str, float]] = []
        for case in group:
            kernel = raised_cosine_kernel(
                len(case.baseline),
                case.event_center,
                HALF_WIDTH,
            )
            if cycle_gate:
                corrected, delta = calibrate_peak(
                    case.baseline,
                    kernel,
                    case.target_peak,
                )
            else:
                corrected = case.baseline.copy()
                delta = 0.0
            metrics = (
                curve_metrics(corrected, case.true)
                if case.true is not None
                else {}
            )
            base_metrics = (
                curve_metrics(case.baseline, case.true)
                if case.true is not None
                else {}
            )
            if metrics:
                corrected_metrics.append(metrics)
                baseline_metrics.append(base_metrics)
            seed_rows.append(
                {
                    "protocol": protocol,
                    "cycle": cycle,
                    "track": track,
                    "seed": case.seed,
                    "tau": tau,
                    "current_peak": current_peak,
                    "target_peak": case.target_peak,
                    "v0_peak": float(np.max(case.baseline)),
                    "seed_amplitude_gap": (
                        case.target_peak - float(np.max(case.baseline))
                    ),
                    "event_center": case.event_center,
                    "base_peak_index": case.base_peak_index,
                    "event_abs_gap": abs(
                        case.event_center - case.base_peak_index
                    ),
                    "cycle_gate": cycle_gate,
                    "r1a_delta": delta,
                    "pred_peak": float(np.max(corrected)),
                    **(
                        {
                            "baseline_mae": base_metrics["mae"],
                            "corrected_mae": metrics["mae"],
                            "baseline_peak_abs_error": base_metrics["peak_abs_error"],
                            "corrected_peak_abs_error": metrics["peak_abs_error"],
                        }
                        if metrics
                        else {}
                    ),
                }
            )

        base_mae = (
            float(np.mean([row["mae"] for row in baseline_metrics]))
            if baseline_metrics
            else np.nan
        )
        corrected_mae = (
            float(np.mean([row["mae"] for row in corrected_metrics]))
            if corrected_metrics
            else np.nan
        )
        base_peak_error = (
            float(np.mean([row["peak_abs_error"] for row in baseline_metrics]))
            if baseline_metrics
            else np.nan
        )
        corrected_peak_error = (
            float(np.mean([row["peak_abs_error"] for row in corrected_metrics]))
            if corrected_metrics
            else np.nan
        )
        group_rows.append(
            {
                "protocol": protocol,
                "cycle": cycle,
                "track": track,
                "seeds": len(group),
                "current_peak": current_peak,
                "target_peak": target_peak,
                "v0_envelope_peak": envelope_peak,
                "envelope_gap": envelope_gap,
                "amplitude_ratio": amplitude_ratio,
                "tau": tau,
                "amplitude_gate": amplitude_gate,
                "max_event_abs_gap": max_event_abs_gap,
                "event_supported_all": event_supported_all,
                "cycle_gate": cycle_gate,
                "baseline_mae": base_mae,
                "corrected_mae": corrected_mae,
                "mae_delta_pct": (
                    100.0 * (corrected_mae / base_mae - 1.0)
                    if np.isfinite(base_mae) and base_mae != 0
                    else np.nan
                ),
                "baseline_peak_abs_error": base_peak_error,
                "corrected_peak_abs_error": corrected_peak_error,
                "seeds_improved": (
                    int(
                        sum(
                            row["corrected_mae"] < row["baseline_mae"]
                            for row in seed_rows
                            if row["protocol"] == protocol
                            and row["cycle"] == cycle
                            and row["track"] == track
                            and "baseline_mae" in row
                        )
                    )
                    if corrected_metrics
                    else np.nan
                ),
            }
        )
    return group_rows, seed_rows


def build_curve_outputs(
    cases: list[CurveCase],
    summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gate_lookup = summary.set_index(
        ["protocol", "cycle", "track"]
    )["cycle_gate"].to_dict()
    curve_rows: list[dict[str, object]] = []
    extrema_rows: list[dict[str, object]] = []

    for case in cases:
        cycle_gate = bool(
            gate_lookup[(case.protocol, case.cycle, case.track)]
        )
        kernel = raised_cosine_kernel(
            len(case.baseline),
            case.event_center,
            HALF_WIDTH,
        )
        if cycle_gate:
            corrected, _ = calibrate_peak(
                case.baseline,
                kernel,
                case.target_peak,
            )
        else:
            corrected = case.baseline.copy()

        for i, date in enumerate(case.dates):
            curve_rows.append(
                {
                    "protocol": case.protocol,
                    "cycle": case.cycle,
                    "track": case.track,
                    "seed": case.seed,
                    "date": date.strftime("%Y-%m-%d"),
                    "true": (
                        float(case.true[i])
                        if case.true is not None
                        else np.nan
                    ),
                    "baseline": float(case.baseline[i]),
                    "corrected": float(corrected[i]),
                    "cycle_gate": cycle_gate,
                }
            )

        if case.protocol == "DEPLOYFREEZE_2026-12-08":
            peak_index = int(np.argmax(corrected))
            trough_index = peak_index + int(
                np.argmin(corrected[peak_index:])
            )
            extrema_rows.append(
                {
                    "cycle": case.cycle,
                    "track": case.track,
                    "seed": case.seed,
                    "cycle_gate": cycle_gate,
                    "target_peak": case.target_peak,
                    "peak_date": case.dates.iloc[peak_index].strftime("%Y-%m"),
                    "peak_value": float(corrected[peak_index]),
                    "trough_date": case.dates.iloc[trough_index].strftime("%Y-%m"),
                    "trough_value": float(corrected[trough_index]),
                }
            )

    return pd.DataFrame(curve_rows), pd.DataFrame(extrema_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    context = load_current_peaks()
    targets = load_r1b_targets()

    cases = [
        *chrono_cases(context, targets),
        *frozen_cases(
            context,
            protocol="VALFREEZE_2026-12-08",
            cycles=(24, 25),
            root=VAL,
            deploy=False,
        ),
        *frozen_cases(
            context,
            protocol="DEPLOYFREEZE_2026-12-08",
            cycles=(26,),
            root=DEPLOY,
            deploy=True,
        ),
    ]

    summary_rows, seed_rows = evaluate_gate(cases, MAIN_TAU)
    summary = pd.DataFrame(summary_rows)
    seed_detail = pd.DataFrame(seed_rows)

    sensitivity_rows: list[dict[str, object]] = []
    for tau in TAU_GRID:
        tau_summary, _ = evaluate_gate(cases, tau)
        sensitivity_rows.extend(tau_summary)
    sensitivity = pd.DataFrame(sensitivity_rows)
    curves, sc26_extrema = build_curve_outputs(cases, summary)

    summary.to_csv(OUT / "gate_by_cycle.csv", index=False)
    seed_detail.to_csv(OUT / "gate_by_seed.csv", index=False)
    sensitivity.to_csv(OUT / "tau_sensitivity.csv", index=False)
    curves.to_csv(OUT / "curves_long.csv", index=False)
    sc26_extrema.to_csv(OUT / "sc26_extrema.csv", index=False)

    audit = {
        "protocol": "zero-training gate audit",
        "main_tau": MAIN_TAU,
        "half_width": HALF_WIDTH,
        "tau_grid": list(TAU_GRID),
        "gate_definition": (
            "(target_peak - max_seed_v0_peak) / current_cycle_peak > tau "
            "AND all_seed_abs(event_center - v0_peak_index) <= half_width"
        ),
        "source_protocols": {
            "CHRONO_V0_2026-11-28": "SC21/22/24 historical V0 all4 curves",
            "VALFREEZE_2026-12-08": "SC24/25 frozen validation curves",
            "DEPLOYFREEZE_2026-12-08": "SC26 no-truth deployment curves",
        },
        "cycles": {
            protocol: sorted(
                summary.loc[summary["protocol"] == protocol, "cycle"].unique().tolist()
            )
            for protocol in summary["protocol"].unique()
        },
        "curves": len(cases),
        "group_rows": len(summary),
        "seed_rows": len(seed_detail),
        "sensitivity_rows": len(sensitivity),
        "curve_rows": len(curves),
        "sc26_extrema_rows": len(sc26_extrema),
        "errors": [],
    }
    (OUT / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
