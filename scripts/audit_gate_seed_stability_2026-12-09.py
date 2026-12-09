"""Compare the cycle-level seed-envelope gate across old, new, and pooled seeds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/GATE_SEED_STABILITY_2026-12-09"
STORAGE_ROOT = OUT / "train"
CONTEXT = ROOT / "analysis/cycle_context/cycle_context_2026-10.csv"
OLD_VAL = ROOT / "analysis/SC2425_VALFREEZE_2026-12-08/curves"
OLD_SPECS = ROOT / "analysis/SC2425_VALFREEZE_2026-12-08/specs"
OLD_DEPLOY = ROOT / "analysis/SC26_DEPLOYFREEZE_2026-12-08/curves"

OLD_SEEDS = (2019, 2020, 2021, 2022, 2023)
NEW_SEEDS = (2024, 2025, 2026, 2027, 2028)
CYCLES = (24, 25, 26)
TRACKS = ("raw", "smooth13")
TARGET_KIND = {"raw": "raw", "smooth13": "smooth"}
HALF_WIDTH = 24
TAU = 0.25
TAU_GRID = (0.15, 0.18, 0.20, 0.22, 0.24, 0.25, 0.26, 0.28, 0.30)


@dataclass
class SeedCurve:
    seed: int
    dates: pd.Series
    true: np.ndarray | None
    baseline: np.ndarray
    target_peak: float
    event_center: int
    base_peak_index: int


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
) -> np.ndarray:
    delta = 0.0
    for _ in range(50):
        corrected = np.clip(baseline + delta * kernel, 0.0, None)
        peak = int(np.argmax(corrected))
        error = target_peak - float(corrected[peak])
        if abs(error) < 1e-8:
            return corrected
        sensitivity = float(kernel[peak])
        if sensitivity <= 1e-10:
            raise RuntimeError("R1A kernel has no peak sensitivity")
        delta += error / sensitivity
    raise RuntimeError("R1A calibration did not converge")


def event_center_from_blocks(blocks: pd.DataFrame, n: int) -> int:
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


def metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    error = pred - true
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mse": float(np.mean(error**2)),
        "peak_abs_error": abs(float(np.max(pred) - np.max(true))),
    }


def old_curves(cycle: int, track: str) -> list[SeedCurve]:
    curves: list[SeedCurve] = []
    for seed in OLD_SEEDS:
        if cycle == 26:
            origin = "origin202610" if track == "raw" else "origin202604"
            path = (
                OLD_DEPLOY
                / "current_fixed"
                / track
                / origin
                / f"forecast_seed{seed}.csv"
            )
            curve = pd.read_csv(path)
            baseline = np.clip(curve["v0"].to_numpy(dtype=float), 0.0, None)
            true = None
            target_peak = float(curve["r1b_target_peak"].iloc[0])
            event_center = int(curve["event_center"].iloc[0])
            base_peak_index = int(curve["base_peak_index"].iloc[0])
        else:
            path = (
                OLD_VAL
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
            target_peak = float(curve["r1b_target_peak"].iloc[0])
            event_center = int(curve["event_center"].iloc[0])
            base_peak_index = int(curve["base_peak_index"].iloc[0])
        curves.append(
            SeedCurve(
                seed=seed,
                dates=pd.to_datetime(curve["date"]),
                true=true,
                baseline=baseline,
                target_peak=target_peak,
                event_center=event_center,
                base_peak_index=base_peak_index,
            )
        )
    return curves


def new_curves(cycle: int, track: str) -> list[SeedCurve]:
    curves: list[SeedCurve] = []
    for seed in NEW_SEEDS:
        if cycle == 26:
            origin = "origin202610" if track == "raw" else "origin202604"
            base_dir = STORAGE_ROOT / "curves/v0" / track / origin
            forecast_path = base_dir / f"forecast_seed{seed}.csv"
            blocks_path = base_dir / f"aux_blocks_seed{seed}.csv"
            target_peak = 212.58506557993766 if track == "raw" else 165.23739332734448
        else:
            base_dir = (
                STORAGE_ROOT
                / "curves"
                / track
                / f"SC{cycle}"
                / "all4"
            )
            forecast_path = base_dir / f"forecast_seed{seed}.csv"
            blocks_path = base_dir / f"blocks_seed{seed}.csv"
            target_peak = (
                177.93585621004092
                if cycle == 24 and track == "raw"
                else 126.58386113913568
                if cycle == 24
                else 210.608737358737
                if track == "raw"
                else 144.59012543013915
            )
        curve = pd.read_csv(forecast_path)
        blocks = pd.read_csv(blocks_path)
        if cycle != 26:
            spec = json.loads(
                (
                    OLD_SPECS / f"valfreeze_SC{cycle}_{track}.json"
                ).read_text(encoding="utf-8")
            )
            outer = spec["folds"][0]["outer_val"]
            start = pd.Timestamp(f"{outer['start_date']}-01")
            end = pd.Timestamp(f"{outer['end_date']}-01")
            curve["date"] = pd.to_datetime(curve["date"])
            curve = curve[
                (curve["date"] >= start) & (curve["date"] <= end)
            ].reset_index(drop=True)
        baseline = np.clip(curve["pred"].to_numpy(dtype=float), 0.0, None)
        true = (
            curve["true"].to_numpy(dtype=float)
            if cycle != 26
            else None
        )
        curves.append(
            SeedCurve(
                seed=seed,
                dates=pd.to_datetime(curve["date"]),
                true=true,
                baseline=baseline,
                target_peak=float(target_peak),
                event_center=event_center_from_blocks(blocks, len(baseline)),
                base_peak_index=int(np.argmax(baseline)),
            )
        )
    return curves


def evaluate_set(
    set_name: str,
    curves: list[SeedCurve],
    cycle: int,
    track: str,
    current_peak: float,
    *,
    tau: float = TAU,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    targets = np.array([curve.target_peak for curve in curves], dtype=float)
    if float(np.max(targets) - np.min(targets)) > 1e-8:
        raise RuntimeError(f"target mismatch: {set_name}/{cycle}/{track}")
    target_peak = float(np.mean(targets))
    envelope_peak = max(float(np.max(curve.baseline)) for curve in curves)
    envelope_gap = target_peak - envelope_peak
    amplitude_ratio = envelope_gap / current_peak
    event_gaps = [
        abs(curve.event_center - curve.base_peak_index) for curve in curves
    ]
    max_event_gap = max(event_gaps)
    amplitude_gate = bool(amplitude_ratio > tau)
    event_supported_all = bool(max_event_gap <= HALF_WIDTH)
    cycle_gate = bool(amplitude_gate and event_supported_all)

    baseline_metrics = []
    corrected_metrics = []
    seed_rows = []
    for curve in curves:
        corrected = (
            calibrate_peak(
                curve.baseline,
                raised_cosine_kernel(
                    len(curve.baseline),
                    curve.event_center,
                    HALF_WIDTH,
                ),
                curve.target_peak,
            )
            if cycle_gate
            else curve.baseline.copy()
        )
        base_metric = (
            metrics(curve.baseline, curve.true)
            if curve.true is not None
            else None
        )
        corrected_metric = (
            metrics(corrected, curve.true)
            if curve.true is not None
            else None
        )
        if base_metric is not None and corrected_metric is not None:
            baseline_metrics.append(base_metric)
            corrected_metrics.append(corrected_metric)
        peak_index = int(np.argmax(corrected))
        seed_rows.append(
            {
                "set": set_name,
                "cycle": cycle,
                "track": track,
                "seed": curve.seed,
                "cycle_gate": cycle_gate,
                "target_peak": curve.target_peak,
                "v0_peak": float(np.max(curve.baseline)),
                "event_center": curve.event_center,
                "base_peak_index": curve.base_peak_index,
                "event_abs_gap": abs(
                    curve.event_center - curve.base_peak_index
                ),
                "corrected_peak": float(corrected[peak_index]),
                "corrected_peak_date": (
                    curve.dates.iloc[peak_index].strftime("%Y-%m")
                ),
                "baseline_mae": (
                    base_metric["mae"] if base_metric is not None else np.nan
                ),
                "corrected_mae": (
                    corrected_metric["mae"]
                    if corrected_metric is not None
                    else np.nan
                ),
                "baseline_peak_abs_error": (
                    base_metric["peak_abs_error"]
                    if base_metric is not None
                    else np.nan
                ),
                "corrected_peak_abs_error": (
                    corrected_metric["peak_abs_error"]
                    if corrected_metric is not None
                    else np.nan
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
    group = {
        "set": set_name,
        "cycle": cycle,
        "track": track,
        "seeds": len(curves),
        "current_peak": current_peak,
        "target_peak": target_peak,
        "v0_envelope_peak": envelope_peak,
        "envelope_gap": envelope_gap,
        "amplitude_ratio": amplitude_ratio,
        "tau": tau,
        "amplitude_gate": amplitude_gate,
        "max_event_abs_gap": max_event_gap,
        "event_supported_all": event_supported_all,
        "cycle_gate": cycle_gate,
        "baseline_mae": base_mae,
        "corrected_mae": corrected_mae,
        "mae_delta_pct": (
            100.0 * (corrected_mae / base_mae - 1.0)
            if np.isfinite(base_mae) and base_mae != 0
            else np.nan
        ),
        "seeds_improved": (
            int(
                sum(
                    row["corrected_mae"] < row["baseline_mae"]
                    for row in seed_rows
                    if np.isfinite(row["baseline_mae"])
                )
            )
            if baseline_metrics
            else np.nan
        ),
    }
    return group, seed_rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    context = pd.read_csv(CONTEXT).set_index("cycle")
    group_rows: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []
    tau_rows: list[dict[str, object]] = []

    curves_by_group: dict[tuple[int, str], dict[str, list[SeedCurve]]] = {}
    for cycle in CYCLES:
        for track in TRACKS:
            kind = TARGET_KIND[track]
            current_peak = float(context.loc[cycle - 1, f"current_peak_{kind}"])
            old = old_curves(cycle, track)
            new = new_curves(cycle, track)
            set_curves = {
                "OLD_2019_2023": old,
                "NEW_2024_2028": new,
                "POOLED_2019_2028": [*old, *new],
            }
            curves_by_group[(cycle, track)] = set_curves
            for set_name, curves in set_curves.items():
                group, seed_detail = evaluate_set(
                    set_name,
                    curves,
                    cycle,
                    track,
                    current_peak,
                )
                group_rows.append(group)
                seed_rows.extend(seed_detail)

    for tau in TAU_GRID:
        for cycle in CYCLES:
            for track in TRACKS:
                kind = TARGET_KIND[track]
                current_peak = float(
                    context.loc[cycle - 1, f"current_peak_{kind}"]
                )
                for set_name, curves in curves_by_group[(cycle, track)].items():
                    group, _ = evaluate_set(
                        set_name,
                        curves,
                        cycle,
                        track,
                        current_peak,
                        tau=tau,
                    )
                    tau_rows.append(group)

    summary = pd.DataFrame(group_rows)
    seed_summary = pd.DataFrame(seed_rows)
    tau_summary = pd.DataFrame(tau_rows)
    summary.to_csv(OUT / "seed_set_stability.csv", index=False)
    seed_summary.to_csv(OUT / "seed_stability_by_seed.csv", index=False)
    tau_summary.to_csv(OUT / "tau_stability.csv", index=False)

    expected = {24: False, 25: True, 26: True}
    pattern_pass = bool(
        all(
            bool(row["cycle_gate"]) == expected[int(row["cycle"])]
            for _, row in summary.iterrows()
        )
    )

    audit = {
        "protocol": "60-run gate seed stability audit",
        "tau": TAU,
        "half_width": HALF_WIDTH,
        "old_seeds": list(OLD_SEEDS),
        "new_seeds": list(NEW_SEEDS),
        "sets": ["OLD_2019_2023", "NEW_2024_2028", "POOLED_2019_2028"],
        "cycles": list(CYCLES),
        "tracks": list(TRACKS),
        "group_rows": len(summary),
        "seed_rows": len(seed_summary),
        "tau_stability_rows": len(tau_summary),
        "expected_groups": 18,
        "expected_gate_by_cycle": {
            str(cycle): gate for cycle, gate in expected.items()
        },
        "main_pattern_pass": pattern_pass,
        "errors": [],
    }
    (OUT / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
