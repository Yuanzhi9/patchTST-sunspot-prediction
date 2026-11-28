"""V5 selective deployment screen for PR24 event-template residual correction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "analysis/pr24_multitask_v1a_template_gate/profiles"
DETAIL = ROOT / "analysis/pr24_multitask_v1a_template_gate/detail.csv"
OUT = ROOT / "analysis/pr24_multitask_v5_selective"
TARGETS = (21, 22, 24)
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = ("raw", "smooth13")
VARIANTS = ("base", "all4")
CANDIDATE_COLUMNS = {
    "ridge": "event_ridge_h24_g075",
    "random_forest": "event_random_forest_h24_g075",
}


def smooth(values: pd.Series) -> pd.Series:
    return values.rolling(13, center=True, min_periods=13).mean()


def metric_block(pred: np.ndarray, true: np.ndarray) -> dict:
    diff = pred - true
    ss_res = float(np.sum(diff**2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": float(np.mean(diff)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }


def extrema(frame: pd.DataFrame, pred: np.ndarray, already_smoothed: bool) -> dict:
    true = frame["true"].astype(float)
    pred_series = pd.Series(pred)
    smooth_true = true if already_smoothed else smooth(true)
    smooth_pred = pred_series if already_smoothed else smooth(pred_series)
    valid = smooth_true.notna() & smooth_pred.notna()
    true_peak = int(smooth_true[valid].idxmax())
    pred_peak = int(smooth_pred[valid].idxmax())
    after_true = valid & (pd.Series(np.arange(len(frame)), index=frame.index) > true_peak)
    after_pred = valid & (pd.Series(np.arange(len(frame)), index=frame.index) > pred_peak)
    true_trough = int(smooth_true[after_true].idxmin())
    pred_trough = int(smooth_pred[after_pred].idxmin())
    dates = pd.to_datetime(frame["date"])

    def month_delta(pred_index: int, true_index: int) -> int:
        return int(
            dates.iloc[pred_index].to_period("M").ordinal
            - dates.iloc[true_index].to_period("M").ordinal
        )

    return {
        "peak_amplitude_error": float(smooth_pred.iloc[pred_peak] - smooth_true.iloc[true_peak]),
        "peak_time_error_months": month_delta(pred_peak, true_peak),
        "trough_amplitude_error": float(smooth_pred.iloc[pred_trough] - smooth_true.iloc[true_trough]),
        "trough_time_error_months": month_delta(pred_trough, true_trough),
        "baseline_peak_index": pred_peak,
        "true_peak_index": true_peak,
    }


def training_peak_range(track: str, target: int) -> tuple[float, float]:
    boundaries = pd.read_csv(
        ROOT / "analysis/cycle_context/cycle_boundaries_2026-10.csv",
        parse_dates=["min_date", "peak_date", "next_min_date"],
    )
    cv_path = ROOT / f"configs/chrono_target_SC{target}_{track}.json"
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    train_end = pd.Timestamp(cv["folds"][0]["train_blocks"][0]["end_date"] + "-01")
    historical = boundaries.loc[boundaries["peak_date"] < train_end]
    column = "peak_raw" if track == "raw" else "peak_smooth"
    values = historical[column].dropna().to_numpy(dtype=float)
    return float(np.quantile(values, 0.05)), float(np.quantile(values, 0.95))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stability = pd.read_csv(
        ROOT / "analysis/double_peak_audit/cycle_stability.csv"
    ).set_index("cycle")
    detail = pd.read_csv(DETAIL)
    rows = []
    ranges = {(track, target): training_peak_range(track, target) for track in TRACKS for target in TARGETS}
    for track in TRACKS:
        for target in TARGETS:
            low, high = ranges[(track, target)]
            double_support = float(stability.loc[target, "double_support"])
            for variant in VARIANTS:
                for seed in SEEDS:
                    frame = pd.read_csv(
                        PROFILE / f"{track}_TSC{target}_{variant}_seed{seed}.csv",
                        parse_dates=["date"],
                    )
                    baseline = frame["baseline"].to_numpy(dtype=float)
                    baseline_metric = metric_block(
                        baseline, frame["true"].to_numpy(dtype=float)
                    )
                    baseline_ext = extrema(frame, baseline, track == "smooth13")
                    for source, column in CANDIDATE_COLUMNS.items():
                        candidate = frame[column].to_numpy(dtype=float)
                        candidate_detail = detail.loc[
                            (detail["track"] == track)
                            & (detail["target_cycle"] == target)
                            & (detail["variant"] == variant)
                            & (detail["seed"] == seed)
                            & (detail["candidate"] == column),
                        ]
                        if len(candidate_detail) != 1:
                            raise RuntimeError(
                                f"expected one candidate row for {track} SC{target} "
                                f"{variant} seed{seed} {column}"
                            )
                        template_peak_error = abs(
                            float(candidate_detail.iloc[0]["template_peak_error"])
                        )
                        event_center = int(
                            float(candidate_detail.iloc[0]["event_peak_center"])
                        )
                        event_shift = abs(event_center - baseline_ext["baseline_peak_index"])
                        target_peak = abs(float(frame[f"target_peak_{source}"].iloc[0]))
                        gate = {
                            "not_stable_double": double_support <= 0.5,
                            "event_peak_aligned_24m": event_shift <= 24,
                            "r1b_in_training_support": low <= target_peak <= high,
                            "template_peak_error_within_5pct": (
                                template_peak_error <= 0.05 * max(target_peak, 1.0)
                            ),
                        }
                        enabled = all(gate.values())
                        final = candidate if enabled else baseline
                        final_ext = extrema(frame, final, track == "smooth13")
                        final_metric = metric_block(
                            final, frame["true"].to_numpy(dtype=float)
                        )
                        rows.append(
                            {
                                "track": track,
                                "target_cycle": target,
                                "upstream_variant": variant,
                                "peak_source": source,
                                "seed": seed,
                                "double_support": double_support,
                                "event_peak_shift": event_shift,
                                "r1b_peak": target_peak,
                                "r1b_support_low": low,
                                "r1b_support_high": high,
                                "template_peak_error": template_peak_error,
                                **gate,
                                "correction_enabled": enabled,
                                **{f"gate_{key}": value for key, value in gate.items()},
                                "baseline_mae": baseline_metric["mae"],
                                "candidate_mae": metric_block(
                                    candidate, frame["true"].to_numpy(dtype=float)
                                )["mae"],
                                "final_mae": final_metric["mae"],
                                "baseline_peak_amp_error": baseline_ext["peak_amplitude_error"],
                                "final_peak_amp_error": final_ext["peak_amplitude_error"],
                                "baseline_peak_time_error": baseline_ext["peak_time_error_months"],
                                "final_peak_time_error": final_ext["peak_time_error_months"],
                                "baseline_trough_time_error": baseline_ext["trough_time_error_months"],
                                "final_trough_time_error": final_ext["trough_time_error_months"],
                            }
                        )
    detail_out = pd.DataFrame(rows)
    detail_out.to_csv(OUT / "detail.csv", index=False)
    grouped = detail_out.groupby(
        ["track", "target_cycle", "upstream_variant", "peak_source"], as_index=False
    ).agg(
        seeds=("seed", "nunique"),
        enabled_seeds=("correction_enabled", "sum"),
        baseline_mae_mean=("baseline_mae", "mean"),
        candidate_mae_mean=("candidate_mae", "mean"),
        final_mae_mean=("final_mae", "mean"),
        baseline_peak_amp_mean=("baseline_peak_amp_error", lambda values: np.mean(np.abs(values))),
        final_peak_amp_mean=("final_peak_amp_error", lambda values: np.mean(np.abs(values))),
        baseline_peak_time_mean=("baseline_peak_time_error", lambda values: np.mean(np.abs(values))),
        final_peak_time_mean=("final_peak_time_error", lambda values: np.mean(np.abs(values))),
        baseline_trough_time_mean=("baseline_trough_time_error", lambda values: np.mean(np.abs(values))),
        final_trough_time_mean=("final_trough_time_error", lambda values: np.mean(np.abs(values))),
    )
    grouped["mae_delta_pct"] = (
        grouped["final_mae_mean"] / grouped["baseline_mae_mean"] - 1
    ) * 100
    grouped.to_csv(OUT / "aggregate.csv", index=False)
    gate_summary = {
        "rules": {
            "not_stable_double": "double_support <= 0.5",
            "event_peak_aligned_24m": "|event peak center - baseline peak| <= 24 months",
            "r1b_in_training_support": "target amplitude within historical training 5–95% range",
            "template_peak_error_within_5pct": "template max differs from R1B target by <=5%",
        },
        "default_configuration": "not_selected",
    }
    (OUT / "gate_rules.json").write_text(
        json.dumps(gate_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    payload = {
        "status": "PASS",
        "detail_rows": len(detail_out),
        "groups": len(grouped),
        "enabled_rate": float(detail_out["correction_enabled"].mean()),
        "default_configuration": "not_selected",
        "training": "none; post-hoc selective deployment of V1-A templates",
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(grouped.to_string(index=False))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
