"""V1-A zero-training screen for event-centred R1B/R1A templates and gated residuals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "analysis/pr24_multitask_v0_chrono"
OUT = ROOT / "analysis/pr24_multitask_v1a_template_gate"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGETS = (21, 22, 24)
VARIANTS = ("base", "all4")
TRACKS = ("raw", "smooth13")
WIDTHS = (12, 24, 36)
GATES = (0.0, 0.25, 0.5, 0.75, 1.0)
OLD_CYCLE = {21: "SC20", 22: "SC21", 24: "SC24"}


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


def extrema_metrics(frame: pd.DataFrame, pred: np.ndarray, already_smoothed: bool) -> dict:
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
        "trough_amplitude_error": float(
            smooth_pred.iloc[pred_trough] - smooth_true.iloc[true_trough]
        ),
        "trough_time_error_months": month_delta(pred_trough, true_trough),
        "pred_peak_date": dates.iloc[pred_peak].strftime("%Y-%m"),
        "true_peak_date": dates.iloc[true_peak].strftime("%Y-%m"),
    }


def raised_cosine_kernel(n: int, center: int, half_width: int) -> np.ndarray:
    distance = np.abs(np.arange(n) - center)
    kernel = np.zeros(n, dtype=float)
    inside = distance <= half_width
    kernel[inside] = 0.5 * (1.0 + np.cos(np.pi * distance[inside] / half_width))
    return kernel


def build_template(
    baseline: np.ndarray,
    kernel: np.ndarray,
    target_peak: float,
) -> np.ndarray:
    delta = target_peak - float(np.max(baseline))
    return np.clip(baseline + delta * kernel, 0.0, None)


def r1b_amplitudes() -> dict[str, dict[int, dict[str, float]]]:
    smooth_decision = json.loads(
        (ROOT / "analysis/r1b_constrained_peak_predicted/decision.json").read_text(
            encoding="utf-8"
        )
    )
    result = {"raw": {}, "smooth13": {}}
    for target in TARGETS:
        old = OLD_CYCLE[target]
        context_cycle = int(old[2:]) if target != 24 else 23
        ridge = pd.read_csv(
            ROOT
            / "analysis/cycle_context/model_screening/loocv_target_peak_raw_reduced_ridge.csv"
        ).set_index("cycle")
        forest = pd.read_csv(
            ROOT
            / "analysis/cycle_context/model_screening/loocv_target_peak_raw_reduced_random_forest.csv"
        ).set_index("cycle")
        result["raw"][target] = {
            "ridge": float(ridge.loc[context_cycle, "prediction"]),
            "random_forest": float(forest.loc[context_cycle, "prediction"]),
        }
        result["smooth13"][target] = {
            "ridge": float(
                smooth_decision["input_peak_predictions"]["ridge"][old]
            ),
            "random_forest": float(
                smooth_decision["input_peak_predictions"]["random_forest"][old]
            ),
        }
    return result


def evaluate_curve(
    frame: pd.DataFrame,
    pred: np.ndarray,
    track: str,
    baseline_mae: float,
    metadata: dict,
) -> dict:
    return {
        **metadata,
        **metric_block(pred, frame["true"].to_numpy(dtype=float)),
        **extrema_metrics(frame, pred, already_smoothed=track == "smooth13"),
        "baseline_mae": baseline_mae,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    amplitudes = r1b_amplitudes()
    rows: list[dict] = []
    profile_dir = OUT / "profiles"
    profile_dir.mkdir(exist_ok=True)

    for track in TRACKS:
        for target in TARGETS:
            for variant in VARIANTS:
                for seed in SEEDS:
                    event_blocks_path = (
                        HOLDOUT
                        / track
                        / f"TSC{target}"
                        / f"all4_seed{seed}"
                        / "p24_recursive_blocks.csv"
                    )
                    block_template = pd.read_csv(event_blocks_path).iloc[0]
                    curve_path = (
                        HOLDOUT
                        / track
                        / f"TSC{target}"
                        / f"{variant}_seed{seed}"
                        / "p24_recursive_curve.csv"
                    )
                    frame = pd.read_csv(curve_path, parse_dates=["date"])
                    baseline = np.clip(frame["pred"].to_numpy(dtype=float), 0.0, None)
                    baseline_metric = metric_block(
                        baseline, frame["true"].to_numpy(dtype=float)
                    )
                    common = {
                        "track": track,
                        "target_cycle": target,
                        "variant": variant,
                        "seed": seed,
                    }
                    rows.append(
                        evaluate_curve(
                            frame,
                            baseline,
                            track,
                            baseline_metric["mae"],
                            {
                                **common,
                                "candidate": "baseline",
                                "amplitude_source": "none",
                                "center": "none",
                                "half_width": 0,
                                "gate": 1.0,
                                "status": "ok",
                            },
                        )
                    )
                    baseline_center = int(np.argmax(baseline))
                    event_center = int(round(float(block_template["months_to_next_peak_pred"]))) - 1
                    event_metadata = {
                        "pred_months_to_next_peak": float(
                            block_template["months_to_next_peak_pred"]
                        ),
                        "pred_months_to_next_trough": float(
                            block_template["months_to_next_trough_pred"]
                        ),
                        "pred_cycle_length": float(block_template["cycle_length_pred"]),
                        "event_peak_center": event_center,
                    }
                    saved = frame.copy()
                    saved["baseline"] = baseline
                    for source, target_peak in amplitudes[track][target].items():
                        for center_name, center in (
                            ("baseline", baseline_center),
                            ("event", event_center),
                        ):
                            if center < 0 or center >= len(frame):
                                rows.append(
                                    {
                                        **common,
                                        **event_metadata,
                                        "candidate": f"{center_name}_{source}",
                                        "amplitude_source": source,
                                        "center": center_name,
                                        "half_width": np.nan,
                                        "gate": np.nan,
                                        "status": "failed_center_out_of_range",
                                        "baseline_mae": baseline_metric["mae"],
                                    }
                                )
                                continue
                            for width in WIDTHS:
                                kernel = raised_cosine_kernel(
                                    len(frame), center, width
                                )
                                template = build_template(
                                    baseline, kernel, target_peak
                                )
                                template_peak_error = float(
                                    np.max(template) - target_peak
                                )
                                for gate in GATES:
                                    candidate = template + gate * (baseline - template)
                                    candidate = np.clip(candidate, 0.0, None)
                                    candidate_name = (
                                        f"{center_name}_{source}_h{width}_g{int(gate * 100):03d}"
                                    )
                                    rows.append(
                                        evaluate_curve(
                                            frame,
                                            candidate,
                                            track,
                                            baseline_metric["mae"],
                                            {
                                                **common,
                                                **event_metadata,
                                                "candidate": candidate_name,
                                                "amplitude_source": source,
                                                "center": center_name,
                                                "half_width": width,
                                                "gate": gate,
                                                "status": "ok",
                                                "template_peak_error": template_peak_error,
                                            },
                                        )
                                    )
                                    saved[candidate_name] = candidate
                        saved[f"target_peak_{source}"] = target_peak
                    profile_path = (
                        profile_dir
                        / f"{track}_TSC{target}_{variant}_seed{seed}.csv"
                    )
                    saved.to_csv(profile_path, index=False)

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "detail.csv", index=False, na_rep="not_applicable")
    valid = detail.loc[detail["status"] == "ok"].copy()
    aggregate = (
        valid.groupby(
            [
                "track",
                "target_cycle",
                "variant",
                "amplitude_source",
                "center",
                "half_width",
                "gate",
                "candidate",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            curve_mae_mean=("mae", "mean"),
            curve_mae_std=("mae", "std"),
            peak_amp_error_mean=("peak_amplitude_error", "mean"),
            peak_time_abs_error_mean=("peak_time_error_months", lambda values: np.mean(np.abs(values))),
            trough_amp_error_mean=("trough_amplitude_error", "mean"),
            trough_time_abs_error_mean=("trough_time_error_months", lambda values: np.mean(np.abs(values))),
            seeds=("seed", "nunique"),
        )
        .sort_values(["track", "target_cycle", "variant", "candidate"])
    )
    aggregate.to_csv(OUT / "aggregate.csv", index=False)

    comparisons = []
    for keys, group in aggregate.groupby(["track", "variant"]):
        track, variant = keys
        baseline = (
            group.loc[group["candidate"] == "baseline"]
            .set_index("target_cycle")["curve_mae_mean"]
        )
        candidates = group.loc[
            (group["candidate"] != "baseline")
            & (group["half_width"] == 24)
            & (group["seeds"] == len(SEEDS))
        ]
        for candidate_name, candidate_group in candidates.groupby("candidate"):
            candidate_group = candidate_group.set_index("target_cycle")
            common = baseline.index.intersection(candidate_group.index)
            if len(common) != 3:
                continue
            delta = (
                candidate_group.loc[common, "curve_mae_mean"] / baseline.loc[common] - 1
            ) * 100
            comparisons.append(
                {
                    "track": track,
                    "variant": variant,
                    "candidate": candidate_name,
                    "mean_curve_delta_pct": float(delta.mean()),
                    "worst_curve_delta_pct": float(delta.max()),
                    "curve_improved_targets": int((delta < 0).sum()),
                }
            )
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(OUT / "candidate_comparison.csv", index=False)

    baseline_detail = detail.loc[
        detail["candidate"] == "baseline",
        ["track", "target_cycle", "variant", "seed", "mae"],
    ].rename(columns={"mae": "baseline_seed_mae"})
    gate_rows = []
    for _, candidate_row in comparison.iterrows():
        track = candidate_row["track"]
        variant = candidate_row["variant"]
        candidate_name = candidate_row["candidate"]
        track_group = aggregate[(aggregate["track"] == track) & (aggregate["variant"] == variant)]
        baseline = track_group.loc[
            track_group["candidate"] == "baseline"
        ].set_index("target_cycle")
        candidate = track_group.loc[
            track_group["candidate"] == candidate_name
        ].set_index("target_cycle")
        if len(baseline) != len(TARGETS) or len(candidate) != len(TARGETS):
            continue
        curve_delta = (
            candidate["curve_mae_mean"] / baseline["curve_mae_mean"] - 1
        ) * 100
        peak_amplitude_improved = (
            candidate["peak_amp_error_mean"].abs()
            < baseline["peak_amp_error_mean"].abs()
        )
        peak_time_improved = (
            candidate["peak_time_abs_error_mean"]
            < baseline["peak_time_abs_error_mean"]
        )
        candidate_detail = detail.loc[
            (detail["track"] == track)
            & (detail["variant"] == variant)
            & (detail["candidate"] == candidate_name)
            & (detail["status"] == "ok"),
            ["track", "target_cycle", "variant", "seed", "mae"],
        ].merge(
            baseline_detail,
            on=["track", "target_cycle", "variant", "seed"],
            how="inner",
        )
        seed_wins = (
            candidate_detail.assign(win=candidate_detail["mae"] < candidate_detail["baseline_seed_mae"])
            .groupby("target_cycle")["win"]
            .sum()
            .reindex(TARGETS, fill_value=0)
        )
        gate = {
            "no_curve_target_worse_5pct": bool((curve_delta <= 5.0).all()),
            "peak_amplitude_improved_2of3": bool(peak_amplitude_improved.sum() >= 2),
            "peak_time_improved_2of3": bool(peak_time_improved.sum() >= 2),
            "seed_direction_2of3_at_least_3of5": bool(
                (seed_wins >= 3).sum() >= 2
            ),
        }
        gate_rows.append(
            {
                **candidate_row.to_dict(),
                "peak_amplitude_improved_targets": int(peak_amplitude_improved.sum()),
                "peak_time_improved_targets": int(peak_time_improved.sum()),
                "seed_wins_SC21": int(seed_wins.loc[21]),
                "seed_wins_SC22": int(seed_wins.loc[22]),
                "seed_wins_SC24": int(seed_wins.loc[24]),
                **gate,
                "passed": bool(all(gate.values())),
            }
        )
    gate_summary = pd.DataFrame(gate_rows).sort_values(
        ["passed", "mean_curve_delta_pct"], ascending=[False, True]
    )
    gate_summary.to_csv(OUT / "gate_summary.csv", index=False)
    payload = {
        "status": "completed",
        "training": "none; post-hoc V1-A screen on existing base/all4 curves",
        "default_configuration": "not_selected",
        "primary_gate": "template + fixed-gated residual; learned gate reserved for V1-B",
        "runs": 60,
        "detail_rows": len(detail),
        "valid_rows": len(valid),
        "failed_rows": int((detail["status"] != "ok").sum()),
        "candidates_checked": len(gate_summary),
        "candidates_passed": int(gate_summary["passed"].sum()),
    }
    (OUT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(comparison.sort_values("mean_curve_delta_pct").head(20).to_string(index=False))
    print(gate_summary.head(20).to_string(index=False))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
