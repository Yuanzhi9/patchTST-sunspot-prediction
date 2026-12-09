#!/usr/bin/env python3
"""Audit the preregistered PatchTST forecast boundary for future-data leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ID = "XPR25-R1-2026-12-09"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record(
    checks: dict[str, dict[str, object]],
    name: str,
    status: str,
    message: str,
    **details: object,
) -> None:
    entry: dict[str, object] = {"status": status, "message": message}
    entry.update(details)
    checks[name] = entry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--output")
    args = parser.parse_args()
    config_path = ROOT / "experiments" / args.experiment_id / "config.json"
    output_path = (
        ROOT / args.output
        if args.output
        else ROOT
        / "results"
        / (
            "patchtst_leakage_preflight.json"
            if args.experiment_id == DEFAULT_EXPERIMENT_ID
            else f"patchtst_leakage_preflight_{args.experiment_id}.json"
        )
    )

    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    checks: dict[str, dict[str, object]] = {}
    monthly_path = ROOT / config["data"]["monthly_ssn_path"]
    cycle_path = ROOT / config["data"]["cycle_features_path"]
    sc25_input_path = ROOT / config["data"]["sc25_input_path"]

    monthly = pd.read_csv(monthly_path, parse_dates=["date"])
    cycles = pd.read_csv(
        cycle_path,
        parse_dates=["min_date", "end_date", "feature_availability_end"],
    )
    sc25_input = pd.read_csv(sc25_input_path)

    forecast = config["forecast"]
    origin = pd.Timestamp(forecast["origin_month"])
    history_start = pd.Timestamp(forecast["history_start"])
    history_end = pd.Timestamp(forecast["history_end"])
    target_start = pd.Timestamp(forecast["target_start"])
    target_end = pd.Timestamp(forecast["target_end"])
    expected_history_start = origin - pd.DateOffset(
        months=config["data"]["history_months"] - 1
    )
    target_months = pd.period_range(target_start, target_end, freq="M")

    status = (
        "PASS"
        if (
            history_start == expected_history_start
            and history_end == origin
            and len(target_months) == forecast["horizon_months"]
            and target_start > origin
        )
        else "FAIL"
    )
    record(
        checks,
        "forecast_window_alignment",
        status,
        "History ends at the origin and targets immediately follow it.",
        history_start=str(history_start.date()),
        expected_history_start=str(expected_history_start.date()),
        history_end=str(history_end.date()),
        origin=str(origin.date()),
        target_start=str(target_start.date()),
        target_end=str(target_end.date()),
        target_months=len(target_months),
        expected_target_months=forecast["horizon_months"],
    )

    origin_rows = monthly.loc[monthly["date"] == origin]
    origin_ok = (
        len(origin_rows) == 1
        and bool(origin_rows.iloc[0]["gaussian_min_flag"])
        and float(origin_rows.iloc[0]["cycle_gaussian"]) == 25.0
    )
    record(
        checks,
        "sc25_origin_marker",
        "PASS" if origin_ok else "FAIL",
        "The origin is one unique SC25 Gaussian minimum month.",
        matched_rows=len(origin_rows),
        cycle=(
            float(origin_rows.iloc[0]["cycle_gaussian"])
            if len(origin_rows) == 1
            else None
        ),
        gaussian_min_flag=(
            bool(origin_rows.iloc[0]["gaussian_min_flag"])
            if len(origin_rows) == 1
            else None
        ),
    )

    requested_cycles = [int(value) for value in config["data"]["training_cycles"]]
    actual_cycles = sorted(int(value) for value in cycles["cycle"].tolist())
    future_window_failures = []
    for row in cycles.itertuples(index=False):
        target_last = pd.Timestamp(row.min_date) + pd.DateOffset(
            months=config["forecast"]["horizon_months"]
        )
        if target_last > monthly["date"].max():
            future_window_failures.append(
                {
                    "cycle": int(row.cycle),
                    "target_last": str(target_last.date()),
                }
            )
    training_ok = actual_cycles == requested_cycles and not future_window_failures
    record(
        checks,
        "training_cycles_and_labels",
        "PASS" if training_ok else "FAIL",
        "Complete-cycle historical labels are available for every registered cycle.",
        requested_cycles=requested_cycles,
        actual_cycles=actual_cycles,
        missing_training_labels=future_window_failures,
    )

    input_series = config["data"]["input_series"]
    centered_allowed = bool(config["data"]["centered_smoothed_input_allowed"])
    input_ok = input_series == "ssn_raw" and not centered_allowed
    record(
        checks,
        "future_free_sequence_input",
        "PASS" if input_ok else "FAIL",
        "Model inputs use raw SSN and reject centered Gaussian smoothing.",
        input_series=input_series,
        centered_smoothed_input_allowed=centered_allowed,
    )

    context = cycles.loc[cycles["cycle"] == config["forecast"]["origin_cycle"] - 1]
    if len(context) == 1:
        context_row = context.iloc[0]
        feature_availability = pd.Timestamp(context_row["feature_availability_end"])
        prior_feature_ok = feature_availability <= origin
        prior_detail = {
            "context_cycle": int(context_row["cycle"]),
            "feature_availability_end": str(feature_availability.date()),
            "origin": str(origin.date()),
        }
    else:
        prior_feature_ok = False
        prior_detail = {"context_rows": len(context)}
    record(
        checks,
        "previous_cycle_feature_availability",
        "PASS" if prior_feature_ok else "FAIL",
        "Previous-cycle aa/skew/RI-max inputs are dated no later than the origin.",
        **prior_detail,
    )

    ri_min_present = (
        len(sc25_input) == 1
        and int(sc25_input.iloc[0]["target_cycle"]) == 25
        and pd.notna(sc25_input.iloc[0]["ri_min_target"])
    )
    record(
        checks,
        "target_cycle_ri_min_available",
        "PASS" if ri_min_present else "FAIL",
        "The target-cycle start value is available at the registered origin.",
        target_cycle=(
            int(sc25_input.iloc[0]["target_cycle"]) if len(sc25_input) == 1 else None
        ),
        ri_min_target=(
            float(sc25_input.iloc[0]["ri_min_target"])
            if len(sc25_input) == 1
            else None
        ),
    )

    d1 = config["arms"]["D1_precursor"]
    causal_path_value = config["leakage"].get("causal_feature_path")
    causal_path = ROOT / causal_path_value if causal_path_value else None
    causal_errors: list[str] = []
    causal_details: dict[str, object] = {}
    if causal_path is None or not causal_path.is_file():
        causal_errors.append("causal feature artifact is missing")
    else:
        causal = pd.read_csv(
            causal_path,
            parse_dates=[
                "origin_date",
                "aa_available_at",
                "skewness_available_at",
                "ri_max_available_at",
                "ri_min_available_at",
            ],
        )
        required_features = d1.get("condition_features", [])
        available_columns = [
            "aa_available_at",
            "skewness_available_at",
            "ri_max_available_at",
            "ri_min_available_at",
        ]
        if len(causal) != 1:
            causal_errors.append(f"expected one causal row, got {len(causal)}")
        else:
            causal_row = causal.iloc[0]
            if int(causal_row["context_cycle"]) != forecast["origin_cycle"] - 1:
                causal_errors.append("context cycle does not match the forecast origin")
            if int(causal_row["target_cycle"]) != forecast["origin_cycle"]:
                causal_errors.append("target cycle does not match the forecast origin")
            if pd.Timestamp(causal_row["origin_date"]) != origin:
                causal_errors.append("causal artifact origin date is incorrect")
            missing_features = [
                name for name in required_features if pd.isna(causal_row.get(name))
            ]
            if missing_features:
                causal_errors.append(
                    f"missing causal features: {', '.join(missing_features)}"
                )
            late_features = [
                column
                for column in available_columns
                if pd.Timestamp(causal_row[column]) > origin
            ]
            if late_features:
                causal_errors.append(
                    f"features available after origin: {', '.join(late_features)}"
                )
            causal_details = {
                "context_cycle": int(causal_row["context_cycle"]),
                "target_cycle": int(causal_row["target_cycle"]),
                "origin_date": str(pd.Timestamp(causal_row["origin_date"]).date()),
                "required_features": required_features,
                "availability_dates": {
                    column: str(pd.Timestamp(causal_row[column]).date())
                    for column in available_columns
                },
            }
    causal_ready = bool(d1.get("causal_regeneration_required")) and not causal_errors
    record(
        checks,
        "causal_precursor_artifact",
        "PASS" if causal_ready else "FAIL",
        "D1 requires one causal precursor artifact with every feature available by the origin.",
        causal_regeneration_required=True,
        causal_feature_path=causal_path_value,
        artifact_exists=bool(causal_path and causal_path.is_file()),
        errors=causal_errors,
        details=causal_details,
        source_input_file_uses_paper_anchors=(
            "paper_anchor"
            in str(sc25_input.iloc[0].get("feature_source", ""))
            if len(sc25_input) == 1
            else None
        ),
    )

    scaler_ok = (
        config["training"].get("scaler_fit_scope") == "training_cycles_only"
        and not bool(config["training"].get("imputation_future_allowed", True))
    )
    record(
        checks,
        "preprocessing_boundary",
        "PASS" if scaler_ok else "FAIL",
        "Scalers fit training cycles only and imputation cannot use future data.",
        scaler_fit_scope=config["training"].get("scaler_fit_scope"),
        imputation_future_allowed=config["training"].get(
            "imputation_future_allowed"
        ),
    )

    forbidden = set(config["leakage"]["forbidden_model_inputs"])
    registered_inputs = set(config["data"]["input_series"].split(","))
    for arm in config["arms"].values():
        registered_inputs.update(arm.get("sequence_features", []))
        registered_inputs.update(arm.get("condition_features", []))
    forbidden_used = sorted(forbidden.intersection(registered_inputs))
    record(
        checks,
        "forbidden_input_scan",
        "PASS" if not forbidden_used else "FAIL",
        "No registered model input name appears on the forbidden list.",
        forbidden_inputs=sorted(forbidden),
        registered_model_inputs=sorted(registered_inputs),
        forbidden_inputs_used=forbidden_used,
    )

    evaluation_ok = (
        config["leakage"].get("prediction_lock_before_evaluation") is True
        and not config["scope"].get("sc25_truth_tuning", True)
        and not config["scope"].get("cycle_validation", True)
    )
    record(
        checks,
        "evaluation_separation",
        "PASS" if evaluation_ok else "FAIL",
        "Predictions must be locked before SC25 truth and truth cannot tune the model.",
        prediction_lock_before_evaluation=config["leakage"].get(
            "prediction_lock_before_evaluation"
        ),
        sc25_truth_tuning=config["scope"].get("sc25_truth_tuning"),
        cycle_validation=config["scope"].get("cycle_validation"),
    )

    failed = [name for name, item in checks.items() if item["status"] == "FAIL"]
    overall_status = "PASS" if not failed else "FAIL"
    input_hashes = {
        str(monthly_path.relative_to(ROOT)): sha256(monthly_path),
        str(cycle_path.relative_to(ROOT)): sha256(cycle_path),
        str(sc25_input_path.relative_to(ROOT)): sha256(sc25_input_path),
    }
    if causal_path is not None and causal_path.is_file():
        input_hashes[str(causal_path.relative_to(ROOT))] = sha256(causal_path)

    output = {
        "audit": "patchtst_leakage_preflight",
        "status": overall_status,
        "training_allowed": overall_status == "PASS",
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256(config_path),
        "inputs": input_hashes,
        "failed_checks": failed,
        "checks": checks,
    }
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if overall_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
