#!/usr/bin/env python3
"""Build the formal SC25 route-3 input windows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


ROOT = Path(__file__).resolve().parents[1]
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
FEATURE_PATH = ROOT / "data" / "xiong_2021_paper_precursors_12_25.csv"
OUTPUT_PATH = (
    ROOT
    / "data"
    / "route3_sc25_slope_2026-12-09"
    / "route3_sc25_input_windows.csv"
)
AUDIT_PATH = ROOT / "results" / "route3_sc25_dataset_audit.json"
HISTORY_MONTHS = 132
HORIZON = 132
GAUSSIAN_SIGMA = 3.6
GAUSSIAN_TRUNCATE = 4.0
TRAIN_CYCLES = list(range(12, 25))
FORECAST_CYCLE = 25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_window(
    ssn: pd.DataFrame,
    target_cycle: int,
    origin: pd.Timestamp,
    split: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    history = ssn.loc[ssn["date"] <= origin].reset_index(drop=True)
    if history.empty or pd.Timestamp(history["date"].iloc[-1]) != origin:
        raise RuntimeError(f"SC{target_cycle}: raw history does not end at origin")
    smoothed_history = gaussian_filter1d(
        history["ssn_raw"].to_numpy(dtype=float),
        sigma=GAUSSIAN_SIGMA,
        mode="reflect",
        truncate=GAUSSIAN_TRUNCATE,
    )
    input_dates = pd.date_range(
        end=origin, periods=HISTORY_MONTHS, freq="MS"
    )
    positions = pd.DatetimeIndex(history["date"]).get_indexer(input_dates)
    if bool((positions < 0).any()):
        raise RuntimeError(f"SC{target_cycle}: missing historical month")
    values = smoothed_history[positions]
    slopes = np.gradient(values, 1.0, edge_order=2)
    target_start = origin + pd.DateOffset(months=1)
    target_end = target_start + pd.DateOffset(months=HORIZON - 1)

    rows = []
    for index, (date, value, slope) in enumerate(
        zip(input_dates, values, slopes, strict=True)
    ):
        rows.append(
            {
                "target_cycle": target_cycle,
                "split": split,
                "origin_date": origin.date().isoformat(),
                "index": index,
                "date": pd.Timestamp(date).date().isoformat(),
                "ssn_smoothed": float(value),
                "slope_per_month": float(slope),
            }
        )

    summary = {
        "target_cycle": target_cycle,
        "split": split,
        "origin_date": origin.date().isoformat(),
        "input_start": input_dates.min().date().isoformat(),
        "input_end": input_dates.max().date().isoformat(),
        "target_start": target_start.date().isoformat(),
        "target_end": target_end.date().isoformat(),
        "rows": len(rows),
        "origin_raw_ssn": float(history["ssn_raw"].iloc[-1]),
        "origin_smoothed_ssn": float(values[-1]),
        "origin_slope": float(slopes[-1]),
        "source_ssn_gaussian_at_origin": float(
            ssn.loc[ssn["date"] == origin, "ssn_gaussian"].iloc[0]
        ),
        "central_difference_max_abs_error": float(
            np.max(np.abs(slopes[1:-1] - (values[2:] - values[:-2]) / 2.0))
        ),
        "endpoint_backward_difference_abs_error": float(
            abs(
                slopes[-1]
                - (3.0 * values[-1] - 4.0 * values[-2] + values[-3]) / 2.0
            )
        ),
        "target_after_origin": bool(target_start > origin),
        "nan_count": int(np.isnan(values).sum() + np.isnan(slopes).sum()),
    }
    return rows, summary


def main() -> int:
    ssn = (
        pd.read_csv(SSN_PATH, parse_dates=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    if ssn["date"].duplicated().any():
        raise RuntimeError("duplicate monthly SSN dates")
    if not bool(ssn["date"].diff().dropna().dt.days.between(28, 31).all()):
        raise RuntimeError("monthly history is not continuous")

    features = pd.read_csv(FEATURE_PATH, parse_dates=["origin_date"])
    selected = features.loc[
        features["target_cycle"].isin([*TRAIN_CYCLES, FORECAST_CYCLE])
    ].copy()
    if len(selected) != len(TRAIN_CYCLES) + 1:
        raise RuntimeError("unexpected SC25 cycle coverage")

    rows = []
    windows = []
    for row in selected.itertuples(index=False):
        cycle = int(row.target_cycle)
        split = "forecast" if cycle == FORECAST_CYCLE else "train"
        window_rows, summary = build_window(
            ssn=ssn,
            target_cycle=cycle,
            origin=pd.Timestamp(row.origin_date),
            split=split,
        )
        rows.extend(window_rows)
        windows.append(summary)

    output = pd.DataFrame(rows)
    expected_rows = (len(TRAIN_CYCLES) + 1) * HISTORY_MONTHS
    checks = {
        "row_count": {
            "status": "PASS" if len(output) == expected_rows else "FAIL",
            "observed": len(output),
            "expected": expected_rows,
        },
        "training_windows": {
            "status": "PASS"
            if sum(w["split"] == "train" for w in windows) == len(TRAIN_CYCLES)
            else "FAIL",
        },
        "forecast_windows": {
            "status": "PASS"
            if sum(w["split"] == "forecast" for w in windows) == 1
            else "FAIL",
        },
        "target_boundary": {
            "status": "PASS"
            if all(w["target_after_origin"] for w in windows)
            else "FAIL",
        },
        "central_difference_identity": {
            "status": "PASS"
            if max(w["central_difference_max_abs_error"] for w in windows) < 1e-10
            else "FAIL",
            "max_abs_error": max(
                w["central_difference_max_abs_error"] for w in windows
            ),
        },
        "causal_endpoint_difference": {
            "status": "PASS"
            if max(w["endpoint_backward_difference_abs_error"] for w in windows)
            < 1e-10
            else "FAIL",
            "max_abs_error": max(
                w["endpoint_backward_difference_abs_error"] for w in windows
            ),
        },
        "finite_values": {
            "status": "PASS"
            if int(
                output[["ssn_smoothed", "slope_per_month"]].isna().sum().sum()
            )
            == 0
            else "FAIL",
        },
    }
    failed = [name for name, item in checks.items() if item["status"] == "FAIL"]
    if failed:
        raise RuntimeError(f"SC25 route3 dataset checks failed: {failed}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "status": "PASS",
        "dataset": str(OUTPUT_PATH.relative_to(ROOT)),
        "dataset_sha256": sha256(OUTPUT_PATH),
        "sources": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (SSN_PATH, FEATURE_PATH)
        },
        "definition": {
            "training_cycles": TRAIN_CYCLES,
            "forecast_cycle": FORECAST_CYCLE,
            "history_months": HISTORY_MONTHS,
            "horizon_months": HORIZON,
            "gaussian_sigma": GAUSSIAN_SIGMA,
            "gaussian_mode": "reflect",
            "gaussian_truncate": GAUSSIAN_TRUNCATE,
            "slope_method": "np.gradient(x, 1.0, edge_order=2)",
            "slope_unit": "SSN/month",
        },
        "checks": checks,
        "windows": windows,
    }
    AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
