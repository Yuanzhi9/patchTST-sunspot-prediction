#!/usr/bin/env python3
"""Build leakage-free D1 precursor features for the SC25 forecast origin."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew


ROOT = Path(__file__).resolve().parents[1]
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
AA_PATH = ROOT / "data" / "monthly_aa_1869-01_2020-05.csv"
OUTPUT_PATH = ROOT / "data" / "xiong_2021_sc25_causal_input.csv"
AUDIT_PATH = ROOT / "results" / "xiong_2021_sc25_causal_input_audit.json"

ORIGIN = pd.Timestamp("2019-11-01")
CONTEXT_CYCLE = 24
TARGET_CYCLE = 25
CONTEXT_START = pd.Timestamp("2009-01-01")
CONTEXT_END = ORIGIN
GAUSSIAN_SIGMA = 3.6
GAUSSIAN_RADIUS = int(np.ceil(4 * GAUSSIAN_SIGMA))


def trailing_gaussian(values: np.ndarray) -> np.ndarray:
    """Apply a normalized Gaussian kernel using present and past values only."""
    values = np.asarray(values, dtype=float)
    if np.isnan(values).any():
        raise ValueError("SSN input contains missing values inside the causal history")

    offsets = np.arange(GAUSSIAN_RADIUS + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / GAUSSIAN_SIGMA) ** 2)
    smoothed = np.empty_like(values)
    for index in range(len(values)):
        first = max(0, index - GAUSSIAN_RADIUS)
        weights = kernel[: index - first + 1]
        weights = weights / weights.sum()
        smoothed[index] = np.dot(weights, values[first : index + 1][::-1])
    return smoothed


def main() -> int:
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    ssn = ssn.loc[ssn["date"] <= ORIGIN].copy()
    if ssn["date"].duplicated().any():
        raise RuntimeError("duplicate SSN months in causal history")
    if ssn["date"].max() != ORIGIN:
        raise RuntimeError(f"SSN history does not end at {ORIGIN.date()}")

    expected_months = pd.period_range(ssn["date"].min(), ORIGIN, freq="M")
    actual_months = pd.PeriodIndex(ssn["date"], freq="M")
    if not expected_months.equals(actual_months):
        raise RuntimeError("SSN months are not continuous through the origin")

    ssn["causal_gaussian"] = trailing_gaussian(ssn["ssn_raw"].to_numpy())
    profile = ssn.loc[
        (ssn["date"] >= CONTEXT_START) & (ssn["date"] < CONTEXT_END)
    ].copy()
    if profile.empty:
        raise RuntimeError("empty SC24 profile")

    ri_max_index = profile["causal_gaussian"].idxmax()
    ri_max_prev = float(profile.loc[ri_max_index, "causal_gaussian"])
    ri_max_available_at = pd.Timestamp(profile.loc[ri_max_index, "date"])
    skewness_prev = float(skew(profile["causal_gaussian"].to_numpy()))
    skewness_available_at = CONTEXT_END
    ri_min_target = float(ssn.loc[ssn["date"] == ORIGIN, "causal_gaussian"].iloc[0])
    ri_min_available_at = ORIGIN

    aa = pd.read_csv(AA_PATH, parse_dates=["date"]).sort_values("date")
    aa = aa.loc[aa["date"] <= ORIGIN].copy()
    aa["aa_complete_mean"] = aa["aa_month_mean"].where(aa["aa_complete"])
    aa["aa_causal_13m"] = aa["aa_complete_mean"].rolling(13, min_periods=13).mean()
    aa_start = CONTEXT_END - pd.DateOffset(years=4)
    aa_end = CONTEXT_END - pd.DateOffset(months=1)
    aa_window = aa.loc[(aa["date"] >= aa_start) & (aa["date"] <= aa_end)]
    if len(aa_window) != 48:
        raise RuntimeError(f"expected 48 aa months in precursor window, got {len(aa_window)}")
    if not aa_window["aa_complete"].all():
        raise RuntimeError("aa precursor window contains incomplete months")

    aa_max_index = aa_window["aa_causal_13m"].idxmax()
    if pd.isna(aa_max_index):
        raise RuntimeError("no complete causally smoothed aa value in precursor window")
    aa_max_prev = float(aa_window.loc[aa_max_index, "aa_causal_13m"])
    aa_available_at = pd.Timestamp(aa_window.loc[aa_max_index, "date"])

    row = {
        "context_cycle": CONTEXT_CYCLE,
        "target_cycle": TARGET_CYCLE,
        "origin_date": ORIGIN,
        "ssn_history_start": ssn["date"].min(),
        "ssn_history_end": ORIGIN,
        "aa_window_start": aa_start,
        "aa_window_end": aa_end,
        "aa_max_prev": aa_max_prev,
        "skewness_prev": skewness_prev,
        "ri_max_prev": ri_max_prev,
        "ri_min_target": ri_min_target,
        "aa_available_at": aa_available_at,
        "skewness_available_at": skewness_available_at,
        "ri_max_available_at": ri_max_available_at,
        "ri_min_available_at": ri_min_available_at,
        "gaussian_sigma": GAUSSIAN_SIGMA,
        "gaussian_kernel": "trailing_normalized_normal_radius_4sigma",
        "ssn_source_column": "ssn_raw",
        "aa_source_column": "aa_month_mean",
        "skewness_formula": "scipy.stats.skew over causal Gaussian SC24 months",
        "causal_status": "PASS",
    }
    output = pd.DataFrame([row])
    output.to_csv(OUTPUT_PATH, index=False)

    audit = {
        "status": "PASS",
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
        "origin": str(ORIGIN.date()),
        "context_cycle": CONTEXT_CYCLE,
        "target_cycle": TARGET_CYCLE,
        "ssn_rows_used": len(ssn),
        "ssn_missing_in_history": int(ssn["ssn_raw"].isna().sum()),
        "sc24_profile_months": len(profile),
        "aa_window_months": len(aa_window),
        "aa_window_complete_months": int(aa_window["aa_complete"].sum()),
        "features": {
            "aa_max_prev": {
                "value": aa_max_prev,
                "available_at": str(aa_available_at.date()),
            },
            "skewness_prev": {
                "value": skewness_prev,
                "available_at": str(skewness_available_at.date()),
            },
            "ri_max_prev": {
                "value": ri_max_prev,
                "available_at": str(ri_max_available_at.date()),
            },
            "ri_min_target": {
                "value": ri_min_target,
                "available_at": str(ri_min_available_at.date()),
            },
        },
    }
    AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
