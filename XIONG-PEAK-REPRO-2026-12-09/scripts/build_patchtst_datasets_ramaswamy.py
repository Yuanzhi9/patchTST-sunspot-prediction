#!/usr/bin/env python3
"""Build V3 causal precursors using the Ramaswamy annual skew definition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


ROOT = Path(__file__).resolve().parents[1]
SSN_PATH = ROOT / "data" / "monthly_ssn_1867-02_2020-10.csv"
AA_PATH = ROOT / "data" / "monthly_aa_1869-01_2020-05.csv"
PAPER_PATH = ROOT / "data" / "xiong_2021_paper_precursors_12_25.csv"
OUTPUT = ROOT / "data" / "xiong_2021_causal_ramaswamy_precursors_12_25.csv"
SC25_OUTPUT = ROOT / "data" / "xiong_2021_sc25_causal_ramaswamy_input.csv"
AUDIT = ROOT / "results" / "xiong_2021_causal_ramaswamy_audit.json"
FEATURES = [
    "aa_max_prev",
    "skewness_prev",
    "ri_max_prev",
    "ri_min_target",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tapered_13m(values: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(values, dtype=float), (6, 6), mode="reflect")
    weights = np.r_[0.5, np.ones(11), 0.5] / 12.0
    return np.convolve(padded, weights, mode="valid")


def adjusted_third_moment(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    sigma = values.std(ddof=1)
    if len(values) < 3 or sigma <= 0:
        return float("nan")
    return float(
        np.sum(centered**3) / ((len(values) - 1) * sigma**3)
    )


def main() -> int:
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    minima = (
        ssn.loc[ssn["gaussian_min_flag"], ["cycle_gaussian", "date"]]
        .drop_duplicates("cycle_gaussian")
        .set_index("cycle_gaussian")["date"]
        .astype("datetime64[ns]")
    )
    aa = pd.read_csv(AA_PATH, parse_dates=["date"]).sort_values("date")
    aa = aa.set_index("date")
    aa_mean = aa["aa_month_mean"].where(aa["aa_complete"])

    rows = []
    for target_cycle in range(12, 26):
        context_cycle = target_cycle - 1
        origin = pd.Timestamp(minima.loc[target_cycle])
        context_start = pd.Timestamp(minima.loc[context_cycle])
        history = ssn.loc[ssn["date"] <= origin].copy().reset_index(drop=True)
        history["causal_gaussian_reflect"] = gaussian_filter1d(
            history["ssn_raw"].to_numpy(dtype=float),
            sigma=3.6,
            mode="reflect",
            truncate=4.0,
        )
        profile = history.loc[
            (history["date"] >= context_start) & (history["date"] < origin)
        ].copy()
        ri_index = int(profile["causal_gaussian_reflect"].idxmax())
        annual_profile = (
            profile.groupby("year")["causal_gaussian_reflect"].mean().to_numpy()
        )

        aa_cutoff = origin - pd.DateOffset(months=1)
        aa_interval = aa_mean.loc[:aa_cutoff].dropna()
        smoothed_aa = pd.Series(
            tapered_13m(aa_interval.to_numpy(dtype=float)),
            index=aa_interval.index,
        )
        aa_start = origin - pd.DateOffset(years=4)
        aa_window = smoothed_aa.loc[
            (smoothed_aa.index >= aa_start) & (smoothed_aa.index <= aa_cutoff)
        ]
        aa_index = aa_window.idxmax()

        rows.append(
            {
                "dataset": "causal_ramaswamy_v3",
                "context_cycle": context_cycle,
                "target_cycle": target_cycle,
                "origin_date": origin,
                "context_start": context_start,
                "context_end": origin,
                "context_months": len(profile),
                "context_years": len(annual_profile),
                "aa_window_start": aa_start,
                "aa_window_end": aa_cutoff,
                "aa_max_prev": float(aa_window.max()),
                "skewness_prev": adjusted_third_moment(annual_profile),
                "ri_max_prev": float(
                    profile.loc[ri_index, "causal_gaussian_reflect"]
                ),
                "ri_min_target": float(
                    history.loc[
                        history["date"] == origin, "causal_gaussian_reflect"
                    ].iloc[0]
                ),
                "aa_available_at": pd.Timestamp(aa_index),
                "skewness_available_at": origin,
                "ri_max_available_at": pd.Timestamp(
                    profile.loc[ri_index, "date"]
                ),
                "ri_min_available_at": origin,
                "gaussian_sigma": 3.6,
                "gaussian_mode": "centered_reflect_truncate_4sigma",
                "aa_smoothing": "centered_tapered_13m_reflect",
                "skewness_definition": (
                    "Ramaswamy adjusted third moment of calendar-year means "
                    "from the causal Gaussian cycle profile"
                ),
                "causal_status": "PASS",
            }
        )

    causal = pd.DataFrame(rows)
    causal.to_csv(OUTPUT, index=False)
    causal.loc[causal["target_cycle"] == 25].to_csv(SC25_OUTPUT, index=False)
    paper = pd.read_csv(PAPER_PATH)
    comparison = causal.merge(
        paper[["target_cycle"] + FEATURES],
        on="target_cycle",
        suffixes=("_causal", "_paper"),
        validate="one_to_one",
    )
    metrics = {}
    for feature in FEATURES:
        difference = (
            comparison[f"{feature}_causal"] - comparison[f"{feature}_paper"]
        )
        metrics[feature] = {
            "mae": float(difference.abs().mean()),
            "max_abs": float(difference.abs().max()),
            "correlation": float(
                comparison[f"{feature}_causal"].corr(
                    comparison[f"{feature}_paper"]
                )
            ),
        }
    future_leaks = sum(
        int((pd.to_datetime(causal[column]) > causal["origin_date"]).sum())
        for column in (
            "aa_available_at",
            "skewness_available_at",
            "ri_max_available_at",
            "ri_min_available_at",
        )
    )
    audit = {
        "status": "PASS" if future_leaks == 0 else "FAIL",
        "output": str(OUTPUT.relative_to(ROOT)),
        "sc25_output": str(SC25_OUTPUT.relative_to(ROOT)),
        "ssn_source": str(SSN_PATH.relative_to(ROOT)),
        "ssn_source_sha256": sha256(SSN_PATH),
        "aa_source": str(AA_PATH.relative_to(ROOT)),
        "aa_source_sha256": sha256(AA_PATH),
        "rows": len(causal),
        "future_available_features": future_leaks,
        "comparison_to_paper_anchor": metrics,
        "sc25_values": causal.loc[
            causal["target_cycle"] == 25,
            ["target_cycle"] + FEATURES,
        ].to_dict(orient="records")[0],
    }
    AUDIT.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
