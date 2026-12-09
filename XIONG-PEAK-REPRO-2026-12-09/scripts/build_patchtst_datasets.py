#!/usr/bin/env python3
"""Build paper-anchor and causal precursor tables for the two PatchTST runs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import skew

from build_causal_sc25_input import (
    AA_PATH,
    GAUSSIAN_SIGMA,
    ORIGIN,
    ROOT,
    SSN_PATH,
    trailing_gaussian,
)


PAPER_OUTPUT = ROOT / "data" / "xiong_2021_paper_precursors_12_25.csv"
CAUSAL_OUTPUT = ROOT / "data" / "xiong_2021_causal_precursors_12_25.csv"
AUDIT_OUTPUT = ROOT / "results" / "xiong_2021_precursor_datasets_audit.json"


def main() -> int:
    ssn = pd.read_csv(SSN_PATH, parse_dates=["date"]).sort_values("date")
    ssn = ssn.loc[ssn["date"] <= ORIGIN].copy()
    ssn["causal_gaussian"] = trailing_gaussian(ssn["ssn_raw"].to_numpy())
    minima = (
        ssn.loc[ssn["gaussian_min_flag"], ["cycle_gaussian", "date"]]
        .drop_duplicates("cycle_gaussian")
        .set_index("cycle_gaussian")["date"]
        .astype("datetime64[ns]")
    )

    aa = pd.read_csv(AA_PATH, parse_dates=["date"]).sort_values("date")
    aa = aa.loc[aa["date"] <= ORIGIN].copy()
    aa["aa_complete_mean"] = aa["aa_month_mean"].where(aa["aa_complete"])
    aa["aa_causal_13m"] = aa["aa_complete_mean"].rolling(13, min_periods=13).mean()

    causal_rows = []
    for target_cycle in range(12, 26):
        context_cycle = target_cycle - 1
        origin = pd.Timestamp(minima.loc[target_cycle])
        context_start = pd.Timestamp(minima.loc[context_cycle])
        profile = ssn.loc[
            (ssn["date"] >= context_start) & (ssn["date"] < origin)
        ].copy()
        if profile.empty:
            raise RuntimeError(f"empty SC{context_cycle} profile")

        aa_start = origin - pd.DateOffset(years=4)
        aa_end = origin - pd.DateOffset(months=1)
        aa_window = aa.loc[(aa["date"] >= aa_start) & (aa["date"] <= aa_end)]
        if len(aa_window) != 48 or not aa_window["aa_complete"].all():
            raise RuntimeError(
                f"SC{target_cycle}: aa precursor window is incomplete "
                f"({len(aa_window)} rows)"
            )
        aa_max_index = aa_window["aa_causal_13m"].idxmax()
        if pd.isna(aa_max_index):
            raise RuntimeError(f"SC{target_cycle}: no causal aa maximum")

        ri_max_index = profile["causal_gaussian"].idxmax()
        causal_rows.append(
            {
                "dataset": "causal_recomputed",
                "context_cycle": context_cycle,
                "target_cycle": target_cycle,
                "origin_date": origin,
                "context_start": context_start,
                "context_end": origin,
                "context_months": len(profile),
                "aa_window_start": aa_start,
                "aa_window_end": aa_end,
                "aa_max_prev": float(
                    aa_window.loc[aa_max_index, "aa_causal_13m"]
                ),
                "skewness_prev": float(
                    skew(profile["causal_gaussian"].to_numpy())
                ),
                "ri_max_prev": float(
                    profile.loc[ri_max_index, "causal_gaussian"]
                ),
                "ri_min_target": float(
                    ssn.loc[ssn["date"] == origin, "causal_gaussian"].iloc[0]
                ),
                "aa_available_at": pd.Timestamp(
                    aa_window.loc[aa_max_index, "date"]
                ),
                "skewness_available_at": origin,
                "ri_max_available_at": pd.Timestamp(
                    profile.loc[ri_max_index, "date"]
                ),
                "ri_min_available_at": origin,
                "gaussian_sigma": GAUSSIAN_SIGMA,
                "gaussian_kernel": "trailing_normalized_normal_radius_4sigma",
                "causal_status": "PASS",
            }
        )
    causal = pd.DataFrame(causal_rows)
    causal.to_csv(CAUSAL_OUTPUT, index=False)

    cycles = pd.read_csv(
        ROOT / "data" / "cycle_features_11_24.csv", parse_dates=["min_date"]
    ).set_index("cycle")
    sc25 = pd.read_csv(ROOT / "data" / "xiong_2021_sc25_input.csv").iloc[0]
    paper_rows = []
    for target_cycle in range(12, 26):
        context_cycle = target_cycle - 1
        context = cycles.loc[context_cycle]
        if target_cycle == 25:
            origin = ORIGIN
            ri_min_target = float(sc25["ri_min_target"])
            causal_status = "PAPER_ANCHOR_REFERENCE_ONLY"
        else:
            origin = pd.Timestamp(cycles.loc[target_cycle, "min_date"])
            ri_min_target = float(cycles.loc[target_cycle, "ri_min_paper"])
            causal_status = "PASS"
        paper_rows.append(
            {
                "dataset": "paper_anchor",
                "context_cycle": context_cycle,
                "target_cycle": target_cycle,
                "origin_date": origin,
                "aa_max_prev": float(context["aa_max_paper"]),
                "skewness_prev": float(context["skewness_paper"]),
                "ri_max_prev": float(context["ri_max_paper"]),
                "ri_min_target": ri_min_target,
                "aa_available_at": pd.Timestamp(context["aa_window_end"]),
                "skewness_available_at": pd.Timestamp(context["end_date"]),
                "ri_max_available_at": pd.Timestamp(context["gaussian_peak_date"]),
                "ri_min_available_at": origin,
                "causal_status": causal_status,
            }
        )
    paper = pd.DataFrame(paper_rows)
    paper.to_csv(PAPER_OUTPUT, index=False)

    audit = {
        "status": "PASS",
        "paper_output": str(PAPER_OUTPUT.relative_to(ROOT)),
        "causal_output": str(CAUSAL_OUTPUT.relative_to(ROOT)),
        "training_target_cycles": list(range(12, 25)),
        "forecast_target_cycle": 25,
        "paper_rows": len(paper),
        "causal_rows": len(causal),
        "paper_training_duplicate_cycles": int(
            paper.loc[paper["target_cycle"] < 25, "target_cycle"].duplicated().sum()
        ),
        "causal_training_duplicate_cycles": int(
            causal.loc[causal["target_cycle"] < 25, "target_cycle"].duplicated().sum()
        ),
        "causal_nonpositive_context_months": int(
            (causal["context_months"] <= 0).sum()
        ),
        "future_available_features": int(
            sum(
                (pd.to_datetime(causal[column]) > causal["origin_date"]).sum()
                for column in (
                    "aa_available_at",
                    "skewness_available_at",
                    "ri_max_available_at",
                    "ri_min_available_at",
                )
            )
        ),
    }
    if audit["future_available_features"] != 0:
        audit["status"] = "FAIL"
    AUDIT_OUTPUT.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
