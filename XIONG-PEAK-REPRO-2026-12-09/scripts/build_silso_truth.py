#!/usr/bin/env python3
"""Extract post-origin SILSO smoothed truth for locked SC25 evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    Path("/output/BASE-2026-11-M-P132")
    / "PatchTST_supervised"
    / "dataset"
    / "SILSO"
    / "SN_ms_tot_V2.0_source_through_2026-10.txt"
)
RAW_SOURCE = (
    Path("/output/BASE-2026-11-M-P132")
    / "PatchTST_supervised"
    / "dataset"
    / "SILSO"
    / "SN_m_tot_V2.0_through_2026-10.txt"
)
GAUSSIAN_OUTPUT = (
    ROOT / "data" / "silso_gaussian_s36_truth_2019-11_2025-07.csv"
)
SMOOTH13_OUTPUT = (
    ROOT / "data" / "silso_smooth13_truth_2019-11_2026-04.csv"
)
AUDIT = ROOT / "results" / "silso_truth_audit.json"
START = pd.Timestamp("2019-11-01")
END = pd.Timestamp("2026-04-01")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    columns = [
        "year",
        "month",
        "decimal_year",
        "ssn_observed_smooth13",
        "ssn_std",
        "n_observations",
        "provisional_marker",
    ]
    source = pd.read_csv(
        SOURCE,
        sep=r"\s+",
        header=None,
        names=columns,
    )
    source["date"] = pd.to_datetime(
        dict(year=source["year"], month=source["month"], day=1)
    )
    truth = source.loc[
        (source["date"] >= START)
        & (source["date"] <= END)
        & (source["ssn_observed_smooth13"] >= 0)
    ][
        [
            "date",
            "ssn_observed_smooth13",
            "ssn_std",
            "n_observations",
            "provisional_marker",
        ]
    ].copy()
    raw = pd.read_csv(
        RAW_SOURCE,
        sep=r"\s+",
        header=None,
        names=[
            "year",
            "month",
            "decimal_year",
            "ssn_observed_raw",
            "ssn_std",
            "n_observations",
            "provisional_marker",
        ],
    )
    raw["date"] = pd.to_datetime(
        dict(year=raw["year"], month=raw["month"], day=1)
    )
    truth = truth.merge(
        raw[["date", "ssn_observed_raw"]],
        on="date",
        how="left",
        validate="one_to_one",
    )
    truth = truth[
        [
            "date",
            "ssn_observed_raw",
            "ssn_observed_smooth13",
            "ssn_std",
            "n_observations",
            "provisional_marker",
        ]
    ]
    truth["provisional"] = truth["provisional_marker"].fillna("").eq("*")
    truth = truth.drop(columns=["provisional_marker"])
    expected = pd.period_range(START, END, freq="M")
    actual = pd.PeriodIndex(truth["date"], freq="M")
    if not expected.equals(actual):
        raise RuntimeError("SILSO smoothed truth is not continuous through 2026-04")
    truth.to_csv(SMOOTH13_OUTPUT, index=False)

    raw = raw.loc[raw["ssn_observed_raw"] >= 0].sort_values("date").reset_index(
        drop=True
    )
    sigma = 3.6
    radius = int(np.ceil(4 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    gaussian_values = np.convolve(
        raw["ssn_observed_raw"].to_numpy(dtype=float),
        kernel,
        mode="valid",
    )
    gaussian_truth = pd.DataFrame(
        {
            "date": raw["date"].iloc[radius : len(raw) - radius].to_numpy(),
            "ssn_observed_gaussian_s36": gaussian_values,
        }
    )
    gaussian_truth = gaussian_truth.loc[
        gaussian_truth["date"] >= START
    ].reset_index(drop=True)
    gaussian_truth.to_csv(GAUSSIAN_OUTPUT, index=False)
    audit = {
        "status": "PASS",
        "purpose": "post-lock SC25 evaluation only",
        "source_path": str(SOURCE),
        "source_sha256": sha256(SOURCE),
        "raw_source_path": str(RAW_SOURCE),
        "raw_source_sha256": sha256(RAW_SOURCE),
        "smooth13_output": str(SMOOTH13_OUTPUT.relative_to(ROOT)),
        "smooth_definition": (
            "WDC-SILSO official 13-month tapered-boxcar smoothed monthly SSN"
        ),
        "start": str(START.date()),
        "end": str(END.date()),
        "months": len(truth),
        "provisional_months": int(truth["provisional"].sum()),
        "smoothed_peak": float(truth["ssn_observed_smooth13"].max()),
        "smoothed_peak_date": str(
            truth.loc[truth["ssn_observed_smooth13"].idxmax(), "date"].date()
        ),
        "gaussian_output": str(GAUSSIAN_OUTPUT.relative_to(ROOT)),
        "gaussian_definition": (
            "Centered Gaussian sigma=3.6, finite normalized kernel radius=15 months; "
            "interior valid values only"
        ),
        "gaussian_start": str(gaussian_truth["date"].min().date()),
        "gaussian_end": str(gaussian_truth["date"].max().date()),
        "gaussian_months": len(gaussian_truth),
        "gaussian_peak": float(gaussian_truth["ssn_observed_gaussian_s36"].max()),
        "gaussian_peak_date": str(
            gaussian_truth.loc[
                gaussian_truth["ssn_observed_gaussian_s36"].idxmax(), "date"
            ].date()
        ),
    }
    AUDIT.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
