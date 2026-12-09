"""Build and audit the formal Xiong/Lu solar-cycle reproduction dataset.

Sources:
  /output/data-aa/1867_today.csv
  /output/data-aa/aa_data.txt

The output keeps published-table anchors and source-derived values separate.
No PatchTST model is created or trained by this script.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import skew


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
SSN_SOURCE = WORKSPACE / "data-aa/1867_today.csv"
AA_SOURCE = WORKSPACE / "data-aa/aa_data.txt"
OUT = ROOT / "data"
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

EXPECTED_SSN_START = pd.Timestamp("1867-02-01")
EXPECTED_SSN_END = pd.Timestamp("2020-10-01")
EXPECTED_CYCLES = tuple(range(11, 25))
AA_WINDOW_YEARS = 4

# Table 1 of Lu et al. (2022), with the corresponding formal-paper values.
PAPER_TABLE_1 = {
    11: dict(ri_max=234.4, ri_min=8.663693813, skewness=0.6273, aa_max=14.2569592,
             ascent=3.5, descent=8.3, length=11.8),
    12: dict(ri_max=126.3, ri_min=3.879836590, skewness=0.3817, aa_max=21.0552019,
             ascent=5.2, descent=6.1, length=11.3),
    13: dict(ri_max=145.5, ri_min=8.021696900, skewness=0.6087, aa_max=14.7866100,
             ascent=3.5, descent=8.2, length=11.7),
    14: dict(ri_max=104.7, ri_min=4.961351790, skewness=0.1807, aa_max=21.1478273,
             ascent=4.1, descent=7.7, length=11.8),
    15: dict(ri_max=179.0, ri_min=2.295111350, skewness=0.2715, aa_max=20.8385850,
             ascent=4.1, descent=5.8, length=9.8),
    16: dict(ri_max=132.6, ri_min=9.775561890, skewness=0.2342, aa_max=31.9322400,
             ascent=5.1, descent=5.3, length=10.4),
    17: dict(ri_max=195.7, ri_min=6.396747510, skewness=0.3041, aa_max=31.0934030,
             ascent=3.7, descent=6.8, length=10.4),
    18: dict(ri_max=220.9, ri_min=12.199149900, skewness=0.2939, aa_max=30.5651372,
             ascent=3.3, descent=6.8, length=10.1),
    19: dict(ri_max=288.8, ri_min=5.900270870, skewness=0.5535, aa_max=29.0224093,
             ascent=3.6, descent=6.8, length=10.3),
    20: dict(ri_max=156.2, ri_min=13.700504800, skewness=0.3355, aa_max=30.1185699,
             ascent=4.5, descent=7.3, length=11.8),
    21: dict(ri_max=232.2, ri_min=18.665094600, skewness=0.2624, aa_max=29.8103836,
             ascent=3.5, descent=6.7, length=10.2),
    22: dict(ri_max=214.7, ri_min=14.497900700, skewness=0.3851, aa_max=33.1512279,
             ascent=3.2, descent=6.8, length=10.0),
    23: dict(ri_max=181.7, ri_min=11.467727700, skewness=0.4151, aa_max=23.3942317,
             ascent=5.3, descent=7.2, length=12.5),
    24: dict(ri_max=115.352205, ri_min=2.423479780, skewness=0.2521, aa_max=21.5309224,
             ascent=5.2, descent=5.7, length=10.8),
}

# Table 2 of Lu et al. (2022): A1, M1, S1, A2, M2, S2.
PAPER_SHAPE_2022 = {
    11: (52.386, 3.103, 0.748, 192.492, 3.889, 0.544),
    12: (91.244, 3.598, 0.742, 64.034, 4.228, 0.279),
    13: (78.761, 3.326, 0.759, 86.575, 3.951, 0.560),
    14: (93.796, 3.799, 0.622, 46.865, 4.387, 0.265),
    15: (87.164, 3.619, 0.881, 86.320, 4.038, 0.346),
    16: (102.945, 3.683, 0.609, 62.591, 4.241, 0.286),
    17: (60.069, 3.499, 0.722, 144.746, 4.003, 0.579),
    18: (188.507, 3.668, 0.642, 68.705, 4.206, 0.314),
    19: (232.864, 3.646, 0.703, 82.296, 4.063, 0.373),
    20: (115.104, 3.709, 0.660, 67.972, 4.284, 0.451),
    21: (198.859, 3.713, 0.585, 78.783, 4.238, 0.268),
    22: (192.950, 3.664, 0.634, 70.418, 4.159, 0.212),
    23: (124.795, 3.656, 0.667, 94.673, 4.211, 0.364),
    24: (86.561, 3.692, 0.649, 58.528, 4.228, 0.250),
}

SC24_SHAPE_2022 = (89.651, 3.663, 0.717, 58.894, 4.223, 0.166)
SC25_SHAPE_2022 = (79.750, 3.659, 0.812, 84.218, 4.132, 0.331)
SC25_MIN_VALUE = 2.127115067


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def month_delta(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return int((end.to_period("M") - start.to_period("M")).n)


def r2_score_np(y: np.ndarray, pred: np.ndarray) -> float:
    denominator = float(np.sum((y - y.mean()) ** 2))
    if denominator <= 0:
        return float("nan")
    return 1.0 - float(np.sum((y - pred) ** 2)) / denominator


def adjusted_third_moment_skew(values: np.ndarray) -> float:
    """Ramaswamy-style standardized third moment with (N-1) sigma."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return float("nan")
    centered = values - values.mean()
    sigma = values.std(ddof=1)
    if sigma <= 0:
        return float("nan")
    return float(
        np.sum(centered**3) / ((len(values) - 1) * sigma**3)
    )


def double_lognormal(t: np.ndarray, params: tuple[float, ...], base: float) -> np.ndarray:
    a1, m1, s1, a2, m2, s2 = params
    t = np.asarray(t, dtype=float)
    result = np.full_like(t, base, dtype=float)
    positive = t > 0
    result[positive] = (
        a1 * np.exp(-((np.log(t[positive]) - m1) / s1) ** 2)
        + a2 * np.exp(-((np.log(t[positive]) - m2) / s2) ** 2)
        + base
    )
    return result


def fit_shape(y: np.ndarray, initial: tuple[float, ...], base: float) -> np.ndarray:
    t = np.arange(1, len(y) + 1, dtype=float)
    lower = np.array([0.0, -10.0, 0.05, 0.0, -10.0, 0.05])
    upper = np.array([1000.0, 10.0, 5.0, 1000.0, 10.0, 5.0])
    result = least_squares(
        lambda params: double_lognormal(t, params, base) - y,
        x0=np.asarray(initial, dtype=float),
        bounds=(lower, upper),
        max_nfev=20000,
    )
    if not result.success:
        raise RuntimeError(f"shape fit failed: {result.message}")
    return result.x


def load_ssn() -> pd.DataFrame:
    frame = pd.read_csv(SSN_SOURCE, encoding="gb18030")
    frame = frame.rename(
        columns={
            "gaussian smoothed": "ssn_gaussian",
            "m谷值": "raw_min_cycle",
            "m峰值": "raw_peak_cycle",
            "g谷值": "gaussian_min_cycle",
            "g峰值": "gaussian_peak_cycle",
        }
    )
    frame = frame.rename(columns={"monthly": "ssn_raw", "smoothed": "ssn_13m"})
    frame["date"] = pd.to_datetime(dict(year=frame["year"], month=frame["month"], day=1))
    frame["gaussian_min_flag"] = frame["gaussian_min_cycle"].gt(0)
    frame["gaussian_peak_flag"] = frame["gaussian_peak_cycle"].gt(0)
    frame["raw_min_flag"] = frame["raw_min_cycle"].notna()
    frame["raw_peak_flag"] = frame["raw_peak_cycle"].notna()
    frame["cycle_gaussian"] = frame["gaussian_min_cycle"].replace(0, np.nan).ffill()
    return frame


def parse_aa() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    records: list[tuple[pd.Timestamp, float]] = []
    for line in AA_SOURCE.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 4 or not parts[0][:4].isdigit():
            continue
        value = float(parts[3])
        if value == 999:
            value = math.nan
        records.append((pd.Timestamp(parts[0]), value))

    aa = pd.DataFrame(records, columns=["date", "aa_3h"]).sort_values("date")
    aa["day"] = aa["date"].dt.normalize()
    daily_grouped = aa.groupby("day")["aa_3h"]
    daily = daily_grouped.agg(
        aa_record_count="count",
        aa_day_mean="mean",
        aa_day_median="median",
        aa_day_max="max",
    ).reset_index()
    daily["aa_coverage"] = daily["aa_record_count"] / 8.0
    daily["aa_complete"] = daily["aa_coverage"].ge(0.8)
    daily["aa_p90"] = daily_grouped.quantile(0.9).to_numpy()

    aa["period"] = aa["date"].dt.to_period("M")
    grouped = aa.groupby("period")["aa_3h"]
    monthly = grouped.agg(
        aa_record_count="count",
        aa_month_mean="mean",
        aa_month_median="median",
        aa_month_3h_max="max",
    ).reset_index()
    monthly["date"] = monthly["period"].dt.to_timestamp()
    expected = monthly["date"].dt.days_in_month * 8
    monthly["aa_coverage"] = monthly["aa_record_count"] / expected
    monthly["aa_complete"] = monthly["aa_coverage"].ge(0.8)
    monthly["aa_p90"] = grouped.quantile(0.9).to_numpy()
    return (
        aa,
        daily[
            [
                "day",
                "aa_record_count",
                "aa_coverage",
                "aa_complete",
                "aa_day_mean",
                "aa_day_median",
                "aa_day_max",
                "aa_p90",
            ]
        ].rename(columns={"day": "date"}),
        monthly[
            [
                "date",
                "aa_record_count",
                "aa_coverage",
                "aa_complete",
                "aa_month_mean",
                "aa_month_median",
                "aa_month_3h_max",
                "aa_p90",
            ]
        ],
    )


def build_aa_candidates(
    cycles: pd.DataFrame, daily: pd.DataFrame, monthly: pd.DataFrame
) -> pd.DataFrame:
    monthly_indexed = monthly.set_index("date").sort_index()
    monthly_mean = monthly_indexed["aa_month_mean"].where(
        monthly_indexed["aa_complete"]
    )
    daily_mean = (
        daily.set_index("date")["aa_day_mean"]
        .where(daily.set_index("date")["aa_complete"])
        .sort_index()
    )
    calendar_year = monthly_mean.groupby(monthly_mean.index.year).mean()
    rolling_3m = monthly_mean.rolling(3, center=True, min_periods=3).mean()
    rolling_6m = monthly_mean.rolling(6, center=True, min_periods=6).mean()
    rolling_12m = monthly_mean.rolling(12, center=True, min_periods=12).mean()
    rolling_13m = monthly_mean.rolling(13, center=True, min_periods=13).mean()

    rows = []
    for record in cycles.itertuples(index=False):
        start = pd.Timestamp(record.end_date) - pd.DateOffset(
            years=AA_WINDOW_YEARS
        )
        end = pd.Timestamp(record.end_date)
        monthly_window = monthly_mean.loc[
            (monthly_mean.index >= start) & (monthly_mean.index < end)
        ]
        daily_window = daily_mean.loc[
            (daily_mean.index >= start) & (daily_mean.index < end)
        ]
        year_window = calendar_year.loc[
            (calendar_year.index >= start.year) & (calendar_year.index < end.year)
        ]
        candidates = {
            "monthly_mean_max": monthly_window.max(),
            "daily_mean_max": daily_window.max(),
            "calendar_year_mean_max": year_window.max(),
            "rolling_3m_mean_max": rolling_3m.loc[
                (rolling_3m.index >= start) & (rolling_3m.index < end)
            ].max(),
            "rolling_6m_mean_max": rolling_6m.loc[
                (rolling_6m.index >= start) & (rolling_6m.index < end)
            ].max(),
            "rolling_12m_mean_max": rolling_12m.loc[
                (rolling_12m.index >= start) & (rolling_12m.index < end)
            ].max(),
            "rolling_13m_mean_max": rolling_13m.loc[
                (rolling_13m.index >= start) & (rolling_13m.index < end)
            ].max(),
        }
        for candidate, value in candidates.items():
            rows.append(
                {
                    "cycle": int(record.cycle),
                    "window_start": start,
                    "window_end": end - pd.DateOffset(months=1),
                    "candidate": candidate,
                    "value": float(value),
                    "paper_anchor": float(record.aa_max_paper),
                    "abs_diff": abs(float(value) - float(record.aa_max_paper)),
                    "rel_diff": (
                        abs(float(value) - float(record.aa_max_paper))
                        / float(record.aa_max_paper)
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_cycles(ssn: pd.DataFrame, aa_monthly: pd.DataFrame) -> pd.DataFrame:
    minima = (
        ssn.loc[ssn["gaussian_min_flag"], ["gaussian_min_cycle", "date"]]
        .set_index("gaussian_min_cycle")["date"]
        .astype("datetime64[ns]")
    )
    peaks = (
        ssn.loc[ssn["gaussian_peak_flag"], ["gaussian_peak_cycle", "date"]]
        .set_index("gaussian_peak_cycle")["date"]
        .astype("datetime64[ns]")
    )
    aa_index = aa_monthly.set_index("date").sort_index()
    aa_mean = aa_index["aa_month_mean"].where(aa_index["aa_complete"])
    aa_13m = aa_mean.rolling(13, center=True, min_periods=13).mean()

    rows = []
    for cycle in EXPECTED_CYCLES:
        start = pd.Timestamp(minima.loc[cycle])
        end = pd.Timestamp(minima.loc[cycle + 1])
        peak_date = pd.Timestamp(peaks.loc[cycle])
        values = ssn.loc[(ssn["date"] >= start) & (ssn["date"] < end)]
        y = values["ssn_gaussian"].to_numpy(dtype=float)
        raw_annual = values.groupby("year")["ssn_raw"].mean().to_numpy(dtype=float)
        gaussian_annual = (
            values.groupby("year")["ssn_gaussian"].mean().to_numpy(dtype=float)
        )
        paper = PAPER_TABLE_1[cycle]
        shape = PAPER_SHAPE_2022[cycle]
        fitted = fit_shape(y[1:], shape, base=float(y[0]))

        fit_t = np.arange(1, len(y), dtype=float)
        fit_pred = double_lognormal(fit_t, tuple(fitted), base=float(y[0]))
        paper_t = np.arange(1, len(y), dtype=float)
        paper_pred = double_lognormal(paper_t, shape, base=float(y[0]))
        curve_t = np.arange(0, len(y), dtype=float)
        curve_y = double_lognormal(curve_t, shape, base=float(y[0]))
        curve_index = int(np.argmax(curve_y))

        aa_start = end - pd.DateOffset(years=AA_WINDOW_YEARS)
        aa_window = aa_mean.loc[(aa_mean.index >= aa_start) & (aa_mean.index < end)]
        aa13_window = aa_13m.loc[(aa_13m.index >= aa_start) & (aa_13m.index < end)]
        if aa_window.notna().sum() == 0:
            raise RuntimeError(f"cycle {cycle}: no aa values in precursor window")

        rows.append(
            {
                "cycle": cycle,
                "min_date": start,
                "gaussian_peak_date": peak_date,
                "end_date": end,
                "feature_availability_end": end - pd.DateOffset(months=1),
                "ascent_years_data": month_delta(start, peak_date) / 12.0,
                "descent_years_data": month_delta(peak_date, end) / 12.0,
                "cycle_length_years_data": month_delta(start, end) / 12.0,
                "ascent_years_paper": paper["ascent"],
                "descent_years_paper": paper["descent"],
                "cycle_length_years_paper": paper["length"],
                "ri_max_gaussian": float(y.max()),
                "ri_min_gaussian": float(y[0]),
                "ri_max_paper": paper["ri_max"],
                "ri_min_paper": paper["ri_min"],
                "ri_max_abs_diff": abs(float(y.max()) - paper["ri_max"]),
                "ri_min_abs_diff": abs(float(y[0]) - paper["ri_min"]),
                "skewness_paper": paper["skewness"],
                "skewness_raw_recomputed": float(skew(values["ssn_raw"].to_numpy())),
                "skewness_gaussian_recomputed": float(skew(y)),
                "annual_max_raw": float(raw_annual.max()),
                "annual_max_gaussian": float(gaussian_annual.max()),
                "skewness_ramaswamy_raw_annual": adjusted_third_moment_skew(
                    raw_annual
                ),
                "skewness_ramaswamy_gaussian_annual": adjusted_third_moment_skew(
                    gaussian_annual
                ),
                "aa_max_paper": paper["aa_max"],
                "aa_max_last4y_monthly_mean": float(aa_window.max()),
                "aa_max_last4y_13m": (
                    float(aa13_window.max()) if aa13_window.notna().any() else math.nan
                ),
                "aa_window_start": aa_start,
                "aa_window_end": end - pd.DateOffset(months=1),
                "shape_a1_paper": shape[0],
                "shape_m1_paper": shape[1],
                "shape_s1_paper": shape[2],
                "shape_a2_paper": shape[3],
                "shape_m2_paper": shape[4],
                "shape_s2_paper": shape[5],
                "shape_a1_fit": fitted[0],
                "shape_m1_fit": fitted[1],
                "shape_s1_fit": fitted[2],
                "shape_a2_fit": fitted[3],
                "shape_m2_fit": fitted[4],
                "shape_s2_fit": fitted[5],
                "shape_fit_max_abs_param_diff": float(
                    np.max(np.abs(fitted - np.asarray(shape)))
                ),
                "shape_r2_paper_params": r2_score_np(y[1:], paper_pred),
                "shape_r_paper_params": float(
                    np.sqrt(max(0.0, r2_score_np(y[1:], paper_pred)))
                ),
                "shape_r2_fitted_params": r2_score_np(y[1:], fit_pred),
                "shape_r_fitted_params": float(
                    np.sqrt(max(0.0, r2_score_np(y[1:], fit_pred)))
                ),
                "paper_shape_peak_value": float(curve_y[curve_index]),
                "paper_shape_peak_date": start + pd.DateOffset(months=curve_index),
            }
        )
    context = pd.DataFrame(rows).sort_values("cycle").reset_index(drop=True)
    for column in ("annual_max_raw", "annual_max_gaussian"):
        next_values = context[column].shift(-1)
        context[f"ramaswamy_mu_to_next_from_{column}"] = next_values / context[column]
    for column in (
        "ramaswamy_mu_to_next_from_annual_max_raw",
        "ramaswamy_mu_to_next_from_annual_max_gaussian",
    ):
        context[f"{column}_implied_skew"] = 0.80 - 0.37 * context[column]
    return context


def reproduce_2021_regression(cycles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = cycles.set_index("cycle")

    def fit(last_target_cycle: int) -> np.ndarray:
        rows = []
        targets = []
        for target_cycle in range(12, last_target_cycle + 1):
            context = data.loc[target_cycle - 1]
            target = data.loc[target_cycle]
            aa = context["aa_max_paper"]
            s = context["skewness_paper"]
            previous_peak = context["ri_max_paper"]
            target_min = target["ri_min_paper"]
            rows.append(
                [
                    1.0,
                    aa * s,
                    aa * previous_peak,
                    target_min * s,
                    target_min * previous_peak,
                    aa**2,
                ]
            )
            targets.append(1.0 / target["ri_max_paper"])
        return np.linalg.lstsq(np.asarray(rows), np.asarray(targets), rcond=None)[0]

    def predict(coefficients: np.ndarray, context_cycle: int, target_min: float) -> float:
        context = data.loc[context_cycle]
        aa = context["aa_max_paper"]
        s = context["skewness_paper"]
        previous_peak = context["ri_max_paper"]
        design = np.asarray(
            [
                1.0,
                aa * s,
                aa * previous_peak,
                target_min * s,
                target_min * previous_peak,
                aa**2,
            ]
        )
        return float(1.0 / (design @ coefficients))

    coefficients_24 = fit(23)
    coefficients_25 = fit(24)
    predictions = pd.DataFrame(
        [
            {
                "model": "Xiong2021 inverse regression",
                "target_cycle": 24,
                "context_cycle": 23,
                "target_min_source": "paper_anchor",
                "target_min": PAPER_TABLE_1[24]["ri_min"],
                "predicted_peak": predict(coefficients_24, 23, PAPER_TABLE_1[24]["ri_min"]),
                "paper_reported_peak": 121.2740,
            },
            {
                "model": "Xiong2021 inverse regression",
                "target_cycle": 25,
                "context_cycle": 24,
                "target_min_source": "paper_anchor",
                "target_min": SC25_MIN_VALUE,
                "predicted_peak": predict(coefficients_25, 24, SC25_MIN_VALUE),
                "paper_reported_peak": 140.1562,
            },
        ]
    )
    predictions["abs_diff_from_paper"] = (
        predictions["predicted_peak"] - predictions["paper_reported_peak"]
    ).abs()
    coefficient_rows = []
    for target_cycle, coefficients in ((24, coefficients_24), (25, coefficients_25)):
        coefficient_rows.append(
            {
                "target_cycle": target_cycle,
                **{f"b{i}": float(value) for i, value in enumerate(coefficients)},
            }
        )
    return predictions, pd.DataFrame(coefficient_rows)


def build_formal_curves() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sc25_start = pd.Timestamp("2019-11-01")
    months = np.arange(0, 133, dtype=float)
    dates = [sc25_start + pd.DateOffset(months=int(month)) for month in months]

    target_peak_2021 = 140.1562
    b_2021 = 49.0460
    c_2021 = 0.7516
    positive_t = months[1:]

    def hwr(a: float) -> np.ndarray:
        result = np.full(len(months), SC25_MIN_VALUE, dtype=float)
        result[1:] = (
            a * positive_t**3 / (np.exp((positive_t / b_2021) ** 2) - c_2021)
            + SC25_MIN_VALUE
        )
        return result

    a_2021 = brentq(lambda value: float(np.max(hwr(value))) - target_peak_2021, 0.001, 0.004)
    curve_2021 = pd.DataFrame(
        {
            "model": "Xiong2021 improved HWR",
            "date": dates,
            "months_from_min": months.astype(int),
            "ssn_predicted": hwr(a_2021),
        }
    )

    curve_2022_values = double_lognormal(months, SC25_SHAPE_2022, SC25_MIN_VALUE)
    curve_2022 = pd.DataFrame(
        {
            "model": "Lu_Xiong2022 double lognormal",
            "date": dates,
            "months_from_min": months.astype(int),
            "ssn_predicted": curve_2022_values,
        }
    )
    anchors = pd.DataFrame(
        [
            {
                "model": "Xiong2021 improved HWR",
                "target_cycle": 25,
                "start_date": sc25_start,
                "predicted_peak": float(curve_2021["ssn_predicted"].max()),
                "peak_date": curve_2021.loc[curve_2021["ssn_predicted"].idxmax(), "date"],
                "paper_reported_peak": 140.2,
                "paper_reported_peak_month": "2024-03",
            },
            {
                "model": "Lu_Xiong2022 double lognormal",
                "target_cycle": 25,
                "start_date": sc25_start,
                "predicted_peak": float(curve_2022["ssn_predicted"].max()),
                "peak_date": curve_2022.loc[curve_2022["ssn_predicted"].idxmax(), "date"],
                "paper_reported_peak": 145.3,
                "paper_reported_peak_month": "2024-10",
            },
        ]
    )
    anchors["peak_abs_diff_from_paper"] = (
        anchors["predicted_peak"] - anchors["paper_reported_peak"]
    ).abs()
    return curve_2021, curve_2022, anchors


def build_model_ready_samples(
    cycles: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    indexed = cycles.set_index("cycle")

    peak_rows = []
    shape_rows = []
    for target_cycle in range(12, 25):
        context = indexed.loc[target_cycle - 1]
        target = indexed.loc[target_cycle]
        common = {
            "context_cycle": target_cycle - 1,
            "target_cycle": target_cycle,
            "aa_max_prev": context["aa_max_paper"],
            "skewness_prev": context["skewness_paper"],
            "ri_max_prev": context["ri_max_paper"],
            "ri_min_target": target["ri_min_paper"],
            "aa_max_prev_recomputed_13m": context["aa_max_last4y_13m"],
            "skewness_prev_recomputed_ramaswamy": context[
                "skewness_ramaswamy_raw_annual"
            ],
            "feature_source": "paper_anchor; recomputed columns are diagnostic",
        }
        peak_rows.append(
            {
                **common,
                "target_ri_max": target["ri_max_paper"],
                "target_ri_max_source": "paper_anchor",
            }
        )
        shape_rows.append(
            {
                **common,
                "target_a1": target["shape_a1_paper"],
                "target_m1": target["shape_m1_paper"],
                "target_s1": target["shape_s1_paper"],
                "target_a2": target["shape_a2_paper"],
                "target_m2": target["shape_m2_paper"],
                "target_s2": target["shape_s2_paper"],
                "target_shape_source": "2022 Table 2 paper_anchor",
            }
        )

    context_25 = indexed.loc[24]
    common_25 = {
        "context_cycle": 24,
        "target_cycle": 25,
        "aa_max_prev": context_25["aa_max_paper"],
        "skewness_prev": context_25["skewness_paper"],
        "ri_max_prev": context_25["ri_max_paper"],
        "ri_min_target": SC25_MIN_VALUE,
        "aa_max_prev_recomputed_13m": context_25["aa_max_last4y_13m"],
        "skewness_prev_recomputed_ramaswamy": context_25[
            "skewness_ramaswamy_raw_annual"
        ],
        "feature_source": "paper_anchor; recomputed columns are diagnostic",
    }
    peak_25 = pd.DataFrame(
        [
            {
                **common_25,
                "paper_predicted_peak": 140.1562,
                "paper_predicted_peak_month": "2024-03",
                "target_ri_max": np.nan,
                "target_ri_max_source": "not available at paper data cutoff",
            }
        ]
    )
    shape_25 = pd.DataFrame(
        [
            {
                **common_25,
                "predicted_a1": SC25_SHAPE_2022[0],
                "predicted_m1": SC25_SHAPE_2022[1],
                "predicted_s1": SC25_SHAPE_2022[2],
                "predicted_a2": SC25_SHAPE_2022[3],
                "predicted_m2": SC25_SHAPE_2022[4],
                "predicted_s2": SC25_SHAPE_2022[5],
                "shape_source": "2022 Table 6 paper_anchor",
            }
        ]
    )
    return pd.DataFrame(peak_rows), peak_25, pd.DataFrame(shape_rows), shape_25


def main() -> None:
    for directory in (OUT, RESULTS, DOCS):
        directory.mkdir(parents=True, exist_ok=True)

    ssn = load_ssn()
    aa_3h, aa_daily, aa_monthly = parse_aa()
    cycles = build_cycles(ssn, aa_monthly)
    aa_candidates = build_aa_candidates(cycles, aa_daily, aa_monthly)
    peak_samples, peak_sc25_input, shape_samples, shape_sc25_input = (
        build_model_ready_samples(cycles)
    )
    regression_predictions, regression_coefficients = reproduce_2021_regression(cycles)
    curve_2021, curve_2022, prediction_anchors = build_formal_curves()

    monthly_out = ssn[
        [
            "date",
            "year",
            "month",
            "ssn_raw",
            "ssn_13m",
            "ssn_gaussian",
            "cycle_gaussian",
            "gaussian_min_flag",
            "gaussian_peak_flag",
            "raw_min_flag",
            "raw_peak_flag",
        ]
    ].copy()
    monthly_out.to_csv(OUT / "monthly_ssn_1867-02_2020-10.csv", index=False)
    aa_daily.to_csv(OUT / "daily_aa_1869-01-01_2020-05-01.csv", index=False)
    aa_monthly.to_csv(OUT / "monthly_aa_1869-01_2020-05.csv", index=False)
    cycles.to_csv(OUT / "cycle_features_11_24.csv", index=False)
    peak_samples.to_csv(
        OUT / "xiong_2021_peak_training_samples_12_24.csv", index=False
    )
    peak_sc25_input.to_csv(OUT / "xiong_2021_sc25_input.csv", index=False)
    shape_samples.to_csv(
        OUT / "xiong_2022_shape_training_samples_12_24.csv", index=False
    )
    shape_sc25_input.to_csv(OUT / "xiong_2022_sc25_shape_input.csv", index=False)
    aa_candidates.to_csv(RESULTS / "aa_max_candidate_comparison.csv", index=False)
    regression_coefficients.to_csv(RESULTS / "xiong_2021_regression_coefficients.csv", index=False)
    regression_predictions.to_csv(RESULTS / "xiong_2021_peak_reproduction.csv", index=False)
    curve_2021.to_csv(RESULTS / "xiong_2021_sc25_curve.csv", index=False)
    curve_2022.to_csv(RESULTS / "xiong_2022_sc25_curve.csv", index=False)
    prediction_anchors.to_csv(RESULTS / "formal_prediction_anchors.csv", index=False)

    checks = {
        "ssn_row_count": {
            "status": "PASS" if len(ssn) == 1845 else "FAIL",
            "observed": len(ssn),
            "expected": 1845,
        },
        "ssn_month_uniqueness": {
            "status": "PASS" if ssn["date"].is_unique else "FAIL",
            "unique_months": int(ssn["date"].nunique()),
        },
        "ssn_date_range": {
            "status": "PASS"
            if ssn["date"].min() == EXPECTED_SSN_START and ssn["date"].max() == EXPECTED_SSN_END
            else "FAIL",
            "observed": [str(ssn["date"].min().date()), str(ssn["date"].max().date())],
            "expected": [str(EXPECTED_SSN_START.date()), str(EXPECTED_SSN_END.date())],
        },
        "ssn_monotonic_monthly_spacing": {
            "status": "PASS"
            if bool((ssn["date"].diff().dropna().dt.days.between(28, 31)).all())
            else "FAIL",
        },
        "gaussian_flags": {
            "status": "PASS"
            if set(cycles["cycle"]) == set(EXPECTED_CYCLES)
            and ssn.loc[ssn["gaussian_min_flag"], "gaussian_min_cycle"].nunique() == 15
            else "FAIL",
            "cycle_minima": sorted(
                ssn.loc[ssn["gaussian_min_flag"], "gaussian_min_cycle"].astype(int).tolist()
            ),
        },
        "paper_ri_min": {
            "status": "PASS" if cycles["ri_min_abs_diff"].max() <= 1e-6 else "FAIL",
            "max_abs_diff": float(cycles["ri_min_abs_diff"].max()),
        },
        "paper_ri_max": {
            "status": "PASS" if cycles["ri_max_abs_diff"].max() <= 0.05 else "WARN",
            "max_abs_diff": float(cycles["ri_max_abs_diff"].max()),
            "note": "Paper prints RI_max to one decimal or reproduces SC24 to six decimals.",
        },
        "paper_cycle_durations": {
            "status": "PASS"
            if max(
                float(np.max(np.abs(cycles[data_column] - cycles[paper_column])))
                for data_column, paper_column in (
                    ("ascent_years_data", "ascent_years_paper"),
                    ("descent_years_data", "descent_years_paper"),
                    ("cycle_length_years_data", "cycle_length_years_paper"),
                )
            )
            <= 0.06
            else "WARN",
            "max_abs_diff_years": max(
                float(np.max(np.abs(cycles[data_column] - cycles[paper_column])))
                for data_column, paper_column in (
                    ("ascent_years_data", "ascent_years_paper"),
                    ("descent_years_data", "descent_years_paper"),
                    ("cycle_length_years_data", "cycle_length_years_paper"),
                )
            ),
            "note": "Includes agreement within the paper's one-decimal rounding.",
        },
        "aa_record_count": {
            "status": "PASS" if len(aa_3h) == 442184 else "FAIL",
            "observed": len(aa_3h),
            "expected": 442184,
        },
        "aa_date_range": {
            "status": "PASS"
            if aa_3h["date"].min() == pd.Timestamp("1869-01-01")
            and aa_3h["date"].max() == pd.Timestamp("2020-05-01")
            else "FAIL",
            "observed": [str(aa_3h["date"].min()), str(aa_3h["date"].max())],
        },
        "aa_missing_999": {
            "status": "PASS" if int(aa_3h["aa_3h"].isna().sum()) == 0 else "WARN",
            "missing_values": int(aa_3h["aa_3h"].isna().sum()),
        },
        "aa_window_coverage": {
            "status": "PASS"
            if bool(
                cycles.apply(
                    lambda row: aa_monthly.set_index("date")
                    .loc[
                        (aa_monthly.set_index("date").index >= row["aa_window_start"])
                        & (aa_monthly.set_index("date").index <= row["aa_window_end"]),
                        "aa_complete",
                    ]
                    .all(),
                    axis=1,
                ).all()
            )
            else "FAIL",
        },
        "paper_aa_max_recomputation": {
            "status": "WARN"
            if float(
                (
                    cycles["aa_max_last4y_monthly_mean"] - cycles["aa_max_paper"]
                ).abs().mean()
                > 1.0
            )
            else "PASS",
            "mean_abs_diff": float(
                (
                    cycles["aa_max_last4y_monthly_mean"] - cycles["aa_max_paper"]
                ).abs().mean()
            ),
            "smoothed_13m_mean_abs_diff": float(
                (
                    cycles["aa_max_last4y_13m"] - cycles["aa_max_paper"]
                ).abs().mean()
            ),
            "note": (
                "The formal-paper table is retained as the exact anchor. "
                "Daily, monthly, calendar-year, 3/6/12/13-month smoothed maxima "
                "are retained; none is silently treated as the paper's exact input."
            ),
        },
        "paper_skewness_recomputation": {
            "status": "WARN"
            if float(
                (
                    cycles["skewness_raw_recomputed"] - cycles["skewness_paper"]
                ).abs().mean()
                > 0.05
            )
            else "PASS",
            "raw_mean_abs_diff": float(
                (
                    cycles["skewness_raw_recomputed"] - cycles["skewness_paper"]
                ).abs().mean()
            ),
            "gaussian_mean_abs_diff": float(
                (
                    cycles["skewness_gaussian_recomputed"] - cycles["skewness_paper"]
                ).abs().mean()
            ),
            "note": (
                "The papers do not state the complete skewness algorithm. "
                "Published skewness is therefore an anchor-only field."
            ),
        },
        "ramaswamy_skew_recomputation": {
            "status": "PASS"
            if float(
                (
                    cycles["skewness_ramaswamy_raw_annual"]
                    - cycles["skewness_paper"]
                ).abs().mean()
            )
            <= 0.05
            else "WARN",
            "raw_annual_mean_abs_diff": float(
                (
                    cycles["skewness_ramaswamy_raw_annual"]
                    - cycles["skewness_paper"]
                ).abs().mean()
            ),
            "gaussian_annual_mean_abs_diff": float(
                (
                    cycles["skewness_ramaswamy_gaussian_annual"]
                    - cycles["skewness_paper"]
                ).abs().mean()
            ),
            "note": (
                "Ramaswamy-style third moment is computed on calendar-year mean "
                "SSN inside each minimum-to-minimum cycle."
            ),
        },
        "ramaswamy_relation": {
            "status": "PASS"
            if float(
                (
                    cycles["ramaswamy_mu_to_next_from_annual_max_raw_implied_skew"]
                    - cycles["skewness_paper"]
                ).abs().mean()
            )
            <= 0.05
            else "WARN",
            "raw_annual_implied_skew_mean_abs_diff": float(
                (
                    cycles["ramaswamy_mu_to_next_from_annual_max_raw_implied_skew"]
                    - cycles["skewness_paper"]
                ).abs().mean()
            ),
            "gaussian_annual_implied_skew_mean_abs_diff": float(
                (
                    cycles[
                        "ramaswamy_mu_to_next_from_annual_max_gaussian_implied_skew"
                    ]
                    - cycles["skewness_paper"]
                ).abs().mean()
            ),
            "relation": "gamma + 0.37 * mu = 0.80",
        },
        "xiong2021_peak_reproduction": {
            "status": "PASS"
            if regression_predictions["abs_diff_from_paper"].max() <= 0.02
            else "WARN",
            "max_abs_diff": float(regression_predictions["abs_diff_from_paper"].max()),
        },
        "formal_curve_peak_anchors": {
            "status": "PASS"
            if prediction_anchors["peak_abs_diff_from_paper"].max() <= 0.1
            else "WARN",
            "max_abs_diff": float(prediction_anchors["peak_abs_diff_from_paper"].max()),
        },
        "model_ready_sample_counts": {
            "status": "PASS"
            if len(peak_samples) == 13
            and len(shape_samples) == 13
            and len(peak_sc25_input) == 1
            and len(shape_sc25_input) == 1
            else "FAIL",
            "xiong_2021_training": len(peak_samples),
            "xiong_2021_sc25_input": len(peak_sc25_input),
            "xiong_2022_training": len(shape_samples),
            "xiong_2022_sc25_input": len(shape_sc25_input),
        },
        "shape_curve_fit": {
            "status": "PASS"
            if abs(float(cycles["shape_r_paper_params"].mean()) - 0.9918) <= 0.003
            else "WARN",
            "observed_mean_r": float(cycles["shape_r_paper_params"].mean()),
            "observed_mean_r2": float(cycles["shape_r2_paper_params"].mean()),
            "paper_reported_mean_r": 0.9918,
            "note": (
                "The published shape parameters reproduce the SC25 peak anchor, "
                "and the paper's R is sqrt(1-SSE/SST), not R^2. The remaining "
                "difference is consistent with three-decimal table rounding."
            ),
        },
        "paper_2022_s1_s2_consistency": {
            "status": "WARN",
            "s1_from_table5_formula": 0.8743296610196001,
            "s1_from_table6": SC25_SHAPE_2022[2],
            "s1_absolute_difference": abs(
                0.8743296610196001 - SC25_SHAPE_2022[2]
            ),
            "s2_from_table5_formula": -0.6083706836,
            "s2_from_table6": SC25_SHAPE_2022[5],
            "s2_absolute_difference": abs(
                -0.6083706836 - SC25_SHAPE_2022[5]
            ),
            "policy": (
                "Record the inconsistency. Use Tables 2, 4, and 6 as the "
                "authoritative published anchors; do not overwrite them with "
                "the Table 5 formula recomputation."
            ),
        },
    }

    status = "PASS"
    if any(check["status"] == "FAIL" for check in checks.values()):
        status = "FAIL"
    elif any(check["status"] == "WARN" for check in checks.values()):
        status = "PASS_WITH_WARNINGS"

    audit = {
        "project": "XIONG-PEAK-REPRO-2026-12-09",
        "status": status,
        "formal_sources": {
            "2021": "10.1093/mnras/stab1159",
            "2022": "10.3847/1538-4357/ac3488",
        },
        "inputs": {
            str(SSN_SOURCE): sha256(SSN_SOURCE),
            str(AA_SOURCE): sha256(AA_SOURCE),
        },
        "outputs": {
            path.name: sha256(path)
            for path in sorted(
                list(OUT.glob("*.csv")) + list(RESULTS.glob("*.csv"))
            )
        },
        "checks": checks,
    }
    (RESULTS / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    report = f"""# Xiong/Lu 正式稿复现数据集审计

## 结论

总体状态：`{status}`。

数据集已从学姐提供的原始文件构建完成。论文表值作为 `paper_anchor`，
从原始序列复算的值作为 `recomputed`，两类值在周期表中分开保存。

本轮没有创建或训练 PatchTST。

## 输入

| 文件 | 内容 | SHA256 |
|---|---|---|
| `{SSN_SOURCE}` | 1867-02 至 2020-10 月均、13m、Gaussian 平滑及峰谷标记 | `{sha256(SSN_SOURCE)}` |
| `{AA_SOURCE}` | 1869-01-01 至 2020-05-01 的 ISGI 三小时 aa | `{sha256(AA_SOURCE)}` |

## 核心核对

- 月序列：{len(ssn)} 个月，`{ssn["date"].min():%Y-%m}` 至 `{ssn["date"].max():%Y-%m}`，无重复月。
- Gaussian 峰谷：SC11–SC25 谷值标记齐全，SC11–SC24 峰值标记齐全。
- `RI_min`：论文锚点与 Gaussian 曲线最大绝对差 `{cycles["ri_min_abs_diff"].max():.3e}`。
- `RI_max`：论文锚点与 Gaussian 曲线最大绝对差 `{cycles["ri_max_abs_diff"].max():.6f}`。
- Xiong 2021 峰值回归复现最大绝对差 `{regression_predictions["abs_diff_from_paper"].max():.6f} SSN`。
- 2021/2022 SC25 正式曲线峰值锚点最大绝对差 `{prediction_anchors["peak_abs_diff_from_paper"].max():.6f} SSN`。
- 周期上升期、下降期和总长度与论文一位小数结果的最大差
  `{checks["paper_cycle_durations"]["max_abs_diff_years"]:.6f} 年`。

## 警告项

1. 论文表使用 `skewness`，但没有在正文给出数值公式。数据集同时保存论文锚点、
   Ramaswamy 三阶矩年均复算值、逐月标准偏度诊断值。Ramaswamy 路线采用
   `γ = Σ(x-mean)^3 / [(N-1)σ^3]`，并按周期内日历年均值构造序列。
2. `aa_max` 的论文值无法由当前原始 aa 文件通过常见的逐月均值、13月平滑或
   三小时最大值口径精确重现。精确复现使用论文表值；开放数据复算使用
   “上一周期最后 4 年完整月份 aa 月均值的最大值”，并同时保留 13 月平滑
   最大值作敏感性口径。
3. 2022 正式稿中的 `R` 是 `sqrt(1-SSE/SST)`，不是 `R²`。按表 2 参数重算的
   平均 `R={cycles["shape_r_paper_params"].mean():.4f}`，论文为 `0.9918`；
   差异来自表中参数只公布到三位小数，不影响 SC25 峰值和峰时复现。
4. 2022 正式稿的表 5 与表 6 在 `S2` 上存在内部不一致。复现方法采用正式稿
   已发表形状参数：历史周期用表 2、SC24 用表 4、SC25 用表 6；不以复算值
   覆盖原文。具体差异只保存在错误审计中，不作为复现操作步骤。

## 输出

- `data/monthly_ssn_1867-02_2020-10.csv`
- `data/daily_aa_1869-01-01_2020-05-01.csv`
- `data/monthly_aa_1869-01_2020-05.csv`
- `data/cycle_features_11_24.csv`
- `data/xiong_2021_peak_training_samples_12_24.csv`
- `data/xiong_2021_sc25_input.csv`
- `data/xiong_2022_shape_training_samples_12_24.csv`
- `data/xiong_2022_sc25_shape_input.csv`
- `results/aa_max_candidate_comparison.csv`
- `results/xiong_2021_regression_coefficients.csv`
- `results/xiong_2021_peak_reproduction.csv`
- `results/xiong_2021_sc25_curve.csv`
- `results/xiong_2022_sc25_curve.csv`
- `results/formal_prediction_anchors.csv`
- `results/audit.json`

## 停止点

数据已可供下一步核对。未经景修确认，不启动 PatchTST。
"""
    (DOCS / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": status, "checks": checks}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
