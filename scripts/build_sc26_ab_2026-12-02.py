"""Build leak-audited A/B R1B scenarios and raw SC26 forecast curves."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(
    os.environ.get("SC26_AB_ROOT", ROOT / "sc26_ab_2026-12-02")
).resolve()
DATA = ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv"
CONTEXT = ROOT / "analysis/cycle_context/cycle_context_2026-10.csv"
BOUNDARIES = ROOT / "analysis/cycle_context/cycle_boundaries_2026-10.csv"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGET_CYCLES = (24, 25, 26)
R1A_HALF_WIDTH = 24
HORIZON = 168
BLOCK_SIZE = 24
COMMON_FEATURES = (
    "current_peak_raw",
    "previous_peak_raw",
    "cycle_parity",
    "previous_cycle_length",
)
VARIANTS = {
    "A": COMMON_FEATURES[:2] + ("decline_pct_24m",) + COMMON_FEATURES[2:],
    "B": COMMON_FEATURES[:2] + ("decline_pct_24m_raw",) + COMMON_FEATURES[2:],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median_month(values: pd.Series) -> str:
    stamps = pd.to_datetime(values.astype(str) + "-01")
    return pd.Timestamp(int(stamps.astype("int64").median())).strftime("%Y-%m")


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


def fit_predict(
    context: pd.DataFrame,
    target_cycle: int,
    features: tuple[str, ...],
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    target = "target_peak_raw"
    context_cycle = target_cycle - 1
    train = context[
        (context["cycle"] < context_cycle) & context[target].notna()
    ].dropna(subset=features).copy()
    test = context[context["cycle"] == context_cycle].dropna(
        subset=features
    ).copy()
    if train.empty or len(test) != 1:
        raise RuntimeError(
            f"target SC{target_cycle}: invalid train/test rows "
            f"{len(train)}/{len(test)}"
        )
    test_origin = pd.Timestamp(test["origin_date"].iloc[0])
    latest_target = pd.Timestamp(train["target_peak_date"].max())
    if latest_target > test_origin:
        raise RuntimeError(
            f"target SC{target_cycle}: training target {latest_target} "
            f"is later than origin {test_origin}"
        )
    model = make_model()
    model.fit(train[list(features)], train[target].to_numpy(dtype=float))
    prediction = float(model.predict(test[list(features)])[0])
    return prediction, train, test


def raw_extrema(
    dates: pd.Series,
    values: np.ndarray,
) -> dict[str, object]:
    trough_candidates = np.arange(0, min(84, len(values)))
    trough_index = int(trough_candidates[np.argmin(values[trough_candidates])])
    peak_candidates = np.arange(min(trough_index + 24, len(values) - 1), len(values))
    peak_index = int(peak_candidates[np.argmax(values[peak_candidates])])
    return {
        "trough_date": dates.iloc[trough_index].strftime("%Y-%m"),
        "trough_value": float(values[trough_index]),
        "peak_date": dates.iloc[peak_index].strftime("%Y-%m"),
        "peak_value": float(values[peak_index]),
    }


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
    iterations: int = 50,
) -> tuple[np.ndarray, float]:
    delta = 0.0
    for _ in range(iterations):
        corrected = np.clip(baseline + delta * kernel, 0.0, None)
        peak_index = int(np.argmax(corrected))
        error = target_peak - float(corrected[peak_index])
        if abs(error) < 1e-8:
            return corrected, delta
        sensitivity = float(kernel[peak_index])
        if sensitivity <= 1e-10:
            raise RuntimeError("R1A kernel has no sensitivity at current peak")
        delta += error / sensitivity
    raise RuntimeError("R1A peak calibration did not converge")


def augment_context(context: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    context = context.copy()
    for column in (
        "min_date",
        "peak_date",
        "origin_date",
        "target_min_date",
        "target_peak_date",
    ):
        context[column] = pd.to_datetime(context[column])
    raw_series = raw.set_index("date")["ssn"]
    causal_13m = raw_series.rolling(13, min_periods=13).mean()
    rows = []
    for record in context.itertuples(index=False):
        origin = pd.Timestamp(record.origin_date)
        observed_to_origin = raw_series.loc[record.min_date:origin]
        causal_peak = float(observed_to_origin.max())
        causal_peak_date = observed_to_origin.idxmax()
        context_peak = float(record.current_peak_raw)
        if abs(causal_peak - context_peak) > 1e-9:
            raise RuntimeError(
                f"cycle {record.cycle}: full-cycle and causal raw peaks differ "
                f"{context_peak} vs {causal_peak}"
            )
        if causal_peak_date > origin:
            raise RuntimeError(
                f"cycle {record.cycle}: raw peak after forecast origin"
            )
        raw_at_origin = float(raw_series.loc[origin])
        smooth_at_origin = float(causal_13m.loc[origin])
        current_peak_smooth = float(record.current_peak_smooth)
        decline_smooth_causal = (
            current_peak_smooth - smooth_at_origin
        ) / current_peak_smooth
        if abs(decline_smooth_causal - float(record.decline_pct_24m)) > 1e-9:
            raise RuntimeError(
                f"cycle {record.cycle}: stored smooth decline is not causal"
            )
        rows.append(
            {
                "cycle": int(record.cycle),
                "origin_date": origin,
                "causal_current_peak_raw": causal_peak,
                "raw_peak_date": causal_peak_date,
                "raw_at_origin": raw_at_origin,
                "decline_pct_24m_causal": decline_smooth_causal,
                "decline_pct_24m_raw": (
                    (causal_peak - raw_at_origin) / causal_peak
                ),
                "feature_last_date": origin,
            }
        )
    augmented = context.merge(
        pd.DataFrame(rows),
        on=["cycle", "origin_date"],
        how="left",
        validate="one_to_one",
    )
    augmented["current_peak_raw"] = augmented["causal_current_peak_raw"]
    augmented["decline_pct_24m"] = augmented["decline_pct_24m_causal"]
    required = set(sum((list(v) for v in VARIANTS.values()), []))
    missing = augmented[augmented["cycle"].between(1, 25)][
        list(required)
    ].isna().sum()
    # Previous-cycle fields are unavailable for cycle 1 by construction and are
    # dropped by every training split.
    missing = missing[missing > 0]
    unexpected_missing = set(missing.index) - {
        "previous_peak_raw",
        "previous_cycle_length",
    }
    if unexpected_missing:
        raise RuntimeError(f"unexpected missing features: {missing.to_dict()}")
    return augmented


def prepare_context() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA, parse_dates=["date"]).sort_values("date")
    if raw["date"].iloc[-1].strftime("%Y-%m") != "2026-10":
        raise ValueError("raw endpoint must be 2026-10")
    if raw["ssn"].isna().any():
        raise ValueError("raw SSN contains missing values")
    context = pd.read_csv(CONTEXT)
    augmented = augment_context(context, raw)
    return augmented, raw


def fit_r1b(context: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    prediction_rows = []
    model_details = {}
    for variant, features in VARIANTS.items():
        for target_cycle in TARGET_CYCLES:
            prediction, train, test = fit_predict(
                context,
                target_cycle,
                features,
            )
            train.to_csv(
                OUT / "r1b" / f"{variant}_SC{target_cycle}_train.csv",
                index=False,
            )
            test[["cycle", "origin_date", *features]].to_csv(
                OUT / "r1b" / f"{variant}_SC{target_cycle}_features.csv",
                index=False,
            )
            true_value = test["target_peak_raw"].iloc[0]
            prediction_rows.append(
                {
                    "variant": variant,
                    "target_cycle": target_cycle,
                    "context_cycle": target_cycle - 1,
                    "origin_date": pd.Timestamp(test["origin_date"].iloc[0]).strftime(
                        "%Y-%m"
                    ),
                    "n_train": len(train),
                    "latest_train_target_date": pd.Timestamp(
                        train["target_peak_date"].max()
                    ).strftime("%Y-%m"),
                    "predicted_peak_raw": prediction,
                    "true_peak_raw": float(true_value)
                    if pd.notna(true_value)
                    else np.nan,
                    "absolute_error": abs(prediction - float(true_value))
                    if pd.notna(true_value)
                    else np.nan,
                }
            )
        prediction, train, test = fit_predict(context, 26, features)
        model = make_model()
        model.fit(
            train[list(features)],
            train["target_peak_raw"].to_numpy(dtype=float),
        )
        model_details[variant] = {
            "features": list(features),
            "prediction_sc26": prediction,
            "train_rows": len(train),
            "train_cycles": [
                int(train["cycle"].min()),
                int(train["cycle"].max()),
            ],
            "latest_train_target_date": pd.Timestamp(
                train["target_peak_date"].max()
            ).strftime("%Y-%m"),
            "test_features": {
                feature: float(test[feature].iloc[0])
                for feature in features
            },
            "scaler_mean": model.named_steps["standardscaler"].mean_.tolist(),
            "scaler_scale": model.named_steps["standardscaler"].scale_.tolist(),
            "ridge_coef_standardized": model.named_steps["ridge"].coef_.tolist(),
            "ridge_intercept_raw": float(
                model.named_steps["ridge"].intercept_
            ),
        }
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(OUT / "r1b" / "r1b_AB_predictions.csv", index=False)
    return predictions, model_details


def target_blindness_checks(
    context: pd.DataFrame,
    predictions: pd.DataFrame,
) -> list[dict[str, object]]:
    checks = []
    for variant, features in VARIANTS.items():
        baseline = float(
            predictions.loc[
                (predictions["variant"] == variant)
                & (predictions["target_cycle"] == 26),
                "predicted_peak_raw",
            ].iloc[0]
        )
        for mode in ("mask", "perturb_zero", "perturb_high"):
            changed = context.copy()
            changed.loc[changed["cycle"] >= 25, "target_peak_raw"] = {
                "mask": np.nan,
                "perturb_zero": 0.0,
                "perturb_high": 1000.0,
            }[mode]
            value, _, _ = fit_predict(changed, 26, features)
            checks.append(
                {
                    "check": "target_blindness",
                    "variant": variant,
                    "mode": mode,
                    "baseline": baseline,
                    "candidate": value,
                    "difference": value - baseline,
                    "passed": bool(abs(value - baseline) <= 1e-10),
                }
            )
    return checks


def truncation_checks(
    context: pd.DataFrame,
    raw: pd.DataFrame,
    predictions: pd.DataFrame,
) -> list[dict[str, object]]:
    audit_path = ROOT / "scripts/audit_r1b_next_leakage.py"
    spec = importlib.util.spec_from_file_location("r1b_audit", audit_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(audit_path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    checks = []
    with tempfile.TemporaryDirectory(prefix="sc26-ab-truncation-") as temp:
        for target_cycle in TARGET_CYCLES:
            context_cycle = target_cycle - 1
            origin = pd.Timestamp(
                context.loc[
                    context["cycle"] == context_cycle, "origin_date"
                ].iloc[0]
            )
            truncated_raw = raw.loc[raw["date"] <= origin].copy()
            truncated_context = audit.build_context(
                truncated_raw,
                Path(temp) / f"SC{target_cycle}",
            )
            augmented = augment_context(truncated_context, truncated_raw)
            for variant, features in VARIANTS.items():
                value, _, _ = fit_predict(
                    augmented,
                    target_cycle,
                    features,
                )
                baseline = float(
                    predictions.loc[
                        (predictions["variant"] == variant)
                        & (predictions["target_cycle"] == target_cycle),
                        "predicted_peak_raw",
                    ].iloc[0]
                )
                checks.append(
                    {
                        "check": "truncation",
                        "variant": variant,
                        "target_cycle": target_cycle,
                        "origin": origin.strftime("%Y-%m"),
                        "baseline": baseline,
                        "candidate": value,
                        "difference": value - baseline,
                        "passed": bool(abs(value - baseline) <= 1e-10),
                    }
                )
    return checks


def load_v0() -> dict[int, pd.DataFrame]:
    curves = {}
    for seed in SEEDS:
        path = OUT / "v0" / f"forecast_seed{seed}.csv"
        frame = pd.read_csv(path, parse_dates=["date"])
        vals = frame["pred"].to_numpy(dtype=float)
        if len(frame) != HORIZON or not np.isfinite(vals).all() or vals.min() < 0:
            raise RuntimeError(f"invalid V0 forecast: {path}")
        curves[seed] = frame
    return curves


def build_curves(
    v0: dict[int, pd.DataFrame],
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail_rows = []
    curve_frames = []
    target_map = {
        variant: float(
            predictions.loc[
                (predictions["variant"] == variant)
                & (predictions["target_cycle"] == 26),
                "predicted_peak_raw",
            ].iloc[0]
        )
        for variant in VARIANTS
    }
    for seed, source in v0.items():
        dates = source["date"].reset_index(drop=True)
        v0_values = source["pred"].to_numpy(dtype=float)
        v0_peak = int(np.argmax(v0_values))
        blocks = pd.read_csv(OUT / "v0" / f"aux_blocks_seed{seed}.csv")
        event_center = int(
            np.clip(
                round(float(blocks["months_to_next_peak"].iloc[0])) - 1,
                R1A_HALF_WIDTH,
                len(v0_values) - R1A_HALF_WIDTH - 1,
            )
        )
        gate_active = bool(event_center > v0_peak)
        scenarios = {"V0": v0_values.copy()}
        for variant in VARIANTS:
            target = target_map[variant]
            if gate_active:
                gated, _ = calibrate_peak(
                    v0_values,
                    raised_cosine_kernel(
                        len(v0_values), event_center, R1A_HALF_WIDTH
                    ),
                    target,
                )
            else:
                gated = v0_values.copy()
            free, _ = calibrate_peak(
                v0_values,
                raised_cosine_kernel(
                    len(v0_values), v0_peak, R1A_HALF_WIDTH
                ),
                target,
            )
            scenarios[f"{variant}_gated"] = gated
            scenarios[f"{variant}_free"] = free
        for method, values in scenarios.items():
            if values.min() < -1e-9 or not np.isfinite(values).all():
                raise RuntimeError(f"{method}/seed{seed}: invalid curve")
            extrema = raw_extrema(dates, values)
            method_gate_active = (
                gate_active if method.endswith("gated") else False
            )
            detail_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "gate_active": method_gate_active,
                    "event_center_index": event_center,
                    "v0_peak_index": v0_peak,
                    **extrema,
                }
            )
            frame = pd.DataFrame(
                {
                    "date": dates,
                    "pred": values,
                    "v0_pred": v0_values,
                    "method": method,
                    "seed": seed,
                    "gate_active": method_gate_active,
                }
            )
            frame.to_csv(
                OUT / "curves" / f"{method}_seed{seed}.csv",
                index=False,
            )
            curve_frames.append(frame)
    detail = pd.DataFrame(detail_rows)
    summary_rows = []
    for method, group in detail.groupby("method"):
        summary_rows.append(
            {
                "method": method,
                "trough_date_median": median_month(group["trough_date"]),
                "trough_value_median": float(group["trough_value"].median()),
                "trough_value_min": float(group["trough_value"].min()),
                "trough_value_max": float(group["trough_value"].max()),
                "peak_date_median": median_month(group["peak_date"]),
                "peak_value_median": float(group["peak_value"].median()),
                "peak_value_min": float(group["peak_value"].min()),
                "peak_value_max": float(group["peak_value"].max()),
                "gate_active_seeds": int(group["gate_active"].sum()),
                "seeds": int(group["seed"].nunique()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    detail.to_csv(OUT / "curves" / "curve_detail.csv", index=False)
    summary.to_csv(OUT / "curves" / "curve_summary.csv", index=False)
    return pd.concat(curve_frames, ignore_index=True), summary


def plot_curves(raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    colors = {
        "V0": "#4C78A8",
        "A_gated": "#238B45",
        "A_free": "#66A61E",
        "B_gated": "#B2182B",
        "B_free": "#E67E22",
    }
    styles = {
        "V0": ":",
        "A_gated": "-",
        "A_free": "--",
        "B_gated": "-",
        "B_free": "--",
    }
    labels = {
        "V0": "V0 retrained",
        "A_gated": "A: smooth-decline Ridge gated",
        "A_free": "A: smooth-decline Ridge free",
        "B_gated": "B: raw-decline Ridge gated",
        "B_free": "B: raw-decline Ridge free",
    }
    fig = plt.figure(figsize=(13, 9.5), dpi=220)
    ax = fig.add_axes([0.08, 0.31, 0.89, 0.59])
    observed = raw[raw["date"] >= pd.Timestamp("2014-01-01")]
    ax.plot(
        observed["date"],
        observed["ssn"],
        color="black",
        lw=1.4,
        label="Observed raw",
        zorder=10,
    )
    for method in ("V0", "A_gated", "A_free", "B_gated", "B_free"):
        frames = [
            pd.read_csv(
                OUT / "curves" / f"{method}_seed{seed}.csv",
                parse_dates=["date"],
            )["pred"]
            for seed in SEEDS
        ]
        values = np.vstack([frame.to_numpy(dtype=float) for frame in frames])
        dates = pd.read_csv(
            OUT / "curves" / f"{method}_seed{SEEDS[0]}.csv",
            parse_dates=["date"],
        )["date"]
        median = np.median(values, axis=0)
        ax.fill_between(
            dates,
            np.min(values, axis=0),
            np.max(values, axis=0),
            color=colors[method],
            alpha=0.08,
            linewidth=0,
        )
        ax.plot(
            dates,
            median,
            color=colors[method],
            ls=styles[method],
            lw=2.2 if method.endswith("gated") else 1.5,
            label=labels[method],
        )
        record = summary[summary["method"] == method].iloc[0]
        ax.scatter(
            pd.Timestamp(f"{record['peak_date_median']}-01"),
            record["peak_value_median"],
            color=colors[method],
            s=38,
            zorder=11,
        )
        ax.scatter(
            pd.Timestamp(f"{record['trough_date_median']}-01"),
            record["trough_value_median"],
            color=colors[method],
            marker="v",
            s=30,
            zorder=11,
        )
    ax.axvline(
        pd.Timestamp("2026-10-01"),
        color="black",
        lw=0.8,
        ls="--",
        alpha=0.45,
    )
    ax.set_xlim(pd.Timestamp("2014-01-01"), pd.Timestamp("2042-01-01"))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Monthly raw SSN")
    ax.set_xlabel("Year")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_title(
        "SC26 raw forecast: A/B retrain from origin 2026-10",
        loc="left",
        fontsize=14,
        fontweight="bold",
    )

    table_ax = fig.add_axes([0.08, 0.04, 0.89, 0.20])
    table_ax.axis("off")
    headers = ("Method", "Peak date / SSN", "Peak seed range", "Trough date / SSN")
    for x, heading in zip((0.0, 0.34, 0.58, 0.79), headers):
        table_ax.text(x, 0.95, heading, fontsize=9, fontweight="bold", va="top")
    for row_index, method in enumerate(
        ("V0", "A_gated", "A_free", "B_gated", "B_free")
    ):
        record = summary[summary["method"] == method].iloc[0]
        y = 0.78 - row_index * 0.16
        table_ax.plot(
            [0.0, 0.07],
            [y, y],
            color=colors[method],
            ls=styles[method],
            lw=3,
        )
        table_ax.text(0.09, y, labels[method], fontsize=8, va="center")
        table_ax.text(
            0.34,
            y,
            f"{record['peak_date_median']} / {record['peak_value_median']:.2f}",
            fontsize=8,
            va="center",
        )
        table_ax.text(
            0.58,
            y,
            f"{record['peak_value_min']:.2f}–{record['peak_value_max']:.2f}",
            fontsize=8,
            va="center",
        )
        table_ax.text(
            0.79,
            y,
            f"{record['trough_date_median']} / {record['trough_value_median']:.2f}",
            fontsize=8,
            va="center",
        )
    fig.text(
        0.01,
        0.008,
        "A uses the original smooth-based decline feature. B uses a raw-only decline feature. "
        "Peaks and troughs are direct raw monthly extrema; no smoothing is applied.",
        fontsize=7,
        color="#555555",
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(
            OUT / "figures" / f"SC26_AB_raw_forecast{suffix}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def plot_curves_v2(raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    colors = {
        "V0": "#35618F",
        "A_gated": "#238B45",
        "A_free": "#85B66F",
        "B_gated": "#B23A48",
        "B_free": "#D88C51",
    }
    styles = {
        "V0": "-",
        "A_gated": "-",
        "A_free": "--",
        "B_gated": "-",
        "B_free": "--",
    }
    labels = {
        "V0": "V0 retrained",
        "A_gated": "A gated",
        "A_free": "A free target",
        "B_gated": "B gated",
        "B_free": "B free target",
    }
    fig, axes = plt.subplot_mosaic(
        [["full", "zoom"], ["table", "table"]],
        figsize=(14, 10),
        dpi=180,
        gridspec_kw={"height_ratios": (1.5, 0.85)},
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.985,
        top=0.91,
        bottom=0.07,
        wspace=0.17,
        hspace=0.30,
    )
    ax = axes["full"]
    observed = raw[raw["date"] >= pd.Timestamp("2014-01-01")]
    ax.plot(
        observed["date"],
        observed["ssn"],
        color="black",
        lw=1.35,
        label="Observed raw",
        zorder=10,
    )
    for method in ("V0", "A_gated", "A_free", "B_gated", "B_free"):
        frames = [
            pd.read_csv(
                OUT / "curves" / f"{method}_seed{seed}.csv",
                parse_dates=["date"],
            )
            for seed in SEEDS
        ]
        values = np.vstack(
            [frame["pred"].to_numpy(dtype=float) for frame in frames]
        )
        dates = frames[0]["date"].reset_index(drop=True)
        median = np.median(values, axis=0)
        if method.endswith("gated"):
            ax.fill_between(
                dates,
                np.min(values, axis=0),
                np.max(values, axis=0),
                color=colors[method],
                alpha=0.08,
                linewidth=0,
            )
        ax.plot(
            dates,
            median,
            color=colors[method],
            ls=styles[method],
            lw=2.4 if method.endswith("gated") else 1.5,
            label=labels[method],
        )
    ax.axvline(
        pd.Timestamp("2026-10-01"),
        color="#333333",
        lw=0.9,
        ls="--",
        alpha=0.55,
    )
    ax.set_xlim(pd.Timestamp("2014-01-01"), pd.Timestamp("2042-01-01"))
    ax.set_ylim(0, 230)
    ax.set_ylabel("Monthly raw SSN")
    ax.set_xlabel("Year")
    ax.grid(axis="y", color="#E2E2E2", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_title(
        "A. Full raw forecast: five-seed medians",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )

    zoom = axes["zoom"]
    zoom_start = pd.Timestamp("2031-01-01")
    zoom_end = pd.Timestamp("2039-01-01")
    observed_zoom = observed[observed["date"].between(zoom_start, zoom_end)]
    zoom.plot(
        observed_zoom["date"],
        observed_zoom["ssn"],
        color="black",
        lw=1.2,
        label="Observed raw",
        zorder=10,
    )
    active_seed = 2023
    active_frames = {}
    for method in ("V0", "A_gated", "B_gated"):
        frame = pd.read_csv(
            OUT / "curves" / f"{method}_seed{active_seed}.csv",
            parse_dates=["date"],
        )
        active_frames[method] = frame
        zoom.plot(
            frame["date"],
            frame["pred"],
            color=colors[method],
            ls=styles[method],
            lw=2.2,
            label=f"{labels[method]} (seed {active_seed})",
        )
    detail = pd.read_csv(OUT / "curves" / "curve_detail.csv")
    active_detail = detail[
        (detail["seed"] == active_seed)
        & (detail["method"] == "A_gated")
    ].iloc[0]
    center = int(active_detail["event_center_index"])
    active_dates = active_frames["V0"]["date"].reset_index(drop=True)
    support_start = active_dates.iloc[max(0, center - R1A_HALF_WIDTH)]
    support_end = active_dates.iloc[
        min(len(active_dates) - 1, center + R1A_HALF_WIDTH)
    ]
    zoom.axvspan(
        support_start,
        support_end,
        color="#777777",
        alpha=0.09,
        linewidth=0,
        label="R1A support: about ±24 months",
    )
    zoom.axvline(
        active_dates.iloc[center],
        color="#444444",
        lw=1.0,
        ls="--",
        alpha=0.75,
        label="event-head center",
    )
    for method in ("A_gated", "B_gated"):
        target = float(
            summary.loc[summary["method"] == method, "peak_value_max"].iloc[0]
        )
        zoom.axhline(
            target,
            color=colors[method],
            lw=1.0,
            ls=":",
            alpha=0.8,
        )
    zoom.set_xlim(zoom_start, zoom_end)
    zoom.set_ylim(0, 235)
    zoom.set_ylabel("Monthly raw SSN")
    zoom.set_xlabel("Year")
    zoom.grid(axis="y", color="#E2E2E2", lw=0.5)
    zoom.spines["top"].set_visible(False)
    zoom.spines["right"].set_visible(False)
    zoom.xaxis.set_major_locator(mdates.YearLocator(2))
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    zoom.legend(frameon=False, fontsize=7.2, loc="upper left")
    zoom.set_title(
        "B. Active seed 2023: R1A changes a 49-month support",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )

    table_ax = axes["table"]
    table_ax.axis("off")
    table_ax.set_xlim(0, 1)
    table_ax.set_ylim(0, 1)
    headers = (
        "Method",
        "Applied",
        "Peak date / SSN",
        "Peak seed range",
        "Trough date / SSN",
    )
    for x, heading in zip((0.01, 0.19, 0.38, 0.61, 0.81), headers):
        table_ax.text(
            x,
            0.94,
            heading,
            fontsize=9,
            fontweight="bold",
            va="top",
        )
    for row_index, method in enumerate(
        ("V0", "A_gated", "A_free", "B_gated", "B_free")
    ):
        record = summary[summary["method"] == method].iloc[0]
        y = 0.76 - row_index * 0.15
        table_ax.plot(
            [0.01, 0.07],
            [y, y],
            color=colors[method],
            ls=styles[method],
            lw=3,
        )
        table_ax.text(0.09, y, labels[method], fontsize=8.2, va="center")
        if method == "V0":
            applied = "baseline"
        elif method.endswith("gated"):
            applied = f"{int(record['gate_active_seeds'])}/5"
        else:
            applied = "5/5"
        table_ax.text(0.19, y, applied, fontsize=8, va="center")
        table_ax.text(
            0.38,
            y,
            f"{record['peak_date_median']} / {record['peak_value_median']:.2f}",
            fontsize=8,
            va="center",
        )
        table_ax.text(
            0.61,
            y,
            f"{record['peak_value_min']:.2f}–{record['peak_value_max']:.2f}",
            fontsize=8,
            va="center",
        )
        table_ax.text(
            0.81,
            y,
            f"{record['trough_date_median']} / {record['trough_value_median']:.2f}",
            fontsize=8,
            va="center",
        )
    fig.text(
        0.015,
        0.012,
        "A uses one smooth-based R1B input feature; B uses raw-based inputs. "
        "Both outputs are raw monthly curves. R1A adds a smooth bump over its support, "
        "so the peak and nearby shoulders change together. No output smoothing is applied.",
        fontsize=7.4,
        color="#555555",
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(
            OUT / "figures" / f"SC26_AB_raw_forecast{suffix}",
            dpi=220,
            bbox_inches=None,
            facecolor="white",
        )
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("r1b", "curves", "figures"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    context, raw = prepare_context()
    predictions, model_details = fit_r1b(context)
    leakage_checks = target_blindness_checks(context, predictions)
    truncations = truncation_checks(context, raw, predictions)
    if not all(check["passed"] for check in leakage_checks + truncations):
        raise RuntimeError("target blindness or truncation check failed")
    v0 = load_v0()
    _, summary = build_curves(v0, predictions)
    plot_curves_v2(raw, summary)
    audit = {
        "status": "PASS",
        "experiment_id": "B26M-SC26-AB",
        "date": "2026-12-02",
        "origin": "2026-10",
        "seeds": list(SEEDS),
        "variant_definition": {
            key: list(value) for key, value in VARIANTS.items()
        },
        "v0_runs": len(v0),
        "v0_configs": len(list((OUT / "configs").glob("*.json"))),
        "v0_checkpoints": len(
            [path for path in (OUT / "checkpoints").glob("*") if path.is_dir()]
        ),
        "forecast_rows_per_curve": HORIZON,
        "raw_extrema_smoothing": "none",
        "future_truth_available": False,
        "target_blindness_checks": leakage_checks,
        "truncation_checks": truncations,
        "model_details": model_details,
        "inputs": {
            "data": str(DATA.relative_to(ROOT)),
            "data_sha256": sha256(DATA),
            "context": str(CONTEXT.relative_to(ROOT)),
            "context_sha256": sha256(CONTEXT),
        },
        "predictions": predictions.to_dict(orient="records"),
        "curve_summary": summary.to_dict(orient="records"),
    }
    if (
        audit["v0_configs"] != len(SEEDS)
        or audit["v0_checkpoints"] != len(SEEDS)
    ):
        raise RuntimeError("V0 config/checkpoint count mismatch")
    (OUT / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(predictions.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
