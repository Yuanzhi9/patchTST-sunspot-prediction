"""Assemble and plot the PR24 V0 base/all4 future and SC24 holdout candidates."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FUTURE = ROOT / "analysis/pr24_multitask_future_v0_candidates"
HOLDOUT = ROOT / "analysis/pr24_multitask_v0_chrono"
OUT = ROOT / "analysis/pr24_multitask_v0_future"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = {
    "raw": {
        "data": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
        "origin": "2026-10",
        "ylabel": "Monthly raw SSN",
    },
    "smooth13": {
        "data": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
        "origin": "2026-04",
        "ylabel": "13-month smoothed SSN",
    },
}
VARIANTS = {
    "base": {"label": "PR24 curve-only", "color": "#0072B2"},
    "all4": {"label": "PR24 four-aux", "color": "#D55E00"},
}


def configure_axis(ax: plt.Axes, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def load_future(track: str, variant: str) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    directory = FUTURE / f"{track}_{variant}"
    curves = {}
    for seed in SEEDS:
        path = directory / f"forecast_seed{seed}.csv"
        frame = pd.read_csv(path, parse_dates=["date"])
        frame = frame.loc[frame["mode"] == "clip0"].sort_values("date").reset_index(drop=True)
        if len(frame) != 168 or frame["pred"].isna().any() or (frame["pred"] < 0).any():
            raise RuntimeError(f"invalid forecast: {path}")
        curves[seed] = frame
    wide = curves[SEEDS[0]][["date", "horizon"]].copy()
    for seed in SEEDS:
        wide = wide.merge(
            curves[seed][["date", "pred"]].rename(columns={"pred": f"seed{seed}"}),
            on="date",
            how="inner",
        )
    values = wide[[f"seed{seed}" for seed in SEEDS]].to_numpy(dtype=float)
    band = pd.DataFrame(
        {
            "date": wide["date"],
            "horizon": wide["horizon"],
            "median": np.median(values, axis=1),
            "q10": np.quantile(values, 0.1, axis=1),
            "q90": np.quantile(values, 0.9, axis=1),
            "min": np.min(values, axis=1),
            "max": np.max(values, axis=1),
        }
    )
    band.to_csv(directory / "forecast_seed_band.csv", index=False)
    return band, curves


def median_month(values: pd.Series) -> pd.Timestamp:
    timestamps = pd.to_datetime(values + "-01")
    return pd.Timestamp(int(timestamps.astype("int64").median()))


def future_extrema(track: str, variant: str, curves: dict[int, pd.DataFrame]) -> pd.DataFrame:
    observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
    origin = observed["date"].iloc[-1]
    history = observed[observed["date"] >= origin - pd.DateOffset(months=180)][["date", "ssn"]]
    rows = []
    for seed, forecast in curves.items():
        combined = pd.concat(
            [
                history,
                forecast[["date", "pred"]].rename(columns={"pred": "ssn"}),
            ],
            ignore_index=True,
        )
        if track == "raw":
            combined["target_smooth"] = (
                combined["ssn"].rolling(13, center=True, min_periods=13).mean()
            )
        else:
            combined["target_smooth"] = combined["ssn"]
        origin_index = int(combined.index[combined["date"] == origin][0])
        trough_candidates = combined.iloc[origin_index + 1 : origin_index + 85].dropna(
            subset=["target_smooth"]
        )
        trough_index = int(trough_candidates["target_smooth"].idxmin())
        peak_candidates = combined.iloc[
            trough_index + 24 : min(origin_index + 169, len(combined))
        ].dropna(subset=["target_smooth"])
        peak_index = int(peak_candidates["target_smooth"].idxmax())
        rows.append(
            {
                "track": track,
                "variant": variant,
                "seed": seed,
                "origin_date": origin.strftime("%Y-%m"),
                "trough_date": combined.loc[trough_index, "date"].strftime("%Y-%m"),
                "trough_value": float(combined.loc[trough_index, "target_smooth"]),
                "peak_date": combined.loc[peak_index, "date"].strftime("%Y-%m"),
                "peak_value": float(combined.loc[peak_index, "target_smooth"]),
                "raw_peak_value": (
                    float(combined.loc[peak_index, "ssn"]) if track == "raw" else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def aggregate_extrema(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (track, variant), group in detail.groupby(["track", "variant"]):
        rows.append(
            {
                "track": track,
                "variant": variant,
                "origin_date": group["origin_date"].iloc[0],
                "trough_date_median": median_month(group["trough_date"]).strftime("%Y-%m"),
                "trough_value_median": float(group["trough_value"].median()),
                "trough_value_min": float(group["trough_value"].min()),
                "trough_value_max": float(group["trough_value"].max()),
                "peak_date_median": median_month(group["peak_date"]).strftime("%Y-%m"),
                "peak_value_median": float(group["peak_value"].median()),
                "peak_value_min": float(group["peak_value"].min()),
                "peak_value_max": float(group["peak_value"].max()),
                "raw_peak_value_median": float(group["raw_peak_value"].dropna().median()),
            }
        )
    return pd.DataFrame(rows)


def plot_future(
    track: str,
    bands: dict[str, pd.DataFrame],
    curves: dict[str, dict[int, pd.DataFrame]],
    aggregate: pd.DataFrame,
) -> None:
    observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
    origin = observed["date"].iloc[-1]
    recent = observed[observed["date"] >= origin - pd.DateOffset(years=15)]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.plot(recent["date"], recent["ssn"], color="black", lw=1.25, label="Observed")
    for variant, band in bands.items():
        color = VARIANTS[variant]["color"]
        for seed, curve in curves[variant].items():
            ax.plot(curve["date"], curve["pred"], color=color, lw=0.45, alpha=0.22)
        ax.fill_between(
            band["date"],
            band["q10"],
            band["q90"],
            color=color,
            alpha=0.12,
            linewidth=0,
            label=f"{VARIANTS[variant]['label']} 10–90% seed range",
        )
        ax.plot(
            band["date"],
            band["median"],
            color=color,
            lw=1.8,
            label=f"{VARIANTS[variant]['label']} median",
        )
        row = aggregate[(aggregate["track"] == track) & (aggregate["variant"] == variant)].iloc[0]
        peak_date = pd.Timestamp(f"{row['peak_date_median']}-01")
        peak_value = float(row["peak_value_median"])
        ax.scatter(peak_date, peak_value, color=color, s=28, zorder=6)
        ax.annotate(
            f"{variant}: {peak_date:%Y-%m}, {peak_value:.1f}",
            (peak_date, peak_value),
            xytext=(5, 7) if variant == "base" else (5, -13),
            textcoords="offset points",
            fontsize=7,
            color=color,
        )
    configure_axis(ax, TRACKS[track]["ylabel"])
    ax.set_title(
        f"PR24 V0 real future forecast — {track} target | origin {TRACKS[track]['origin']}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=1)
    fig.text(
        0.01,
        0.01,
        "Recursive block24, clip0. Base and all4 are co-equal candidates; no default configuration selected.",
        fontsize=7,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save_figure(fig, OUT / f"forecast_real_{track}_origin{TRACKS[track]['origin']}_base_vs_all4")


def load_holdout(track: str, variant: str, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    truth = None
    for seed in SEEDS:
        path = (
            HOLDOUT
            / track
            / "TSC24"
            / f"{variant}_seed{seed}"
            / f"p24_{method}_curve.csv"
        )
        frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if len(frame) != 132:
            raise RuntimeError(f"invalid holdout curve: {path}")
        current_truth = frame[["date", "true"]]
        if truth is None:
            truth = current_truth
        elif not np.allclose(current_truth["true"], truth["true"]):
            raise RuntimeError(f"truth mismatch: {path}")
        frames.append(frame[["date", "pred"]].rename(columns={"pred": f"seed{seed}"}))
    wide = frames[0]
    for frame in frames[1:]:
        wide = wide.merge(frame, on="date", how="inner")
    values = wide[[f"seed{seed}" for seed in SEEDS]].to_numpy(dtype=float)
    band = pd.DataFrame(
        {
            "date": wide["date"],
            "median": np.median(values, axis=1),
            "low": np.min(values, axis=1),
            "high": np.max(values, axis=1),
        }
    )
    return band, truth


def plot_holdout(track: str, method: str) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    truth = None
    for variant in VARIANTS:
        band, current_truth = load_holdout(track, variant, method)
        truth = current_truth if truth is None else truth
        color = VARIANTS[variant]["color"]
        mae = float(np.mean(np.abs(band["median"] - truth["true"])))
        ax.fill_between(
            band["date"],
            band["low"],
            band["high"],
            color=color,
            alpha=0.12,
            linewidth=0,
            label=f"{VARIANTS[variant]['label']} seed range",
        )
        ax.plot(
            band["date"],
            band["median"],
            color=color,
            lw=1.7,
            label=f"{VARIANTS[variant]['label']} median (MAE {mae:.2f})",
        )
    ax.plot(truth["date"], truth["true"], color="black", lw=1.4, label="Observed SC24")
    configure_axis(ax, TRACKS[track]["ylabel"])
    method_label = "recursive block24" if method == "recursive" else "observed update"
    ax.set_title(
        f"SC24 chronological holdout — {track} | {method_label}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.text(
        0.01,
        0.01,
        "Train ends 2008-12; test is 2009-01–2019-12. Curves are unclipped model outputs.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save_figure(fig, OUT / f"holdout_SC24_{track}_{method}_base_vs_all4")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detail_rows = []
    bands = {}
    curves = {}
    for track in TRACKS:
        bands[track] = {}
        curves[track] = {}
        for variant in VARIANTS:
            band, seed_curves = load_future(track, variant)
            bands[track][variant] = band
            curves[track][variant] = seed_curves
            detail_rows.append(future_extrema(track, variant, seed_curves))
    detail = pd.concat(detail_rows, ignore_index=True)
    aggregate = aggregate_extrema(detail)
    detail.to_csv(OUT / "future_extrema_by_seed.csv", index=False, na_rep="not_applicable")
    aggregate.to_csv(OUT / "future_extrema_aggregate.csv", index=False, na_rep="not_applicable")
    for track in TRACKS:
        plot_future(track, bands[track], curves[track], aggregate)
        for method in ("recursive", "update"):
            plot_holdout(track, method)
    payload = {
        "status": "PASS",
        "expected_forecasts": 20,
        "checked_forecasts": 20,
        "horizon_months": 168,
        "default_configuration": "not_selected",
        "candidates": ["raw/base", "raw/all4", "smooth13/base", "smooth13/all4"],
    }
    (OUT / "audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
