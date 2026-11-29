"""Assemble and plot PR24 V3 MLP-256 real-future forecasts."""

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
FUTURE = ROOT / "analysis/pr24_multitask_future_v3_mlp256_candidates"
V0_FUTURE = ROOT / "analysis/pr24_multitask_future_v0_candidates"
V0_OUT = ROOT / "analysis/pr24_multitask_v0_future"
OUT = ROOT / "analysis/pr24_multitask_v3_mlp256_future"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = {
    "raw": {
        "data": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
        "origin": "2026-10",
        "ylabel": "Monthly raw SSN",
        "label": "raw monthly mean",
    },
    "smooth13": {
        "data": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
        "origin": "2026-04",
        "ylabel": "13-month smoothed SSN",
        "label": "official 13-month smooth",
    },
}


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def configure_axis(ax: plt.Axes, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def load_seed_forecasts(track: str) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    directory = FUTURE / f"{track}_all4"
    curves = {}
    for seed in SEEDS:
        path = directory / f"forecast_seed{seed}.csv"
        frame = pd.read_csv(path, parse_dates=["date"])
        frame = frame.loc[frame["mode"] == "clip0"].sort_values("date").reset_index(drop=True)
        expected_start = pd.Timestamp(f"{TRACKS[track]['origin']}-01") + pd.DateOffset(months=1)
        if len(frame) != 168:
            raise RuntimeError(f"invalid forecast length: {path}")
        if frame["horizon"].tolist() != list(range(1, 169)):
            raise RuntimeError(f"invalid forecast horizon: {path}")
        if frame["date"].iloc[0] != expected_start:
            raise RuntimeError(f"invalid forecast origin: {path}")
        if frame["pred"].isna().any() or (frame["pred"] < 0).any():
            raise RuntimeError(f"invalid forecast values: {path}")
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


def future_extrema(
    track: str, curves: dict[int, pd.DataFrame]
) -> pd.DataFrame:
    observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
    origin = observed["date"].iloc[-1]
    history = observed[observed["date"] >= origin - pd.DateOffset(months=180)][
        ["date", "ssn"]
    ]
    rows = []
    for seed, forecast in curves.items():
        combined = pd.concat(
            [history, forecast[["date", "pred"]].rename(columns={"pred": "ssn"})],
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
                "candidate": "V3_MLP256_all4",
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
    for track, group in detail.groupby("track"):
        rows.append(
            {
                "track": track,
                "candidate": "V3_MLP256_all4",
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
    band: pd.DataFrame,
    curves: dict[int, pd.DataFrame],
    aggregate: pd.DataFrame,
) -> None:
    observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
    origin = observed["date"].iloc[-1]
    recent = observed[observed["date"] >= origin - pd.DateOffset(years=15)]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.plot(recent["date"], recent["ssn"], color="black", lw=1.35, label="Observed")
    for curve in curves.values():
        ax.plot(curve["date"], curve["pred"], color="#D55E00", lw=0.45, alpha=0.22)
    ax.fill_between(
        band["date"],
        band["q10"],
        band["q90"],
        color="#D55E00",
        alpha=0.14,
        linewidth=0,
        label="V3 MLP-256 10-90% seed range",
    )
    ax.plot(
        band["date"],
        band["median"],
        color="#D55E00",
        lw=1.9,
        label="V3 MLP-256 median",
    )
    row = aggregate.loc[aggregate["track"] == track].iloc[0]
    for name, date_column, value_column, color in (
        ("trough", "trough_date_median", "trough_value_median", "#009E73"),
        ("peak", "peak_date_median", "peak_value_median", "#CC79A7"),
    ):
        date = pd.Timestamp(f"{row[date_column]}-01")
        value = float(row[value_column])
        ax.scatter(date, value, color=color, s=32, zorder=7)
        ax.annotate(
            f"{name}: {date:%Y-%m}, {value:.1f}",
            (date, value),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=7.5,
            color=color,
        )
    configure_axis(ax, TRACKS[track]["ylabel"])
    ax.set_title(
        f"PR24 V3 MLP-256 real future forecast - {TRACKS[track]['label']} | "
        f"origin {TRACKS[track]['origin']}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(
        frameon=False,
        fontsize=7.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        borderaxespad=0,
    )
    fig.text(
        0.01,
        0.01,
        "Recursive block24, clip0, five training seeds. The band is seed variability, "
        "not a calibrated probability interval.",
        fontsize=7,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save_figure(
        fig,
        OUT / f"real_future_{track}_V3_MLP256_origin{TRACKS[track]['origin']}",
    )


def plot_v0_comparison(track: str, band: pd.DataFrame) -> None:
    observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
    origin = observed["date"].iloc[-1]
    recent = observed[observed["date"] >= origin - pd.DateOffset(years=15)]
    v0_path = V0_FUTURE / f"{track}_all4/forecast_seed_band.csv"
    v0 = pd.read_csv(v0_path, parse_dates=["date"])
    v0_extrema = pd.read_csv(V0_OUT / "future_extrema_aggregate.csv")
    v0_extrema = v0_extrema.loc[
        (v0_extrema["track"] == track) & (v0_extrema["variant"] == "all4")
    ].iloc[0]
    v3_extrema = pd.read_csv(OUT / "future_extrema_aggregate.csv")
    v3_extrema = v3_extrema.loc[v3_extrema["track"] == track].iloc[0]
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.plot(recent["date"], recent["ssn"], color="black", lw=1.35, label="Observed")
    ax.plot(v0["date"], v0["median"], color="#0072B2", lw=1.8, label="V0 linear all4 median")
    ax.plot(
        band["date"],
        band["median"],
        color="#D55E00",
        lw=1.8,
        label="V3 MLP-256 all4 median",
    )
    y_values = np.concatenate(
        [
            recent["ssn"].to_numpy(dtype=float),
            v0["median"].to_numpy(dtype=float),
            band["median"].to_numpy(dtype=float),
        ]
    )
    ax.set_ylim(
        min(-5.0, float(np.nanmin(y_values)) - 5.0),
        float(np.nanmax(y_values)) * 1.15,
    )
    annotations = (
        (
            "V0",
            v0_extrema,
            "#0072B2",
            {"trough": (-32, 22), "peak": (12, 10)},
        ),
        (
            "V3",
            v3_extrema,
            "#D55E00",
            {"trough": (16, 30), "peak": (-12, 18)},
        ),
    )
    for label, row, color, offsets in annotations:
        for kind, date_column, value_column in (
            ("trough", "trough_date_median", "trough_value_median"),
            ("peak", "peak_date_median", "peak_value_median"),
        ):
            date = pd.Timestamp(f"{row[date_column]}-01")
            value = float(row[value_column])
            ax.scatter(date, value, color=color, s=32, zorder=7)
            ax.annotate(
                f"{label} {'T' if kind == 'trough' else 'P'}",
                (date, value),
                xytext=offsets[kind],
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=color,
                ha="left" if offsets[kind][0] >= 0 else "right",
            )
    configure_axis(ax, TRACKS[track]["ylabel"])
    ax.set_title(
        f"PR24 real future comparison - {TRACKS[track]['label']} | "
        f"origin {TRACKS[track]['origin']}",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(
        frameon=False,
        fontsize=7.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        borderaxespad=0,
    )
    extrema_summary = (
        "Five-seed median extrema\n"
        "          Trough                 Peak\n"
        f"V0   {v0_extrema['trough_date_median']} / "
        f"{float(v0_extrema['trough_value_median']):.1f}       "
        f"{v0_extrema['peak_date_median']} / "
        f"{float(v0_extrema['peak_value_median']):.1f}\n"
        f"V3   {v3_extrema['trough_date_median']} / "
        f"{float(v3_extrema['trough_value_median']):.1f}       "
        f"{v3_extrema['peak_date_median']} / "
        f"{float(v3_extrema['peak_value_median']):.1f}"
    )
    fig.text(
        0.5,
        0.022,
        extrema_summary,
        ha="center",
        va="bottom",
        fontsize=7.2,
        family="monospace",
    )
    fig.text(
        0.01,
        0.01,
        "Five-seed medians from separately trained models. Recursive block24, clip0.",
        fontsize=7,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    save_figure(
        fig,
        OUT
        / f"real_future_{track}_V3_MLP256_vs_V0_all4_origin{TRACKS[track]['origin']}",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bands = {}
    details = []
    for track in TRACKS:
        band, curves = load_seed_forecasts(track)
        bands[track] = band
        details.append(future_extrema(track, curves))
    detail = pd.concat(details, ignore_index=True)
    aggregate = aggregate_extrema(detail)
    detail.to_csv(OUT / "future_extrema_by_seed.csv", index=False, na_rep="not_applicable")
    aggregate.to_csv(
        OUT / "future_extrema_aggregate.csv", index=False, na_rep="not_applicable"
    )
    for track in TRACKS:
        plot_future(track, bands[track], load_seed_forecasts(track)[1], aggregate)
        plot_v0_comparison(track, bands[track])
    payload = {
        "status": "PASS",
        "expected_forecasts": 10,
        "checked_forecasts": 10,
        "horizon_months": 168,
        "candidate": "PR24 V3 all4 MLP-256",
        "seeds": list(SEEDS),
        "tracks": list(TRACKS),
    }
    (OUT / "assembly.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
