"""Assemble the completed two-stage real-future forecast."""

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
BASE = ROOT / "analysis/pr24_multitask_future_v0_candidates"
EVENT = ROOT / "analysis/pr24_event2stage_future/stage1_event_candidates"
OUT = ROOT / "analysis/pr24_event2stage_future"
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


def configure_axis(ax: plt.Axes, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def load_track(track: str) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], dict[int, dict]]:
    observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
    base_curves = {}
    events = {}
    for seed in SEEDS:
        path = BASE / f"{track}_base" / f"forecast_seed{seed}.csv"
        frame = pd.read_csv(path, parse_dates=["date"])
        frame = frame.loc[frame["mode"] == "clip0"].sort_values("date").reset_index(drop=True)
        if len(frame) != 168:
            raise RuntimeError(f"invalid base future: {path}")
        base_curves[seed] = frame
        event_path = EVENT / track / f"event_forecast_seed{seed}.csv"
        events[seed] = pd.read_csv(event_path).iloc[0].to_dict()
    return observed, base_curves, events


def event_correct(
    curve: np.ndarray,
    event: dict[str, float],
    base_trough_month: float,
    base_peak_month: float,
) -> tuple[np.ndarray, bool, bool]:
    positions = np.arange(1.0, curve.size + 1)
    result = curve.astype(float).copy()
    displacement = np.zeros_like(positions)
    peak_activated = False
    trough_activated = False
    peak_time = float(event["peak_time_months"])
    trough_time = float(event["trough_time_months"])
    peak_time_valid = (
        1.0 <= peak_time <= curve.size
        and abs(peak_time - base_peak_month) <= 6.0
    )
    trough_time_valid = (
        1.0 <= trough_time <= curve.size
        and abs(trough_time - base_trough_month) <= 8.0
    )
    if peak_time_valid:
        displacement += 0.75 * (peak_time - base_peak_month) * np.exp(
            -0.5 * ((positions - peak_time) / 6.0) ** 2
        )
        peak_activated = True
    if trough_time_valid:
        displacement += 0.75 * (trough_time - base_trough_month) * np.exp(
            -0.5 * ((positions - trough_time) / 6.0) ** 2
        )
        trough_activated = True
    if np.any(displacement):
        result = np.interp(
            positions - displacement,
            positions,
            result,
            left=float(result[0]),
            right=float(result[-1]),
        )
    for amplitude_key, time_key, shrink in (
        ("peak_amplitude", "peak_time_months", 0.25),
        ("trough_amplitude", "trough_time_months", 0.10),
    ):
        if amplitude_key == "peak_amplitude" and not peak_time_valid:
            continue
        if amplitude_key == "trough_amplitude" and not trough_time_valid:
            continue
        target_time = float(event[time_key])
        amplitude = float(event[amplitude_key])
        if not 1.0 <= target_time <= curve.size or not 0.0 <= amplitude <= 300.0:
            continue
        target_index = min(int(round(target_time)) - 1, curve.size - 1)
        difference = shrink * (amplitude - float(result[target_index]))
        result += difference * np.exp(
            -0.5 * ((positions - target_time) / 4.0) ** 2
        )
        if amplitude_key == "peak_amplitude":
            peak_activated = True
        else:
            trough_activated = True
    return np.clip(result, 0.0, None), peak_activated, trough_activated


def base_extrema(
    track: str,
    observed: pd.DataFrame,
    forecast: pd.DataFrame,
) -> tuple[float, float]:
    origin = observed["date"].iloc[-1]
    history = observed[observed["date"] >= origin - pd.DateOffset(months=180)][
        ["date", "ssn"]
    ]
    combined = pd.concat(
        [
            history,
            forecast[["date", "pred"]].rename(columns={"pred": "ssn"}),
        ],
        ignore_index=True,
    )
    if track == "raw":
        target = combined["ssn"].rolling(13, center=True, min_periods=13).mean()
    else:
        target = combined["ssn"]
    origin_index = int(combined.index[combined["date"] == origin][0])
    trough_candidates = target.iloc[origin_index + 1 : origin_index + 85].dropna()
    trough_index = int(trough_candidates.idxmin())
    peak_candidates = target.iloc[
        trough_index + 24 : min(origin_index + 169, len(combined))
    ].dropna()
    peak_index = int(peak_candidates.idxmax())
    return (
        float(trough_index - origin_index),
        float(peak_index - origin_index),
    )


def corrected_extrema(
    track: str,
    observed: pd.DataFrame,
    curve: np.ndarray,
    forecast: pd.DataFrame,
) -> dict[str, object]:
    origin = observed["date"].iloc[-1]
    history = observed[observed["date"] >= origin - pd.DateOffset(months=180)][
        ["date", "ssn"]
    ]
    combined = pd.concat(
        [
            history,
            forecast[["date"]].assign(ssn=curve),
        ],
        ignore_index=True,
    )
    if track == "raw":
        target = combined["ssn"].rolling(13, center=True, min_periods=13).mean()
    else:
        target = combined["ssn"]
    origin_index = int(combined.index[combined["date"] == origin][0])
    trough_candidates = target.iloc[origin_index + 1 : origin_index + 85].dropna()
    trough_index = int(trough_candidates.idxmin())
    peak_candidates = target.iloc[
        trough_index + 24 : min(origin_index + 169, len(combined))
    ].dropna()
    peak_index = int(peak_candidates.idxmax())
    return {
        "trough_date": combined.loc[trough_index, "date"].strftime("%Y-%m"),
        "trough_value": float(target.loc[trough_index]),
        "peak_date": combined.loc[peak_index, "date"].strftime("%Y-%m"),
        "peak_value": float(target.loc[peak_index]),
    }


def median_month(values: pd.Series) -> str:
    stamps = pd.to_datetime(values + "-01")
    return pd.Timestamp(int(stamps.astype("int64").median())).strftime("%Y-%m")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detail_rows = []
    bands = {}
    corrected_curves = {}
    for track in TRACKS:
        observed, base_curves, events = load_track(track)
        track_rows = []
        corrected_curves[track] = {}
        for seed in SEEDS:
            base = base_curves[seed]
            trough_month, peak_month = base_extrema(track, observed, base)
            corrected, peak_activated, trough_activated = event_correct(
                base["pred"].to_numpy(dtype=float),
                events[seed],
                trough_month,
                peak_month,
            )
            corrected_curves[track][seed] = corrected
            base_info = corrected_extrema(track, observed, base["pred"].to_numpy(), base)
            corrected_info = corrected_extrema(track, observed, corrected, base)
            detail_rows.append(
                {
                    "track": track,
                    "seed": seed,
                    "origin": TRACKS[track]["origin"],
                    "predicted_peak_time_months": events[seed]["peak_time_months"],
                    "predicted_peak_amplitude": events[seed]["peak_amplitude"],
                    "predicted_trough_time_months": events[seed]["trough_time_months"],
                    "predicted_trough_amplitude": events[seed]["trough_amplitude"],
                    "peak_activated": peak_activated,
                    "trough_activated": trough_activated,
                    "activated": peak_activated or trough_activated,
                    "base_trough_date": base_info["trough_date"],
                    "base_trough_value": base_info["trough_value"],
                    "base_peak_date": base_info["peak_date"],
                    "base_peak_value": base_info["peak_value"],
                    "corrected_trough_date": corrected_info["trough_date"],
                    "corrected_trough_value": corrected_info["trough_value"],
                    "corrected_peak_date": corrected_info["peak_date"],
                    "corrected_peak_value": corrected_info["peak_value"],
                }
            )
        values = np.stack([corrected_curves[track][seed] for seed in SEEDS])
        base_values = np.stack(
            [base_curves[seed]["pred"].to_numpy(dtype=float) for seed in SEEDS]
        )
        dates = base_curves[SEEDS[0]]["date"].reset_index(drop=True)
        band = pd.DataFrame(
            {
                "date": dates,
                "base_median": np.median(base_values, axis=0),
                "base_q10": np.quantile(base_values, 0.1, axis=0),
                "base_q90": np.quantile(base_values, 0.9, axis=0),
                "corrected_median": np.median(values, axis=0),
                "corrected_q10": np.quantile(values, 0.1, axis=0),
                "corrected_q90": np.quantile(values, 0.9, axis=0),
            }
        )
        band.to_csv(OUT / f"{track}_future_seed_band.csv", index=False)
        bands[track] = band

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(OUT / "future_by_seed.csv", index=False)
    aggregate_rows = []
    for track, group in detail.groupby("track"):
        aggregate_rows.append(
            {
                "track": track,
                "origin": group["origin"].iloc[0],
                "peak_activation_rate": float(group["peak_activated"].mean()),
                "trough_activation_rate": float(group["trough_activated"].mean()),
                "activation_rate": float(group["activated"].mean()),
                "base_trough_date_median": median_month(group["base_trough_date"]),
                "base_trough_value_median": float(group["base_trough_value"].median()),
                "base_peak_date_median": median_month(group["base_peak_date"]),
                "base_peak_value_median": float(group["base_peak_value"].median()),
                "corrected_trough_date_median": median_month(
                    group["corrected_trough_date"]
                ),
                "corrected_trough_value_median": float(
                    group["corrected_trough_value"].median()
                ),
                "corrected_peak_date_median": median_month(
                    group["corrected_peak_date"]
                ),
                "corrected_peak_value_median": float(
                    group["corrected_peak_value"].median()
                ),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(OUT / "future_extrema_aggregate.csv", index=False)

    for track, band in bands.items():
        observed = pd.read_csv(TRACKS[track]["data"], parse_dates=["date"]).sort_values("date")
        origin = observed["date"].iloc[-1]
        recent = observed[observed["date"] >= origin - pd.DateOffset(years=15)]
        row = aggregate.loc[aggregate["track"] == track].iloc[0]
        fig, ax = plt.subplots(figsize=(10.2, 5.3))
        ax.plot(recent["date"], recent["ssn"], color="black", lw=1.3, label="Observed")
        ax.fill_between(
            band["date"],
            band["base_q10"],
            band["base_q90"],
            color="#0072B2",
            alpha=0.10,
            linewidth=0,
            label="PR24 base 10-90% seed range",
        )
        ax.plot(band["date"], band["base_median"], color="#0072B2", lw=1.6, label="PR24 base median")
        ax.fill_between(
            band["date"],
            band["corrected_q10"],
            band["corrected_q90"],
            color="#D55E00",
            alpha=0.12,
            linewidth=0,
            label="Two-stage 10-90% seed range",
        )
        ax.plot(
            band["date"],
            band["corrected_median"],
            color="#D55E00",
            lw=1.7,
            label="Two-stage corrected median",
        )
        base_trough = (
            pd.Timestamp(f"{row['base_trough_date_median']}-01"),
            float(row["base_trough_value_median"]),
        )
        corrected_trough = (
            pd.Timestamp(f"{row['corrected_trough_date_median']}-01"),
            float(row["corrected_trough_value_median"]),
        )
        if (
            base_trough[0] == corrected_trough[0]
            and abs(base_trough[1] - corrected_trough[1]) < 0.05
        ):
            ax.scatter(*corrected_trough, color="#009E73", s=38, zorder=8)
            ax.annotate(
                f"Trough: {corrected_trough[0]:%Y-%m}, {corrected_trough[1]:.1f}\n"
                "(base = two-stage)",
                corrected_trough,
                xytext=(-24, 34),
                textcoords="offset points",
                fontsize=7.2,
                color="#009E73",
                ha="right",
                arrowprops={"arrowstyle": "-", "color": "#009E73", "lw": 0.7},
            )
        else:
            for label_name, point, color, offset in (
                ("Base trough", base_trough, "#0072B2", (-28, -26)),
                ("Two-stage trough", corrected_trough, "#D55E00", (12, -26)),
            ):
                ax.scatter(*point, color=color, s=34, zorder=8)
                ax.annotate(
                    f"{label_name}: {point[0]:%Y-%m}, {point[1]:.1f}",
                    point,
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=7.2,
                    color=color,
                    ha="right" if offset[0] < 0 else "left",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7},
                )
        for label_name, date_column, value_column, color, offset in (
            (
                "Base peak",
                "base_peak_date_median",
                "base_peak_value_median",
                "#0072B2",
                (-48, -22),
            ),
            (
                "Two-stage peak",
                "corrected_peak_date_median",
                "corrected_peak_value_median",
                "#D55E00",
                (14, 17),
            ),
        ):
            point = (
                pd.Timestamp(f"{row[date_column]}-01"),
                float(row[value_column]),
            )
            ax.scatter(*point, color=color, s=36, zorder=8)
            ax.annotate(
                f"{label_name}: {point[0]:%Y-%m}, {point[1]:.1f}",
                point,
                xytext=offset,
                textcoords="offset points",
                fontsize=7.2,
                color=color,
                ha="right" if offset[0] < 0 else "left",
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7},
            )
        configure_axis(ax, TRACKS[track]["ylabel"])
        ax.set_title(
            f"Two-stage real future | {track} | origin {TRACKS[track]['origin']}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        fig.legend(
            frameon=False,
            fontsize=6.8,
            ncol=3,
            loc="upper right",
            bbox_to_anchor=(0.98, 0.965),
            borderaxespad=0,
        )
        fig.text(
            0.01,
            0.01,
            "Five-seed median and 10-90% range; no future truth is available.",
            fontsize=6.5,
            color="#555555",
        )
        fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.10)
        save_figure(fig, OUT / f"real_future_two_stage_{track}_origin{TRACKS[track]['origin']}")

    print(detail.to_string(index=False))
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
