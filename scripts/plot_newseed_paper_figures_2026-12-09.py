"""Plot new-seed paper figures for the cycle-level seed-envelope gate."""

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
EVIDENCE = (
    ROOT
    / "analysis/GATE_SEED_STABILITY_2026-12-09/paper_newseed"
)
OUT = ROOT / "yubaocailiao/prototype_academic-newseed"
OBS_RAW = ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv"
OBS_SMOOTH = (
    ROOT
    / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv"
)
LITERATURE = (
    ROOT / "analysis/literature_comparison/literature_sc26_monthly_digitized.csv"
)

SEEDS = (2024, 2025, 2026, 2027, 2028)
TRACKS = ("raw", "smooth13")
MODELS = ("PR24 baseline", "V0 all4", "Fixed new gate")
MODEL_FOLDER = {
    "PR24 baseline": "baseline",
    "V0 all4": "v0",
    "Fixed new gate": "fixed",
}
COLORS = {
    "PR24 baseline": "#0072B2",
    "V0 all4": "#D55E00",
    "Fixed new gate": "#009E73",
    "observed": "#111111",
}
STYLES = {
    "PR24 baseline": (0, (5, 2)),
    "V0 all4": (0, (3, 1.5, 1, 1.5)),
    "Fixed new gate": "solid",
}
TRACK_LABEL = {
    "raw": "Monthly mean SSN",
    "smooth13": "13-month smoothed SSN",
}
TRACK_SHORT = {"raw": "RAW", "smooth13": "13m"}
TITLE_FONT = "DejaVu Serif"


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.labelsize": 9,
            "axes.linewidth": 0.65,
            "axes.unicode_minus": False,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style(ax) -> None:
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.6)


def observed(track: str) -> pd.DataFrame:
    path = OBS_RAW if track == "raw" else OBS_SMOOTH
    return pd.read_csv(path, parse_dates=["date"]).sort_values("date")


def load_curves(
    cycle: int,
    track: str,
    model: str,
) -> tuple[pd.Series, np.ndarray, np.ndarray | None]:
    frames = [
        pd.read_csv(
            EVIDENCE
            / "curves"
            / track
            / f"SC{cycle}"
            / MODEL_FOLDER[model]
            / f"forecast_seed{seed}.csv",
            parse_dates=["date"],
        ).sort_values("date")
        for seed in SEEDS
    ]
    dates = frames[0]["date"].reset_index(drop=True)
    matrix = np.vstack(
        [frame["pred"].to_numpy(dtype=float) for frame in frames]
    )
    true = (
        frames[0]["true"].to_numpy(dtype=float)
        if "true" in frames[0]
        else None
    )
    return dates, matrix, true


def extrema(
    dates: pd.Series,
    values: np.ndarray,
    *,
    complete: bool,
    deployment: bool = False,
) -> dict[str, tuple[pd.Timestamp, float] | None]:
    if deployment:
        trough_i = int(np.argmin(values[: min(84, len(values))]))
        start = min(trough_i + 24, len(values) - 1)
        stop = min(trough_i + 108, len(values))
        peak_i = start + int(np.argmax(values[start:stop]))
        return {
            "trough": (dates.iloc[trough_i], float(values[trough_i])),
            "peak": (dates.iloc[peak_i], float(values[peak_i])),
        }
    peak_i = int(np.argmax(values))
    result: dict[str, tuple[pd.Timestamp, float] | None] = {
        "peak": (dates.iloc[peak_i], float(values[peak_i])),
        "trough": None,
    }
    if complete:
        trough_i = peak_i + int(np.argmin(values[peak_i:]))
        result["trough"] = (
            dates.iloc[trough_i],
            float(values[trough_i]),
        )
    return result


def seed_peak_summary(
    dates: pd.Series,
    matrix: np.ndarray,
) -> tuple[pd.Timestamp, float]:
    peak_indices = np.argmax(matrix, axis=1)
    peak_dates = pd.to_datetime(
        [dates.iloc[int(index)] for index in peak_indices]
    ).sort_values()
    peak_values = matrix[
        np.arange(matrix.shape[0]),
        peak_indices,
    ]
    return (
        pd.Timestamp(peak_dates[len(peak_dates) // 2]),
        float(np.median(peak_values)),
    )


def save(fig, stem: Path) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for suffix in (".png", ".pdf"):
        path = stem.with_suffix(suffix)
        fig.savefig(
            path,
            dpi=350 if suffix == ".png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
        paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    return paths


def metric_line(
    ax,
    dates: pd.Series,
    median: np.ndarray,
    matrix: np.ndarray,
    model: str,
) -> None:
    color = COLORS[model]
    ax.fill_between(
        dates,
        matrix.min(axis=0),
        matrix.max(axis=0),
        color=color,
        alpha=0.10,
        linewidth=0,
    )
    ax.plot(
        dates,
        median,
        color=color,
        lw=2.0,
        ls=STYLES[model],
        label=model,
    )


def event_table(
    ax,
    rows: list[tuple[str, dict[str, tuple[pd.Timestamp, float] | None], str]],
    note: str,
    precise_peak_labels: set[str] | None = None,
) -> None:
    ax.axis("off")
    precise_peak_labels = precise_peak_labels or set()
    columns = ["Series", "Peak month", "Peak SSN", "Trough month", "Trough SSN"]
    xs = [0.03, 0.33, 0.48, 0.65, 0.84]
    for x, label in zip(xs, columns):
        ax.text(
            x,
            0.90,
            label,
            transform=ax.transAxes,
            fontsize=7,
            fontweight="bold",
            va="center",
        )
    ax.plot([0, 1], [0.76, 0.76], transform=ax.transAxes, color="#888888", lw=0.6)
    for index, (label, events, color) in enumerate(rows):
        y = 0.62 - 0.19 * index
        peak = events["peak"]
        trough = events["trough"]
        peak_text = (
            f"{peak[1]:.3f}"
            if label in precise_peak_labels
            else f"{peak[1]:.1f}"
        ) if peak else "—"
        values = [
            label,
            f"{peak[0]:%Y-%m}" if peak else "—",
            peak_text,
            f"{trough[0]:%Y-%m}" if trough else "not observed",
            f"{trough[1]:.1f}" if trough else "—",
        ]
        for column, (x, value) in enumerate(zip(xs, values)):
            ax.text(
                x,
                y,
                value,
                transform=ax.transAxes,
                fontsize=6.8,
                va="center",
                ha="left" if column == 0 else "center",
                color=color if column == 0 else "#222222",
            )

def make_validation_figure(track: str, cycle: int) -> list[str]:
    data = {
        model: load_curves(cycle, track, model)
        for model in MODELS
    }
    dates, _, true = data["PR24 baseline"]
    if true is None:
        raise RuntimeError(f"missing truth: SC{cycle}/{track}")
    true_events = extrema(dates, true, complete=cycle == 24)

    fig = plt.figure(figsize=(12.6, 7.0))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[5.8, 0.38, 1.55],
        width_ratios=[1.55, 1.0],
        hspace=0.12,
        wspace=0.20,
    )
    ax = fig.add_subplot(gs[0, 0])
    zoom = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])
    table_ax = fig.add_subplot(gs[2, :])
    style(ax)
    style(zoom)
    observed_line = ax.plot(
        dates,
        true,
        color=COLORS["observed"],
        lw=1.45,
        label="Observed",
    )[0]
    handles = [observed_line]
    labels = ["Observed"]
    rows = [("Observed", true_events, COLORS["observed"])]
    for model in MODELS:
        d, matrix, _ = data[model]
        median = np.median(matrix, axis=0)
        metric_line(ax, d, median, matrix, model)
        metric_line(zoom, d, median, matrix, model)
        events = extrema(d, median, complete=cycle == 24)
        if model == "Fixed new gate" and cycle != 24:
            events["peak"] = seed_peak_summary(d, matrix)
        ax.scatter(*events["peak"], color=COLORS[model], s=24, zorder=7)
        zoom.scatter(*events["peak"], color=COLORS[model], s=22, zorder=7)
        if events["trough"] is not None:
            ax.scatter(
                *events["trough"],
                color=COLORS[model],
                marker="v",
                s=23,
                zorder=7,
            )
            zoom.scatter(
                *events["trough"],
                color=COLORS[model],
                marker="v",
                s=20,
                zorder=7,
            )
        handles.append(ax.lines[-1])
        labels.append(model)
        rows.append((model, events, COLORS[model]))

    zoom.plot(dates, true, color=COLORS["observed"], lw=1.2)
    peak_date = true_events["peak"][0]
    zoom.set_xlim(
        peak_date - pd.DateOffset(years=3),
        peak_date + pd.DateOffset(years=3),
    )
    ax.set_xlim(dates.iloc[0], dates.iloc[-1])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(TRACK_LABEL[track])
    gate_text = (
        "New cycle gate closed | safe fallback 0/5"
        if cycle == 24
        else "New cycle gate active 5/5"
    )
    ax.text(
        0.01,
        0.97,
        gate_text,
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82},
    )
    fig.text(
        0.065,
        0.975,
        f"SC{cycle} {TRACK_SHORT[track]} validation | new seeds 2024–2028",
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        fontfamily=TITLE_FONT,
    )
    legend_ax.axis("off")
    legend_ax.legend(
        handles,
        labels,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=2.2,
        columnspacing=2.4,
    )
    event_table(
        table_ax,
        rows,
        "Curves are five-seed medians; bands are min–max across new seeds. "
        "Event markers are extrema of the median curve.",
        precise_peak_labels=(
            {"Fixed new gate"} if cycle != 24 else set()
        ),
    )
    fig.text(
        0.065,
        0.012,
        "Curves are new-seed medians; bands are min–max across 2024–2028. "
        "For active fixed models, table and peak marker report the median of "
        "per-seed calibrated peaks; the curve remains the pointwise median.",
        fontsize=6,
        color="#555555",
    )
    fig.subplots_adjust(top=0.88, bottom=0.055, left=0.065, right=0.985)
    return save(fig, OUT / f"SC{cycle}_{track}_main")


def make_deployment_figure(track: str) -> list[str]:
    data = {
        model: load_curves(26, track, model)
        for model in MODELS
    }
    dates, _, _ = data["PR24 baseline"]
    source = observed(track)
    origin = source["date"].iloc[-1]
    recent = source[source["date"] >= origin - pd.DateOffset(years=15)]

    fig = plt.figure(figsize=(12.6, 7.0))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[5.8, 0.38, 1.55],
        width_ratios=[1.55, 1.0],
        hspace=0.12,
        wspace=0.20,
    )
    ax = fig.add_subplot(gs[0, 0])
    zoom = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])
    table_ax = fig.add_subplot(gs[2, :])
    style(ax)
    style(zoom)
    observed_line = ax.plot(
        recent["date"],
        recent["ssn"],
        color=COLORS["observed"],
        lw=1.4,
        label="Observed",
    )[0]
    handles = [observed_line]
    labels = ["Observed"]
    rows = []
    for model in MODELS:
        d, matrix, _ = data[model]
        median = np.median(matrix, axis=0)
        metric_line(ax, d, median, matrix, model)
        metric_line(zoom, d, median, matrix, model)
        events = extrema(d, median, complete=False, deployment=True)
        if model == "Fixed new gate":
            events["peak"] = seed_peak_summary(d, matrix)
        ax.scatter(*events["peak"], color=COLORS[model], s=25, zorder=7)
        ax.scatter(
            *events["trough"],
            color=COLORS[model],
            marker="v",
            s=22,
            zorder=7,
        )
        zoom.scatter(*events["peak"], color=COLORS[model], s=22, zorder=7)
        zoom.scatter(
            *events["trough"],
            color=COLORS[model],
            marker="v",
            s=18,
            zorder=7,
        )
        handles.append(ax.lines[-1])
        labels.append(model)
        rows.append((model, events, COLORS[model]))

    peak_dates = [row[1]["peak"][0] for row in rows]
    zoom.set_xlim(
        min(peak_dates) - pd.DateOffset(years=3),
        max(peak_dates) + pd.DateOffset(years=3),
    )
    ax.axvline(origin, color="#777777", ls="--", lw=0.75)
    ax.text(
        0.01,
        0.97,
        f"New cycle gate active 5/5 | origin {origin:%Y-%m}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82},
    )
    ax.set_xlim(recent["date"].iloc[0], dates.iloc[-1])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(TRACK_LABEL[track])
    fig.text(
        0.065,
        0.975,
        f"SC26 {TRACK_SHORT[track]} future forecast | new seeds 2024–2028",
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        fontfamily=TITLE_FONT,
    )
    legend_ax.axis("off")
    legend_ax.legend(
        handles,
        labels,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=2.2,
        columnspacing=2.4,
    )
    event_table(
        table_ax,
        rows,
        "SC26 has no future truth. Curves are five-seed medians; bands show "
        "the new-seed min–max range. Trough is the predicted SC25 minimum.",
        precise_peak_labels={"Fixed new gate"},
    )
    fig.text(
        0.065,
        0.012,
        "SC26 has no future truth. Curves are new-seed medians; bands are "
        "min–max across 2024–2028. Fixed peak labels use the median of "
        "per-seed calibrated peaks; trough uses the median curve.",
        fontsize=6,
        color="#555555",
    )
    fig.subplots_adjust(top=0.88, bottom=0.055, left=0.065, right=0.985)
    return save(fig, OUT / f"SC26_{track}_main")


def make_metrics_figure() -> list[str]:
    table = pd.read_csv(EVIDENCE / "metrics_summary.csv")
    datasets = (
        ("raw", 24, "SC24 raw"),
        ("smooth13", 24, "SC24 13m"),
        ("raw", 25, "SC25 raw"),
        ("smooth13", 25, "SC25 13m"),
    )
    metrics = ("mae", "rmse", "mse")
    fig, axes = plt.subplots(
        4,
        3,
        figsize=(14.5, 11.8),
        gridspec_kw={"wspace": 0.42, "hspace": 0.46},
    )
    global_max = {
        metric: float(table[metric].max())
        for metric in metrics
    }
    for row, (track, cycle, row_label) in enumerate(datasets):
        subset = table[
            (table["track"] == track) & (table["cycle"] == cycle)
        ].set_index("model").loc[list(MODELS)]
        for column, metric in enumerate(metrics):
            ax = axes[row, column]
            values = subset[metric].to_numpy(dtype=float)
            labels = list(MODELS)
            colors = [COLORS[model] for model in labels]
            bars = ax.barh(
                np.arange(len(values)),
                values,
                color=colors,
                height=0.62,
            )
            for bar, value in zip(bars, values):
                ax.text(
                    value + global_max[metric] * 0.018,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}",
                    va="center",
                    fontsize=7,
                )
            ax.set_yticks(np.arange(len(labels)), labels)
            ax.invert_yaxis()
            ax.set_xlim(0, global_max[metric] * 1.18)
            ax.grid(axis="x", color="#DDDDDD", lw=0.5, alpha=0.85)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_title(
                f"{row_label} | {metric.upper()}",
                loc="left",
                fontsize=10,
                fontfamily=TITLE_FONT,
                fontweight="bold",
                pad=6,
            )
    fig.suptitle(
        "SC24 and SC25 validation metrics | new seeds 2024–2028",
        x=0.055,
        y=0.995,
        ha="left",
        fontsize=13,
        fontfamily=TITLE_FONT,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.012,
        "Five-seed mean of per-seed metrics after clip0. The new cycle-level "
        "gate is closed for SC24 and active 5/5 for SC25. Fixed=V0 for SC24.",
        fontsize=7.1,
        color="#555555",
    )
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.12, right=0.985)
    return save(fig, OUT / "SC24_SC25_validation_metrics")


def annual(frame: pd.DataFrame, column: str) -> pd.Series:
    clean = frame.dropna(subset=["date", column]).copy()
    clean["year"] = clean["date"].dt.year
    return clean.groupby("year")[column].mean()


def make_sc26_triplet() -> list[str]:
    literature = pd.read_csv(LITERATURE, parse_dates=["date"]).sort_values("date")
    observed_raw = observed("raw")
    observed_raw = observed_raw[observed_raw["date"] >= "2020-01-01"]
    bands: dict[str, pd.DataFrame] = {}
    medians: dict[str, pd.Series] = {}
    for model in MODELS:
        dates, matrix, _ = load_curves(26, "raw", model)
        medians[model] = pd.Series(np.median(matrix, axis=0), index=dates)
        bands[model] = pd.DataFrame(
            {
                "date": dates,
                "median": np.median(matrix, axis=0),
                "min": matrix.min(axis=0),
                "max": matrix.max(axis=0),
            }
        )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 13),
        gridspec_kw={"height_ratios": [1.35, 0.9, 1.0]},
    )
    ax = axes[0]
    ax.plot(
        observed_raw["date"],
        observed_raw["ssn"],
        color=COLORS["observed"],
        lw=1.2,
        label="Observed monthly mean",
    )
    for model in MODELS:
        frame = bands[model]
        ax.fill_between(
            frame["date"],
            frame["min"],
            frame["max"],
            color=COLORS[model],
            alpha=0.10,
            linewidth=0,
        )
        ax.plot(
            frame["date"],
            frame["median"],
            color=COLORS[model],
            ls=STYLES[model],
            lw=2.2 if model == "Fixed new gate" else 1.5,
            label=model,
        )
    for column, label, color, linestyle in (
        ("gerceker_pred1", "Gerçeker et al. 2025 (digitized)", "#CC79A7", (0, (4, 2))),
        ("dang_xgboost_dl", "Dang et al. 2022 (digitized)", "#7570B3", (0, (1.5, 1.5))),
    ):
        ax.plot(
            literature["date"],
            literature[column],
            color=color,
            ls=linestyle,
            lw=1.3,
            label=label,
        )
    origin = pd.Timestamp("2026-10-01")
    ax.axvline(origin, color="#555555", lw=0.75, alpha=0.55)
    ax.text(
        origin + pd.DateOffset(months=2),
        3,
        "forecast origin",
        fontsize=7,
        color="#555555",
    )
    ax.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2042-01-01"))
    ax.set_ylim(0, 230)
    ax.set_ylabel("Monthly mean SSN")
    ax.set_title(
        "A. Raw monthly curves: SC26 new-seed scenarios and selected literature",
        loc="left",
        fontsize=11.3,
        fontfamily=TITLE_FONT,
        fontweight="bold",
        pad=8,
    )
    style(ax)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    for model in MODELS:
        series = annual(bands[model], "median")
        series = series[series.index >= 2027]
        ax.plot(
            series.index,
            series.values,
            marker="o",
            ms=3.8,
            color=COLORS[model],
            ls=STYLES[model],
            lw=1.6,
            label=model,
        )
    for column, label, color, linestyle in (
        (
            "gerceker_pred1",
            "Gerçeker et al. 2025 (digitized)",
            "#CC79A7",
            (0, (4, 2)),
        ),
        (
            "dang_xgboost_dl",
            "Dang et al. 2022 (digitized)",
            "#7570B3",
            (0, (1.5, 1.5)),
        ),
    ):
        series = annual(literature, column)
        series = series[(series.index >= 2027) & (series.index <= 2040)]
        ax.plot(
            series.index,
            series.values,
            color=color,
            ls=linestyle,
            lw=1.1,
            label=label,
        )
    kumar = pd.DataFrame(
        {"year": [2032, 2036, 2037], "annual_ssn": [10.41, 165.35, 155.25]}
    )
    ax.plot(
        kumar["year"],
        kumar["annual_ssn"],
        marker="D",
        ms=4,
        color="#8C564B",
        ls=":",
        lw=1.2,
        label="Kumar & Kumar: annual extrema",
    )
    ax.set_xlim(2027, 2040)
    ax.set_ylim(0, 230)
    ax.set_ylabel("Annual mean SSN")
    ax.set_xlabel("Year")
    ax.set_title(
        "B. Annual means",
        loc="left",
        fontsize=11.3,
        fontfamily=TITLE_FONT,
        fontweight="bold",
        pad=8,
    )
    style(ax)
    for handle, label in zip(*ax.get_legend_handles_labels()):
        if label not in labels:
            handles.append(handle)
            labels.append(label)

    ax = axes[2]
    rows = []
    for model in MODELS:
        if model == "Fixed new gate":
            _, matrix, _ = load_curves(26, "raw", model)
            peak = seed_peak_summary(pd.Series(medians[model].index), matrix)
            trough = extrema(
                pd.Series(medians[model].index),
                medians[model].to_numpy(dtype=float),
                complete=False,
                deployment=True,
            )["trough"]
            events = {"peak": peak, "trough": trough}
        else:
            events = extrema(
                pd.Series(medians[model].index),
                medians[model].to_numpy(dtype=float),
                complete=False,
                deployment=True,
            )
        rows.append(
            {
                "label": model,
                "trough": events["trough"][0],
                "peak": events["peak"][0],
                "value": events["peak"][1],
                "range": None,
                "color": COLORS[model],
                "note": (
                    f"{events['peak'][1]:.3f}"
                    if model == "Fixed new gate"
                    else f"{events['peak'][1]:.1f}"
                ),
            }
        )
    rows.extend(
        [
            {
                "label": "Gerçeker",
                "trough": pd.Timestamp("2030-06-01"),
                "peak": pd.Timestamp("2035-06-01"),
                "value": 166.05,
                "range": (150.6, 181.5),
                "color": "#CC79A7",
                "note": "range 150.6–181.5",
            },
            {
                "label": "Dang",
                "trough": pd.Timestamp("2031-01-01"),
                "peak": pd.Timestamp("2035-11-01"),
                "value": 164.62,
                "range": None,
                "color": "#7570B3",
                "note": "164.6",
            },
            {
                "label": "Kumar",
                "trough": pd.Timestamp("2032-06-01"),
                "peak": pd.Timestamp("2036-06-01"),
                "value": 165.35,
                "range": None,
                "color": "#8C564B",
                "note": "165.4 (year 2036)",
            },
        ]
    )
    for y, row in enumerate(rows):
        ax.plot(
            [row["trough"], row["peak"]],
            [y, y],
            color=row["color"],
            lw=1.4,
            alpha=0.6,
        )
        ax.scatter(row["trough"], y, color=row["color"], marker="o", s=42)
        ax.scatter(row["peak"], y, color=row["color"], marker="^", s=56)
        ax.annotate(
            row["note"],
            (row["peak"], y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7,
            color=row["color"],
        )
    ax.set_yticks(range(len(rows)), [row["label"] for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(pd.Timestamp("2029-06-01"), pd.Timestamp("2037-02-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title(
        "C. Timing and amplitude",
        loc="left",
        fontsize=11.3,
        fontfamily=TITLE_FONT,
        fontweight="bold",
        pad=8,
    )
    style(ax)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=4,
        frameon=False,
        fontsize=6.8,
    )
    fig.text(
        0.01,
        0.01,
        "New seeds 2024–2028. Fixed curves use the cycle-level 25% seed-envelope "
        "gate and are active 5/5 for SC26. Fixed peak labels use the median of "
        "per-seed calibrated peaks; curves remain pointwise medians. "
        "SC26 has no future truth.",
        fontsize=6,
        color="#555555",
    )
    fig.subplots_adjust(
        left=0.06,
        right=0.992,
        top=0.985,
        bottom=0.145,
        hspace=0.30,
    )
    return save(fig, OUT / "SC26_true_triplet_selected_literature")


def main() -> None:
    configure()
    created: list[str] = []
    for track in TRACKS:
        created.extend(make_validation_figure(track, 24))
        created.extend(make_validation_figure(track, 25))
        created.extend(make_deployment_figure(track))
    created.extend(make_sc26_triplet())
    created.extend(make_metrics_figure())
    expected_peak = {
        (25, "raw"): (pd.Timestamp("2024-09-01"), 210.608737358737),
        (25, "smooth13"): (pd.Timestamp("2023-11-01"), 144.590125430139),
        (26, "raw"): (pd.Timestamp("2035-09-01"), 212.585065579938),
        (26, "smooth13"): (pd.Timestamp("2034-12-01"), 165.237393327344),
    }
    checks: list[dict[str, object]] = []
    for (cycle, track), (expected_date, expected_value) in expected_peak.items():
        dates, matrix, _ = load_curves(cycle, track, "Fixed new gate")
        peak_date, peak_value = seed_peak_summary(dates, matrix)
        checks.append(
            {
                "check": "fixed_calibrated_peak",
                "cycle": cycle,
                "track": track,
                "expected_date": expected_date.strftime("%Y-%m"),
                "actual_date": peak_date.strftime("%Y-%m"),
                "expected_value": expected_value,
                "actual_value": peak_value,
                "passed": bool(
                    peak_date == expected_date
                    and abs(peak_value - expected_value) < 1e-6
                ),
            }
        )
    for track in TRACKS:
        _, v0, _ = load_curves(24, track, "V0 all4")
        _, fixed, _ = load_curves(24, track, "Fixed new gate")
        checks.append(
            {
                "check": "sc24_fixed_equals_v0",
                "cycle": 24,
                "track": track,
                "passed": bool(np.allclose(v0, fixed)),
            }
        )
    audit = {
        "seeds": list(SEEDS),
        "figures": created,
        "figure_count": len(created),
        "checks": checks,
        "all_checks_passed": all(bool(row["passed"]) for row in checks),
    }
    (OUT / "figure_data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUT / "figure_manifest.json").write_text(
        json.dumps(created, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n".join(created))


if __name__ == "__main__":
    main()
