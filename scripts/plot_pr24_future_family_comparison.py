"""Compare baseline, V-series, R-series and two-stage future scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from assemble_pr24_event2stage_future import corrected_extrema  # noqa: E402


OUT = ROOT / "analysis/pr24_future_family_comparison"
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


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def load_sources(track: str) -> list[dict[str, object]]:
    v0 = ROOT / "analysis/pr24_multitask_future_v0_candidates"
    v3 = ROOT / "analysis/pr24_multitask_future_v3_mlp256_candidates"
    r1 = ROOT / "analysis/pr24_multitask_future_correction"
    two = ROOT / "analysis/pr24_event2stage_future"
    r1_name = f"mt_{track}_with_R1A_R1B.csv"
    r1 = pd.read_csv(r1 / r1_name, parse_dates=["date"])
    return [
        {
            "name": "PR24 base",
            "date": pd.read_csv(v0 / f"{track}_base/forecast_seed_band.csv", parse_dates=["date"])["date"],
            "value": pd.read_csv(v0 / f"{track}_base/forecast_seed_band.csv")["median"].to_numpy(),
            "color": "#555555",
            "style": "-",
        },
        {
            "name": "V0 linear all4",
            "date": pd.read_csv(v0 / f"{track}_all4/forecast_seed_band.csv", parse_dates=["date"])["date"],
            "value": pd.read_csv(v0 / f"{track}_all4/forecast_seed_band.csv")["median"].to_numpy(),
            "color": "#0072B2",
            "style": "-",
        },
        {
            "name": "V3 MLP-256",
            "date": pd.read_csv(v3 / f"{track}_all4/forecast_seed_band.csv", parse_dates=["date"])["date"],
            "value": pd.read_csv(v3 / f"{track}_all4/forecast_seed_band.csv")["median"].to_numpy(),
            "color": "#009E73",
            "style": "-",
        },
        {
            "name": "R1A+R1B Ridge H24",
            "date": r1["date"],
            "value": r1["R1B-Ridge_H24"].to_numpy(),
            "color": "#CC79A7",
            "style": "--",
        },
        {
            "name": "R1A+R1B RF H24",
            "date": r1["date"],
            "value": r1["R1B-RF_H24"].to_numpy(),
            "color": "#E69F00",
            "style": ":",
        },
        {
            "name": "Two-stage",
            "date": pd.read_csv(two / f"{track}_future_seed_band.csv", parse_dates=["date"])["date"],
            "value": pd.read_csv(two / f"{track}_future_seed_band.csv")["corrected_median"].to_numpy(),
            "color": "#D55E00",
            "style": "-",
        },
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for track, info in TRACKS.items():
        observed = pd.read_csv(info["data"], parse_dates=["date"]).sort_values("date")
        origin = observed["date"].iloc[-1]
        sources = load_sources(track)
        rows = []
        for source in sources:
            dates = pd.to_datetime(source["date"]).reset_index(drop=True)
            curve = np.asarray(source["value"], dtype=float)
            if len(dates) != 168 or len(curve) != 168:
                raise RuntimeError(f"{track}/{source['name']}: expected 168 rows")
            info_row = corrected_extrema(
                track,
                observed,
                curve,
                pd.DataFrame({"date": dates, "pred": curve}),
            )
            rows.append(
                {
                    "name": source["name"],
                    "color": source["color"],
                    "style": source["style"],
                    "dates": dates,
                    "curve": curve,
                    **info_row,
                }
            )
            summary_rows.append(
                {
                    "track": track,
                    "origin": info["origin"],
                    "candidate": source["name"],
                    "peak_date": info_row["peak_date"],
                    "peak_value": info_row["peak_value"],
                    "trough_date": info_row["trough_date"],
                    "trough_value": info_row["trough_value"],
                }
            )

        fig, ax = plt.subplots(figsize=(12.8, 5.8))
        recent = observed[observed["date"] >= origin - pd.DateOffset(years=12)]
        ax.plot(recent["date"], recent["ssn"], color="black", lw=1.2, label="Observed")
        handles = [
            Line2D([0], [0], color="black", lw=1.2, label="Observed")
        ]
        for row in rows:
            ax.plot(
                row["dates"],
                row["curve"],
                color=row["color"],
                linestyle=row["style"],
                lw=1.65,
                label=row["name"],
            )
            peak_date = pd.Timestamp(f"{row['peak_date']}-01")
            trough_date = pd.Timestamp(f"{row['trough_date']}-01")
            ax.scatter(peak_date, row["peak_value"], color=row["color"], s=18, zorder=6)
            ax.scatter(trough_date, row["trough_value"], color=row["color"], s=14, zorder=6)
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=row["color"],
                    linestyle=row["style"],
                    lw=1.8,
                    label=(
                        f"{row['name']}\n"
                        f"P {row['peak_date']} / {row['peak_value']:.1f}  |  "
                        f"T {row['trough_date']} / {row['trough_value']:.1f}"
                    ),
                )
            )
        ax.set_ylabel(info["ylabel"])
        ax.set_xlabel("Year")
        ax.grid(axis="y", color="#DDDDDD", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(
            f"Future scenario comparison | {track} | origin {info['origin']}",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.70, 0.91),
            frameon=False,
            fontsize=6.7,
            handlelength=2.0,
            labelspacing=0.8,
        )
        fig.text(
            0.01,
            0.01,
            "Five-seed median curves; no future truth. R series is R1A+R1B on the earlier multitask profile.",
            fontsize=6.7,
            color="#555555",
        )
        fig.subplots_adjust(left=0.07, right=0.68, top=0.91, bottom=0.09)
        save_figure(
            fig,
            OUT / f"future_family_comparison_{track}_origin{info['origin']}",
        )
    pd.DataFrame(summary_rows).to_csv(OUT / "future_family_extrema.csv", index=False)
    (OUT / "audit.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "tracks": list(TRACKS),
                "curves_per_track": 6,
                "horizon_months": 168,
                "future_truth_available": False,
                "figures_png": 2,
                "figures_pdf": 2,
                "r_series_note": "R1A+R1B applied to the earlier multitask profile",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
