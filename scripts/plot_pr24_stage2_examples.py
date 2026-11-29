"""Plot median-improvement Stage 2 examples from chronological holdouts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_pr24_stage2_event_screen import (
    ROOT,
    SEEDS,
    TRACKS,
    local_event_correction,
    one,
    physical_curve,
    physical_events,
    save_figure,
)


OUT = ROOT / "analysis/pr24_stage2_event_chrono"
TARGETS = (21, 22, 24)
DATA = {
    "raw": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
    "smooth13": ROOT
    / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
}


def representative_window(track: str) -> dict:
    examples = []
    for target in TARGETS:
        for seed in SEEDS:
            stage1 = one(
                f"results/*_B26M-STAGE1-{TRACKS[track]['id']}-TSC{target}_F1_seed{seed}",
                f"{track} SC{target} seed{seed} Stage1",
            )
            base = one(
                f"results/*_B26M-V0-BASE-{TRACKS[track]['id']}-TSC{target}_F1_seed{seed}",
                f"{track} SC{target} seed{seed} base",
            )
            meta = json.loads(
                (stage1 / "cv_window_meta.json").read_text(encoding="utf-8")
            )
            mean = float(meta["scaler_mean"][-1])
            scale = float(meta["scaler_scale"][-1])
            truth = physical_curve(np.load(base / "true.npy"), mean, scale)
            base_curve = physical_curve(np.load(base / "pred.npy"), mean, scale)
            event_pred = physical_events(
                np.load(stage1 / "event_pred.npy"), mean, scale
            )
            masks = np.load(stage1 / "event_mask.npy") > 0
            stage2_curve, activated = local_event_correction(
                base_curve, event_pred, masks, True
            )
            for index, true_curve in enumerate(truth):
                if not activated[index]:
                    continue
                peak = int(np.argmax(true_curve))
                if not 2 <= peak <= true_curve.size - 3:
                    continue
                edge = max(float(true_curve[0]), float(true_curve[-1]))
                if float(true_curve[peak]) - edge < 0.5:
                    continue
                left = max(0, peak - 3)
                right = min(true_curve.size, peak + 4)
                base_error = float(
                    np.mean(np.abs(base_curve[index, left:right] - true_curve[left:right]))
                )
                stage2_error = float(
                    np.mean(
                        np.abs(stage2_curve[index, left:right] - true_curve[left:right])
                    )
                )
                examples.append(
                    {
                        "target": target,
                        "seed": seed,
                        "window_index": index,
                        "target_start": int(meta["window_target_starts"][index]),
                        "base_error": base_error,
                        "stage2_error": stage2_error,
                        "delta_pct": (stage2_error / base_error - 1.0) * 100.0,
                        "truth": true_curve,
                        "base": base_curve[index],
                        "stage2": stage2_curve[index],
                    }
                )
    deltas = np.asarray([example["delta_pct"] for example in examples])
    median_index = int(np.argsort(deltas)[len(deltas) // 2])
    return examples[median_index]


def main() -> None:
    observed = {
        track: pd.read_csv(path, parse_dates=["date"]).sort_values("date")
        for track, path in DATA.items()
    }
    summary = []
    for track in TRACKS:
        example = representative_window(track)
        start = example["target_start"]
        dates = observed[track]["date"].iloc[start : start + 24].reset_index(drop=True)
        if len(dates) != 24:
            raise RuntimeError(f"{track}: example window exceeds data")
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        ax.plot(dates, example["truth"], color="black", lw=1.8, label="Observed")
        ax.plot(
            dates,
            example["base"],
            color="#0072B2",
            lw=1.7,
            label="PR24 base",
        )
        ax.plot(
            dates,
            example["stage2"],
            color="#D55E00",
            lw=1.7,
            label="Stage 2: predicted events",
        )
        ax.set_ylabel("SSN")
        ax.set_xlabel("Date")
        ax.grid(axis="y", color="#DDDDDD", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        ax.set_title(
            f"Stage 2 representative window - {track} | "
            f"SC{example['target']} seed{example['seed']}",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        fig.text(
            0.01,
            0.01,
            f"Peak-region MAE change {example['delta_pct']:+.2f}%. "
            "Selected as the median change among activated windows, not the best case.",
            fontsize=7,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        save_figure(fig, OUT / f"stage2_representative_window_{track}")
        summary.append(
            {
                "track": track,
                "target": f"SC{example['target']}",
                "seed": example["seed"],
                "window_index": example["window_index"],
                "start_date": dates.iloc[0].strftime("%Y-%m"),
                "base_peak_region_mae": example["base_error"],
                "stage2_peak_region_mae": example["stage2_error"],
                "delta_pct": example["delta_pct"],
            }
        )
    pd.DataFrame(summary).to_csv(OUT / "representative_windows.csv", index=False)
    (OUT / "representative_windows.json").write_text(
        json.dumps({"rows": summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
