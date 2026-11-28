"""Create unambiguous chronological holdout configs for target solar cycles."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRACKS = {
    "raw": {
        "data_path": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
        "data_csv": "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv",
    },
    "smooth13": {
        "data_path": ROOT / "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
        "data_csv": "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv",
    },
}
TARGET_CYCLES = {
    21: ("1976-06", "1987-05"),
    22: ("1986-04", "1997-03"),
    24: ("2009-01", "2019-12"),
}


def month_index(dates: pd.Series, value: str) -> int:
    target = pd.Timestamp(f"{value}-01")
    matches = dates.index[dates == target].tolist()
    if len(matches) != 1:
        raise ValueError(f"{value} not found exactly once")
    return int(matches[0])


def main() -> None:
    for track, paths in TRACKS.items():
        frame = pd.read_csv(paths["data_path"], parse_dates=["date"])
        dates = frame["date"]
        n_months = len(frame)
        for target_cycle, (test_start, test_end) in TARGET_CYCLES.items():
            test_start_index = month_index(dates, test_start)
            test_end_index = month_index(dates, test_end)
            train_end_index = test_start_index - 1
            val_end_index = train_end_index
            val_start_index = val_end_index - 131
            train_start_index = 0
            train_end_inner_index = val_start_index - 1
            record = {
                "schema": "BASE-2026-11-M-target-cycle-chronological-holdout-v2",
                "created_utc": "2026-11-28T00:00:00+00:00",
                "data_csv": paths["data_csv"],
                "n_months": n_months,
                "start_date": dates.iloc[0].strftime("%Y-%m"),
                "end_date": dates.iloc[-1].strftime("%Y-%m"),
                "n_folds": 1,
                "split_rule": "single chronological holdout; no cross-validation",
                "target_cycle": target_cycle,
                "naming_note": "ID denotes the physical cycle being forecast",
                "blocks": [
                    {
                        "block_id": 1,
                        "start": 0,
                        "end": n_months - 1,
                        "n_months": n_months,
                        "start_date": dates.iloc[0].strftime("%Y-%m"),
                        "end_date": dates.iloc[-1].strftime("%Y-%m"),
                    }
                ],
                "folds": [
                    {
                        "fold": 1,
                        "outer_val": {
                            "block_id": 1,
                            "start": test_start_index,
                            "end": test_end_index,
                            "n_months": test_end_index - test_start_index + 1,
                            "start_date": test_start,
                            "end_date": test_end,
                        },
                        "train_blocks": [
                            {
                                "block_id": 1,
                                "start": train_start_index,
                                "end": train_end_index,
                                "n_months": train_end_index - train_start_index + 1,
                                "start_date": dates.iloc[train_start_index].strftime("%Y-%m"),
                                "end_date": dates.iloc[train_end_index].strftime("%Y-%m"),
                                "inner_train": {
                                    "start": train_start_index,
                                    "end": train_end_inner_index,
                                    "n_months": train_end_inner_index - train_start_index + 1,
                                    "start_date": dates.iloc[train_start_index].strftime("%Y-%m"),
                                    "end_date": dates.iloc[train_end_inner_index].strftime("%Y-%m"),
                                },
                                "inner_val": {
                                    "start": val_start_index,
                                    "end": val_end_index,
                                    "n_months": val_end_index - val_start_index + 1,
                                    "start_date": dates.iloc[val_start_index].strftime("%Y-%m"),
                                    "end_date": dates.iloc[val_end_index].strftime("%Y-%m"),
                                },
                            }
                        ],
                    }
                ],
            }
            out = ROOT / "configs" / f"chrono_target_SC{target_cycle}_{track}.json"
            out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(out)


if __name__ == "__main__":
    main()
