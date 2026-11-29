"""Audit Stage 1 full-history training and Stage 2 future assembly."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_event2stage_future"
EVENT = OUT / "stage1_event_candidates"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = {
    "raw": ("RAW", "2026-10"),
    "smooth13": ("S13", "2026-04"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors = []
    checked = 0
    for track, (tag, origin) in TRACKS.items():
        data = ROOT / (
            "PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv"
            if track == "raw"
            else "PatchTST_supervised/dataset/sunspot_with_cycle_smoothed13_2026-04.csv"
        )
        for seed in SEEDS:
            setting = f"EVENT2STAGE-STAGE1-FUTURE-{tag}_seed{seed}"
            configs = sorted((ROOT / "configs").glob(f"{setting}_*.json"))
            checkpoint = ROOT / "checkpoints" / setting / "full_checkpoint.pth"
            event_path = EVENT / track / f"event_forecast_seed{seed}.csv"
            if len(configs) != 1 or not checkpoint.exists() or not event_path.exists():
                errors.append(f"{track}/seed{seed}: missing config/checkpoint/event")
                continue
            config = json.loads(configs[0].read_text(encoding="utf-8"))
            event = pd.read_csv(event_path)
            if config["data_sha256"] != sha256(data):
                errors.append(f"{track}/seed{seed}: data hash mismatch")
            if config["last_date"][:7] != origin:
                errors.append(f"{track}/seed{seed}: origin mismatch")
            if len(event) != 1 or event.isna().any().any():
                errors.append(f"{track}/seed{seed}: invalid event forecast")
            checked += 1

    aggregation = pd.read_csv(OUT / "future_extrema_aggregate.csv")
    detail = pd.read_csv(OUT / "future_by_seed.csv")
    if len(aggregation) != 2 or len(detail) != 10:
        errors.append("invalid future aggregate/detail rows")
    for track in TRACKS:
        for suffix in (".png", ".pdf"):
            if not (OUT / f"real_future_two_stage_{track}_origin{TRACKS[track][1]}{suffix}").exists():
                errors.append(f"missing figure {track}{suffix}")
        band = pd.read_csv(OUT / f"{track}_future_seed_band.csv")
        if len(band) != 168 or band.isna().any().any():
            errors.append(f"{track}: invalid future band")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_stage1_runs": 10,
        "checked_stage1_runs": checked,
        "future_forecasts": len(detail),
        "horizon_months": 168,
        "figures_png": 2,
        "figures_pdf": 2,
        "future_truth_available": False,
        "errors": errors,
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
