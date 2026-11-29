"""Audit PR24 V3 MLP-256 real-future training and assembled outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FUTURE = ROOT / "analysis/pr24_multitask_future_v3_mlp256_candidates"
OUT = ROOT / "analysis/pr24_multitask_v3_mlp256_future"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = {
    "raw": ("sunspot_with_cycle_monthly_2026-10.csv", "2026-10"),
    "smooth13": ("sunspot_with_cycle_smoothed13_2026-04.csv", "2026-04"),
}
TAG = "REALFUTURE-PR24-V3-MLP256"
AUX_COLUMNS = (
    "next_peak_amplitude",
    "months_to_next_peak",
    "months_to_next_trough",
    "cycle_length",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []
    expected_configs: set[Path] = set()
    checked = 0
    for track, (data_name, origin) in TRACKS.items():
        data_path = ROOT / "PatchTST_supervised/dataset" / data_name
        expected_start = (
            pd.Timestamp(f"{origin}-01") + pd.DateOffset(months=1)
        ).strftime("%Y-%m")
        for seed in SEEDS:
            prefix = f"{TAG}-ALL4-{track.upper()}_seed{seed}"
            configs = sorted((ROOT / "configs").glob(f"{prefix}_*.json"))
            if len(configs) != 1:
                errors.append(f"{track}/seed{seed}: {len(configs)} configs")
                continue
            config_path = configs[0]
            expected_configs.add(config_path)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config["target_track"] != track or config["variant"] != "all4":
                errors.append(f"{config_path.name}: track/variant mismatch")
            if config["model_args"]["mt_mode"] != "all4":
                errors.append(f"{config_path.name}: mt_mode mismatch")
            if int(config["model_args"]["mt_head_hidden"]) != 256:
                errors.append(f"{config_path.name}: auxiliary head is not MLP-256")
            if abs(float(config["mt_aux_weight"]) - 0.1) > 1e-12:
                errors.append(f"{config_path.name}: auxiliary weight mismatch")
            if config["data_sha256"] != sha256(data_path):
                errors.append(f"{config_path.name}: data hash mismatch")
            if config["horizon"] != 168 or config["block_size"] != 24:
                errors.append(f"{config_path.name}: forecast protocol mismatch")
            if config["last_date"][:7] != origin:
                errors.append(f"{config_path.name}: last date mismatch")

            setting = config["setting"]
            checkpoint = ROOT / "checkpoints" / setting / "full_checkpoint.pth"
            if not checkpoint.exists() or checkpoint.stat().st_size == 0:
                errors.append(f"{setting}: missing checkpoint")

            directory = FUTURE / f"{track}_all4"
            forecast_path = directory / f"forecast_seed{seed}.csv"
            blocks_path = directory / f"aux_blocks_seed{seed}.csv"
            if not forecast_path.exists() or not blocks_path.exists():
                errors.append(f"{track}/seed{seed}: missing forecast outputs")
                continue
            forecast = pd.read_csv(forecast_path, parse_dates=["date"])
            blocks = pd.read_csv(blocks_path)
            if len(forecast) != 168 or forecast["mode"].ne("clip0").any():
                errors.append(f"{forecast_path.name}: invalid rows/mode")
            if forecast["horizon"].tolist() != list(range(1, 169)):
                errors.append(f"{forecast_path.name}: invalid horizon sequence")
            if forecast["date"].iloc[0].strftime("%Y-%m") != expected_start:
                errors.append(f"{forecast_path.name}: invalid first forecast month")
            if forecast["pred"].isna().any() or (forecast["pred"] < 0).any():
                errors.append(f"{forecast_path.name}: invalid predictions")
            if len(blocks) != 7 or not set(AUX_COLUMNS).issubset(blocks.columns):
                errors.append(f"{blocks_path.name}: invalid auxiliary blocks")
            else:
                numeric = blocks[list(AUX_COLUMNS)].apply(pd.to_numeric, errors="coerce")
                if numeric.isna().any().any():
                    errors.append(f"{blocks_path.name}: invalid auxiliary values")
            checked += 1

    expected_configs = expected_configs
    observed_configs = set((ROOT / "configs").glob(f"{TAG}-*.json"))
    for path in sorted(observed_configs - expected_configs):
        errors.append(f"unexpected config: {path.name}")

    figure_stems = [
        "real_future_raw_V3_MLP256_origin2026-10",
        "real_future_smooth13_V3_MLP256_origin2026-04",
        "real_future_raw_V3_MLP256_vs_V0_all4_origin2026-10",
        "real_future_smooth13_V3_MLP256_vs_V0_all4_origin2026-04",
    ]
    for stem in figure_stems:
        for suffix in (".png", ".pdf"):
            if not (OUT / f"{stem}{suffix}").exists():
                errors.append(f"missing figure: {stem}{suffix}")

    detail_path = OUT / "future_extrema_by_seed.csv"
    aggregate_path = OUT / "future_extrema_aggregate.csv"
    if not detail_path.exists() or not aggregate_path.exists():
        errors.append("missing extrema tables")
    else:
        detail = pd.read_csv(detail_path)
        aggregate = pd.read_csv(aggregate_path)
        if len(detail) != 10 or len(aggregate) != 2:
            errors.append("invalid extrema table row counts")

    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 10,
        "checked_runs": checked,
        "horizon_months": 168,
        "block_size": 24,
        "candidate": "PR24 V3 all4 MLP-256",
        "figures_png": 4,
        "figures_pdf": 4,
        "errors": errors,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
