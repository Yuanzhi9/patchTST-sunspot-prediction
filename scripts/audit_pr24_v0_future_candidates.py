"""Audit PR24 V0 real-future training outputs and configurations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v0_future"
FUTURE = ROOT / "analysis/pr24_multitask_future_v0_candidates"
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = {
    "raw": ("sunspot_with_cycle_monthly_2026-10.csv", "2026-10"),
    "smooth13": ("sunspot_with_cycle_smoothed13_2026-04.csv", "2026-04"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []
    expected_configs: set[Path] = set()
    checked = 0
    for track, (data_name, origin) in TRACKS.items():
        data_path = ROOT / "PatchTST_supervised/dataset" / data_name
        for variant in ("base", "all4"):
            for seed in SEEDS:
                prefix = f"FINAL-PR24-MTV0-{variant.upper()}-{track.upper()}_seed{seed}_"
                configs = sorted((ROOT / "configs").glob(f"{prefix}*.json"))
                if len(configs) != 1:
                    errors.append(f"{track}/{variant}/seed{seed}: {len(configs)} configs")
                    continue
                config_path = configs[0]
                expected_configs.add(config_path)
                config = json.loads(config_path.read_text(encoding="utf-8"))
                expected_mode = "none" if variant == "base" else "all4"
                expected_weight = 0.0 if variant == "base" else 0.1
                if config["variant"] != variant or config["target_track"] != track:
                    errors.append(f"{config_path.name}: candidate mismatch")
                if config["model_args"]["mt_mode"] != expected_mode:
                    errors.append(f"{config_path.name}: multitask mode mismatch")
                if abs(config["mt_aux_weight"] - expected_weight) > 1e-12:
                    errors.append(f"{config_path.name}: auxiliary weight mismatch")
                if config["data_sha256"] != sha256(data_path):
                    errors.append(f"{config_path.name}: data hash mismatch")
                if config["horizon"] != 168 or config["block_size"] != 24:
                    errors.append(f"{config_path.name}: forecast protocol mismatch")

                forecast_path = FUTURE / f"{track}_{variant}" / f"forecast_seed{seed}.csv"
                blocks_path = FUTURE / f"{track}_{variant}" / f"aux_blocks_seed{seed}.csv"
                if not forecast_path.exists() or not blocks_path.exists():
                    errors.append(f"{track}/{variant}/seed{seed}: missing forecast outputs")
                    continue
                forecast = pd.read_csv(forecast_path, parse_dates=["date"])
                blocks = pd.read_csv(blocks_path)
                if len(forecast) != 168 or forecast["mode"].ne("clip0").any():
                    errors.append(f"{forecast_path.name}: invalid forecast rows/mode")
                if forecast["pred"].isna().any() or (forecast["pred"] < 0).any():
                    errors.append(f"{forecast_path.name}: invalid nonnegative prediction")
                if forecast["horizon"].tolist() != list(range(1, 169)):
                    errors.append(f"{forecast_path.name}: invalid horizon sequence")
                if forecast["date"].iloc[0].strftime("%Y-%m") != (
                    pd.Timestamp(f"{origin}-01") + pd.DateOffset(months=1)
                ).strftime("%Y-%m"):
                    errors.append(f"{forecast_path.name}: invalid first forecast month")
                aux_columns = [
                    "next_peak_amplitude",
                    "months_to_next_peak",
                    "months_to_next_trough",
                    "cycle_length",
                ]
                if len(blocks) != 7 or not set(aux_columns).issubset(blocks.columns):
                    errors.append(f"{blocks_path.name}: invalid auxiliary blocks")
                elif variant == "base":
                    if not blocks[aux_columns].eq("not_applicable").all().all():
                        errors.append(f"{blocks_path.name}: base auxiliary values are not N/A")
                else:
                    numeric = blocks[aux_columns].apply(pd.to_numeric, errors="coerce")
                    if numeric.isna().any().any():
                        errors.append(f"{blocks_path.name}: invalid all4 auxiliary values")
                checked += 1

    observed_configs = set((ROOT / "configs").glob("FINAL-PR24-MTV0-*.json"))
    for path in sorted(observed_configs - expected_configs):
        errors.append(f"unexpected candidate config: {path.name}")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 20,
        "checked_runs": checked,
        "default_configuration": "not_selected",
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
