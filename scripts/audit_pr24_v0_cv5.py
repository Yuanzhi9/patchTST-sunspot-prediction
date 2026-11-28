"""Audit PR24 V0 five-fold multitask runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2019, 2020, 2021, 2022, 2023)
FOLDS = (1, 2, 3, 4, 5)
TRACKS = {
    "raw": ("RAW", "sunspot_with_cycle_monthly_2026-10.csv", "configs/cv5_folds_2026-10.json"),
    "smooth13": ("S13", "sunspot_with_cycle_smoothed13_2026-04.csv", "configs/cv5_folds_a0_smoothed13_2026-04.json"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []
    expected_results: set[Path] = set()
    expected_configs: set[Path] = set()
    checked = 0
    for track, (track_id, data_name, cv_name) in TRACKS.items():
        des = f"B26M-V0-ALL4-{track_id}"
        data_path = ROOT / "PatchTST_supervised/dataset" / data_name
        cv_path = ROOT / cv_name
        labels_path = ROOT / f"analysis/pr24_multitask_extrema/v0_labels/{track}_cv5/event_labels_all_windows.csv"
        cv_spec = json.loads(cv_path.read_text(encoding="utf-8"))
        for seed in SEEDS:
            result_dirs = sorted((ROOT / "results").glob(f"*_{des}_F*_seed{seed}"))
            configs = sorted((ROOT / "configs").glob(f"{des}_mtall4_F*_seed{seed}_*.json"))
            if len(result_dirs) != 5 or len(configs) != 5:
                errors.append(f"{track} seed{seed}: results={len(result_dirs)} configs={len(configs)}")
                continue
            expected_results.update(result_dirs)
            expected_configs.update(configs)
            for result_dir in result_dirs:
                meta = json.loads((result_dir / "cv_window_meta.json").read_text(encoding="utf-8"))
                fold = int(meta["fold"])
                expected_outer = cv_spec["folds"][fold - 1]["outer_val"]
                if any(meta["fold_spec"]["outer_val"][key] != expected_outer[key] for key in ("start", "end", "start_date", "end_date")):
                    errors.append(f"{result_dir.name}: outer_val mismatch")
                if meta["event_target_kind"] != track or meta["mt_mode"] != "all4":
                    errors.append(f"{result_dir.name}: mode/target mismatch")
                for name in ("pred.npy", "true.npy", "aux_pred.npy", "aux_true.npy", "aux_mask.npy"):
                    if not (result_dir / name).exists():
                        errors.append(f"{result_dir.name}: missing {name}")
                checked += 1
            for config_path in configs:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                params = config["params"]
                if params["random_seed"] != seed or params["mt_mode"] != "all4":
                    errors.append(f"{config_path.name}: seed/mode mismatch")
                if params["event_target_kind"] != track:
                    errors.append(f"{config_path.name}: target kind mismatch")
                if Path(config["data_file"]).name != data_name:
                    errors.append(f"{config_path.name}: data track mismatch")
                if config["data_sha256"] != sha256(data_path):
                    errors.append(f"{config_path.name}: data hash mismatch")
                if config["cv_sha256"] != sha256(cv_path):
                    errors.append(f"{config_path.name}: cv hash mismatch")
                if config["event_labels_sha256"] != sha256(labels_path):
                    errors.append(f"{config_path.name}: label hash mismatch")
            aggregate_path = ROOT / f"analysis/pr24_multitask_v0_cv5/{track}/seed{seed}/cv5_aggregate.json"
            if not aggregate_path.exists():
                errors.append(f"{track} seed{seed}: missing CV5 aggregate")
            elif json.loads(aggregate_path.read_text(encoding="utf-8"))["folds_found"] != 5:
                errors.append(f"{track} seed{seed}: aggregate does not cover five folds")

    observed_results = set((ROOT / "results").glob("*B26M-V0-ALL4-*_F*_seed*"))
    observed_results = {path for path in observed_results if "-TSC" not in path.name}
    observed_configs = set((ROOT / "configs").glob("B26M-V0-ALL4-*_mtall4_F*_seed*.json"))
    observed_configs = {path for path in observed_configs if "-TSC" not in path.name}
    for path in sorted(observed_results - expected_results):
        errors.append(f"unexpected V0 CV5 result: {path.name}")
    for path in sorted(observed_configs - expected_configs):
        errors.append(f"unexpected V0 CV5 config: {path.name}")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 50,
        "checked_runs": checked,
        "result_dirs": len(observed_results),
        "config_files": len(observed_configs),
        "errors": errors,
    }
    (ROOT / "analysis/pr24_multitask_v0_cv5/audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
