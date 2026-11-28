"""Audit PR24 V0 chronological runs and analysis coverage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2019, 2020, 2021, 2022, 2023)
TARGET_CYCLES = (21, 22, 24)
TRACKS = {"raw": ("RAW", "sunspot_with_cycle_monthly_2026-10.csv"), "smooth13": ("S13", "sunspot_with_cycle_smoothed13_2026-04.csv")}
VARIANTS = {"base": ("BASE", "none", 0.0), "all4": ("ALL4", "all4", 0.1)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []
    expected_results: set[Path] = set()
    expected_configs: set[Path] = set()
    checked = 0
    for track, (track_id, data_name) in TRACKS.items():
        data_path = ROOT / "PatchTST_supervised/dataset" / data_name
        for target_cycle in TARGET_CYCLES:
            cv_path = ROOT / f"configs/chrono_target_SC{target_cycle}_{track}.json"
            labels_path = ROOT / f"analysis/pr24_multitask_extrema/v0_labels/{track}_target_SC{target_cycle}/event_labels_all_windows.csv"
            cv_spec = json.loads(cv_path.read_text(encoding="utf-8"))
            expected_outer = cv_spec["folds"][0]["outer_val"]
            for variant, (variant_id, mode, weight) in VARIANTS.items():
                des = f"B26M-V0-{variant_id}-{track_id}-TSC{target_cycle}"
                for seed in SEEDS:
                    marker = f"{des}_F1_seed{seed}"
                    result_dirs = sorted((ROOT / "results").glob(f"*_{marker}"))
                    configs = sorted((ROOT / "configs").glob(f"{des}_mt{mode}_F1_seed{seed}_*.json"))
                    out_dir = ROOT / f"analysis/pr24_multitask_v0_chrono/{track}/TSC{target_cycle}/{variant}_seed{seed}"
                    if len(result_dirs) != 1:
                        errors.append(f"{marker}: {len(result_dirs)} result dirs")
                        continue
                    if len(configs) != 1:
                        errors.append(f"{marker}: {len(configs)} configs")
                        continue
                    result_dir, config_path = result_dirs[0], configs[0]
                    expected_results.add(result_dir)
                    expected_configs.add(config_path)
                    for name in ("pred.npy", "true.npy", "cv_window_meta.json"):
                        if not (result_dir / name).exists():
                            errors.append(f"{result_dir.name}: missing {name}")
                    if variant == "all4":
                        for name in ("aux_pred.npy", "aux_true.npy", "aux_mask.npy"):
                            if not (result_dir / name).exists():
                                errors.append(f"{result_dir.name}: missing {name}")
                    meta = json.loads((result_dir / "cv_window_meta.json").read_text(encoding="utf-8"))
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    params = config["params"]
                    if any(meta["fold_spec"]["outer_val"][key] != expected_outer[key] for key in ("start", "end", "start_date", "end_date")):
                        errors.append(f"{marker}: outer_val mismatch")
                    if meta["event_target_kind"] != track or params["event_target_kind"] != track:
                        errors.append(f"{marker}: event target kind mismatch")
                    if meta["mt_mode"] != mode or params["mt_mode"] != mode:
                        errors.append(f"{marker}: multitask mode mismatch")
                    if abs(meta["mt_aux_weight"] - weight) > 1e-12:
                        errors.append(f"{marker}: auxiliary weight mismatch")
                    if params["cv_file"] != str(cv_path.relative_to(ROOT)):
                        errors.append(f"{marker}: cv path mismatch")
                    if Path(config["data_file"]).name != data_name:
                        errors.append(f"{marker}: data track mismatch")
                    if config["data_sha256"] != sha256(data_path):
                        errors.append(f"{marker}: data hash mismatch")
                    if config["cv_sha256"] != sha256(cv_path):
                        errors.append(f"{marker}: cv hash mismatch")
                    if config["event_labels_sha256"] != sha256(labels_path):
                        errors.append(f"{marker}: label hash mismatch")
                    audit_path = out_dir / "run_audit.json"
                    if not audit_path.exists():
                        errors.append(f"{marker}: missing per-run audit")
                    elif json.loads(audit_path.read_text(encoding="utf-8"))["status"] != "PASS":
                        errors.append(f"{marker}: per-run audit failed")
                    for method in ("update", "recursive"):
                        curve_path = out_dir / f"p24_{method}_curve.csv"
                        extrema_path = out_dir / f"{method}_extrema.json"
                        if not curve_path.exists() or not extrema_path.exists():
                            errors.append(f"{marker}: missing {method} outputs")
                            continue
                        curve = pd.read_csv(curve_path)
                        if len(curve) != 132 or curve["true"].isna().any() or curve["pred"].isna().any():
                            errors.append(f"{marker}: invalid {method} curve")
                    if variant == "all4":
                        for name in ("aux_aggregate.json", "aux_detail.csv", "aux_summary.csv"):
                            if not (out_dir / name).exists():
                                errors.append(f"{marker}: missing auxiliary {name}")
                        blocks_path = out_dir / "p24_recursive_blocks.csv"
                        if not blocks_path.exists():
                            errors.append(f"{marker}: missing recursive auxiliary blocks")
                        else:
                            blocks = pd.read_csv(blocks_path)
                            if (
                                len(blocks) != 6
                                or "cycle_length_pred" not in blocks
                                or blocks["cycle_length_pred"].isna().any()
                            ):
                                errors.append(f"{marker}: invalid recursive auxiliary blocks")
                    checked += 1

    observed_results = set((ROOT / "results").glob("*B26M-V0-*TSC*"))
    for path in sorted(observed_results - expected_results):
        errors.append(f"unexpected V0 result dir: {path.name}")
    observed_configs = set((ROOT / "configs").glob("B26M-V0-*-TSC*_F1_seed*.json"))
    for path in sorted(observed_configs - expected_configs):
        errors.append(f"unexpected V0 config: {path.name}")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "expected_runs": 60,
        "checked_runs": checked,
        "result_dirs": len(observed_results),
        "config_files": len(observed_configs),
        "errors": errors,
    }
    (ROOT / "analysis/pr24_multitask_v0_chrono/audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
