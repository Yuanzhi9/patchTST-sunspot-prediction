"""Audit PR24 V1-A template/gate screening outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v1a_template_gate"
TRACKS = ("raw", "smooth13")
VARIANTS = ("base", "all4")
TARGETS = (21, 22, 24)
SEEDS = (2019, 2020, 2021, 2022, 2023)


def main() -> None:
    errors: list[str] = []
    profile_count = 0
    for track in TRACKS:
        for target in TARGETS:
            for variant in VARIANTS:
                for seed in SEEDS:
                    path = OUT / "profiles" / f"{track}_TSC{target}_{variant}_seed{seed}.csv"
                    if not path.exists():
                        errors.append(f"missing profile: {path.name}")
                        continue
                    frame = pd.read_csv(path)
                    if len(frame) != 132 or frame[["date", "true", "baseline"]].isna().any().any():
                        errors.append(f"invalid profile: {path.name}")
                    profile_count += 1
    detail = pd.read_csv(OUT / "detail.csv")
    aggregate = pd.read_csv(OUT / "aggregate.csv")
    gates = pd.read_csv(OUT / "gate_summary.csv")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if len(detail) != 3660 or not detail["status"].eq("ok").all():
        errors.append("detail does not contain 3660 valid rows")
    if len(aggregate) < 80 or len(gates) != 80:
        errors.append("aggregate/gate summary coverage mismatch")
    if summary.get("default_configuration") != "not_selected":
        errors.append("default configuration must remain unselected")
    pngs = sorted((OUT / "figures").glob("*.png"))
    pdfs = sorted((OUT / "figures").glob("*.pdf"))
    if len(pngs) != 6 or len(pdfs) != 6:
        errors.append("expected six PNG/PDF V1-A figures")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "profiles": profile_count,
        "detail_rows": len(detail),
        "width24_gate_candidates": len(gates),
        "passed_candidates": int(gates["passed"].sum()),
        "default_configuration": "not_selected",
        "figures_png": len(pngs),
        "figures_pdf": len(pdfs),
        "errors": errors,
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
