"""Audit V1-B learned-gate outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v1b_learned_gate"


def main() -> None:
    errors: list[str] = []
    detail = pd.read_csv(OUT / "detail.csv")
    aggregate = pd.read_csv(OUT / "aggregate.csv")
    summary = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    if len(detail) != 240 or len(aggregate) != 48:
        errors.append(f"unexpected rows: detail={len(detail)} aggregate={len(aggregate)}")
    if detail[["baseline_mae", "learned_mae", "oracle_mae"]].isna().any().any():
        errors.append("NaN metrics")
    if any(not set(detail[column].unique()).issubset({0.0, 0.25, 0.5, 0.75, 1.0}) for column in ("learned_gate", "oracle_gate")):
        errors.append("gate value outside predefined grid")
    if summary.get("default_configuration") != "not_selected":
        errors.append("default configuration changed")
    pngs = list((OUT / "figures").glob("*.png"))
    pdfs = list((OUT / "figures").glob("*.pdf"))
    if len(pngs) != 12 or len(pdfs) != 12:
        errors.append("expected 12 PNG and 12 PDF figures")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "detail_rows": len(detail),
        "aggregate_rows": len(aggregate),
        "validation": "leave-one-target-cycle-out",
        "default_configuration": "not_selected",
        "figures_png": len(pngs),
        "figures_pdf": len(pdfs),
        "errors": errors,
    }
    (OUT / "final_audit.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
