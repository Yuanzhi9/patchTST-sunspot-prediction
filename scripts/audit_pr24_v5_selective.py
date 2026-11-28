"""Audit the V5 selective deployment screen."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v5_selective"


def main() -> None:
    errors: list[str] = []
    detail = pd.read_csv(OUT / "detail.csv")
    aggregate = pd.read_csv(OUT / "aggregate.csv")
    summary = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    if len(detail) != 120 or len(aggregate) != 24:
        errors.append(f"unexpected rows: detail={len(detail)} aggregate={len(aggregate)}")
    if detail[["baseline_mae", "candidate_mae", "final_mae"]].isna().any().any():
        errors.append("NaN in curve metrics")
    double_targets = detail.loc[
        detail["target_cycle"].isin([22, 24]), "correction_enabled"
    ]
    if double_targets.any():
        errors.append("correction enabled on stable-double SC22/SC24")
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
        "enabled_rate": float(detail["correction_enabled"].mean()),
        "enabled_targets": sorted(detail.loc[detail["correction_enabled"], "target_cycle"].unique().tolist()),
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
