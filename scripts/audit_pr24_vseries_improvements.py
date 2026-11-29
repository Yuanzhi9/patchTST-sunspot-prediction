"""Audit representative PR24 V-series improvement figures and table."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/pr24_multitask_v_series_improvements"


def main() -> None:
    errors = []
    summary = pd.read_csv(OUT / "improvement_summary.csv")
    if len(summary) != 11:
        errors.append(f"expected 11 summary rows, got {len(summary)}")
    if summary[["original_MAE", "optimized_MAE", "delta_pct"]].isna().any().any():
        errors.append("NaN in improvement summary")
    if (summary["delta_pct"] >= 0).any():
        errors.append("non-improving row in improvement summary")
    pngs = sorted((OUT).glob("*.png"))
    pdfs = sorted((OUT).glob("*.pdf"))
    if len(pngs) != 12 or len(pdfs) != 12:
        errors.append(f"expected 12 PNG/PDF figures, got {len(pngs)}/{len(pdfs)}")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "summary_rows": len(summary),
        "figures_png": len(pngs),
        "figures_pdf": len(pdfs),
        "default_configuration": "not_selected",
        "errors": errors,
    }
    (OUT / "audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
