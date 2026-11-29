"""Aggregate audit status for all PR24 V-series stages."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDITS = {
    "V0_CV5": ROOT / "analysis/pr24_multitask_v0_cv5/audit.json",
    "V0_chrono": ROOT / "analysis/pr24_multitask_v0_chrono/audit.json",
    "V0_future": ROOT / "analysis/pr24_multitask_v0_future/audit.json",
    "V1A": ROOT / "analysis/pr24_multitask_v1a_template_gate/audit.json",
    "V1B": ROOT / "analysis/pr24_multitask_v1b_learned_gate/final_audit.json",
    "V2_screen": ROOT / "analysis/pr24_multitask_v2_screen/audit.json",
    "V2_full": ROOT / "analysis/pr24_multitask_v2_full/audit.json",
    "V3_topology": ROOT / "analysis/pr24_multitask_v3_topology/audit.json",
    "V3_full": ROOT / "analysis/pr24_multitask_v3_full/audit.json",
    "V3_grad": ROOT / "analysis/pr24_multitask_v3_grad/audit.json",
    "V4_screen": ROOT / "analysis/pr24_multitask_v4_p132/audit.json",
    "V4_full": ROOT / "analysis/pr24_multitask_v4_full/audit.json",
    "V5": ROOT / "analysis/pr24_multitask_v5_selective/final_audit.json",
    "improvement_curves": ROOT / "analysis/pr24_multitask_v_series_improvements/audit.json",
}


def main() -> None:
    errors = []
    stages = {}
    for name, path in AUDITS.items():
        if not path.exists():
            errors.append(f"missing audit: {path}")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        stages[name] = {
            "path": str(path.relative_to(ROOT)),
            "status": payload.get("status"),
            "errors": payload.get("errors", []),
        }
        if payload.get("status") != "PASS":
            errors.append(f"{name}: status={payload.get('status')}")
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "stages": stages,
        "default_configuration": "not_selected",
        "errors": errors,
    }
    out = ROOT / "analysis/pr24_multitask_v_series_audit.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "stages": len(stages), "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
