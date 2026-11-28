"""Aggregate V0 auxiliary-head evaluations across seeds."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2019, 2020, 2021, 2022, 2023)


def append_rows(rows: list[dict], path: Path, scope: str, track: str, target: int | None, seed: int) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for result in payload["summary"]:
        rows.append(
            {
                "scope": scope,
                "track": track,
                "target_cycle": "CV5" if target is None else str(target),
                "seed": seed,
                **result,
            }
        )


def main() -> None:
    rows: list[dict] = []
    for track in ("raw", "smooth13"):
        for seed in SEEDS:
            path = ROOT / f"analysis/pr24_multitask_v0_cv5/{track}/seed{seed}/aux_aggregate.json"
            append_rows(rows, path, "CV5", track, None, seed)
        for target in (21, 22, 24):
            for seed in SEEDS:
                path = ROOT / f"analysis/pr24_multitask_v0_chrono/{track}/TSC{target}/all4_seed{seed}/aux_aggregate.json"
                append_rows(rows, path, "chrono", track, target, seed)
    metrics = ["mae_mean", "rmse_mean", "bias_mean", "within_6m_mean", "within_12m_mean"]
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["scope", "track", "target_cycle", "column"], dropna=False)[metrics]
        .mean()
        .reset_index()
        .sort_values(["scope", "track", "target_cycle", "column"])
    )
    out = ROOT / "analysis/pr24_multitask_v0_aux_summary.csv"
    summary.to_csv(out, index=False, na_rep="not_applicable")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
