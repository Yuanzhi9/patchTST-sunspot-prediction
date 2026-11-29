"""V1-B leave-one-cycle-out learned gate for event-template residuals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "analysis/pr24_multitask_v1a_template_gate"
PROFILE = INPUT / "profiles"
OUT = ROOT / "analysis/pr24_multitask_v1b_learned_gate"
TARGETS = (21, 22, 24)
SEEDS = (2019, 2020, 2021, 2022, 2023)
TRACKS = ("raw", "smooth13")
VARIANTS = ("base", "all4")
SOURCES = ("ridge", "random_forest")
CENTERS = ("baseline", "event")
GATES = (0.0, 0.25, 0.5, 0.75, 1.0)


def metric_block(pred: np.ndarray, true: np.ndarray) -> dict:
    diff = pred - true
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": float(np.mean(diff)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detail = pd.read_csv(INPUT / "detail.csv")
    candidate = detail.loc[
        (detail["status"] == "ok")
        & (detail["half_width"] == 24)
        & detail["gate"].isin(GATES)
    ].copy()
    group_keys = ["track", "target_cycle", "variant", "amplitude_source", "center", "seed"]
    best_rows = (
        candidate.sort_values("mae")
        .groupby(group_keys, as_index=False)
        .first()
    )
    feature_columns = [
        "pred_months_to_next_peak",
        "pred_months_to_next_trough",
        "pred_cycle_length",
        "event_peak_center",
        "template_peak_error",
    ]
    categorical = pd.get_dummies(
        best_rows[["variant", "amplitude_source", "center"]],
        drop_first=False,
        dtype=float,
    )
    features = pd.concat(
        [best_rows[feature_columns].reset_index(drop=True), categorical.reset_index(drop=True)],
        axis=1,
    )
    best_rows["best_gate"] = best_rows["gate"]

    prediction_rows = []
    for track in TRACKS:
        for held_out in TARGETS:
            train_mask = (best_rows["track"] == track) & (best_rows["target_cycle"] != held_out)
            test_mask = (best_rows["track"] == track) & (best_rows["target_cycle"] == held_out)
            x_train = features.loc[train_mask]
            x_test = features.loc[test_mask]
            y_train = best_rows.loc[train_mask, "best_gate"]
            model = RandomForestRegressor(
                n_estimators=300,
                max_depth=4,
                min_samples_leaf=3,
                random_state=20211121,
                n_jobs=1,
            )
            model.fit(x_train, y_train)
            predicted_gate = np.clip(model.predict(x_test), 0.0, 1.0)
            test_rows = best_rows.loc[test_mask].copy()
            test_rows["predicted_gate"] = predicted_gate
            prediction_rows.append(test_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions["learned_gate"] = predictions["predicted_gate"].map(
        lambda value: min(GATES, key=lambda gate: abs(gate - value))
    )

    rows = []
    for row in predictions.itertuples(index=False):
        frame = pd.read_csv(
            PROFILE
            / f"{row.track}_TSC{row.target_cycle}_{row.variant}_seed{row.seed}.csv"
        )
        baseline = frame["baseline"].to_numpy(dtype=float)
        true = frame["true"].to_numpy(dtype=float)
        baseline_mae = metric_block(baseline, true)["mae"]
        candidates = {}
        for gate in GATES:
            column = (
                f"{row.center}_{row.amplitude_source}_h24_"
                f"g{int(gate * 100):03d}"
            )
            candidates[gate] = frame[column].to_numpy(dtype=float)
        learned = candidates[float(row.learned_gate)]
        oracle = candidates[float(row.best_gate)]
        rows.append(
            {
                "track": row.track,
                "target_cycle": row.target_cycle,
                "variant": row.variant,
                "amplitude_source": row.amplitude_source,
                "center": row.center,
                "seed": row.seed,
                "predicted_gate_raw": float(row.predicted_gate),
                "learned_gate": float(row.learned_gate),
                "oracle_gate": float(row.best_gate),
                "baseline_mae": baseline_mae,
                "learned_mae": metric_block(learned, true)["mae"],
                "oracle_mae": metric_block(oracle, true)["mae"],
            }
        )
    result = pd.DataFrame(rows)
    result["learned_delta_pct"] = (
        result["learned_mae"] / result["baseline_mae"] - 1
    ) * 100
    result["oracle_delta_pct"] = (
        result["oracle_mae"] / result["baseline_mae"] - 1
    ) * 100
    result.to_csv(OUT / "detail.csv", index=False)
    aggregate = result.groupby(
        ["track", "target_cycle", "variant", "amplitude_source", "center"],
        as_index=False,
    ).agg(
        seeds=("seed", "nunique"),
        baseline_mae=("baseline_mae", "mean"),
        learned_mae=("learned_mae", "mean"),
        oracle_mae=("oracle_mae", "mean"),
        learned_winning_seeds=("learned_mae", "size"),
    )
    aggregate["learned_delta_pct"] = (
        aggregate["learned_mae"] / aggregate["baseline_mae"] - 1
    ) * 100
    aggregate["oracle_delta_pct"] = (
        aggregate["oracle_mae"] / aggregate["baseline_mae"] - 1
    ) * 100
    baseline_by_key = result[
        [
            "track",
            "target_cycle",
            "variant",
            "amplitude_source",
            "center",
            "seed",
            "baseline_mae",
            "learned_mae",
        ]
    ].copy()
    win_counts = (
        baseline_by_key.assign(win=baseline_by_key["learned_mae"] < baseline_by_key["baseline_mae"])
        .groupby(["track", "target_cycle", "variant", "amplitude_source", "center"], as_index=False)["win"]
        .sum()
    )
    aggregate = aggregate.drop(columns=["learned_winning_seeds"]).merge(
        win_counts, on=["track", "target_cycle", "variant", "amplitude_source", "center"], how="left"
    )
    aggregate.to_csv(OUT / "aggregate.csv", index=False)
    payload = {
        "status": "PASS",
        "validation": "leave-one-target-cycle-out",
        "training": "RandomForest gate on two cycles; evaluate held-out cycle",
        "detail_rows": len(result),
        "groups": len(aggregate),
        "default_configuration": "not_selected",
        "learned_better_groups": int((aggregate["learned_delta_pct"] < 0).sum()),
        "oracle_better_groups": int((aggregate["oracle_delta_pct"] < 0).sum()),
    }
    (OUT / "audit.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        aggregate.sort_values("learned_delta_pct")
        .head(30)
        .to_string(index=False)
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
