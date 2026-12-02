# SC26 A/B experiment workspace

## Scope

This directory contains a standalone retraining experiment for SC26 raw prediction.
It does not modify or replace the 2026-12-01 result directories.

## Fixed rules

1. Input data ends at 2026-10.
2. Only the raw monthly SSN track is used.
3. SC26 truth is unavailable and must never enter training, features, gating, or ranking.
4. V0 is retrained once for seeds 2019-2023 and shared by both R1B variants.
5. A and B differ only in the R1B decline feature.
6. Raw peak and trough are computed directly from raw monthly curves.
7. No centered or trailing smoothing may be applied to raw forecast outputs.
8. Every curve and prediction must be covered by audit.json.

## Variants

- A: `current_peak_raw`, `previous_peak_raw`, smooth-based `decline_pct_24m`.
- B: `current_peak_raw`, `previous_peak_raw`, raw-based `decline_pct_24m_raw`.

## Layout

```text
checkpoints/   V0 checkpoints
configs/       V0 configs
logs/          training and build logs
v0/            V0 monthly forecasts and auxiliary blocks
r1b/           A/B features, training tables, predictions and leakage audit
curves/        per-seed V0, gated and free curves
figures/       PNG/PDF
audit.json     machine checks
```
