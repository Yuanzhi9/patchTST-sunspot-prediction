# New-seed paper figures (2026-12-09)

Primary seeds: `2024, 2025, 2026, 2027, 2028`.

The figures use the cycle-level seed-envelope gate:

```text
target_peak - max_seed(V0 peak) > 0.25 * current_cycle_peak
and all seed event peaks are within H=24 months of their V0 peak
```

Gate status:

- SC24 raw/13m: closed, 0/5.
- SC25 raw/13m: active, 5/5.
- SC26 raw/13m: active, 5/5.

For active fixed models, the figure table and large peak marker report the
median of the five seed-wise calibrated peaks:

```text
SC25 raw:     210.609
SC25 13m:     144.590
SC26 raw:     212.585
SC26 13m:     165.237
```

The plotted fixed curve remains the pointwise median across seeds. Its own
maximum can be slightly lower when seed peak months differ; this distinction
is stated under each figure.

Files:

```text
SC24_raw_main.png/.pdf
SC24_smooth13_main.png/.pdf
SC25_raw_main.png/.pdf
SC25_smooth13_main.png/.pdf
SC26_raw_main.png/.pdf
SC26_smooth13_main.png/.pdf
SC26_true_triplet_selected_literature.png/.pdf
SC24_SC25_validation_metrics.png/.pdf
```

Source evidence:

```text
analysis/GATE_SEED_STABILITY_2026-12-09/paper_newseed/
analysis/GATE_SEED_STABILITY_2026-12-09/train/
```

The old seeds `2019–2023` are retained as replication evidence and are not
used in these paper-facing figures.
