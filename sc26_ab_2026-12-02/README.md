# B26M-SC26-AB

SC26 raw A/B retraining experiment, 2026-12-02.

## Result

- A R1B Ridge raw prediction for SC26: `212.585066`
- B R1B Ridge raw prediction for SC26: `219.019569`
- Retrained V0 five-seed median peak: `102.520103 @ 2035-12`
- Gate activation: `1/5`
- A gated median/range: `105.659348`, `97.643898–212.585066`
- B gated median/range: `105.659348`, `97.643898–219.019569`
- A free / B free: `212.585066` / `219.019569`
- Trough median: `2030-08 / 0.00`

All raw extrema are direct monthly extrema. No post-prediction smoothing was
applied.

R1A is an additive raised-cosine correction over `center ± 24 months`, not a
single-point replacement. For the active seed, it changes 47 monthly values
and therefore changes the local peak shoulders as well as the summit. The
figure's right panel shows the active seed and the full R1A support region.

## Audit

`audit.json` status: `PASS`.

- Five V0 runs completed 50 epochs.
- V0 seeds were trained with five concurrent workers; GPU utilization was about
  100%, memory use about 3.7 GB, and no worker crashed.
- Five forecasts contain 168 rows each, with no NaN or negative values.
- Target masking and perturbation checks: 6/6 pass.
- Truncation-to-origin checks: 6/6 pass, prediction difference exactly zero.
- SC26 target truth is unavailable and was not used.

## Files

- `figures/SC26_AB_raw_forecast.png`
- `figures/SC26_AB_raw_forecast.pdf`
- `figures/fig05_sc26_ab_peak_zoom.png`
- `figures/fig05_sc26_ab_peak_zoom.pdf`
- `curves/curve_summary.csv`
- `curves/curve_detail.csv`
- `r1b/r1b_AB_predictions.csv`
- `r1b/A_SC26_features.csv`
- `r1b/B_SC26_features.csv`
- `r1b/A_SC26_train.csv`
- `r1b/B_SC26_train.csv`
- `audit.json`

## Reproduce

```bash
bash scripts/run_sc26_ab_2026-12-02.sh
```

The training entry does not modify the 2026-12-01 result directories.
