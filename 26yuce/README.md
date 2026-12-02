# 26yuce：SC26 重训归档

> ⚠️ **2026-12-02 纠错标记：raw 峰谷汇总作废，文件保留**
> `future_extrema_summary.csv`、`future_extrema_by_seed.csv`、对应图和本文旧摘要
> 对 raw 输出再次做了 13 月中心平滑，不能作为 raw 峰谷。
> checkpoint、config、训练日志和 `forecasts/raw/` 逐月预测未受影响。
> 新结果见 `../EXPERIMENT_B26M-SC26-AB_2026-12-02.md` 和 `../sc26_ab_2026-12-02/`。

> 创建日期：2026-12-01
> 主模型：`V0 + R1A/R1B Ridge gated`
> 对照版：`V0 + R1A/R1B Ridge free`（取消门控，始终在 V0 峰位应用 Ridge 目标）
> 状态：20/20 训练完成，审计 PASS，待景修审核；不批准 push。

## 数据口径

- raw：`sunspot_with_cycle_monthly_2026-10.csv`，截至 2026-10。
- smooth13：`sunspot_with_cycle_smoothed13_2026-04.csv`，截至 2026-04。
- 输入特征：`month_sin`、`month_cos`、`ssn`。
- SC26 真值不存在，不进入训练、峰幅预测或门控。

## 训练任务

- V0 all4：2 tracks × 5 seeds = 10 runs。
- Stage1 event-only：2 tracks × 5 seeds = 10 runs。
- 固定 50 epoch，无验证集早停。
- eval mode、block24、horizon168、最终 clip0。

## 峰值修正

- R1B Ridge `alpha=10`，仅使用 SC25 当前可见特征。
- R1A：H24 raised-cosine 局部峰修正。
- gated：首个 V0 block 事件峰晚于 V0 原峰时应用 Ridge 目标，否则回退 V0。
- free：不设门控，始终在 V0 原峰应用 Ridge 目标。

## 结果摘要

- gated raw：门控 `1/5`，官方平滑峰 `97.48 @2035-11`，范围
  `93.77–205.24`。
- gated smooth13：门控 `0/5`，峰 `120.07 @2036-01`，
  范围 `103.92–123.78`。
- free raw：`5/5` 应用，官方平滑峰 `202.82 @2035-11`，
  原始月均曲线峰 `212.59`。
- free smooth13：`5/5` 应用，峰 `165.24 @2036-01`。

正式图见 `figures/`，完整运行日志见 `RUN_LOG.md`，机器审计见
`audit.json`，摘要清单见 `MANIFEST.json`。

## 目录

```text
26yuce/
  README.md
  MANIFEST.json
  configs/
  logs/
  checkpoints/
  v0/
  stage1_events/
  forecasts/
  figures/
  tables/
  audit.json
```

本次未使用 skill。
