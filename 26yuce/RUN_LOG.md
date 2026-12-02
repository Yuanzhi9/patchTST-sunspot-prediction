# B26M-26YUCE Run Log

> ⚠️ **2026-12-02 纠错标记，运行日志保留**
> 本日志后面的 raw 峰谷摘要是旧的后处理结果：raw 曲线又被中心 13 月平滑。
> 这些 raw 峰谷值不可用于汇报；训练、checkpoint、配置和逐月预测有效。
> 后续 correct 对照见 `../EXPERIMENT_B26M-SC26-AB_2026-12-02.md`。

> 日期：2026-12-01
> 状态：`PASS_PENDING_USER_REVIEW`
> 正式结果目录：`/output/PR24-MULTITASK-EXTREMA/26yuce`

## 运行命令

```bash
bash scripts/run_26yuce_2026-12-01.sh
```

## 执行记录

- 首次误启动 8 路并行；已停止并隔离到
  `26yuce_parallel_invalid_20261201/`。
- 随后验证串行时 GPU 利用率约 11%、显存 746 MiB / 32 GB。
- 景修明确要求充分利用算力；已登记本实验级 8 路并发例外。
- 串行半成品隔离到 `26yuce_serial_partial_20261201/`。
- 正式批次 `2026-12-01 15:45:52 UTC` 启动，8 路并行，
  约 `2026-12-01 15:49:37 UTC` 完成训练、修正和制图。
- 并发运行时 GPU 利用率 `100%`，显存约 `5.9 GB / 32 GB`。

## 完整性

```text
V0 checkpoints / forecasts: 10 / 10
Stage1 checkpoints / forecasts: 10 / 10
configs: 20 / 20
logs: 20 / 20
epochs: 50 / 50 each
forecast rows: 168 / 168 each
NaN: 0
negative forecast values: 0
```

## Stage1 标签修正

- 旧脚本误用 V0 标签：`峰幅、峰时、谷时、周期长度`。
- 新脚本使用 Stage1 标签：`峰幅、峰时、谷幅、谷时`。
- 修正后 Stage1 谷幅范围：
  raw `0–44.7`，smooth13 `0–18.6`。
- 旧 Stage1 的谷幅 `290–389` 语义错误已消除。

## SC26 中位结果

### 主模型 Ridge gated

- raw：门控 `1/5`；官方 13m 平滑峰 `2035-11 / 97.48`，
  范围 `93.77–205.24`。
- smooth13：门控 `0/5`；峰 `2036-01 / 120.07`，
  范围 `103.92–123.78`。
- 未激活 seed 逐点保持 V0；激活 seed 原始曲线峰精确等于 Ridge 目标。

### 对照 Ridge free

- raw：`5/5` 应用；官方 13m 平滑峰 `2035-11 / 202.82`，
  范围 `202.02–203.63`；原始月均曲线峰为 `212.59`。
- smooth13：`5/5` 应用；峰 `2036-01 / 165.24`。

## 正式图

- `figures/SC26_gated_vs_free_raw.png/pdf`
- `figures/SC26_gated_vs_free_smooth13.png/pdf`
- `figures/future_family_raw_evalmode.png/pdf`
- `figures/future_family_smooth13_evalmode.png/pdf`
- `figures/fig_sc26_v0_two_stage_peak_triplet_raw.png/pdf`
- `figures/fig_sc26_v0_two_stage_peak_triplet_smooth13.png/pdf`
- `figures/fig_sc26_table_style_raw.png/pdf`
- `figures/fig_sc26_table_style_smooth13.png/pdf`

## 审计

- `audit.json`: `PASS`
- SC26 无未来真值。
- Ridge gated 保持景修选定的主模型身份。
- Ridge free 仅为无门控对照，不替换主模型。

本次未使用 skill。
