# B26M-26YUCE — SC26 全流程重训、Ridge gated / free 双口径预测

> ⚠️ **2026-12-02 纠错标记，原文和数值保留不删**
> 本文件中的 raw 峰谷汇总曾对 raw 预测再次执行 13 月中心平滑，导致
> `97.48 / 202.82 / 93.77–205.24` 以及 raw 谷值等汇总不可作为 raw 月均峰谷。
> raw 训练、checkpoint 和逐月预测文件未受影响。
> 后续有效结果见 `EXPERIMENT_B26M-SC26-AB_2026-12-02.md`：
> raw 直接峰中位 V0=`102.52`、A-free=`212.59`、B-free=`219.02`，
> 且旧 `26yuce/` 不作为新实验的替代或覆盖。

| 字段 | 内容 |
|---|---|
| 日期 | 2026-12-01 |
| 实验ID | `B26M-26YUCE` |
| 类型 | 训练实验 |
| 状态 | `COMPLETE_PASS_PENDING_REVIEW` |
| 目的 | 修正 Stage1 标签后，重新训练 SC26 主模型，并同时比较 Ridge gated 与 free |
| 改动变量 | Stage1 事件标签语义修正；新增 Ridge free 诊断曲线 |
| 对照基线 | `analysis/sc26_v0_two_stage_peak_2026-12-01`（旧结果作废） |
| 训练入口 | `scripts/run_26yuce_2026-12-01.sh` |
| features | `month_sin`, `month_cos`, `ssn` |
| 主模型 | `V0 + R1A/R1B Ridge gated` |
| 诊断模型 | `V0 + R1A/R1B Ridge free` |
| 种子 | `2019, 2020, 2021, 2022, 2023` |
| 归档 | `/output/PR24-MULTITASK-EXTREMA/26yuce/` |

## 坑清单回顾

- Stage1 四头必须是 `峰幅、峰时、谷幅、谷时`；不能复用 V0 的
  `峰幅、峰时、谷时、周期长度`。
- 所有未来预测必须 `model.eval()`。
- 递归 block24、horizon168，最终 `clip0`。
- SC26 无真值，不能用于训练、门控选择或模型排名。
- 旧 SC26 Stage1 因标签语义错误，全部作废。
- 门控使用首个 V0 block 的 `months_to_next_peak`，截断到 R1A 支持范围，
  只有晚于 V0 原峰才应用 Ridge。
- Ridge free 始终在 V0 曲线自身峰位应用 Ridge 目标，不移动峰时。

## 数据

| 轨道 | 文件 | 时间范围 | SHA256 |
|---|---|---|---|
| raw | `sunspot_with_cycle_monthly_2026-10.csv` | 1749-01–2026-10 | `675f5ab2bc88ef7a92734b8d87d1fbc6f12be587f4f4f9652a6a7b58d4eff69c` |
| smooth13 | `sunspot_with_cycle_smoothed13_2026-04.csv` | 1749-07–2026-04 | `97590679284b483b2a56df5e04d38a04f35b3f1412ce2d6be9be15afc7b63929` |

raw 最后三个月 `2026-08–2026-10` 为 provisional；13m 有效终点为
`2026-04`。

## 配置

```yaml
model: PatchTST
seq_len: 132
pred_len: 24
patch_len: 36
stride: 18
d_model: 128
n_heads: 8
e_layers: 2
d_ff: 2048
dropout: 0.2
fc_dropout: 0.2
head_dropout: 0.0
revin: 1
epochs: 50
batch_size: 32
learning_rate: 3e-4
validation_early_stopping: false
horizon: 168
block_size: 24
postprocessing: clip0
```

## 可证伪假设

- gated 在门控通过时，曲线峰等于 R1B Ridge 目标；
- gated 未通过时，曲线必须逐值等于 V0，不得静默应用目标；
- free 在所有 seed 上，原始曲线峰等于同一 R1B Ridge 目标；
- 若 gated 与 free 峰值仍大幅分裂，说明差异来自门控而非 Ridge 训练。

## 训练与生成命令

```bash
bash scripts/run_26yuce_2026-12-01.sh
```

## 预检结果

- Stage1 修正后 raw 谷幅范围：`0–44.7`。
- Stage1 修正后 smooth13 谷幅范围：`0–18.6`。
- 旧 Stage1 谷幅 `290–389` 的语义错误已消失。
- 首次启动误用 8 路并行，违反 SOP 串行铁律；该批已整体隔离到
  `26yuce_parallel_invalid_20261201/`，不进入正式结果。
- 随后按串行启动，但实测 GPU 利用率约 11%、显存 746 MiB / 32 GB。
- 景修明确要求充分利用算力；已在 SOP 登记本实验级 8 路并发例外。
- 串行半成品隔离到 `26yuce_serial_partial_20261201/`，正式批次从空目录重跑。

## 结果

- 20/20 模型完成，全部 50/50 epoch。
- 20/20 config、20/20 checkpoint、20 条 V0/Stage1 预测齐全。
- `audit.json = PASS`；每条曲线 168 行，NaN=0，负值=0。
- Ridge gated / free 的激活目标逐 seed 精确核对通过。

### 主模型 `Ridge gated`

| 轨道 | 门控激活 | 峰值中位 | 峰值范围 |
|---|---:|---:|---:|
| raw | 1/5 | 2035-11 / 97.48 | 93.77–205.24 |
| smooth13 | 0/5 | 2036-01 / 120.07 | 103.92–123.78 |

### 对照 `Ridge free`

| 轨道 | 应用数 | 峰值中位 | 曲线峰 |
|---|---:|---:|---:|
| raw | 5/5 | 2035-11 / 202.82 | 212.59 |
| smooth13 | 5/5 | 2036-01 / 165.24 | 165.24 |

## 结论

1. Stage1 标签修正通过；谷幅回到合理物理范围。
2. Ridge gated 在 SC26 仍出现明显 seed 分支，不能把激活上界当主中位结果。
3. Ridge free 证明 Ridge 峰幅本身稳定；差异来自门控是否放行。
4. 景修选定的主模型保持 Ridge gated；free 仅作并列诊断线，不替换主模型。
5. SC26 无未来真值，本实验只形成条件情景，不作未来精度排名。

## 自检

- [x] V0 10/10
- [x] Stage1 10/10
- [x] 20 个 checkpoint
- [x] gated / free 逐 seed 峰目标核对
- [x] 168 行、无 NaN、无负值
- [x] PNG + PDF
- [x] result.txt
- [x] experiment_history.md
- [x] diary/2026-12-01.md

本次未使用 skill。
