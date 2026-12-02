# 峰值误差最佳模型：独立重跑与学术缺陷审计

> 日期：2026-12-01
> 范围：SC24、SC25；raw 与 13m 分轨；五 seed
> 指标：先对每个 seed 计算 `|预测峰幅 - 真值峰幅|`，再对五 seed 取平均
> 机器审计：PASS

## 1. 先纠正上一轮排名错误

上一轮使用“五 seed 有符号误差均值的绝对值”排序。该算法允许正负误差互相抵消，
不能作为峰值误差排名。

本轮改为：

```text
每 seed: abs(pred_peak - true_peak)
汇总: mean over seeds
```

修正后，SC24 的单周期最佳发生变化，因此上一轮“SC24 raw 峰值误差 1.53、
SC24 13m 0.19”不能作为最终排名。它们分别是正负误差抵消后的均值偏差，
不是平均绝对峰值误差。

## 2. 每个周期的最佳

独立重跑后的结果：

| 周期/轨道 | 峰值幅度误差最小方法 | 平均绝对误差 | seed 标准差 | 峰值时间误差 | 同方法 RMSE |
|---|---|---:|---:|---:|---:|
| SC24 raw | PR24 base + 两步法 | 9.97 | 5.95 | 6.8 月 | 24.685 |
| SC25 raw | V0 + R1A/R1B-Ridge gated | 5.39 | 0.00 | 1.6 月 | 32.167 |
| SC24 13m | V3 | 3.40 | 2.23 | 7.4 月 | 11.813 |
| SC25 13m | V0 + 两步法 + R1A/R1B-Ridge event | 16.31 | 0.00 | 8.2 月 | 15.777 |

并列情况：

- SC24 raw 的 `PR24 base + 两步法` 与其峰修版并列；峰修门没有激活，误差不变。
- SC25 13m 的 `V0 + 两步法 + 峰修 event` 与
  `V3 + 两步法 + 峰修 event` 峰值误差并列 `16.31`。按 RMSE 二次判定，
  V0 版本 `15.777` 优于 V3 版本 `18.872`。

## 3. 跨周期综合最佳

raw 与 13m 的 SSN 范围不同，不能直接平均两者的绝对 SSN 误差。

### raw 综合

| 方法 | SC24 峰值误差 | SC25 峰值误差 | 平均 | 最差周期 |
|---|---:|---:|---:|---:|
| **V0 + R1A/R1B-Ridge gated** | **20.53** | **5.39** | **12.96** | **20.53** |
| V0 + R1A/R1B-RF gated | 20.53 | 23.03 | 21.78 | 23.03 |
| PR24 base + 两步法 + 峰修 | 9.97 | 61.90 | 35.94 | 61.90 |
| V3 + R1A/R1B gated | 17.78 | 57.34 | 37.56 | 57.34 |

raw 综合最佳：`V0 + R1A/R1B-Ridge gated`。

### 13m 综合

| 方法 | SC24 峰值误差 | SC25 峰值误差 | 平均 | 最差周期 |
|---|---:|---:|---:|---:|
| **V0 + 两步法 + 峰修 event** | **10.18** | **16.31** | **13.25** | **16.31** |
| **V3 + 两步法 + 峰修 event** | **10.18** | **16.31** | **13.25** | **16.31** |
| V0 + R1A/R1B-Ridge gated | 5.75 | 24.20 | 14.97 | 24.20 |

13m 综合峰值误差并列最小；按 RMSE，`V0 + 两步法 + 峰修 event` 更优。

### 跨 raw/13m 的统一排名

为消除 SSN 幅度尺度差异，将绝对峰值误差除以该目标周期的真实峰值，得到相对误差：

```text
relative error = abs(pred_peak - true_peak) / true_peak
```

| 方法 | 四条件平均相对误差 | 最差条件 |
|---|---:|---:|
| **V0 + R1A/R1B-Ridge gated** | **9.13%** | **15.04%** |
| V0 + R1A/R1B-Ridge base/event/selective | 10.79% | 21.79% |
| V0 + R1A/R1B-RF gated | 13.31% | 23.59% |
| PR24 base + 两步法 + 峰修 | 17.80% | 29.28% |

如果必须给出一个跨两轨、跨两周期的单一方法，归一化峰值排名选：

```text
raw:   V0 + R1A/R1B-Ridge gated
13m:   V0 + R1A/R1B-Ridge gated
```

统一名称：`V0 + R1A/R1B-Ridge gated`。但按每个轨道各自的跨周期峰值最优，
13m 仍应选 `V0 + 两步法 + 峰修 event`。

## 4. V0 + 两步法 + 峰修

| 条件 | 方法 | 平均绝对峰值误差 | RMSE |
|---|---|---:|---:|
| raw SC24 | V0 + 两步法 + 峰修 gated | 25.73 | 29.502 |
| raw SC25 | V0 + 两步法 + 峰修 gated | 82.40 | 32.999 |
| 13m SC24 | V0 + 两步法 + 峰修 event | 10.18 | 13.099 |
| 13m SC25 | V0 + 两步法 + 峰修 event | **16.31** | **15.777** |

结论：该组合只在 SC25 13m 形成明确峰值收益；raw 两周期均未改善峰值误差。

## 5. 独立重跑和一致性

重新训练 Stage 1：

```text
2 tracks x 2 cycles x 5 seeds = 20 runs
```

结果：

- `event_pred.npy` 最大差异：`0`
- `event_mask.npy` 最大差异：`0`
- 本次新增的 14 方法 x 4 条件排名完全一致；并入旧 Ridge/RF 变体后共比较 24 种方法
- 峰值幅度指标最大差异：`0`
- 峰值时间指标最大差异：`0`

完整曲线 checkpoint 重放：

| 模型 | 重放最大绝对差 |
|---|---:|
| PR24 base | `5.21e-5` |
| V0 | `7.50e-5` |
| V3 | `5.33e-5` |

差异仅为 GPU 浮点误差。

## 6. 数据泄漏检查

| 检查 | 结果 |
|---|---|
| 训练截止早于目标周期 | PASS |
| 目标周期真值篡改后预测不变 | PASS，最大变化 `7.63e-5` |
| Stage 1 mask 仅由预测事件月份生成 | PASS |
| Stage 2 使用预测事件，不使用真实事件 | PASS |
| R1B 特征早于目标周期 | PASS，SC24 提前 56 月、SC25 提前 44 月 |
| 独立 R1A Oracle 排除 | PASS |
| raw/13m 分轨评价 | PASS |
| 五 seed 与配置哈希 | PASS |

数值数据泄漏未发现。

## 7. 学术缺陷审查

按 `idea-evaluator` 的 fatal-flaws 框架检查：

| 缺陷 | 严重度 | 判断 |
|---|---|---|
| 同周期选模偏差 | MAJOR | SC24/25 同时用于选“最佳”和报告成绩，因此只能称验证集内最佳，不能称无偏泛化最佳 |
| 周期样本只有两个 | MAJOR | 不同周期的胜者会变化，综合最佳只基于两周期 |
| 基线不足 | MINOR/不成立 | 已包含 PR24 base、V0、V3、两步法及各峰修版本 |
| 无失败案例 | 不成立 | raw 与 13m、SC24 与 SC25 的失败条件均已报告 |
| 数值泄漏 | 不成立 | 独立重跑、篡改和特征时点检查均通过 |

结论：

- **峰值误差数值可信，计算和防泄漏通过。**
- **单周期最佳是验证集内的描述性结论。**
- **综合最佳同样是这两个验证周期内选出的结果，不具有独立泛化证明。**
- 最终无偏验证仍需等待 SC26 真值或新的未参与选模周期。

学术判定：**Accept with Revisions**。可以报告“在本轮 SC24/25 验收中峰值误差最小”，
不能报告“模型已被证明普适峰值最优”。

## 8. 图件

逐周期峰值误差：

```text
analysis/peak_error_audit_2026-12-01/fig_peak_error_by_cycle.png
analysis/peak_error_audit_2026-12-01/fig_peak_error_by_cycle.pdf
```

分轨跨周期综合：

```text
analysis/peak_error_audit_2026-12-01/fig_peak_error_cycle_composite.png
analysis/peak_error_audit_2026-12-01/fig_peak_error_cycle_composite.pdf
```

跨轨归一化综合：

```text
analysis/peak_error_audit_2026-12-01/fig_peak_error_overall_normalized.png
analysis/peak_error_audit_2026-12-01/fig_peak_error_overall_normalized.pdf
```

数据：

```text
analysis/peak_error_audit_2026-12-01/cycle_peak_ranking_rerun.csv
analysis/peak_error_audit_2026-12-01/cycle_composite_peak_ranking.csv
analysis/peak_error_audit_2026-12-01/normalized_overall_peak_ranking.csv
analysis/peak_error_audit_2026-12-01/leakage_checks.csv
analysis/peak_error_audit_2026-12-01/stage1_reproducibility.csv
analysis/peak_error_audit_2026-12-01/audit_summary.json
```

本次使用了 `idea-evaluator` 的 fatal-flaws 框架；模型数值结论来自独立重跑和审计，
不是由 skill 推导。
