# V0 + R1A/R1B Ridge 峰值修正方法说明

> ⚠️ **2026-12-02 纠错标记，原文保留不删**
> 本文件有四处需要与代码核对的旧描述：
> 1. 旧 raw 峰谷表（`97.32/97.48` 等）由 raw 预测再做 13 月平滑得到，不能当 raw 月均峰；
> 2. 文中写 Ridge 使用 `log1p`，正式 SC26 A 路径实际传入 `representation="raw"`；
> 3. raw R1B 的 `decline_pct_24m` 使用平滑历史序列计算，不是完整 raw 特征；
> 4. R1A 会在事件中心前后约 24 月整体叠加 raised-cosine 鼓包，改变峰区形状，不是只替换最高点。
> 当前 A/B、无输出平滑的新结果见 `EXPERIMENT_B26M-SC26-AB_2026-12-02.md`。

> 日期：2026-12-01
> 主用途：峰值幅度修正
> 数据口径：raw 与 official 13-month smoothed SSN 完全分轨

## 1. 目的

V0 完整曲线模型能学习周期轮廓，但仍会明显低估峰值。R1A/R1B 不是在重新训练整条曲线，
而是只修正峰区：

- R1B 用目标周期以前已知的周期特征预测下一周期峰值；
- R1A 在预测峰附近施加平滑局部核，把峰幅校准到 R1B 预测值；
- 峰区以外尽量不改动 V0 曲线。

目标是同时比单纯缩放全曲线、只替换单个峰点更平滑，并减少对谷区和下降段的破坏。

## 2. 数据口径

### 2.1 曲线数据

| 轨道 | 数据 | 训练/评价终点 |
|---|---|---|
| raw | SILSO 月均 SSN | 2026-10 |
| 13m | official 13-month smoothed SSN | 2026-04 |

两条轨道分别训练、分别评价，不把 raw 预测与 13m 真值比较，也不把两种口径的 SSN
直接平均。

### 2.2 R1B 特征

预测下一周期峰幅的 W0 特征：

```text
current_peak
previous_peak
decline_pct_24m
cycle_parity
previous_cycle_length
```

预测 SC24 时，特征所属上下文为 SC23，截至 2004-03，距 SC24 起点提前 56 月。

预测 SC25 时，特征所属上下文为 SC24，截至 2016-04，距 SC25 起点提前 44 月。

预测 SC26 时，使用 SC25 在 2026 年预测起点已经可见的峰值和衰减信息。

### 2.3 不使用的数据

可部署的 R1A+R1B 路径不使用：

- 目标周期真实峰幅；
- 目标周期真实峰时；
- 目标周期未来曲线；
- R1A Oracle 的真值校准结果。

独立 R1A Oracle 只用于机制上界，已经排除出正式排名。

## 3. 操作

### 3.1 Ridge 预测峰幅

R1B 的 Ridge 流程为：

```text
SimpleImputer(median)
-> StandardScaler
-> Ridge(alpha=10)
```

在 log1p 表示上拟合下一周期峰值。Ridge 是确定性线性模型，不依赖随机初始化；
因此相同训练数据、相同特征下，五个 seed 的预测峰值相同。

SC26 峰幅预测：

| 轨道 | Ridge 峰幅 |
|---|---:|
| raw | 212.59 |
| 13m | 165.24 |

### 3.2 R1A 局部核

```text
w_H(t) = 0.5 * [1 + cos(pi * |t - t0| / H)],  |t-t0| <= H
w_H(t) = 0,                                     |t-t0| > H
```

当前 `H=24` 月。修正曲线：

```text
y_corr(t) = max[y_V0(t) + delta * w_H(t), 0]
```

通过迭代求 `delta`，使修正后的最高点等于 R1B 预测峰幅。

### 3.3 gated 规则

raw 的可部署规则：

```text
如果 V0 事件头预测峰晚于 V0 曲线原峰：
    以事件头峰位为 R1A 核中心
    将峰幅校准到 Ridge 预测峰幅
否则：
    保持 V0 原曲线
```

SC25 raw 中该门在五 seed 均启用。

SC26 应用时，事件头取第一个 24 月递推 block 的
`months_to_next_peak`，再按 R1A 支持范围截断；不能因为它超出当前 block
就直接丢弃。否则 raw 的全部 seed 会错误回退到 V0。

### 3.4 13m 的最终组合

SC25 13m 的峰值最佳组合不是裸 V0 直接峰修，而是：

```text
V0 曲线
-> 独立 Stage 1 预测事件
-> Stage 2 局部修正
-> R1A/R1B Ridge event 峰修
```

其中 Stage 2 和 R1A 都只使用预测事件。

## 4. 结果

### 4.1 SC25 峰值

| 轨道 | 方法 | 真值峰幅 | 预测峰幅 | 峰值误差 |
|---|---|---:|---:|---:|
| raw | V0 | 216.0 | 106.76 | -109.24 |
| raw | V0 + two-stage | 216.0 | 122.25 | -93.75 |
| raw | V0 + R1A/R1B Ridge gated | 216.0 | **210.61** | **-5.39** |
| 13m | V0 | 160.9 | 102.27 | -58.63 |
| 13m | V0 + two-stage | 160.9 | 112.91 | -47.99 |
| 13m | V0 + two-stage + R1A/R1B Ridge event | 160.9 | **144.59** | **-16.31** |

SC25 raw 的 Ridge 峰修正：

- 峰时预测范围：2024-05 至 2024-10；
- 真值峰时：2024-08；
- 五个 seed 平均峰时绝对误差：1.6 月；
- 整段 RMSE：32.167。

RF 版本峰时也接近，但峰幅误差为 23.03，所以只按峰值标准时 Ridge 更优。

### 4.2 SC26 全历史重训结果

本轮重新进行了：

```text
V0 full-history: 2 tracks x 5 seeds = 10 runs
Stage 1 full-history: 2 tracks x 5 seeds = 10 runs
```

预测 horizon 168 月，block24 无重叠递推，`model.eval()`，最终 clip0。

五 seed 中位结果：

| 轨道 | 方法 | SC25 谷 | SC26 峰 |
|---|---|---|---:|
| raw | V0 | 2030-10 / 1.28 | 2035-11 / 97.32 |
| raw | V0 + R1A/R1B Ridge gated | 2030-10 / 1.28 | 2035-11 / 97.48（1/5 激活；范围 93.77–205.24） |
| raw | V0 + two-stage | 2030-10 / 1.32 | 2035-10 / 112.03 |
| raw | V0 + two-stage + R1A/R1B Ridge event | 2030-10 / 1.32 | **2035-10 / 193.85** |
| 13m | V0 | 2031-01 / 5.50 | 2036-01 / 120.07 |
| 13m | V0 + R1A/R1B Ridge gated | 2031-01 / 5.50 | 2036-01 / 120.07（0/5 激活） |
| 13m | V0 + two-stage | 2031-01 / 5.50 | 2035-06 / 125.67 |
| 13m | V0 + two-stage + R1A/R1B Ridge event | 2031-01 / 5.50 | **2035-06 / 165.24** |

注意：景修选定的 SC26 主模型是 `V0 + R1A/R1B Ridge gated`。该模型在
SC26 raw 中仅 1/5 个 seed 激活；激活 seed 的原始月均峰值精确落在 Ridge
目标 `212.59`，其余 4 个 seed 按规则回退 V0。13m 的五个 seed 均未通过
门控，因此保持 V0。

`V0 + two-stage + R1A/R1B Ridge event` 是“强制在全部 seed 应用 Ridge
目标”的辅助对照，不作为本轮主模型。其 SC26 峰值为 raw
`193.85 @ 2035-10`、13m `165.24 @ 2035-06`。

13m 的 R1B 特征已严格截到 2026-04 起报点，`decline_pct_24m` 使用当时可见的
causal 13m 均值计算，为 `0.3176`；不再使用 2026-10 的后期值。

SC26 没有真值，以上只能作为条件情景，不能计算未来误差或据此宣布普适最优。

## 5. 图与数据

图：

```text
analysis/sc26_v0_two_stage_peak_2026-12-01/fig_sc26_v0_two_stage_peak_triplet_raw.png
analysis/sc26_v0_two_stage_peak_2026-12-01/fig_sc26_v0_two_stage_peak_triplet_smooth13.png
analysis/sc26_v0_two_stage_peak_2026-12-01/fig_sc26_table_style_raw.png
analysis/sc26_v0_two_stage_peak_2026-12-01/fig_sc26_table_style_smooth13.png
analysis/sc26_v0_two_stage_peak_2026-12-01/future_family_raw_evalmode.png
analysis/sc26_v0_two_stage_peak_2026-12-01/future_family_smooth13_evalmode.png
```

数据：

```text
analysis/sc26_v0_two_stage_peak_2026-12-01/r1b_sc26_peak_predictions_checked.csv
analysis/sc26_v0_two_stage_peak_2026-12-01/future_extrema_by_seed.csv
analysis/sc26_v0_two_stage_peak_2026-12-01/future_extrema_summary.csv
analysis/sc26_v0_two_stage_peak_2026-12-01/audit.json
```

本次未使用 skill。
