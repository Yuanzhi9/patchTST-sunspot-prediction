# PatchTST 直接预报太阳活动周 25：先兆参数与纯平滑序列对照

**实验编号：** `XPR25-R1-RAMASWAMY-2026-12-09`  
**日期：** 2026-12-09  
**状态：** 五随机种子训练与事后评价完成

## 摘要

本报告比较三种输入方案对 PatchTST 直接预报 SC25 的影响。三组模型使用
相同的 132 个月 raw SSN 序列、相同的 SC12–SC24 监督目标、相同的网络结构、
相同的训练预算和相同的五个随机种子；差异仅在四个周期条件：

```text
aa_max(n-1)
skewness(n-1)
RI_max(n-1)
RI_min(n)
```

论文锚点组直接使用正式论文表值；因果组从截至各周期起报时刻的观测数据重新
构造，并使用中心 Gaussian 反射边界和 Ramaswamy 年均轮廓偏度定义；纯序列组
只输入平滑 SSN，不使用 aa、偏度、峰值或谷值参数。

预测范围与熊 2021 正式稿一致：

```text
2019-11 至 2030-11
```

起报点为 `2019-11`，模型实际输出 `2019-12` 至 `2030-11` 共 132 个月。

主评价使用 SILSO raw 月均重新计算的中心 Gaussian `sigma=3.6` 平滑真值，
完整滤波窗口有效至 `2025-07`，共 68 个月。平滑观测峰值为
`160.74 @ 2024-08`。五 seed 中位曲线结果为：

| 模型 | 峰值 | 峰时 | Gaussian MAE | Gaussian RMSE | Bias |
|---|---:|---|---:|---:|---:|
| PatchTST，论文锚点 | 154.48 | 2024-01 | 12.59 | 15.70 | +4.73 |
| PatchTST，因果输入 | 156.50 | 2024-01 | 13.93 | 16.65 | +7.82 |
| PatchTST，仅平滑 SSN | 152.35 | 2023-09 | 14.52 | 16.71 | +7.38 |

因果输入已达到与论文锚点相同的量级，之前旧版本中约 40 SSN 的断层消失。
论文锚点组整体误差略低；因果组峰值更接近实际观测；纯平滑 SSN 组在 MAE、
RMSE 和峰值上均弱于两组带先兆参数的模型。

## 1. 研究目标与边界

本研究只处理路线 1：直接预测 SC25 完整轮廓，不构建峰值修正分支，不进行
SC22–SC24 周期验证，也不使用 SC25 事后真值选择模型、超参数或随机种子。

训练使用：

```text
目标周期：SC12–SC24，共 13 个周期
输入长度：132 个月
预测长度：132 个月
输入序列：ssn_raw 的 log1p
监督目标：ssn_gaussian 的 log1p
```

历史监督标签只使用不晚于 SC25 起报时刻 `2019-11` 的月份。SC25 在
`2019-11` 之后的真值只在预测文件锁定后读取，用于评价。

## 2. 数据与因果边界

训练和先兆量构造使用项目内构建的原始 SSN 与 aa 数据；事后评价使用
WDC-SILSO V2.0 官方月均数据。

因果条件遵循以下规则：

1. 每个目标周期只读取截至其起始谷值月的 raw SSN；
2. 在截断序列末端使用 reflection padding；
3. 对补边后的序列应用中心 Gaussian 滤波，`sigma=3.6`，截断半径
   `4 sigma=15` 个月；
4. aa 使用截至四年前兆窗口末月的中心 tapered 13-month 平滑；
5. 上一周期偏度使用周期内日历年均值计算 Ramaswamy adjusted third moment；
6. 所有特征记录最早可用日期，且不得晚于对应起报时刻。

SC25 因果条件为：

| 条件 | 数值 |
|---|---:|
| `aa_max_prev` | 21.5396 |
| `skewness_prev` | 0.1618 |
| `ri_max_prev` | 115.1803 |
| `ri_min_target` | 1.4761 |

下图展示 SC25 预报实际使用的上一个周期数据：SC24 raw SSN、中心 Gaussian
轮廓、最后四年 aa，以及由这些数据得到的四个条件值。

![SC24 data used for SC25 causal predictors](../results/sc24_dataset_used_academic.png)

论文锚点条件为：

| 条件 | 数值 |
|---|---:|
| `aa_max_prev` | 21.5309 |
| `skewness_prev` | 0.2521 |
| `ri_max_prev` | 115.3522 |
| `ri_min_target` | 2.1271 |

## 3. PatchTST 模型

两组模型共用以下结构：

```text
input length       132
patch length       11
patch stride       11
patch count        12
d_model            64
attention heads    4
encoder layers     2
feed-forward dim   128
parameters         178,628
horizon            132
```

四个周期条件通过 FiLM 调制 patch 表示。目标在训练集上完成标准化；输入
scaler 和条件 scaler 都只在训练周期拟合。

损失由三部分组成：

```text
masked curve MSE + 0.25 * peak loss + 0.01 * curve smoothness
```

使用 AdamW，固定 1500 epoch，五个随机种子：

```text
11, 22, 33, 44, 55
```

每个种子单独留档；最终曲线报告五个种子的中位曲线和 min-max 包络。

## 4. 评价真值

主真值使用与模型目标相同的中心 Gaussian `sigma=3.6` 处理：

```text
SILSO raw monthly SSN
-> centered Gaussian sigma=3.6
-> complete kernel window only
```

因此主评价区间为 `2019-12` 至 `2025-07`，共 68 个月。

WDC-SILSO 官方 13-month tapered-boxcar 平滑值可到 `2026-04`，共 77
个评价月。它采用不同的平滑定义，仅作为稳健性对照。

## 5. 结果

### 5.1 主评价

| 模型/数据 | 峰值 | 峰时 | MAE | RMSE | Bias |
|---|---:|---|---:|---:|---:|
| Gaussian 平滑观测 | **160.74** | **2024-08** | — | — | — |
| PatchTST，论文锚点 | 154.48 | 2024-01 | **12.59** | **15.70** | +4.73 |
| PatchTST，因果输入 | 156.50 | 2024-01 | 13.93 | 16.65 | +7.82 |
| PatchTST，仅平滑 SSN | 152.35 | 2023-09 | 14.52 | 16.71 | +7.38 |
| Xiong et al. 2021 | 140.16 | 2024-03 | — | — | — |
| Lu et al. 2022 | 145.24 | 2024-10 | — | — | — |

### 5.2 13 月平滑稳健性检查

| 模型 | MAE | RMSE | Bias |
|---|---:|---:|---:|
| PatchTST，论文锚点 | 11.56 | 14.66 | +4.02 |
| PatchTST，因果输入 | 12.52 | 15.51 | +6.88 |
| PatchTST，仅平滑 SSN | 13.56 | 15.94 | +5.68 |

排序与主评价一致。

### 5.3 种子范围

```text
论文锚点组峰值：151.08–162.35
因果输入组峰值：157.79–172.57
仅平滑 SSN 组峰值：152.93–166.32
```

因果组种子整体略偏高，但处于与论文基准相同的量级。

### 5.4 图件

![SC25 PatchTST comparison](../results/patchtst_sc25_threeway_comparison_academic.png)

## 6. 讨论

论文锚点组的 MAE 和 RMSE 略低，说明正式论文表中的先兆量具有较强解释力。
因果组峰值更接近同口径平滑观测，但曲线整体正偏差更大，说明模型在上升段和
峰后段有高估。

两组带先兆参数的模型峰时都为 `2024-01`，比 Gaussian 平滑观测峰时
`2024-08` 早约 7 个月。仅平滑 SSN 组峰时更早。当前主要剩余误差不是简单
由参数数量决定，而是峰时偏早和峰顶附近轮廓形态。

因果输入在修正后不再产生异常低峰，说明中心 Gaussian 边界方式和 Ramaswamy
年均轮廓偏度是两项关键定义。旧版本的单边核和月序列偏度不能用于主结论。

## 7. 限制

1. 当前评价覆盖 68 个月，包含上升段、峰值和部分下降段，但未覆盖完整 SC25。
2. 训练集只有 13 个完整历史周期，种子离散仍然明显。
3. 论文锚点分支不是严格实时输入，只作为论文口径对照。
4. 未进行周期验证；模型选择流程不能基于 SC22–SC24 或 SC25 真值调参。
5. 2026-01 至 2026-04 的官方 13m 平滑值仍为 provisional，稳健性结果可能随
   SILSO 修订变化。

## 8. 复现入口

```bash
python3 scripts/build_patchtst_datasets_ramaswamy.py
python3 scripts/audit_patchtst_leakage.py \
  --experiment-id XPR25-R1-SEQONLY-2026-12-09
python3 scripts/train_patchtst_sc25.py \
  --experiment-id XPR25-R1-SEQONLY-2026-12-09 \
  --arm paper --seeds 11 22 33 44 55 --epochs 1500
python3 scripts/train_patchtst_sc25.py \
  --experiment-id XPR25-R1-SEQONLY-2026-12-09 \
  --arm causal_ramaswamy --seeds 11 22 33 44 55 --epochs 1500
python3 scripts/train_patchtst_sc25.py \
  --experiment-id XPR25-R1-SEQONLY-2026-12-09 \
  --arm seq_only_smooth --seeds 11 22 33 44 55 --epochs 1500
python3 scripts/evaluate_and_plot_patchtst_sc25.py \
  --experiment-id XPR25-R1-SEQONLY-2026-12-09 \
  --arm-a paper --arm-b causal_ramaswamy \
  --arm-c seq_only_smooth --output-prefix patchtst_sc25_threeway
python3 scripts/plot_patchtst_sc25_threeway_comparison.py
```

## 9. 结论

V3 结果表明，在统一数据和中心 Gaussian 口径后，PatchTST 的两种先兆输入
都达到了合理量级。论文锚点组整体误差略低；因果输入组更接近实际峰值，但
峰顶平台和峰后段存在高估。纯平滑 SSN 序列能够恢复大致的周期轮廓，但整体
误差最大，说明额外先兆参数仍有增益。当前结果可作为路线 1 的正式初版结果，
但仍需在获得完整 SC25 下降段后继续检验。

