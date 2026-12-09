# PatchTST SC25 初次直接预报结果

> **状态：SUPERSEDED。** 本页的因果峰值约 `119` 来自错误的单边 Gaussian
> 和月序列偏度定义，不得作为现役结果。请使用
> `docs/RESULTS_2026-12-09_PATCHTST_SC25_THREEWAY.md`。

## 结论

两种条件数据集都已使用同一套 PatchTST 结构、同一时间范围和相同的五个随机
种子完成 SC25 直接预报。

- 同口径 Gaussian 平滑观测峰值为 `160.74 SSN`，峰时 `2024-08`。
- 论文锚点组 5-seed 中位峰值：`154.48 SSN`，峰时 `2024-01`。
- 因果输入组 5-seed 中位峰值：`119.21 SSN`，峰时 `2024-10`。
- 论文锚点组整体明显更好：`MAE=12.59`、`RMSE=15.70`；
  因果输入组为 `MAE=13.26`、`RMSE=19.23`，并存在约 `-11.01` 的持续低估偏差。
- 现有真值覆盖起报后 68 个月，已经包含 SC25 峰值，但还没覆盖完整下降段。

## 实验设置

```text
输入长度       132 个月
预测范围       2019-12 至 2030-11，132 个月
训练目标周期   SC12–SC24，共 13 个周期
输入序列       ssn_raw 的 log1p
监督目标       ssn_gaussian 的 log1p
PatchTST       patch=11, stride=11, d_model=64, heads=4, layers=2
训练           1500 epoch，AdamW，固定预算
随机种子       11, 22, 33, 44, 55
周期验证       未做
SC25 真值调参  未做
```

训练标签只使用不晚于 SC25 起报点 `2019-11` 的平滑值；SC24 末尾超过该时刻
的目标位置使用 masking。SC25 在 `2019-12` 之后的实测数据在预测文件写出后
才读取用于评价。

## 平滑真值评价

主真值由 WDC-SILSO 官方 raw 月均 SSN 重新按熊 2021 的
`sigma=3.6` 做中心 Gaussian 平滑得到。为了不让卷积边界使用反射或补齐值，
只保留完整 `±15` 个月窗口都落入观测区间的月份：

```text
2019-12 至 2025-07，共 68 个月
```

因此这不是完整 SC25 曲线验证，但已覆盖上升段、峰值和部分下降段。

| 数据集 | 峰值 | 峰时 | 峰值误差 | 峰时误差 | MAE | RMSE | Bias |
|---|---:|---|---:|---:|---:|---:|---:|
| 平滑观测 | 160.74 | 2024-08 | — | — | — | — | — |
| 论文锚点 | 154.48 | 2024-01 | -6.25 | -7 月 | 12.59 | 15.70 | +4.73 |
| 因果重算 | 119.21 | 2024-10 | -41.52 | +2 月 | 13.26 | 19.23 | -11.01 |

WDC-SILSO 官方 13-month tapered-boxcar 平滑值可到 `2026-04`，共 77 个
评价月。它使用不同的平滑定义，只作稳健性对照：

| 数据集 | 13m MAE | 13m RMSE | 13m Bias |
|---|---:|---:|---:|
| 论文锚点 | 11.56 | 14.66 | +4.02 |
| 因果重算 | 12.98 | 18.33 | -10.78 |

论文对照：

```text
Xiong et al. 2021: 140.16 @ 2024-03
Lu & Xiong 2022:   145.24 @ 2024-10
```

## 种子离散度

- 论文锚点组峰值范围约 `151.08–162.35`，种间离散明显。
- 因果输入组峰值范围约 `117.17–140.82`，离散更大。
- 因没有周期验证且样本只有 13 个，不能根据这一点继续挑“最好”的种子。

## 产物

- 旧图已按清理清单删除。当前顶层图见
  [patchtst_sc25_threeway_comparison_academic.png](../results/patchtst_sc25_threeway_comparison_academic.png)。
- 汇总指标：[patchtst_sc25_metrics.csv](../results/patchtst_sc25_metrics.csv)
- 各种子指标：[patchtst_sc25_seed_metrics.csv](../results/patchtst_sc25_seed_metrics.csv)
- 同口径真值比较：[patchtst_sc25_matched_truth_comparison.csv](../results/patchtst_sc25_matched_truth_comparison.csv)
- 13m 稳健性比较：[patchtst_sc25_smooth13_robustness.csv](../results/patchtst_sc25_smooth13_robustness.csv)
- 评价记录：[patchtst_sc25_evaluation.json](../results/patchtst_sc25_evaluation.json)

完整运行目录：

```text
experiments/XPR25-R1-2026-12-09/runs/20261209T114436Z_paper_full/
experiments/XPR25-R1-2026-12-09/runs/20261209T114436Z_causal_full/
```

## 解释边界

论文锚点分支使用正式稿表中的中心平滑和事后统计量，只用于比较，不宣称无泄漏。
因果分支只使用起报时刻可得的数据。以当前 68 个月同口径平滑真值看，论文锚点
分支明显优于因果分支，尤其没有因果分支的系统性低估。负偏差不是想当然的
“平滑噪声”，而是当前主模型需要解释的误差。第 2 条路线不在本轮继续展开。

进一步的条件替换诊断表明，SC25 四项条件互换只能造成约 `3–4 SSN` 的峰值变化，
不能解释约 35 SSN 的主差距。主差距来自两组训练得到的条件响应和模型函数不同。
因此本结果不能解释为“因果化导致峰值下降 35”。详见
[差异诊断](DIAGNOSTIC_2026-12-09_PATCHTST_SC25.md)。
