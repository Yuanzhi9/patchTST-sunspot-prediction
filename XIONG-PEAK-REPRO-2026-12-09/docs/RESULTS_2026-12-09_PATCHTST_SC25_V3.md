# PatchTST SC25 V3 修正结果

> **定位：有效的因果条件组件结果。** 当前 SC25 顶层对照请使用
> `docs/RESULTS_2026-12-09_PATCHTST_SC25_THREEWAY.md`。

## 结论

V3 修正了旧因果条件中的两处定义错误：

1. 单边 Gaussian 改为截至起报点的中心 Gaussian 反射边界；
2. 月序列标准偏度改为 Ramaswamy 的年均轮廓 adjusted third moment。

修正后异常消失。SC25 五个种子的中位峰值：

```text
论文锚点 PatchTST      161.53
因果输入 PatchTST      161.03
```

两组只差约 `0.5 SSN`，不再出现旧版约 35 SSN 的异常断层。

## 同口径真值

真值为 SILSO raw 月均经过中心 Gaussian `sigma=3.6` 平滑。为了保持完整滤波
窗口，主评价到 `2025-07`，共 68 个预测月。

| 模型 | 5-seed 中位曲线峰值 | 峰时 | MAE | RMSE | Bias |
|---|---:|---|---:|---:|---:|
| Gaussian 平滑观测 | 160.74 | 2024-08 | — | — | — |
| 论文锚点 PatchTST | 154.48 | 2024-01 | 12.59 | 15.70 | +4.73 |
| 因果 PatchTST | 156.50 | 2024-01 | 13.93 | 16.65 | +7.82 |

论文锚点组误差略低；因果组峰值更接近观测，但整体正偏差更大。两组峰时都
比观测峰早约 7 个月。

官方 13-month tapered-boxcar 平滑可评价到 `2026-04`，共 77 个月。稳健性
结果保持相同排序：

| 模型 | 13m MAE | 13m RMSE | 13m Bias |
|---|---:|---:|---:|
| 论文锚点 | 11.56 | 14.66 | +4.02 |
| 因果输入 | 12.52 | 15.51 | +6.88 |

## 种子范围

- 论文锚点峰值：`151.08–162.35`
- 因果输入峰值：`157.79–172.57`

因果组种子整体偏高，但量级正常。没有周期验证，不能挑单个 seed 作为最终模型；
图中使用全部种子的中位曲线和 min-max 包络。

## 结论边界

- 当前 68 个月已覆盖上升段、峰值和部分下降段，但未覆盖完整 SC25 下降期。
- 因果 V3 是当前无未来输入的主方案。
- 论文锚点组保留为文献口径对照，不宣称无泄漏。
- 旧 V1/V2 结果只用于错误诊断，不作为最终结果。

## 产物

- 当前顶层图：`results/patchtst_sc25_threeway_comparison_academic.png`
- 当前顶层 PDF：`results/patchtst_sc25_threeway_comparison_academic.pdf`
- Markdown 报告：`reports/PATCHTST_SC25_V3_REPORT.md`
- LaTeX 报告：`reports/PATCHTST_SC25_V3_REPORT.tex`
- 编译后报告：`reports/PATCHTST_SC25_V3_REPORT.pdf`
- SC24 数据图：`results/sc24_dataset_used_academic.png`
- 指标：`results/patchtst_sc25_ramaswamy_metrics.csv`
- 种子指标：`results/patchtst_sc25_ramaswamy_seed_metrics.csv`
- 条件审计：`results/xiong_2021_causal_ramaswamy_audit.json`
