# XPR25-R1-SEQONLY-2026-12-09

三组直接预报对照：

1. 论文锚点先兆输入；
2. 因果先兆输入；
3. 仅使用因果中心 Gaussian 平滑 SSN 序列，不输入 aa、偏度、峰值或谷值。

三组使用相同 PatchTST 主体、训练周期、训练预算、预测区间和五个随机种子。

## 事后口径补正

原 README 未完整披露 `seq_only_smooth` 的实际训练实现。代码快照确认其输入
和目标均做过 `log1p`，损失为曲线 MSE、`0.25 × peak_loss` 与
`0.01 × smooth_loss` 之和；历史训练窗口的 Gaussian 平滑端点还可能受到
对应训练起报点之后最多 14 个月观测的影响。

因此“仅平滑 SSN”不得再被理解为“纯曲线 MSE、逐窗口严格因果”的同口径
基线。完整补正见 [AMENDMENTS.md](AMENDMENTS.md)。

## 结果

- 论文锚点：MAE 12.59，RMSE 15.70，峰值 154.48；
- 因果先兆：MAE 13.93，RMSE 16.65，峰值 156.50；
- 仅平滑 SSN：MAE 14.52，RMSE 16.71，峰值 152.35。

完整结果图：`results/patchtst_sc25_threeway_comparison_academic.png`。
