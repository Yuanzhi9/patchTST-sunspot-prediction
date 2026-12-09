# XPR25-R1-SEQONLY-2026-12-09

三组直接预报对照：

1. 论文锚点先兆输入；
2. 因果先兆输入；
3. 仅使用因果中心 Gaussian 平滑 SSN 序列，不输入 aa、偏度、峰值或谷值。

三组使用相同 PatchTST 主体、训练周期、训练预算、预测区间和五个随机种子。

## 结果

- 论文锚点：MAE 12.59，RMSE 15.70，峰值 154.48；
- 因果先兆：MAE 13.93，RMSE 16.65，峰值 156.50；
- 仅平滑 SSN：MAE 14.52，RMSE 16.71，峰值 152.35。

完整结果图：`results/patchtst_sc25_threeway_comparison_academic.png`。
