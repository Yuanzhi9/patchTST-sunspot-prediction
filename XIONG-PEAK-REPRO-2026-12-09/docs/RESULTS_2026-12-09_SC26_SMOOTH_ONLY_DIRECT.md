# SC26 仅平滑 SSN 直接预测

## 重要边界

当前实验形式起报点为 `2026-04`，但官方 13-month 中心平滑在 `2026-04`
使用截至 `2026-10` 的 raw 观测。因此当前结果只保留为方法演示，不能作为
无泄漏实时预测。

## 模型直接输出

- 输入：132 个月平滑 SSN
- 输出：240 个月
- 无 aa、偏度、峰值、谷值参数
- 无弱/中/强分类
- 五 seed 中位曲线全局峰值：`2035-04，166.03`

## 产物

- `results/sc26_smooth_only_raw_forecast.png`
- `results/sc26_smooth_only_raw_forecast.pdf`
- `results/sc26_smooth_only_direct_forecast.csv`
- `results/sc26_smooth_only_raw_forecast.json`
