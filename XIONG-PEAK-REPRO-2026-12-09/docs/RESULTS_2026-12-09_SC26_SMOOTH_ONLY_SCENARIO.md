# SC26 仅平滑 SSN 直接预测

> **状态：文件名历史保留，内容已被
> `docs/RESULTS_2026-12-09_SC26_SMOOTH_ONLY_DIRECT.md` 接替。**

## 边界

现有数据到 2026-04 的平滑序列，SC26 起始谷值尚未发生。本实验只使用平滑
SSN，不加入 aa、偏度、峰值或谷值参数，属于未来情景预测，不是周期起始回测。

## 设置

```text
起报点：2026-04
输入：最近 132 个月
输出：未来 240 个月
训练：历史周期峰值后 18 个月起报
seeds：11, 22, 33, 44, 55
epochs：1500
```

## 直接预测结果

模型只输出一条五 seed 中位曲线。之前的弱/中/强分类已撤回，因为它只是 seed
分位数，不是有物理依据的情景：

```text
直接预测全局峰值：2035-04，166.03
```

SC25 谷值情景为 `2030-07`，平滑 SSN 约 `3.05`。模型给出的 SC26 结束
谷值情景为 `2042-07`。

## 产物

- `results/sc26_smooth_only_raw_forecast.png`
- `results/sc26_smooth_only_raw_forecast.pdf`
- `results/sc26_smooth_only_direct_forecast.csv`
- `results/sc26_smooth_only_direct_forecast.json`
