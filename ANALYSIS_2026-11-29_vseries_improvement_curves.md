# PR24 V 系列改善配置与曲线图（2026-11-29）

## 1. 口径

本文的“改善”只表示同一 track、同一目标周期、同一 evaluation method 下，
优化曲线相对原曲线的 MAE 降低。不同 horizon、不同轨道的结果不能横比。

主配置仍未选择。表中既有正式五 seed 局部结果，也有 post-hoc 或
exploratory 结果，最后一列必须与数值一起阅读。

## 2. 代表性改善配置

百分比按五 seed 平均 MAE 计算。负值表示更好。

| 阶段 | 轨道 | 目标 | 方法 | 原 MAE | 优化 MAE | 变化 | 性质 |
|---|---|---|---:|---|---:|---:|---:|---|
| V4 PR132 | 13m | SC24 | direct-cycle | 23.48 | 18.82 | -19.85% | 完整 all4 候选，未被选择；CV5 总体仍差于 base |
| V1-B | raw | SC21 | recursive | 42.39 | 34.41 | -18.84% | post-hoc learned gate，5/5 seed 改善 |
| V1-B | 13m | SC22 | recursive | 22.90 | 19.01 | -16.98% | post-hoc learned gate，4/5 seed 改善 |
| V3 MLP256 | raw | SC22 | recursive | 31.36 | 27.88 | -11.10% | exploratory，CV5 均值为退化 |
| V3 MLP256 | 13m | SC22 | recursive | 24.80 | 22.23 | -10.37% | exploratory，SC24 recursive 反而恶化 |
| V3 MLP256 | 13m | SC21 | update | 16.75 | 15.02 | -10.30% | exploratory |
| V3 MLP256 | 13m | SC24 | update | 8.21 | 7.70 | -6.10% | 同 target recursive 恶化 |
| V4 PR132 | raw | SC21 | direct-cycle | 51.11 | 48.72 | -4.67% | 完整 all4 候选，未被选择；raw SC22/24 恶化 |
| V5 selective | raw | SC21 | recursive | 42.59 | 41.93 | -1.55% | 仅 1/5 seed 触发修正 |
| V2 consistency | raw | SC21 | recursive | 42.59 | 42.09 | -1.19% | full 五 seed，CV5 均值仍差 |
| V5 selective | 13m | SC21 | recursive | 36.22 | 35.86 | -0.99% | 4/5 seed 触发，SC22/24 全部回退 |

完整表：

```text
analysis/pr24_multitask_v_series_improvements/improvement_summary.csv
```

## 3. 如何理解这些改善

### 最大局部曲线改善

- V4 13m SC24 direct-cycle `-19.85%`；
- V1-B raw SC21 learned gate `-18.84%`；
- V1-B 13m SC22 learned gate `-16.98%`。

这些都不是已确定的主配置。V4 all4 在 CV5 五 seed 平均仍差于 base；
V1-B 是依赖 R1B 特征的 post-hoc residual gate。

### 最接近正式机制候选

V3 MLP256 在 SC22、SC21 多个 chronological holdout 上有 4%–11% 的
五 seed 曲线改善，但 CV5 五 seed 均值变差，且 13m SC24 recursive
恶化 7.52%。因此它是局部机制线索，不是部署胜者。

### 最安全但幅度最小

V5 selective deployment 只允许 SC21 的部分 seed 启用，避免了 SC22/SC24
stable-double 误修正；代价是启用率仅 15.83%，MAE 改善有限。

## 4. 学术曲线图

每张图包含：

- 黑线：真实观测；
- 蓝线和浅蓝范围：原始五 seed 中位曲线与 seed 范围；
- 橙线和浅橙范围：优化五 seed 中位曲线与 seed 范围；
- 图内文字：原始 MAE、优化 MAE、变化百分比。

代表图：

```text
analysis/pr24_multitask_v_series_improvements/vseries_local_improvement_ranking.png
analysis/pr24_multitask_v_series_improvements/v4_smooth13_SC24_P132.png
analysis/pr24_multitask_v_series_improvements/v1b_raw_SC21_base_ridge_baseline.png
analysis/pr24_multitask_v_series_improvements/v1b_smooth13_SC22_base_ridge_baseline.png
analysis/pr24_multitask_v_series_improvements/v3_raw_SC22_recursive.png
analysis/pr24_multitask_v_series_improvements/v3_smooth13_SC22_recursive.png
analysis/pr24_multitask_v_series_improvements/v3_smooth13_SC21_update.png
analysis/pr24_multitask_v_series_improvements/v3_smooth13_SC24_update.png
analysis/pr24_multitask_v_series_improvements/v4_raw_SC21_P132.png
analysis/pr24_multitask_v_series_improvements/v5_raw_SC21_all4_ridge_selective.png
analysis/pr24_multitask_v_series_improvements/v5_smooth13_SC21_base_ridge_selective.png
analysis/pr24_multitask_v_series_improvements/v2_raw_SC21_recursive.png
```

每条同名 `.pdf` 均存在。

## 5. 审核建议

1. 先看排名图，确认哪些是局部机制改善；
2. 再看 V1-B raw SC21 与 V3 raw/13m SC22 的曲线形状；
3. 对照 V3 13m SC24 recursive 的退化，避免只挑有利周期；
4. 在审核前不要把任何一个名称写成“主配置”。
