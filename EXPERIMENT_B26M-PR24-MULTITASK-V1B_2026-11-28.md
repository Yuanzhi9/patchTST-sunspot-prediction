# B26M PR24 多任务 V1-B：学习型残差门控

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：leave-one-target-cycle-out post-hoc gate；未重训 PatchTST  
> 主配置：未选择

## 1. 方法

V1-A 使用固定 gate 网格。V1-B 改为学习门控：

- 候选仍为 V1-A 的 R1B/R1A 模板和残差；
- 门控特征包括事件峰位、峰/谷剩余月数、周期长度、模板峰误差；
- 目标为训练周期上误差最低的固定 gate；
- 每次留出一个目标周期 SC21/22/24，只用另外两个周期训练
  RandomForest 门控；
- 门控输出映射回预定义网格 `0/0.25/0.5/0.75/1`。

没有使用测试周期真值拟合门控。`oracle_gate` 只作为不可部署上界。

## 2. 结果

```text
detail rows = 240
group rows = 48
learned gate better than baseline groups = 27/48
oracle gate would improve groups = 43/48
```

代表性改善：

| track | target | upstream | source/center | learned delta | oracle delta | seed wins |
|---|---|---|---|---:|---:|---:|
| raw | SC21 | base | Ridge/baseline | -18.84% | -23.63% | 5/5 |
| raw | SC21 | all4 | Ridge/baseline | -18.11% | -22.72% | 5/5 |
| 13m | SC22 | base | Ridge/baseline | -15.02% | -20.68% | 4/5 |
| 13m | SC22 | all4 | Ridge/baseline | -12.50% | -12.98% | 5/5 |
| raw | SC22 | all4 | Ridge/baseline | -6.98% | -6.98% | 5/5 |

但并非全部组改善；例如 13m SC21 的 Ridge/baseline 只有约 -1%，
部分 RandomForest source 在 13m SC21 变差。

## 3. 图

每 target/track/upstream 单独 PNG/PDF：

```text
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC21_raw_base_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC21_raw_all4_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC22_raw_base_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC22_raw_all4_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC24_raw_base_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC24_raw_all4_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC21_smooth13_base_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC21_smooth13_all4_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC22_smooth13_base_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC22_smooth13_all4_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC24_smooth13_base_ridge_baseline.png
analysis/pr24_multitask_v1b_learned_gate/figures/V1B_SC24_smooth13_all4_ridge_baseline.png
```

同名 PDF 均存在。

## 4. 审计与限制

```text
detail rows=240
aggregate rows=48
validation=leave-one-target-cycle-out
default_configuration=not_selected
figures PNG=12, PDF=12
errors=[]
```

重要限制：

- 这是 post-hoc 门控，不是端到端 PatchTST 残差头；
- R1B 峰幅依赖仍继承 `R1B-NEXT` 的 forecast-origin 防泄漏待审问题；
- 每个 track 只有三个目标周期，LOCO 样本少；
- 不得用未来 SC26 结果回调 gate；
- 主配置仍未选择。

## 5. 错误与修正

首次汇总把 `groupby` 对象直接调用 `assign`，触发
`AttributeError: 'DataFrameGroupBy' object has no attribute 'assign'`。
逐样本结果虽然已产生，但汇总未成立；已改为先保留逐 seed 表再聚合，并从脚本入口完整重跑。
