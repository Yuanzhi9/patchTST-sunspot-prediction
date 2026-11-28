# B26M PR24 多任务 V5：选择性部署

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：零训练选择性部署筛选  
> 主配置：未选择

## 1. 目的

V1-A 显示事件模板和固定门控没有全量通过，但不能继续 always-on。
V5 把修正改为条件启用，只有以下条件全部满足时才采用：

1. 目标周期不是 stable double；
2. all4 事件峰位与 baseline 峰位相差不超过 24 月；
3. R1B 峰幅位于训练周期历史 5%–95% 支持范围内；
4. 模板实际峰与 R1B 目标峰相差不超过 5%。

不满足时严格退回 baseline。

## 2. 结果

```text
detail rows = 120
group rows = 24
enabled rate = 15.83%
enabled target cycles = SC21 only
SC22/SC24 enabled = 0
```

SC22/SC24 在双峰稳定性审计中分别是 `double_support=0.75/0.833`，
被稳定双峰规则排除。SC21 是 `0.5 ambiguous`，允许在其余条件满足时启用。

代表性结果（ridge source）：

| track | target | upstream | enabled seeds | baseline MAE | final MAE | delta |
|---|---|---|---:|---:|---:|---:|
| raw | SC21 | base | 0/5 | 42.392 | 42.392 | 0% |
| raw | SC21 | all4 | 1/5 | 42.594 | 41.886 | -1.66% |
| raw | SC22 | base/all4 | 0/5 | — | baseline | 0% |
| raw | SC24 | base/all4 | 0/5 | — | baseline | 0% |
| raw | SC21 | base Ridge | 0/5 | 42.392 | 42.392 | 0% |
| raw | SC21 | all4 Ridge | 1/5 | 42.594 | 41.932 | -1.55% |
| 13m | SC21 | base | 4/5 | 36.219 | 35.862 | -0.99% |
| 13m | SC21 | all4 | 3/5 | 38.326 | 38.006 | -0.83% |
| 13m | SC22/SC24 | base/all4 | 0/5 | — | baseline | 0% |

选择性部署避免了 SC22/24 的误修正，但 SC21 也不是五 seed 全启用；
raw 只有个别 seed 满足全部条件，整体改善幅度有限。

## 3. 图

每个 target/track/upstream 的 Ridge 版本均输出 PNG/PDF：

```text
analysis/pr24_multitask_v5_selective/figures/V5_SC21_raw_base_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC21_raw_all4_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC22_raw_base_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC22_raw_all4_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC24_raw_base_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC24_raw_all4_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC21_smooth13_base_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC21_smooth13_all4_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC22_smooth13_base_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC22_smooth13_all4_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC24_smooth13_base_ridge_selective.png
analysis/pr24_multitask_v5_selective/figures/V5_SC24_smooth13_all4_ridge_selective.png
```

同名 PDF 均存在。

## 4. 数据与审计

```text
analysis/pr24_multitask_v5_selective/detail.csv
analysis/pr24_multitask_v5_selective/aggregate.csv
analysis/pr24_multitask_v5_selective/gate_rules.json
analysis/pr24_multitask_v5_selective/final_audit.json
```

审计：

```text
detail rows=120
aggregate rows=24
enabled rate=15.83%
enabled target cycles=[21]
default_configuration=not_selected
figures PNG=12, PDF=12
errors=[]
```

## 5. 错误与修正

首次运行把 CSV 中的事件中心 `"59.0"` 直接传给 `int()`，触发 ValueError。
脚本没有写出有效结果；已改为显式 `int(float(...))` 后从头重跑。

## 6. 结论

- V5 成功阻止 stable-double SC22/SC24 启用修正；
- SC21 的启用量和改善幅度都不足以支持默认部署；
- 选择性门比 always-on 更安全，但当前没有足够证据把它定为正式主配置；
- 主配置仍未选择。
