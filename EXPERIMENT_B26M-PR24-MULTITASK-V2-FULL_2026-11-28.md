# B26M PR24 多任务 V2-Full：一致性损失全量验证

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：raw/13m 五 seed CV5 与 chrono 完成  
> 主配置：未选择

## 1. 协议

V2 screen 中 0.05 的曲线指标略好于 0.10，因此在不改预登记失败结论的前提下，
把 0.05 作为探索候选扩展到：

```text
mt_mode=all4
mt_consistency_weight=0.05
raw + smooth13
CV5: 2 × 5 seeds × 5 folds = 50 runs
chrono: 2 × SC21/22/24 × 5 seeds = 30 runs
```

对照为 V0 linear all4。

## 2. CV5

| track | V0 Full | V2 Full | seed 改善 | V0 Block24 | V2 Block24 | seed 改善 |
|---|---:|---:|---:|---:|---:|---:|
| raw | 26.789 | 26.864 | 1/5 | 26.478 | 26.604 | 2/5 |
| 13m | 16.309 | 16.325 | 1/5 | 17.612 | 17.641 | 2/5 |

全量五 seed 后，V2 没有稳定改善；多数 seed 退化。

## 3. Chrono

| track | target | method | V0 MAE | V2 MAE | delta |
|---|---|---|---:|---:|---:|
| raw | SC21 | recursive | 42.594 | 42.089 | -1.19% |
| raw | SC21 | update | 25.150 | 24.975 | -0.69% |
| raw | SC22 | recursive | 31.360 | 32.303 | +3.29% |
| raw | SC22 | update | 26.603 | 26.677 | +0.30% |
| raw | SC24 | recursive | 14.243 | 14.504 | +1.85% |
| raw | SC24 | update | 15.187 | 15.345 | +1.05% |
| 13m | SC21 | recursive | 38.326 | 38.631 | +0.82% |
| 13m | SC21 | update | 16.749 | 16.828 | +0.51% |
| 13m | SC22 | recursive | 24.802 | 26.767 | +8.42% |
| 13m | SC22 | update | 15.261 | 15.414 | +1.07% |
| 13m | SC24 | recursive | 8.748 | 8.886 | +1.55% |
| 13m | SC24 | update | 8.206 | 8.330 | +1.56% |

只有 raw SC21 两项同时改善；其余目标基本变差，13m SC22 recursive 明显退化。

## 4. 图

每个 target/track/method 单独 PNG/PDF：

```text
analysis/pr24_multitask_v2_full/figures/V2_SC21_raw_recursive_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC21_raw_update_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC22_raw_recursive_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC22_raw_update_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC24_raw_recursive_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC24_raw_update_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC21_smooth13_recursive_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC21_smooth13_update_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC22_smooth13_recursive_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC22_smooth13_update_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC24_smooth13_recursive_linear_vs_consistency.png
analysis/pr24_multitask_v2_full/figures/V2_SC24_smooth13_update_linear_vs_consistency.png
```

同名 PDF 均存在。

## 5. 审计

```text
cv5 expected=50, found=50
chrono expected=30, found=30
figures PNG=12, PDF=12
default_configuration=not_selected
errors=[]
```

数据：

```text
analysis/pr24_multitask_v2_full/cv5_seed_comparison.csv
analysis/pr24_multitask_v2_full/cv5_aggregate_comparison.csv
analysis/pr24_multitask_v2_full/chrono_seed_detail.csv
analysis/pr24_multitask_v2_full/chrono_aggregate_comparison.csv
analysis/pr24_multitask_v2_full/audit.json
```

## 6. 结论

- V2 screen 的局部改善没有扩展到五 seed；
- 一致性损失只保住 raw SC21，未形成跨轨道稳定收益；
- 主配置仍未选择；
- 不再扩大固定 consistency weight 搜索，除非改变一致性目标或时序表示。
