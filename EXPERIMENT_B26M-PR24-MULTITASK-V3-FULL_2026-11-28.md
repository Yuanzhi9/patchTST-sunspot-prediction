# B26M PR24 多任务 V3-Full：MLP-256 五 seed 探索性扩展

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：越过原始跨轨门槛后的 exploratory expansion，不用于选择主配置  
> 状态：raw/13m CV5 与 chrono 完成

## 1. 原因

原始 V3 门槛要求 raw 与 13m 同时通过，13m 因周期长度退化 10.91% 未通过。
为避免直接丢弃 raw 的峰时/谷时改善线索，景修要求继续做全量探索。

本轮保留原结论：

- 正式预登记筛选仍未通过；
- MLP-256 只作为 exploratory candidate；
- 不从五 seed 或 chrono 结果反向修改门槛。

## 2. 训练矩阵

```text
head topology = MLP-256 + GELU
mt_mode = all4
mt_aux_weight = 0.1 fixed
mt_consistency_weight = 0
seeds = 2019–2023
CV5 = 2 tracks × 5 seeds × 5 folds = 50 runs
chrono = 2 tracks × SC21/22/24 × 5 seeds = 30 runs
```

## 3. CV5

| track | V0 linear all4 Full | MLP-256 Full | Full 改善 seed | V0 linear all4 Block24 | MLP-256 Block24 | Block24 改善 seed |
|---|---:|---:|---:|---:|---:|---:|
| raw | 26.789 | 27.003 | 1/5 | 26.478 | 26.849 | 1/5 |
| smooth13 | 16.309 | 16.413 | 2/5 | 17.612 | 17.669 | 2/5 |

五 seed 后 MLP-256 的平均曲线指标反而变差。seed2021 的局部改善不能外推为
稳定收益。

## 4. Chrono

曲线 delta 为 MLP-256 相对 V0 linear all4；负值表示改善。

| track | target | method | linear MAE | MLP MAE | delta |
|---|---|---|---:|---:|---:|
| raw | SC21 | recursive | 42.594 | 41.334 | -2.68% |
| raw | SC21 | update | 25.150 | 24.620 | -2.04% |
| raw | SC22 | recursive | 31.360 | 27.880 | -10.53% |
| raw | SC22 | update | 26.603 | 26.568 | +0.10% |
| raw | SC24 | recursive | 14.243 | 14.236 | +0.78% |
| raw | SC24 | update | 15.187 | 14.719 | -3.04% |
| 13m | SC21 | recursive | 38.326 | 36.459 | -4.31% |
| 13m | SC21 | update | 16.749 | 15.024 | -6.64% |
| 13m | SC22 | recursive | 24.802 | 22.229 | -7.87% |
| 13m | SC22 | update | 15.261 | 14.963 | -0.48% |
| 13m | SC24 | recursive | 8.748 | 9.398 | +7.52% |
| 13m | SC24 | update | 8.206 | 7.705 | -5.96% |

chrono 有明确混合信号：部分强/中周期改善，但 13m SC24 recursive 恶化 7.52%，
而且 update/recursive 方向不一致。不能据此定义主配置。

## 5. 图

每个 target/track/method 均有独立 PNG/PDF：

```text
analysis/pr24_multitask_v3_full/figures/V3_SC21_raw_recursive_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC21_raw_update_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC22_raw_recursive_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC22_raw_update_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC24_raw_recursive_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC24_raw_update_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC21_smooth13_recursive_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC21_smooth13_update_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC22_smooth13_recursive_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC22_smooth13_update_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC24_smooth13_recursive_linear_vs_mlp256.png
analysis/pr24_multitask_v3_full/figures/V3_SC24_smooth13_update_linear_vs_mlp256.png
```

同名 `.pdf` 均存在。

## 6. 数据与审计

```text
analysis/pr24_multitask_v3_full/cv5_seed_comparison.csv
analysis/pr24_multitask_v3_full/cv5_aggregate_comparison.csv
analysis/pr24_multitask_v3_full/chrono_seed_detail.csv
analysis/pr24_multitask_v3_full/chrono_aggregate_comparison.csv
analysis/pr24_multitask_v3_full/audit.json
```

审计：

```text
CV5 result dirs=50/50
chrono result dirs=30/30
figures PNG=12, PDF=12
default_configuration=not_selected
errors=[]
```

## 7. 结论

- MLP-256 在 CV5 五个 seed 上没有稳定曲线优势；
- chrono 存在值得继续分析的混合信号，尤其是 raw SC22 recursive 和
  13m SC21/22；
- 13m SC24 recursive 的 7.52% 退化必须保留；
- 原始 V3 门槛仍判定未通过；
- 主配置仍未选择。
