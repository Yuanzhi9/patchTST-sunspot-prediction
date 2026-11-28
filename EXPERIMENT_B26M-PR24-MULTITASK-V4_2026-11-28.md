# B26M PR24 多任务 V4：PR132 四辅助输出全量验证

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：raw/13m 五 seed CV5 与 chrono 完成  
> 主配置：未选择

## 1. 目标

验证 `pred_len=132` 的直接完整周期曲线头与四辅助输出：

```text
曲线 + 峰幅 + 峰时 + 谷时 + 周期长度
```

PR132 与 PR24 是不同任务，MAE 不跨 horizon 横比。

## 2. 标签

使用 `seq_len=132, pred_len=132` 重建 CV5 与目标周期标签：

```text
analysis/pr24_multitask_extrema/v4_labels/raw_cv5/
analysis/pr24_multitask_extrema/v4_labels/smooth13_cv5/
analysis/pr24_multitask_extrema/v4_labels/raw_target_SC21/22/24/
analysis/pr24_multitask_extrema/v4_labels/smooth13_target_SC21/22/24/
```

所有标签审计 PASS。发现并修正审计汇总字段写死为
`next_peak_in_24m` 的命名错误，已改为通用的 `next_peak_in_horizon`；
标签 CSV 本身一直使用正确列名。

## 3. CV5

每轨 base/all4 × 5 seeds × 5 folds，共：

```text
CV5 profile: 2 × 2 × 5 × 5 = 100 runs
```

| track | variant | Full MAE | direct-cycle MAE | peak amp | peak time | trough amp | trough time |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | base | 44.064 | 43.045 | 44.182 | 53.517 | 25.233 | 52.664 |
| raw | all4 | 45.584 | 45.183 | 45.983 | 47.909 | 30.495 | 54.580 |
| 13m | base | 44.512 | 45.459 | 48.996 | 42.115 | 32.084 | 17.658 |
| 13m | all4 | 46.111 | 46.840 | 54.531 | 41.533 | 35.343 | 18.352 |

all4 在 raw/13m 的 Full 与 direct-cycle 上均未胜过 base；十组
track-seed 配对中只有 2 组改善。峰时在 raw 改善，但以峰幅和谷幅恶化为代价。

## 4. Chrono

| track | target | base cycle MAE | all4 cycle MAE | delta |
|---|---|---:|---:|---:|
| raw | SC21 | 51.109 | 48.722 | -4.67% |
| raw | SC22 | 33.402 | 35.530 | +6.37% |
| raw | SC24 | 22.966 | 25.591 | +11.43% |
| 13m | SC21 | 41.227 | 44.207 | +7.23% |
| 13m | SC22 | 25.183 | 24.492 | -2.74% |
| 13m | SC24 | 23.478 | 18.816 | -19.85% |

chrono 仍是混合结果，不能形成统一优势。13m SC24 有明显改善，但 raw SC24
明显恶化，不能平均成一个结论。

## 5. 图

每个目标周期/轨道均单独 PNG/PDF：

```text
analysis/pr24_multitask_v4_full/figures/V4_SC21_raw_P132_base_vs_all4.png
analysis/pr24_multitask_v4_full/figures/V4_SC22_raw_P132_base_vs_all4.png
analysis/pr24_multitask_v4_full/figures/V4_SC24_raw_P132_base_vs_all4.png
analysis/pr24_multitask_v4_full/figures/V4_SC21_smooth13_P132_base_vs_all4.png
analysis/pr24_multitask_v4_full/figures/V4_SC22_smooth13_P132_base_vs_all4.png
analysis/pr24_multitask_v4_full/figures/V4_SC24_smooth13_P132_base_vs_all4.png
```

同名 `.pdf` 均存在。

## 6. 审计

```text
cv5_expected_runs=100
cv5_result_dirs=100
chrono_expected_runs=60
chrono_result_dirs=60
figures PNG=6, PDF=6
default_configuration=not_selected
errors=[]
```

数据：

```text
analysis/pr24_multitask_v4_full/cv5_seed_detail.csv
analysis/pr24_multitask_v4_full/cv5_aggregate_comparison.csv
analysis/pr24_multitask_v4_full/cv5_seed_wins.csv
analysis/pr24_multitask_v4_full/chrono_seed_detail.csv
analysis/pr24_multitask_v4_full/chrono_aggregate_comparison.csv
analysis/pr24_multitask_v4_full/chrono_all4_vs_base.csv
analysis/pr24_multitask_v4_full/audit.json
```

## 7. 结论

- V4 已完成全量验证，但 all4 没有稳定胜出；
- raw/13m 的方向不同，禁止合并平均；
- 主配置仍未选择；
- PR132 可作为完整周期形状和周期长度的诊断任务，但当前四头联合不值得直接部署。
