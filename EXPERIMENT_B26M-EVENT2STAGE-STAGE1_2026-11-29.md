# B26M PR24 两步走 Stage 1：纯事件预测完整验证

> 日期：2026-11-29  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：与 V 系列同分支、但方法独立的两步走第一阶段  
> 状态：CV5 50/50、chrono 30/30 完成，审计通过

## 1. 方法边界

该阶段不是 V6，也不是四辅助头多任务模型的继续扩展。Stage 1 完全不训练
24 月曲线头，不使用曲线 loss，只预测：

```text
峰幅
峰时
谷幅
谷时
```

四项由共享 PatchTST encoder 和四个独立 event heads 输出。Stage 2 尚未运行，
后续必须使用 Stage 1 的预测事件生成曲线，不能用真实事件作为 oracle 输入。

## 2. 训练协议

```text
model=PatchTSTEventOnly
seq_len=132, pred_len=24, patch_len=36, stride=18
d_model=128, n_heads=8, e_layers=2, d_ff=2048
dropout=0.2, fc_dropout=0.2
stage1_head_hidden=64
epochs=50, batch=32, lr=3e-4
event_layout=stage1
seeds=2019/2020/2021/2022/2023
```

| 验证 | 范围 | run 数 |
|---|---|---:|
| CV5 | raw/13m × 5 seeds × 5 folds | 50 |
| chrono | raw/13m × SC21/22/24 × 5 seeds | 30 |

raw 与 13m 使用各自的数据、事件标签、scaler 和评价，不混合。

## 3. CV5 结果

相对每个训练折的气候中位数：

| 轨道 | 任务 | 模型 MAE | 中位数 MAE | 变化 | seed 方向 |
|---|---|---:|---:|---:|---|
| raw | 峰幅 | 57.71 | 79.63 | -21.47% | 5/5 改善 |
| raw | 峰时 | 26.07 月 | 35.04 月 | -26.09% | 5/5 改善 |
| raw | 谷幅 | 7.92 | 7.52 | +6.26% | 5/5 变差 |
| raw | 谷时 | 21.12 月 | 34.12 月 | -38.55% | 5/5 改善 |
| 13m | 峰幅 | 47.65 | 55.75 | -13.47% | 5/5 改善 |
| 13m | 峰时 | 25.80 月 | 34.89 月 | -26.62% | 5/5 改善 |
| 13m | 谷幅 | 5.54 | 5.51 | +2.70% | 3/5 变差 |
| 13m | 谷时 | 20.57 月 | 34.17 月 | -40.30% | 5/5 改善 |

RMSE 同步计算。raw 的峰幅/峰时/谷时模型 RMSE 为
`72.51/35.13/31.84`，中位数为 `95.72/42.00/39.95`；13m 为
`58.47/34.60/30.59`，中位数为 `64.34/41.84/39.99`。谷幅 RMSE 在
raw/13m 分别为 `9.66/6.80`，中位数为 `8.67/6.20`，再次显示谷幅没有
稳定胜出。

相对 V0 linear all4 的事件头，Stage 1 的 CV5 峰时分别改善
`23.12%/22.00%`，谷时改善 `36.25%/34.62%`。峰幅只改善
`2.88%/1.80%`，不是主要收益来源。V0 all4 没有谷幅头，因此谷幅不进行
跨模型比较。

## 4. Chrono 结果

对 SC21/22/24、五 seed 进行平均。

| 轨道 | 任务 | 模型 MAE | 中位数 MAE | 变化 | 对 V0 all4 |
|---|---|---:|---:|---:|---:|
| raw | 峰幅 | 32.77 | 78.27 | -52.57% | +2.83% |
| raw | 峰时 | 22.81 月 | 38.35 月 | -40.39% | -28.04% |
| raw | 谷幅 | 7.39 | 7.87 | -1.21% | 无同目标任务 |
| raw | 谷时 | 11.33 月 | 27.76 月 | -58.93% | -34.98% |
| 13m | 峰幅 | 29.26 | 37.25 | -6.39% | +19.06% |
| 13m | 峰时 | 27.31 月 | 38.35 月 | -28.94% | -14.98% |
| 13m | 谷幅 | 5.38 | 6.63 | -22.53% | 无同目标任务 |
| 13m | 谷时 | 12.82 月 | 27.75 月 | -53.48% | -21.85% |

周期依赖必须保留：

- raw 峰幅三个目标周期均优于中位数；
- 13m SC22 峰幅比中位数差 `39.9%`；
- raw SC21 谷幅比中位数差 `32.0%`；
- 13m SC21 谷幅比中位数差 `23.5%`；
- 峰时和谷时在所有 track-target 组合上都优于中位数。

因此当前最稳的结论是“时间和谷时事件可预测性较强”，峰幅和谷幅仍需
周期条件或选择性模型。

## 5. 图

CV5 相对气候中位数：

```text
analysis/pr24_stage1_full/stage1_cv5_event_delta_vs_median_raw.png
analysis/pr24_stage1_full/stage1_cv5_event_delta_vs_median_raw.pdf
analysis/pr24_stage1_full/stage1_cv5_event_delta_vs_median_smooth13.png
analysis/pr24_stage1_full/stage1_cv5_event_delta_vs_median_smooth13.pdf
```

Chrono 相对气候中位数：

```text
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_median_raw.png
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_median_raw.pdf
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_median_smooth13.png
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_median_smooth13.pdf
```

Chrono 相对 V0 all4 事件头：

```text
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_v0_all4_raw.png
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_v0_all4_raw.pdf
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_v0_all4_smooth13.png
analysis/pr24_stage1_full/stage1_chrono_event_delta_vs_v0_all4_smooth13.pdf
```

## 6. 数据与审计

```text
analysis/pr24_stage1_full/cv5_summary.csv
analysis/pr24_stage1_full/cv5_detail_all_seeds.csv
analysis/pr24_stage1_full/chrono_by_target.csv
analysis/pr24_stage1_full/chrono_aggregate.csv
analysis/pr24_stage1_full/chrono_detail_all_seeds.csv
analysis/pr24_stage1_full/audit.json
```

审计结果：

```text
status=PASS
cv5_expected_runs=50
cv5_checked_runs=50
chrono_expected_runs=30
chrono_checked_runs=30
figures_png=6
figures_pdf=6
errors=[]
```

审计覆盖模型、event layout、head hidden size、pred_len、数据/标签/CV 哈希、
result/config/eval 一一对应、event pred/true/mask 数组形状和全部图表。

## 7. 错误与修正

1. 初始评估脚本 glob 多拼了一次 `_stage1`，训练产物有效但评估找不到结果；
   修正 glob 后复用训练产物重评，没有重训。
2. 用固定目录深度统计 chrono 时曾得到 `28/30`。逐
   `track × target × seed` 核对后，实际 result/config/eval 为 `30/30`；
   是计数层级错误，不是数据缺失。后续审计改为矩阵核对，不再用固定深度总数
   代替完整性检查。

## 8. 结论

- Stage 1 完成并可以作为两步走的预测事件供给器；
- 峰时、谷时是当前最强、跨 track-target 最一致的信号；
- 峰幅相对气候中位数有改善，但相对 V0 all4 不稳定；
- 谷幅不能统一使用，需要按周期或增加条件信息；
- Stage 2 必须使用预测事件，并做事件扰动敏感性；
- 不允许把 oracle 事件生成的曲线当作 Stage 1 的真实性能。
