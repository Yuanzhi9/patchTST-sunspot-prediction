# B26M PR24 V0 候选真实未来预测

> **BASE 错误（事后审计）**：表中 raw base `128.21`、13m base `146.07`
> 及同页未来曲线在 Dropout 开启的 train mode 下递归得到，不能作为正式
> future baseline。checkpoint 与训练结果仍有效；修正后的 eval-mode 图表见
> `EXPERIMENT_B26M-PR24-EVALMODE-FUTURE-REBUILD_2026-11-29.md`。
>
> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：20 个未来候选训练和图表完成；**主配置未选择**

## 1. 目的

对 V0 的 `base` 和 `all4` 做全历史重训，分别生成 raw 与官方 13m
两条独立轨道上的真实未来外推，并补出 SC24 历史盲测的学术曲线图。

本轮不根据新未来曲线反向选择主配置。`base` 与 `all4` 作为并列候选保留。

## 2. 候选定义

| 候选 | 主曲线 | 辅助输出 | 辅助损失 |
|---|---|---|---|
| base | PR24 24 月曲线头 | 无 | 0 |
| all4 | PR24 24 月曲线头 | 峰幅、峰时、谷时、周期长度 | 固定 0.1 |

all4 的未来曲线仍由主曲线头直接输出，辅助头不会在推理后改写曲线。
因此 base/all4 的差异只反映辅助训练对共享主干的影响。
base 的逐块辅助诊断显式写为 `not_applicable`，不会把无辅助头误记成数值 0。
all4 的峰幅字段统一命名为 `next_peak_amplitude`，raw/13m 的语义由轨道决定。

固定训练参数：

```text
seq_len=132, pred_len=24, patch_len=36, stride=18
d_model=128, n_heads=8, e_layers=2, d_ff=2048
dropout=0.2, fc_dropout=0.2
epochs=50, batch=32, lr=3e-4
seeds=2019/2020/2021/2022/2023
```

## 3. 未来起报口径

| 轨道 | 数据 | 最后观测 | 起报后期限 | 输出 |
|---|---|---|---:|---|
| raw | SILSO raw 月均 SSN | 2026-10 | 168 月 | recursive block24, clip0 |
| smooth13 | 官方 13 月中心平滑 SSN | 2026-04 | 168 月 | recursive block24, clip0 |

raw 与 13m 分开训练、分开递推、分开画图。13m 曲线没有再次做 13 月平滑。
五 seed 的 10%–90% 范围只表示训练随机性，不是概率预测区间。

## 4. 未来峰谷

峰谷先从五 seed 逐 seed 识别，再报告中位日期和中位幅度。

| 轨道 | 候选 | 谷中位 | 谷幅中位 | 峰中位 | 峰幅中位 | 逐 seed 峰幅范围 |
|---|---|---|---:|---|---:|---:|
| raw | base | 2030-04 | 0.21 | 2034-08 | 128.21 | 124.50–145.53 |
| raw | all4 | 2030-08 | 2.48 | 2035-05 | 125.91 | 114.81–144.18 |
| smooth13 | base | 2030-03 | 3.51 | 2034-09 | 146.07 | 131.76–182.90 |
| smooth13 | all4 | 2030-06 | 0.00 | 2034-08 | 135.22 | 130.62–200.79 |

说明：

- raw 的峰幅按 raw 月均目标评价；表中未来峰幅为 13m 平滑后的曲线峰值。
- smooth13 的峰幅直接使用已平滑目标，不再二次平滑。
- smooth13/all4 的 seed2023 峰值为 200.79，是明显高值尾部，不能把中位数
  当成已经校准的点预测。

数据：

```text
analysis/pr24_multitask_v0_future/future_extrema_by_seed.csv
analysis/pr24_multitask_v0_future/future_extrema_aggregate.csv
analysis/pr24_multitask_future_v0_candidates/{track}_{variant}/forecast_seed_band.csv
```

## 5. 实际未来曲线图

每张图均单独输出 PNG 和 PDF，不使用 2×1 排版：

```text
analysis/pr24_multitask_v0_future/forecast_real_raw_origin2026-10_base_vs_all4.png
analysis/pr24_multitask_v0_future/forecast_real_raw_origin2026-10_base_vs_all4.pdf
analysis/pr24_multitask_v0_future/forecast_real_smooth13_origin2026-04_base_vs_all4.png
analysis/pr24_multitask_v0_future/forecast_real_smooth13_origin2026-04_base_vs_all4.pdf
```

图中包含观测曲线、五 seed 逐条弱轨迹、10%–90% seed 范围、base/all4
中位曲线及 SC26 峰位注记。

## 6. SC24 历史模拟

`target_SC24` 的训练截止为 2008-12，测试段为 2009-01–2019-12。
这是对已有真值的历史盲测，不是未来预测。

| 轨道 | 方法 | base MAE | all4 MAE | 判断 |
|---|---|---:|---:|---|
| raw | recursive block24 | 14.483 | 14.243 | all4 略低，但 seed 方差更大 |
| raw | observed update | 14.779 | 15.187 | base 更低 |
| smooth13 | recursive block24 | 9.438 | 8.748 | all4 略低 |
| smooth13 | observed update | 8.554 | 8.206 | all4 略低 |

图：

```text
analysis/pr24_multitask_v0_future/holdout_SC24_raw_recursive_base_vs_all4.png
analysis/pr24_multitask_v0_future/holdout_SC24_raw_recursive_base_vs_all4.pdf
analysis/pr24_multitask_v0_future/holdout_SC24_raw_update_base_vs_all4.png
analysis/pr24_multitask_v0_future/holdout_SC24_raw_update_base_vs_all4.pdf
analysis/pr24_multitask_v0_future/holdout_SC24_smooth13_recursive_base_vs_all4.png
analysis/pr24_multitask_v0_future/holdout_SC24_smooth13_recursive_base_vs_all4.pdf
analysis/pr24_multitask_v0_future/holdout_SC24_smooth13_update_base_vs_all4.png
analysis/pr24_multitask_v0_future/holdout_SC24_smooth13_update_base_vs_all4.pdf
```

历史盲测曲线展示未截断的模型输出；真实未来正式曲线使用 clip0。

## 7. 审计

```text
expected_runs=20
checked_runs=20
default_configuration=not_selected
errors=[]
```

审计覆盖：

- 20 个 config、20 个 forecast、20 个 checkpoint；
- track/variant/seed/mode/aux weight；
- 数据 SHA；
- 168 月长度、horizon 连续、正式输出 `clip0` 和非负；
- 7 个辅助块的 cycle-length 输出。

证据：

```text
analysis/pr24_multitask_v0_future/audit.json
```

## 8. 当前结论边界

- 本轮没有确定主配置；
- base/all4 在历史盲测中互有胜负，未来曲线差异也不足以替代预先定义的
  chrono 门槛；
- 未来峰谷只能作为条件情景，没有 SC26 真值，不能评价精度；
- 下一步应先由景修决定是否扩展候选，或进入模板/残差等新结构。
