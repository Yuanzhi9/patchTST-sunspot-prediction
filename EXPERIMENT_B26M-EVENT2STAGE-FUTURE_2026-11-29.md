# B26M 两步走真实未来预测

> **BASE 错误（事后审计）**：本页 base future 与 Stage 1 事件输出均在
> train mode 下生成，Dropout 未关闭。Stage 1 checkpoint、Stage 2 方法仍在，
> 但本文未来峰谷不能作为正式 eval-mode 结果。修正版见
> `EXPERIMENT_B26M-PR24-EVALMODE-FUTURE-REBUILD_2026-11-29.md`。
>
> 日期：2026-11-29  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：全历史 Stage 1 重训 + Stage 2 预测事件条件化未来曲线  
> 状态：10/10 Stage 1 run、10/10 未来曲线完成；审计 PASS；没有未来真值

## 1. 口径

两步走未来预测分为：

```text
最新历史
→ Stage 1 预测下一峰幅/峰时/谷幅/谷时
→ PR24 base 生成 168 月未来曲线
→ Stage 2 使用预测事件做局部安全修正
```

模型仍为 PR24：

```text
seq_len=132
pred_len=24
recursive block24
horizon=24 × 7 = 168 月
```

`132` 在这里是输入历史长度，不是最终 horizon；V4 的一次性 `pred_len=132`
是另一种任务，不能与 168 月递归结果直接横比。

## 2. Stage 1 全历史训练

raw/13m 分别训练，五 seed、固定 50 epochs、batch32、lr3e-4。

| 轨道 | 最后观测 | 训练窗口 |
|---|---|---:|
| raw | 2026-10 | 3179 |
| 13m | 2026-04 | 3167 |

最新端点的五 seed 中位事件预测：

| 轨道 | 峰幅 | 峰时 | 谷幅 | 谷时 |
|---|---:|---:|---:|---:|
| raw | 228.40 SSN | 102.37 月 | 321.80 SSN | 133.87 月 |
| 13m | 177.20 SSN | 108.65 月 | 374.91 SSN | 140.81 月 |

这里必须区分“局部波动”和“官方周期边界极小期”。当前 Stage 1 的谷目标来自
`min_date / next_min_date`，不是任意局部低点。谷幅是预测谷月的 SSN 值，
不是峰值到谷值的下降量。

raw/13m 历史官方极小期分别只有 `0–44.7` 和 `0–18.7` SSN；本轮预测谷幅
明显超出这个范围，因此判为不可信的分布外预测。

## 3. Stage 2 安全回退

Stage 2 使用 PR24 base 未来曲线，并分别检查峰、谷事件：

- 峰/谷时间必须落在 168 月内；
- 修正位置不能离基础曲线对应极值太远；
- 幅度修正只有在合理范围内才启用；
- 不满足时逐点保持 PR24 base。

本轮结果：

| 轨道 | 峰修正启用 | 谷修正启用 |
|---|---:|---:|
| raw | 5/5 seed | 0/5 seed |
| 13m | 5/5 seed | 0/5 seed |

因此最终两步走未来曲线实际只使用了峰时和软峰幅修正；谷区严格回退到 PR24
base，没有把约 2037 年/300 SSN 的错误谷事件写入曲线。

## 4. 未来峰谷

| 轨道 | PR24 base 谷 | PR24 base 峰 | 两步走 谷 | 两步走 峰 |
|---|---|---|---|---|
| raw | 2030-04 / 0.21 | 2034-08 / 128.21 | 2030-04 / 0.21 | 2035-02 / 142.07 |
| 13m | 2030-03 / 3.51 | 2034-09 / 146.07 | 2030-03 / 3.51 | 2035-02 / 154.96 |

这些不是已验证的未来真值，只是固定 origin 下的五 seed 条件情景。

## 5. 图

```text
analysis/pr24_event2stage_future/real_future_two_stage_raw_origin2026-10.png
analysis/pr24_event2stage_future/real_future_two_stage_raw_origin2026-10.pdf
analysis/pr24_event2stage_future/real_future_two_stage_smooth13_origin2026-04.png
analysis/pr24_event2stage_future/real_future_two_stage_smooth13_origin2026-04.pdf
```

图中直接标注 base/两步走的峰谷日期和值；蓝色为 PR24 base，橙色为两步走。
10%–90% band 是五 seed 训练随机性，不是校准概率区间。

## 6. 数据和审计

```text
analysis/pr24_event2stage_future/stage1_event_candidates/
analysis/pr24_event2stage_future/future_by_seed.csv
analysis/pr24_event2stage_future/future_extrema_aggregate.csv
analysis/pr24_event2stage_future/raw_future_seed_band.csv
analysis/pr24_event2stage_future/smooth13_future_seed_band.csv
analysis/pr24_event2stage_future/audit.json
```

审计：

```text
status=PASS
expected_stage1_runs=10
checked_stage1_runs=10
future_forecasts=10
horizon_months=168
figures_png=2
figures_pdf=2
future_truth_available=False
errors=[]
```

## 7. 当前限制

- Stage 1 的端点谷事件明显分布外，当前不能用于谷修正；
- 峰幅的五 seed 范围仍宽，不能把中位峰幅当确定值；
- future curve 只有情景证据，没有 SC26 真值；
- V3 相关配置继续保留为候选，不因本轮未来图而淘汰；
- 主配置仍未确定。
