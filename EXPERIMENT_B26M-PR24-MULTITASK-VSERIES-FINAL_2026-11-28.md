# B26M PR24 多任务 V 系列总报告

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：V0–V5 全部完成审计验证；主配置仍未选择

## 1. 总结

本系列验证了四辅助输出、真实未来预测、事件模板、残差门控、一致性损失、
辅助头拓扑、梯度权重、PR132 和选择性部署。

没有找到一个同时满足以下条件的统一主配置：

- raw/13m 双轨稳定改善；
- Full 与 recursive/update 指标同向；
- 峰幅、峰时、谷幅、谷时、周期长度不同时恶化；
- 五 seed 方向一致。

当前应把结论表述为“机制筛选结果”，而不是“多任务路线失败”。

## 2. 阶段索引

| 阶段 | 完成内容 | 核心结果 | 详细记录 |
|---|---|---|---|
| V0 | 四辅助输出；raw/13m CV5 + chrono | raw CV5 小幅波动；13m 3/5 seed；chrono 不稳定 | `EXPERIMENT_B26M-PR24-MULTITASK-V0_2026-11-28.md` |
| Future V0 | raw/13m × base/all4 × 5 seeds 真实未来 | 主配置未选；四组未来情景并存 | `EXPERIMENT_B26M-PR24-MULTITASK-FUTURE-V0_2026-11-28.md` |
| V1-A | R1B/R1A 事件模板 + 固定 gate | 80 个完整候选 0 通过 | `EXPERIMENT_B26M-PR24-MULTITASK-V1A_2026-11-28.md` |
| V1-B | LOCO 学习型残差 gate | 27/48 组改善；oracle 43/48 | `EXPERIMENT_B26M-PR24-MULTITASK-V1B_2026-11-28.md` |
| V2 screen | consistency 0.05/0.10 | 曲线微改善，辅助指标退化；0/2 | `EXPERIMENT_B26M-PR24-MULTITASK-V2-SCREEN_2026-11-28.md` |
| V2 full | consistency 0.05 双轨五 seed + chrono | 每轨仅 1/5 Full seed 改善；不稳定 | `EXPERIMENT_B26M-PR24-MULTITASK-V2-FULL_2026-11-28.md` |
| V3 topology | linear/MLP128/MLP256 | MLP256 raw 过内层门，13m 周期长度失败 | `EXPERIMENT_B26M-PR24-MULTITASK-V3-TOPOLOGY_2026-11-28.md` |
| V3 full | MLP256 双轨五 seed + chrono | CV5 变差；chrono 混合 | `EXPERIMENT_B26M-PR24-MULTITASK-V3-FULL_2026-11-28.md` |
| V3 grad | PCGrad / GradNorm-style | PCGrad 曲线/事件好但周期长度 +8.62%；均未过门 | `EXPERIMENT_B26M-PR24-MULTITASK-V3-GRAD_2026-11-28.md` |
| V4 | PR132 base/all4 双轨五 seed + chrono | all4 无稳定胜出；chrono 混合 | `EXPERIMENT_B26M-PR24-MULTITASK-V4_2026-11-28.md` |
| V5 | 选择性部署 | 启用率 15.83%，仅 SC21 部分 seed | `EXPERIMENT_B26M-PR24-MULTITASK-V5-SELECTIVE_2026-11-28.md` |

## 3. 最有信息量的结果

### 峰时/谷时信号

PCGrad 的峰时和谷时 MAE 分别改善 `15.97%/34.72%`，但周期长度恶化
`8.62%`。这说明事件时间并非完全不可学，主要矛盾转到了周期长度和曲线
主指标的一致性。

### 学习型 gate

V1-B 的 48 个组中 27 个优于 baseline，oracle gate 可改善 43 个组，
说明“残差是否启用”本身存在可学习结构。但结果依赖 R1B forecast-origin，
且只有三个目标周期，不能直接部署。

### PR132

PR132 all4 在两轨五 seed 的 Full/direct-cycle 都没有胜过 base；
chrono 中 13m SC24 改善 19.85%，但 raw SC24 恶化 11.43%。方向冲突，
不能合并平均。

### 选择性部署

SC22/SC24 均为 stable double，选择性门全部回退 baseline；只有 SC21
部分 seed 启用。该策略避免误修正，但收益不足以定主配置。

## 4. 图和审计入口

```text
analysis/pr24_multitask_v0_future/
analysis/pr24_multitask_v1a_template_gate/figures/
analysis/pr24_multitask_v1b_learned_gate/figures/
analysis/pr24_multitask_v2_full/figures/
analysis/pr24_multitask_v3_topology/v3_topology_metric_deltas.png
analysis/pr24_multitask_v3_full/figures/
analysis/pr24_multitask_v3_grad/v3_grad_metric_deltas.png
analysis/pr24_multitask_v4_full/figures/
analysis/pr24_multitask_v5_selective/figures/
```

各目录的 `audit.json` / `final_audit.json` 记录 run 数、seed 数、
结果目录数、图和错误列表。

总审计入口：

```text
analysis/pr24_multitask_v_series_audit.json
```

## 5. 错误记录

本轮实际发生并修正的错误均已写入 SOP 坑 47–53：

- event-centred 严格模板出现 170 个无灵敏度组合；
- 不完整 seed 候选被纳入均值，导致 `g=1` 非零；
- PR132 标签审计字段写死 `24m`；
- V1-B `groupby.assign` 错误；
- V5 `"59.0"` 直接转 int 错误；
- V3/V2 短时形成 8 路 GPU 并发；
- 全量扩展后旧 screen 审计通配符误报。

没有把失败批次作为最终证据；修正后均已重新生成或重新审计。

## 6. 当前决策

- 主配置：`not_selected`；
- 不因未来 SC26 无真值而选择主模型；
- V0 base/all4 未来情景均保留；
- MLP-256、PCGrad、学习型 gate 均为候选机制证据；
- 下一步最值得做的是统一修复周期长度头与曲线主指标冲突，而不是继续扩权重网格。
