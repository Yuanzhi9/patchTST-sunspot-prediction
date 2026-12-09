# B26M SEED-ENVELOPE-GATE — 周期级峰值修正门控

| 字段 | 内容 |
|---|---|
| 日期 | 2026-12-09 |
| 实验 ID | `B26M-SEED-ENVELOPE-GATE` |
| 类型 | 零训练派生审计 + 新 seed 重训验证 |
| 目的 | 将 seed 级事件门控替换为周期级“严重低估 + 事件一致”门控 |
| 改动变量 | 只改变门控规则，不改变网络、Ridge 特征、alpha 或 R1A H |
| 对照基线 | 同 seed 的 V0 all4；SC24 关闭门控 |
| 数据 | raw 至 2026-10；13m 至 2026-04 |
| seed | 主：2024–2028；复刻：2019–2023 |
| 坑清单回顾 | 25、26、32、38、41、44、48、56、67 |

> 流程说明：本实验包含已完成项，但跑前没有先建立本模板与预尸检文档。
> 这是流程缺陷，现按追溯记录补档；不能把本条补写当作事前预检。

## 门控

```text
s_k = max_seed(V0 peak)
G_k = 1[(Ahat_k - s_k) / current_peak > 0.25
      and all seed |event_center - V0 peak| <= 24]
```

周期级开启或关闭，五个 seed 不得部分分支。门控不使用目标周期真值。

## 可证伪预期

- 若规则稳定：SC24 raw/13m 关闭，SC25/26 raw/13m 开启。
- 若无效：任一目标周期出现 seed 分支或目标模式翻转。
- 若结果依赖窄阈值：改变 tau 后模式迅速翻转，必须降级为探索规则。

## 追溯预尸检

1. 为了让 SC24 关闭而事后挑阈值，形成周期标签分类器。
2. `max_seed` 包络受单个 seed 峰值影响过大。
3. SC26 13m 只是擦边通过，换 seed 后关闭。
4. 事件容差与核宽共用 H，改变 H 会混淆门控和形状敏感度。
5. 训练输出含负值时未先 clip0，导致峰幅比例错误。
6. 新 seed 与旧 seed 混成主结果，产生 seed shopping。

## 结果

- 新 seed 模式：SC24 `0/5`、`0/5`；SC25 `5/5`、`5/5`；SC26 `5/5`、`5/5`。
- 旧 seed 模式相同。
- 10 seed 合并模式相同。
- 目标模式在 `tau=0.20–0.26` 保持。
- SC25 修正后逐 seed 全部优于 V0。
- SC26 raw/13m 固定峰幅为 `212.585`、`165.237`。

## 结论

当前 24/25/26 范围内可把新规则作为冻结门控候选。
它仍不是独立盲测，也不能证明跨周期普适。

## 证据

```text
project_docs/REPORT_2026-12-09_gate_seed_stability.md
analysis/GATE_SEED_STABILITY_2026-12-09/audit.json
analysis/GATE_SEED_STABILITY_2026-12-09/seed_set_stability.csv
analysis/GATE_SEED_STABILITY_2026-12-09/tau_stability.csv
yubaocailiao/prototype_academic-newseed/figure_data_audit.json
```
