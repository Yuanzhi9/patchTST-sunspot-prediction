# B26M NEWSEED-ROBUSTNESS — 门控、事件位置、核宽与 Ridge 敏感性

| 字段 | 内容 |
|---|---|
| 日期 | 2026-12-09 |
| 实验 ID | `B26M-NEWSEED-ROBUSTNESS` |
| 类型 | 分析任务；无新训练 |
| 目的 | 检查新 seed 主结果对事件中心、R1A 核宽和 Ridge 设定的敏感性 |
| 改动变量 | 评估任务；主模型与门控冻结，逐项改变敏感性参数 |
| 对照基线 | `V0 all4`；主设定 `Ridge alpha=10`、`H=24`、`tau=0.25` |
| 数据来源 | `analysis/GATE_SEED_STABILITY_2026-12-09/paper_newseed/` |
| seed 范围 | `2024–2028`，5 个 seed |
| 训练入口 | 无；复用已冻结曲线与 checkpoint 产物 |
| 坑清单回顾 | 25、26、32、38、41、44、45、47、48、56、67 |

## 冻结前提

```text
raw 数据截止：2026-10
13m 数据截止：2026-04
gate: cycle-level seed-envelope, tau=0.25, event tolerance H=24
gate status: SC24 off, SC25/26 on
Ridge features: current_peak, previous_peak, decline_pct_24m,
                cycle_parity, previous_cycle_length
Ridge representation: raw target
```

本实验只做敏感性分析，不根据结果自动替换主设定。

## 可证伪假设

### A. 事件中心敏感性

1. 若峰位结论稳健，中心偏移 `±3/±6` 月后 SC25 仍应保持相对 V0 的改善方向。
2. 若结论依赖碰巧的峰位，中心稍偏移后 MAE 或峰时误差会明显翻转。
3. 若 `±12` 月失效，只能说明较大位置误差有风险，不自动否定主中心。

### B. 核宽敏感性

1. 若峰区修正不依赖单一宽度，`H=18/24/30` 应保持相近方向和量级。
2. 若 `H=12` 明显恶化，说明峰肩覆盖不足。
3. 若 `H=12–36` 方向相反，则 H=24 只能视为开发选择，不能称稳健参数。

### C. Ridge 敏感性

1. 若 A-hat 对 alpha 与单特征不敏感，SC26 raw 应围绕当前 212.585 稳定变化。
2. 若删除一个特征即导致大幅跳变，说明当前小样本 Ridge 依赖强，应写入限制。
3. 若 exact LOOCV 与顺序扩测方向不同，必须分别报告，不得只保留有利口径。

## 成功标准

本任务属于分析任务，不以“找到更好参数”为成功：

- 所有计划组合完整运行；
- 对照数值可复现；
- 每项都有逐 seed 与汇总结果；
- 不把敏感性最优值自动替换为部署配置；
- 对失效区间、边界截断和混合口径明确披露。

## 预尸检

如果这些实验两周后被证明没有价值，最可能因为：

1. 事件中心偏移受 R1A 支撑边界截断，名义 `+12` 月并非实际 `+12` 月。
2. H 变化后无意重算门控，把“门控变化”混成“核宽变化”。
3. Ridge 只有少量周期样本，alpha/消融差异主要反映训练集组成，而非稳健机制。
4. LOOCV 被误写成时间顺序盲测。
5. raw 与 13m 指标混算或平均。
6. SC26 无真值却被用于选择最佳偏移、H 或 alpha。
7. 汇总未强制每个 seed 覆盖，部分 seed 缺失导致均值偏差。
8. 图中标签继续使用中位曲线峰代替校准峰，造成数值错标。

## 文献与项目先例

- `EXPERIMENT_B26M-CONSTRAINED-PEAK_2026-11-23.md`：已有 H=12/24/36 Oracle 敏感性；
- `EXPERIMENT_B26M-R1B-MULTICYCLE_2026-11-23.md`：周期级 LOOCV 与顺序扩测先例；
- `project_docs/AUDIT_2026-12-07_r1b_log1p_and_peak_formula.md`：Ridge 公式与贡献分解先例；
- 本轮无新增外部方法，不把敏感性结果当作新文献结论。

## 计划计算矩阵

### 1. 事件中心

```text
周期：SC25
轨道：raw, 13m
seed：2024–2028
offset：-12, -6, -3, 0, +3, +6, +12
expected rows：2 × 5 × 7 = 70
```

### 2. 核宽

```text
周期：SC25, SC26
轨道：raw, 13m
seed：2024–2028
kernel H：12, 18, 24, 30, 36
gate event tolerance：固定为 24
expected rows：2 × 2 × 5 × 5 = 100
```

### 3. Ridge

```text
alpha：0.1, 1, 10, 100, 1000
feature ablation：full + 5 one-out models
LOOCV：所有具备完整 W0 特征的目标周期
```

## 输出

```text
analysis/NEWSEED_ROBUSTNESS_2026-12-09/
├── event_center_by_seed.csv
├── event_center_summary.csv
├── h_sensitivity_by_seed.csv
├── h_sensitivity_summary.csv
├── ridge_alpha_sensitivity.csv
├── ridge_feature_ablation.csv
├── ridge_loocv.csv
├── audit.json
└── figures/
```

## 对拍与安全门

- 输入 seed 必须恰为 2024–2028；
- `offset=0`、`H=24`、`alpha=10`、full-feature 结果必须与现役曲线对拍；
- raw/13m 分轨；
- SC26 不计算误差；
- 门控在 H 敏感性中保持不变；
- 记录实际中心偏移，不只记录名义偏移；
- 图中固定峰标签继续使用 per-seed calibrated peak 中位数。

## 运行后状态

```text
preflight: complete before run
execution: pending
results: pending
```
