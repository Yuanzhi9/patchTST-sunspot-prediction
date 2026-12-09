# 周期级峰值修正门控的种子稳定性复核

> 日期：2026-12-09
> 状态：零训练派生审计 + 60 个新训练 run 完成；未修改 V3
> 重点：SC24/SC25/SC26，raw 与 13m 分轨

## 1. 门控定义

门控只使用起报点可见信息和模型输出，不使用目标周期真值：

```text
s_k = 五个 V0 seed 中最高的预测峰
P_k = 起报点可见的当前周期峰
Delta_k = Ahat_k - s_k

amplitude_gate = Delta_k / P_k > tau
event_gate = 每个 seed 的 |事件峰位置 - V0峰位置| <= H
cycle_gate = amplitude_gate AND event_gate
```

主配置为 `tau=0.25`、`H=24` 月。门控是周期级决定：
同一周期五个 seed 同时启用或同时回退，不再产生 seed 间分支。

## 2. 数据

| seed 集 | seeds | 用途 |
|---|---|---|
| 旧集 | 2019–2023 | 已冻结的 VALFREEZE/DEPLOYFREEZE 曲线 |
| 新集 | 2024–2028 | 本次重新训练 30 个 V0 all4 + 30 个 PR24 baseline run |
| 合并集 | 2019–2028 | 十个 seed 的周期级包络 |

新增训练覆盖：

```text
SC24 raw/13m × 5 seeds × 2 variants
SC25 raw/13m × 5 seeds × 2 variants
SC26 raw/13m × 5 seeds × 2 variants
= 60 runs
```

## 3. 主结果

`tau=0.25`：

| seed 集 | 周期 | 轨道 | 幅度比 | 事件最大差/月 | 门控 | MAE 变化 |
|---|---|---:|---:|---:|---|---:|
| 旧 | 24 | raw | 0.1900 | 12 | 关 | 0 |
| 新 | 24 | raw | 0.1837 | 9 | 关 | 0 |
| 合并 | 24 | raw | 0.1837 | 12 | 关 | 0 |
| 旧 | 24 | 13m | 0.0588 | 19 | 关 | 0 |
| 新 | 24 | 13m | 0.0292 | 19 | 关 | 0 |
| 合并 | 24 | 13m | 0.0292 | 19 | 关 | 0 |
| 旧 | 25 | raw | 0.6753 | 16 | 开 | -10.91% |
| 新 | 25 | raw | 0.6730 | 16 | 开 | -13.04% |
| 合并 | 25 | raw | 0.6730 | 16 | 开 | -11.99% |
| 旧 | 25 | 13m | 0.3358 | 5 | 开 | -37.99% |
| 新 | 25 | 13m | 0.3173 | 7 | 开 | -47.79% |
| 合并 | 25 | 13m | 0.3173 | 7 | 开 | -42.89% |
| 旧 | 26 | raw | 0.4881 | 5 | 开 | — |
| 新 | 26 | raw | 0.4766 | 5 | 开 | — |
| 合并 | 26 | raw | 0.4766 | 5 | 开 | — |
| 旧 | 26 | 13m | 0.2604 | 23 | 开 | — |
| 新 | 26 | 13m | 0.3232 | 16 | 开 | — |
| 合并 | 26 | 13m | 0.2604 | 23 | 开 | — |

SC25 的 MAE 为五或十个 seed 的均值。
旧集 raw/13m 分别 `5/5`、`5/5` 改善；新集 `5/5`、`5/5` 改善；
合并集 `10/10`、`10/10` 改善。

SC26 没有未来真值，因此只报告门控状态，不计算 MAE。

## 4. 阈值敏感性

五个周期组的所有 seed 集都保持“24 关、25 开、26 开”时：

```text
0.20 <= tau <= 0.26
```

- `tau=0.18`：部分 SC24 raw 会误开；
- `tau=0.28`：SC26 13m 会关闭；
- `tau=0.25` 位于稳定带中部。

合并 10 seed 时：

```text
SC24 最大幅度比 = 0.1900
SC25/26 最小幅度比 = 0.2604
```

因此在不要求 SC21/22 通过的前提下，阈值可用区间约为
`0.1900 < tau <= 0.2604`。

## 5. 完整性

```text
new forecast files = 60
new block files = 50
configs = 60
checkpoints = 60
training logs = 60
empty logs = 0
forecast rows/file = 168
NaN predictions = 0
```

部分 raw 曲线训练输出保留负值，按正式口径在门控审计前统一执行
`clip0=max(pred,0)`；这与正式预测口径一致。

新 seed 主图与 5 seed 基线/修正指标：

| 周期 | 轨道 | baseline MAE | V0 MAE | 新门控 MAE |
|---|---|---:|---:|---:|
| SC24 | raw | 18.8249 | 16.7619 | 16.7619 |
| SC24 | 13m | 11.3576 | 9.6905 | 9.6905 |
| SC25 | raw | 26.1354 | 26.3879 | 22.9458 |
| SC25 | 13m | 24.3153 | 22.5156 | 11.7562 |

SC25 raw 和 13m 的修正后 MAE 均在五个新 seed 上逐 seed 低于 V0。

## 6. 边界

1. SC24/25 仍属于开发历史，不是独立盲测。
2. SC26 没有真值，门控通过只说明规则可应用，不证明峰幅和峰时正确。
3. 新 seed 改变了 V0 曲线，但 Ridge 目标仍是确定性值。
4. 该门控解决了原“事件峰晚于 V0 峰”规则在 SC26 只部分触发的问题；
   不能据此宣称跨周期普遍有效。

## 7. 文件

```text
scripts/run_gate_seed_stability_2026-12-09.sh
scripts/audit_gate_seed_stability_2026-12-09.py
analysis/GATE_SEED_STABILITY_2026-12-09/seed_set_stability.csv
analysis/GATE_SEED_STABILITY_2026-12-09/seed_stability_by_seed.csv
analysis/GATE_SEED_STABILITY_2026-12-09/tau_stability.csv
analysis/GATE_SEED_STABILITY_2026-12-09/audit.json
analysis/GATE_SEED_STABILITY_2026-12-09/train/
analysis/GATE_SEED_STABILITY_2026-12-09/paper_newseed/
yubaocailiao/prototype_academic-newseed/
```
