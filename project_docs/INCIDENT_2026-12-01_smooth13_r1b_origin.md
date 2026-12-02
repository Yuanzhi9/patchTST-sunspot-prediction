# 事故记录：13m SC26 R1B 特征使用了晚于起报点的数据

> 日期：2026-12-01
> 严重度：MAJOR（特征时点错误）
> 状态：已修正并重新生成

## 1. 问题

SC26 的 13m 正式起报点是 **2026-04**。

R1B 的 `decline_pct_24m` 最初直接读取 `cycle_context_2026-10.csv` 的 SC25 上下文行，
该行按峰后 24 月定义在 **2026-10**。这比 13m 起报点多用了 6 个月观测信息。

## 2. 影响

| 项目 | 错误值 | 修正值 |
|---|---:|---:|
| 13m R1B 特征时点 | 2026-10 | **2026-04** |
| 13m causal 13m 均值 | 87.9923 | **108.6538** |
| 13m decline_pct_24m | 0.4474 | **0.3176** |
| 13m Ridge SC26 峰目标 | 146.44 | **165.24** |

受影响：

- SC26 13m R1B Ridge/RF 峰目标；
- SC26 13m 峰修后的曲线和峰谷表。

不受影响：

- SC24/SC25 历史验收；
- V0 与 Stage 1 的训练 checkpoint；
- raw 轨道；
- 两步法 Stage 2 的事件修正本身。

## 3. 修正

13m 的 `decline_pct_24m` 改为在 2026-04 用当时可见的 causal 13 月滚动均值计算：

```text
causal_13m(2026-04) = 108.6538
decline_pct_24m = (159.2231 - 108.6538) / 159.2231
                 = 0.3176
```

重新计算后：

```text
13m Ridge SC26 peak target = 165.24
```

## 4. 防复发规则

1. 每个 R1B 推理必须显式声明轨道起报点。
2. raw 与 13m 分别建立上下文行，不再共用 2026-10 行。
3. 所有特征写入输出审计文件，至少包含 feature origin、数据终点和计算方式。
4. 生成图前检查：

```text
raw feature origin   == 2026-10
smooth13 feature origin == 2026-04
```

5. 若起报点不一致，程序直接失败，不允许静默继续。

## 5. 修正后证据

```text
analysis/sc26_v0_two_stage_peak_2026-12-01/audit.json
analysis/sc26_v0_two_stage_peak_2026-12-01/r1b_sc26_peak_predictions_checked.csv
analysis/sc26_v0_two_stage_peak_2026-12-01/future_extrema_summary.csv
```

本次未使用 skill。
