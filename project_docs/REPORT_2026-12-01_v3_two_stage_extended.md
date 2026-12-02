# V3 两步法与峰值修正扩展验收

> 日期：2026-12-01
> 切分：SC24 使用 2008-11 至 2019-11；SC25 使用 2019-12 至 2026-10
> 随机种子：2019–2023
> 审计：PASS

> 峰值误差排名已被独立审计报告修正。旧表中 `peak_amplitude_error` 为五 seed
> 有符号均值；“峰值最佳”必须使用逐 seed 绝对误差后取平均。最终排名见
> `project_docs/AUDIT_2026-12-01_peak_error_best.md`。

## 1. 目的

在老师要求的两步跨周期验收上追加两组测试：

1. 用独立 Stage 1 预测事件修正 V3 完整曲线，即 `V3 + two-stage`；
2. 在 V3 两步法结果上继续尝试 R1A/R1B 峰值修正。

标准两步法仍以 PR24 base 为曲线底模，单独保留：

```text
PR24 base + Stage 1 predicted events -> Stage 2 local correction
```

V3 两步法是组合探索，不与标准两步法混称：

```text
V3 + Stage 1 predicted events -> Stage 2 local correction
```

## 2. 新增训练

旧 Stage 1 的 SC24 起报点为 2009-01，与本轮 teacher 切分不一致，不能复用。
本轮重新训练了完全同切分的 Stage 1：

```text
2 tracks x 2 cycles x 5 seeds = 20 runs
```

全部 20 个 checkpoint 和 event 数组完成，Stage 1 只预测峰幅、峰时、谷幅、谷时，
没有曲线损失。

## 3. 防泄漏

- Stage 1 输入窗口只包含起报点及以前的数据；
- 进入后续 block 的历史是模型预测曲线，不回填目标周期真实 SSN；
- Stage 2 修正在线计算时，事件有效性只由预测事件月份是否位于 1–24 月决定，
  不读取目标真值 mask；
- R1B 峰值只使用目标周期以前的周期上下文；
- 真值只用于最终误差、峰谷评价和作图。

未来真值篡改测试：把目标周期 SSN 全部替换为 0 后重放，预测最大变化：

| 测试 | 最大预测变化 |
|---|---:|
| raw SC25 seed2019 | `2.29e-5` |
| smooth13 SC24 seed2020 | `7.63e-5` |

结论：目标周期真值没有进入预测链。

## 4. 结果

指标为五 seed 平均。RMSE 与 MAE 越低越好。

### SC24 raw

| 方法 | RMSE | MAE | 预测峰 | 峰幅误差 | 峰时误差 |
|---|---:|---:|---|---:|---:|
| PR24 base | 23.881 | 18.284 | 2013-05 / 128.3 | -17.8 | 11.4 月 |
| V0 all4 | **23.189** | **17.736** | 2013-07 / 124.4 | -20.5 | 8.2 月 |
| V3 | 23.800 | 18.300 | 2013-05 / 127.6 | -17.8 | 10.8 月 |
| V3 + R1A/R1B gated | 23.800 | 18.300 | 2013-05 / 127.6 | -17.8 | 10.8 月 |
| PR24 base + two-stage | 24.685 | 18.916 | 2013-07 / 129.6 | -8.7 | 6.8 月 |
| V3 + two-stage | 24.566 | 18.916 | 2013-04 / 127.8 | -9.8 | 6.8 月 |
| V3 + two-stage + R1A/R1B event | 35.903 | 25.822 | 2013-06 / 182.2 | +34.7 | 6.8 月 |
| V3 + two-stage + R1A/R1B gated | 27.098 | 20.756 | 2013-02 / 130.9 | +1.5 | 6.8 月 |

V3 两步法改善峰时，但没有降低整段误差；叠加峰修后明显过冲。

### SC24 13m

| 方法 | RMSE | MAE | 预测峰 | 峰幅误差 | 峰时误差 |
|---|---:|---:|---|---:|---:|
| PR24 base | 12.399 | 9.900 | 2013-10 / 117.9 | -0.3 | 8.2 月 |
| V0 all4 | **11.137** | **9.000** | 2013-10 / 112.5 | -5.7 | 6.8 月 |
| V3 | 11.813 | 9.591 | 2013-06 / 113.9 | -2.1 | 7.4 月 |
| V3 + R1A/R1B gated | 12.390 | 9.941 | 2013-06 / 115.6 | +0.8 | 6.4 月 |
| PR24 base + two-stage | 12.221 | 9.702 | 2013-06 / 116.6 | +1.2 | 8.0 月 |
| V3 + two-stage | 11.929 | 9.711 | 2013-03 / 113.0 | -0.2 | 7.2 月 |
| V3 + two-stage + R1A/R1B event | 13.760 | 11.042 | 2013-09 / 124.2 | +10.2 | 4.6 月 |
| V3 + two-stage + R1A/R1B gated | 13.335 | 10.726 | 2013-09 / 124.0 | +7.7 | 4.6 月 |

V3 两步法略差于单 V3；叠加峰修后继续恶化。

### SC25 raw

| 方法 | RMSE | MAE | 预测峰 | 峰幅误差 | 峰时误差 |
|---|---:|---:|---|---:|---:|
| PR24 base | 35.434 | 25.252 | 2023-09 / 111.3 | -105.4 | 11.8 月 |
| V0 all4 | 36.125 | 25.837 | 2023-05 / 105.9 | -109.2 | 12.0 月 |
| V3 | 36.120 | 25.756 | 2023-05 / 106.1 | -108.5 | 12.8 月 |
| V3 + R1A/R1B gated | 35.410 | 26.083 | 2023-09 / 188.7 | -57.3 | 11.2 月 |
| PR24 base + two-stage | **31.766** | **22.604** | 2023-09 / 130.5 | -84.6 | 11.4 月 |
| V3 + two-stage | 33.246 | 23.723 | 2023-09 / 122.2 | -93.4 | 11.6 月 |
| V3 + two-stage + R1A/R1B event | 33.386 | 24.852 | 2023-09 / 183.3 | -59.0 | 11.6 月 |
| V3 + two-stage + R1A/R1B gated | 33.248 | 24.336 | 2023-08 / 129.2 | -71.3 | 11.6 月 |

raw SC25 上，标准两步法最好。V3 两步法优于单 V3，但叠加峰修没有继续改善
整段误差。

### SC25 13m

| 方法 | RMSE | MAE | 预测峰 | 峰幅误差 | 峰时误差 |
|---|---:|---:|---|---:|---:|
| PR24 base | 32.144 | 24.136 | 2023-08 / 102.0 | -60.2 | 13.6 月 |
| V0 all4 | 30.149 | 22.492 | 2023-10 / 100.2 | -58.6 | 12.2 月 |
| V3 | 31.996 | 23.748 | 2023-08 / 100.8 | -61.0 | 14.8 月 |
| V3 + R1A/R1B gated | 31.996 | 23.748 | 2023-08 / 100.8 | -61.0 | 14.8 月 |
| PR24 base + two-stage | 27.250 | 20.398 | 2023-08 / 110.8 | -49.7 | 9.0 月 |
| V3 + two-stage | 28.262 | 21.078 | 2023-08 / 107.6 | -49.7 | 9.4 月 |
| V3 + two-stage + R1A/R1B event | **18.872** | **13.696** | 2023-08 / 141.9 | -16.3 | 9.4 月 |
| V3 + two-stage + R1A/R1B gated | 28.262 | 21.078 | 2023-08 / 107.6 | -49.7 | 9.4 月 |

SC25 13m 是唯一明显改善的组合：V3+两步法的 RMSE 从单 V3 的 `31.996`
降到 `28.262`；事件中心峰修继续降到 `18.872`。

但必须注意：当前选择门没有在该条件触发，所以 gated 版本保持不变。`event`
版本虽未读取真值，却绕过了选择门。它只在 SC25 13m 表现很好，在 SC24 两轨
和 raw SC25 均未形成稳定收益，因此只能列为新增探索候选，不能替换当前主模型。

## 5. 结论

1. 标准两步法在 SC25 两轨都优于 PR24 base，仍是当前最稳定的两步法版本。
2. V3+两步法在 SC25 两轨都优于单 V3，但没有超过标准两步法。
3. V3+R1A/R1B 未形成稳定收益；SC24 和 smooth13 SC25 大多回退或不激活。
4. `V3+两步法+R1A/R1B event` 在 SC25 13m 明显改善，但跨周期不稳定，不能据此选定主模型。
5. 当前主结论仍保留 V0 整曲线 + 既有门控峰修；新增方法等待更多周期验证。

## 5.1 全部完整曲线同图比较

为避免只比较 V3，又补做了 PR24 base、V0、V3 的同一套门控峰值修正，并把标准两步法、
V3+两步法及其峰修版本放在同一张总图中。

新增结果：

- SC24 raw：PR24 base 峰修从 RMSE `23.881` 恶化到 `34.344`；V0/V3 峰修未进一步改善。
- SC24 13m：PR24 base 峰修从 `12.399` 恶化到 `13.615`；V0 仍为 `11.137`。
- SC25 raw：V0 峰修达到 `26.405`，仍是当前最好；PR24 base 峰修 `36.070`，没有改善。
- SC25 13m：PR24 base 峰修从 `32.144` 明显降到 `17.415`，略优于
  `V3+两步法+峰修 event` 的 `18.872`。但这套收益没有在另外三个条件复现。

因此“所有完整曲线都做峰修”后的结论不是统一胜者，而是：

- raw 仍偏向 V0 峰修；
- smooth13 SC25 的 PR24 base 峰修值得继续验证；
- smooth13 SC24 仍由 V0 整体最好；
- 峰修方法存在明显周期和轨道依赖。

总图：

- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_master_acceptance_SC24_raw.png`
- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_master_acceptance_SC24_smooth13.png`
- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_master_acceptance_SC25_raw.png`
- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_master_acceptance_SC25_smooth13.png`

## 6. 图

- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_v3_two_stage_acceptance_SC24_raw.png`
- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_v3_two_stage_acceptance_SC24_smooth13.png`
- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_v3_two_stage_acceptance_SC25_raw.png`
- `analysis/v3_two_stage_extended_2026-12-01/figures/fig_v3_two_stage_acceptance_SC25_smooth13.png`

旧的 V3 扩展图和新的全方法总图均直接标出观测真值峰值月份和 SSN，
同目录提供 PDF 矢量版。

## 7. 证据

- `analysis/v3_two_stage_extended_2026-12-01/metrics_by_seed.csv`
- `analysis/v3_two_stage_extended_2026-12-01/metrics_summary.csv`
- `analysis/v3_two_stage_extended_2026-12-01/audit.json`
- `analysis/v3_two_stage_extended_2026-12-01/run.log`
- `analysis/v3_two_stage_extended_2026-12-01/stage1/`

本次未使用 skill。
