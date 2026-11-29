# B26M 两步走 Stage 2：预测事件条件化曲线筛选

> 日期：2026-11-29  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：Stage 2 零训练局部修正 screen  
> 状态：五 seed CV5 + SC21/22/24 chrono 完成；条件性候选，不设默认配置

## 1. 目的

Stage 1 已经预测峰时、谷时、峰幅和谷幅。本轮检验：

1. 只使用预测事件时间能否改善 PR24 曲线；
2. 预测时间加软峰谷幅度是否比时间单独使用更好；
3. 修正叠加在 PR24 base 上还是已有 V0 all4 上更合理；
4. 在 CV5 和严格 chrono 中，收益是否集中在峰区，还是能扩展到整段曲线。

所有正式候选都使用 Stage 1 的 out-of-fold 预测事件。真实事件只用于 oracle
上界，不进入部署候选。

## 2. 方法

曲线局部修正由事件中心的对角高斯核构造：

```text
y_corr(t) = Warp(BasePR24(t); event times)
          + shrink * [predicted event amplitude - current event value]
            * Gaussian(t; predicted event time)
```

- 峰时最大局部偏移门：6 月；
- 谷时最大局部偏移门：8 月；
- 峰幅软修正系数：0.25；
- 谷幅软修正系数：0.10；
- 未触发的窗口严格等于 PR24 base；
- 输出最终执行 `clip0`；
- `peak-only` 分支不读取峰幅以外的谷幅/谷时修正。

## 3. 验证矩阵

| 验证 | 范围 |
|---|---|
| CV5 | raw/13m × 5 seeds × folds1–4 |
| chrono | raw/13m × SC21/22/24 × 5 seeds |

对照：

```text
PR24 base
V0 all4
S2 time
S2 time + soft amplitude
S2 peak only
V0 all4 + Stage 2 variants
Oracle time / amplitude upper bounds
```

## 4. 五 seed CV5

以下变化均相对 PR24 base，负值更好。

| 轨道 | 候选 | Full MAE | 峰区 ±3m | 谷区 ±3m | 峰幅 MAE | 峰时 MAE |
|---|---|---:|---:|---:|---:|---:|
| raw | V0 all4 | -0.399% | +0.697% | -1.373% | — | — |
| raw | S2 time | -0.061% | -0.063% | +0.002% | +0.13% | -0.25% |
| raw | S2 time + soft amplitude | -0.217% | -1.089% | +0.555% | -3.408% | -1.751% |
| raw | S2 peak only | -0.123% | -1.089% | +0.617% | -3.408% | -1.751% |
| 13m | V0 all4 | -0.685% | +0.074% | -4.210% | — | — |
| 13m | S2 time | -0.165% | -0.157% | -0.564% | +0.00% | -0.22% |
| 13m | S2 time + soft amplitude | -0.758% | -2.185% | -0.569% | -4.739% | -0.927% |
| 13m | S2 peak only | -0.485% | -2.177% | +0.638% | -4.739% | -0.927% |

五 seed × 四 fold 共 20 个配对：

| 轨道 | Full 改善 | 峰区改善 | 谷区改善 |
|---|---:|---:|---:|
| raw | 13/20 | 19/20 | 8/20 |
| 13m | 15/20 | 16/20 | 16/20 |

## 5. Chrono

| 轨道 | 候选 | Full MAE | 峰区 ±3m | 谷区 ±3m | 峰幅 MAE | 峰时 MAE |
|---|---|---:|---:|---:|---:|---:|
| raw | V0 all4 | +0.418% | -0.902% | +0.724% | — | — |
| raw | S2 time | -0.035% | -0.178% | +0.037% | +0.10% | -0.50% |
| raw | S2 time + soft amplitude | -0.523% | -1.561% | +0.253% | -2.900% | -1.211% |
| 13m | V0 all4 | +3.651% | +5.225% | +5.305% | — | — |
| 13m | S2 time | -0.041% | +0.439% | +0.250% | +0.17% | -4.14% |
| 13m | S2 time + soft amplitude | -1.650% | -4.693% | -0.314% | -6.268% | -2.867% |

五 seed × 三目标周期共 15 个配对：

| 轨道 | Full 改善 | 峰区改善 | 谷区改善 |
|---|---:|---:|---:|
| raw | 9/15 | 10/15 | 8/15 |
| 13m | 11/15 | 11/15 | 6/15 |

## 6. Oracle 上界与误差传播

| 轨道/验证 | 预测事件 Full | Oracle Full | 预测/Oracle 改善捕获 |
|---|---:|---:|---:|
| raw CV5 | -0.217% | -3.169% | 6.8% |
| raw chrono | -0.523% | -2.493% | 21.0% |
| 13m CV5 | -0.758% | -3.241% | 23.4% |
| 13m chrono | -1.650% | -2.842% | 58.1% |

Oracle 与预测事件之间的巨大差距说明：当前主要瓶颈不是局部修正形式本身，
而是 Stage 1 的峰幅/峰时误差传播。继续训练更重的曲线网络不会自动解决这个
问题。

## 7. 判定

按预登记 screen 思路：

- 整段曲线没有超过 1% 的恶化，形式上安全；
- 13m 的峰区收益超过 2%，方向较稳；
- raw 的峰区平均改善不足 2%，chrono 方向也不够一致；
- 谷区没有形成稳定收益；
- 单独事件时间几乎无效，软峰幅是主要收益来源；
- V0 all4 在 raw CV5 可用，但在 chrono 中不稳定；Stage 2 在 base 上更稳。

结论：`S2 time + soft amplitude` 是**条件性候选**，暂不设默认配置。
13m 可进入下一轮残差学习；raw 应先提高峰幅预测或限制修正激活条件。

## 8. 图

CV5 相对 PR24 base：

```text
analysis/pr24_stage2_event_screen/stage2_delta_vs_PR24_base_raw.png
analysis/pr24_stage2_event_screen/stage2_delta_vs_PR24_base_raw.pdf
analysis/pr24_stage2_event_screen/stage2_delta_vs_PR24_base_smooth13.png
analysis/pr24_stage2_event_screen/stage2_delta_vs_PR24_base_smooth13.pdf
```

Chrono 相对 PR24 base：

```text
analysis/pr24_stage2_event_chrono/stage2_chrono_delta_vs_PR24_base_raw.png
analysis/pr24_stage2_event_chrono/stage2_chrono_delta_vs_PR24_base_raw.pdf
analysis/pr24_stage2_event_chrono/stage2_chrono_delta_vs_PR24_base_smooth13.png
analysis/pr24_stage2_event_chrono/stage2_chrono_delta_vs_PR24_base_smooth13.pdf
```

代表性曲线：

```text
analysis/pr24_stage2_event_chrono/stage2_representative_window_raw.png
analysis/pr24_stage2_event_chrono/stage2_representative_window_raw.pdf
analysis/pr24_stage2_event_chrono/stage2_representative_window_smooth13.png
analysis/pr24_stage2_event_chrono/stage2_representative_window_smooth13.pdf
```

代表性窗口按“已激活窗口中峰区变化的中位数”选取，不选最好看的窗口。

## 9. 审计

```text
analysis/pr24_stage2_event_screen/audit.json
analysis/pr24_stage2_event_screen/candidate_detail.csv
analysis/pr24_stage2_event_screen/candidate_summary.csv
analysis/pr24_stage2_event_chrono/audit.json
analysis/pr24_stage2_event_chrono/candidate_detail.csv
analysis/pr24_stage2_event_chrono/candidate_summary.csv
analysis/pr24_stage2_event_chrono/representative_windows.csv
```

## 10. 下一步

1. raw 先做激活门槛：只有峰幅预测处于训练支持范围时才修正；
2. 训练轻量 event-conditioned residual，而不是继续扩大固定高斯修正；
3. 用 inner validation 选择 gate，禁止根据 SC21/22/24 事后选择；
4. 保留 no-op 与逐点恒等测试；
5. 五 seed 固定后再进入真实未来应用。
