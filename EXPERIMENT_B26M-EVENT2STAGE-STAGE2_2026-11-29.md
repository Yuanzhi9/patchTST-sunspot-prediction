# B26M 两步走 Stage 2：预测事件条件化曲线筛选

> 日期：2026-11-29  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：Stage 2 手工局部修正 + 低维学习残差 screen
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
| CV5 | raw/13m × 5 seeds × folds1–5 |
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
| raw | V0 all4 | -0.641% | +0.523% | -1.713% | +0.20% | -0.97% |
| raw | S2 time | -0.045% | -0.038% | -0.053% | +0.14% | -0.38% |
| raw | S2 time + soft amplitude | -0.223% | -0.994% | +0.298% | -3.279% | -1.703% |
| raw | S2 peak only | -0.104% | -0.981% | +0.464% | -3.300% | -1.353% |
| 13m | V0 all4 | -0.804% | +0.302% | -4.402% | -3.704% | -3.224% |
| 13m | S2 time | -0.168% | -0.033% | -0.521% | -0.040% | -0.301% |
| 13m | S2 time + soft amplitude | -0.893% | -2.219% | -1.035% | -4.709% | -0.953% |
| 13m | S2 peak only | -0.590% | -2.217% | +0.077% | -4.537% | -0.935% |

五 seed × 五 fold 共 25 个配对：

| 轨道 | Full 改善 | 峰区改善 | 谷区改善 |
|---|---:|---:|---:|
| raw | 18/25 | 24/25 | 13/25 |
| 13m | 20/25 | 20/25 | 20/25 |

同期 RMSE：

| 轨道 | PR24 base | S2 time + soft amplitude | 变化 |
|---|---:|---:|---:|
| raw CV5 | 37.330 | 37.214 | -0.31% |
| 13m CV5 | 24.043 | 23.828 | -0.89% |
| raw chrono | 33.818 | 33.693 | -0.37% |
| 13m chrono | 21.533 | 21.125 | -1.89% |

MAE 和 RMSE 同向，但幅度都小于峰区局部改善，说明整段大误差仍有残留。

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
| raw CV5 | -0.223% | -3.149% | 7.1% |
| raw chrono | -0.523% | -2.493% | 21.0% |
| 13m CV5 | -0.893% | -3.266% | 27.3% |
| 13m chrono | -1.650% | -2.842% | 58.1% |

Oracle 与预测事件之间的巨大差距说明：当前主要瓶颈不是局部修正形式本身，
而是 Stage 1 的峰幅/峰时误差传播。继续训练更重的曲线网络不会自动解决这个
问题。

## 7. 低维学习残差

为避免手工核函数被视为“调出来的效果”，额外训练了一个低维 Ridge 学习残差：

```text
输入：预测峰幅/峰时/谷幅/谷时 + 基础曲线均值/最大/最小/末值
输出：峰、谷局部 Gaussian basis 的幅度修正系数
训练：训练折真值事件与 PR24/V0 基础曲线
验证：inner-val 使用 Stage 1 预测事件选 alpha
测试：outer-test 使用 Stage 1 预测事件
Oracle：测试时把预测事件替换为真实事件，仅作上界
```

同时测试了完整峰谷残差、peak-only 残差，以及只在预测峰位距基础峰位
不超过 6 月时启用的 gated peak-only 残差。

### 7.1 CV5

相对 V0 all4 基础曲线：

| 轨道 | 学习残差 | Full | 峰区 | 谷区 |
|---|---|---:|---:|---:|
| raw | ridge 峰+谷 | +0.164% | -0.878% | +1.033% |
| raw | ridge peak-only | +0.160% | -0.929% | +1.079% |
| raw | ridge peak gated | +0.182% | -0.435% | +0.815% |
| 13m | ridge 峰+谷 | -0.038% | -2.758% | +0.132% |
| 13m | ridge peak-only | +0.163% | -2.541% | +1.545% |
| 13m | ridge peak gated | +0.166% | -1.424% | +1.139% |

学习残差能改善峰区，但整段收益明显小于手工 S2 修正。raw 和 13m 的
谷区都出现退化。

### 7.2 Chrono

相对 V0 all4 基础曲线：

| 轨道 | 学习残差 | Full | 峰区 | 谷区 |
|---|---|---:|---:|---:|
| raw | ridge 峰+谷 | -0.480% | -2.112% | +1.477% |
| raw | ridge peak-only | -0.335% | -2.129% | +1.673% |
| raw | ridge peak gated | +0.080% | -1.150% | +1.698% |
| 13m | ridge 峰+谷 | -0.892% | -6.390% | +5.032% |
| 13m | ridge peak-only | -0.451% | -6.246% | +6.087% |
| 13m | ridge peak gated | -0.129% | -5.522% | +6.155% |

学习残差进一步压低峰区误差，但峰区修正会传播到同一 24 月窗口的谷区，
导致显著谷区退化。gated peak-only 的整段收益也几乎消失。因此当前没有证据
支持用更复杂的学习残差替代手工 S2。

学习残差的 RMSE 也没有形成稳定优势。例如 chrono raw 的 analytic/ridge
RMSE 为 `33.705/33.804`，13m 为 `22.264/22.728`；手工 S2 的
`22.264` 明显优于学习残差。完整 RMSE 保留在 residual 目录的 `summary.csv`。

配对方向也支持停止：

- raw chrono 的 gated peak-only Full 只有 `5/15` 改善；
- 13m chrono 的 gated peak-only Full 只有 `5/15` 改善；
- 两者谷区分别只有 `4/15` 和 `0/15` 改善；
- Ridge 正则 alpha 在 `0.01` 与 `1000` 两端频繁跳变，说明 inner-val
  没有选出稳定映射，模型时而强修正、时而近似 no-op。

这不是“再调一个 alpha 就能解决”的问题，而是当前预测事件与残差目标之间
缺少稳定关系。

## 8. 判定

按预登记 screen 思路：

- 整段曲线没有超过 1% 的恶化，形式上安全；
- 13m 的峰区收益超过 2%，方向较稳；
- raw 的峰区平均改善不足 2%，chrono 方向也不够一致；
- 谷区没有形成稳定收益；
- 单独事件时间几乎无效，软峰幅是主要收益来源；
- V0 all4 在 raw CV5 可用，但在 chrono 中不稳定；Stage 2 在 base 上更稳。
- 低维学习残差能改善峰区，但整段和谷区都不如手工 S2；
- gated peak-only 没有形成可接受的净增益。

结论：`S2 time + soft amplitude` 是**条件性候选**，暂不设默认配置。
当前不继续增加残差网络复杂度。下一步应先提高 Stage 1 峰幅预测，
再做事件误差传播和选择性部署。

## 9. 图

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

学习残差：

```text
analysis/pr24_stage2_residual_screen/stage2_residual_delta_raw.png
analysis/pr24_stage2_residual_screen/stage2_residual_delta_raw.pdf
analysis/pr24_stage2_residual_screen/stage2_residual_delta_smooth13.png
analysis/pr24_stage2_residual_screen/stage2_residual_delta_smooth13.pdf
analysis/pr24_stage2_residual_chrono/stage2_residual_chrono_delta_raw.png
analysis/pr24_stage2_residual_chrono/stage2_residual_chrono_delta_raw.pdf
analysis/pr24_stage2_residual_chrono/stage2_residual_chrono_delta_smooth13.png
analysis/pr24_stage2_residual_chrono/stage2_residual_chrono_delta_smooth13.pdf
```

## 10. 审计

```text
analysis/pr24_stage2_event_screen/audit.json
analysis/pr24_stage2_event_screen/candidate_detail.csv
analysis/pr24_stage2_event_screen/candidate_summary.csv
analysis/pr24_stage2_event_chrono/audit.json
analysis/pr24_stage2_event_chrono/candidate_detail.csv
analysis/pr24_stage2_event_chrono/candidate_summary.csv
analysis/pr24_stage2_event_chrono/representative_windows.csv
analysis/pr24_stage2_residual_screen/audit.json
analysis/pr24_stage2_residual_screen/summary.csv
analysis/pr24_stage2_residual_screen/detail.csv
analysis/pr24_stage2_residual_chrono/audit.json
analysis/pr24_stage2_residual_chrono/summary.csv
analysis/pr24_stage2_residual_chrono/detail.csv
```

## 11. 下一步

1. raw 先做激活门槛：只有峰幅预测处于训练支持范围时才修正；
2. 暂时不再增加 residual 网络复杂度；
3. 先改进峰幅事件预测，或研究只影响峰肩、不跨入谷区的更窄 basis；
4. 用 inner validation 选择 gate，禁止根据 SC21/22/24 事后选择；
5. 保留 no-op 与逐点恒等测试；
6. 五 seed 固定后再进入真实未来应用。
