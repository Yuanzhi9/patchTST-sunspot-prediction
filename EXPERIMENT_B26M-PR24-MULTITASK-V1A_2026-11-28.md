# B26M PR24 多任务 V1-A：事件条件模板与门控残差筛选

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：零训练筛选完成；0/80 candidates 通过完整门槛  
> 主配置：未选择

## 1. 目的

在正式训练 V1 残差头前，先检验一个更便宜的问题：

> 用 all4 事件头预测峰/谷时间、R1B 预测峰幅构造局部模板，
> 再把 PatchTST 曲线相对模板的残差按门控混合，是否已有稳定收益？

本轮不训练新模型，只复用已完成的 base/all4 五 seed 曲线。

## 2. 方法

对每个 `track × target_cycle × upstream_variant × seed`：

1. all4 事件头提供下一峰时间 `Tp`、下一谷时间 `Tv` 和周期长度 `L`；
2. R1B Ridge/RF 提供目标周期峰幅；
3. 在 baseline 峰位或事件预测峰位放置 raised-cosine 核；
4. 用单步常数增量把模板峰值推向 R1B 峰幅；
5. 残差定义为：

```text
residual = baseline_curve - template
final(g) = template + g * residual
```

门控检查 `g=0, 0.25, 0.5, 0.75, 1.0`。其中 `g=1` 严格等于
baseline，作为内部一致性控制。`g=0.75` 是筛选值，不是选定主配置。

核半宽检查 `H=12/24/36`；主合并表只比较 `H=24`。

## 3. 数据规模

```text
upstream profiles: 2 tracks × 3 cycles × 2 variants × 5 seeds = 60
detail rows: 3660
width=24 complete candidates: 80
failed rows in final matrix: 0
```

每条 profile 都有 132 月真值和预测，五 seed 完整。

## 4. 结果

### raw

最佳完整候选也没有改善全部门槛：

| upstream | 代表候选 | 平均曲线 delta | 最差 target | 峰幅改善 target | 峰时改善 target |
|---|---|---:|---:|---:|---:|
| base | baseline-centred Ridge, g=0.75 | +2.86% | +16.14% | 2/3 | 0/3 |
| all4 | baseline-centred Ridge, g=0.75 | +0.62% | +10.58% | 2/3 | 2/3 |

raw 即使峰时方向有少量改善，曲线最差 target 也超过 5% 退化门槛。

### 13m

| upstream | 代表候选 | 平均曲线 delta | 最差 target | 峰幅改善 target | 峰时改善 target |
|---|---|---:|---:|---:|---:|
| base | baseline-centred Ridge, g=0.75 | -2.83% | +4.25% | 3/3 | 0/3 |
| all4 | event-centred Ridge, g=0.75 | -1.12% | +2.62% | 3/3 | 0/3 |

13m 的曲线和峰幅有改善迹象，但峰时在三个目标周期均未改善，因此完整门槛
仍失败。事件中心候选的 seed 胜出数为 SC21/22/24 = `5/5/1`，
说明 SC24 不是 seed 稳定改善。

### 总门槛

预登记门槛：

- 任一 target 曲线 MAE 恶化不超过 5%；
- 峰幅至少 2/3 target 改善；
- 峰时至少 2/3 target 改善；
- 至少 2/3 target 有 ≥3/5 seed 同向。

`80` 个完整候选中通过数：`0`。

结论：当前 event head 的峰时不足以稳定控制模板；不启动 V1-B 残差头训练。
这不是否定模板残差路线，而是否定“用当前事件时间头直接驱动模板”的部署条件。

## 5. 图

每个 target/track 单独 PNG/PDF：

```text
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC21_raw_event_ridge_h24_g075.png
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC21_raw_event_ridge_h24_g075.pdf
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC22_raw_event_ridge_h24_g075.png
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC22_raw_event_ridge_h24_g075.pdf
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC24_raw_event_ridge_h24_g075.png
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC24_raw_event_ridge_h24_g075.pdf
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC21_smooth13_event_ridge_h24_g075.png
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC21_smooth13_event_ridge_h24_g075.pdf
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC22_smooth13_event_ridge_h24_g075.png
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC22_smooth13_event_ridge_h24_g075.pdf
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC24_smooth13_event_ridge_h24_g075.png
analysis/pr24_multitask_v1a_template_gate/figures/V1A_SC24_smooth13_event_ridge_h24_g075.pdf
```

## 6. 数据与审计

```text
analysis/pr24_multitask_v1a_template_gate/detail.csv
analysis/pr24_multitask_v1a_template_gate/aggregate.csv
analysis/pr24_multitask_v1a_template_gate/candidate_comparison.csv
analysis/pr24_multitask_v1a_template_gate/gate_summary.csv
analysis/pr24_multitask_v1a_template_gate/summary.json
analysis/pr24_multitask_v1a_template_gate/audit.json
```

审计：

```text
profiles=60
detail_rows=3660
width24_gate_candidates=80
passed_candidates=0
default_configuration=not_selected
errors=[]
```

## 7. 本轮错误与修正

1. 第一版使用严格迭代峰幅校准。当事件峰位偏离曲线实际峰时，170 个组合
   因局部核无灵敏度而无法形成模板。该批结果没有进入最终证据；改为可复现的
   单步常数增量模板，并记录模板实际峰与 R1B 目标峰之差。
2. 第一版候选汇总没有要求每个候选覆盖五 seed。部分失败候选用较少 seed
   参与均值，导致 `g=1` 本应严格等于 baseline 却出现非零差异。
   已修正为候选必须在三个 target 上均覆盖 5 seed，并重新生成全部汇总。
3. 图中明确标注 `g=0.75` 只是固定筛选值，不是从外层测试选出的主配置。
