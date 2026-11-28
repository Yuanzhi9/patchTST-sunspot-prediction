# B26M PR24 多任务极值 V0：四辅助输出完整验证

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：V0 训练、评估和机器审计完成；四头尚无稳定净增益  
> 对照：同一 raw/13m 数据轨道上的 PR24 曲线-only base

## 1. 结论

V0 补齐了“周期长度”独立辅助输出，并把 raw 与官方 13m 两条数据轨道完全分开验证。
结果说明：

1. `all4` 的联合损失仍没有稳定改善主曲线。raw CV5 Full 仅改善 0.121%，
   Block24 恶化 0.061%；13m CV5 两项平均改善，但都只有 3/5 seed 同向。
2. 按目标周期做时间顺序留出时，raw/13m 的 recursive 和 update 都只有 1/3
   目标周期的曲线 MAE 优于 base。不能把 CV5 的小幅均值变化外推为稳定增益。
3. 峰时仍有弱信号：raw recursive 的峰值绝对时间误差均值 7.87→7.07 月，
   2/3 目标周期改善；13m 没有复现这一方向。
4. 新增周期长度头没有超过训练折中位数。CV5 MAE 约 13.9–14.0 月，
   中位数基线约 13.9 月，且模型 ±6 月命中率只有 16%–18%。
   因此周期长度头目前只能作为诊断输出，不能直接控制模板跨度。
5. 这不是“整条多任务路线失败”。稳定成立的是“当前固定权重 four-aux 联合损失
   不足以控制曲线”，不稳定但可继续验证的是“峰时监督和事件条件化轮廓”。

## 2. V0 定义

`all4` 表示在主曲线输出之外增加四个辅助输出：

```text
next_peak_amplitude   下一主峰幅度
months_to_next_peak   到下一主峰剩余月数
months_to_next_trough 到下一谷剩余月数
cycle_length          当前周期长度
```

辅助损失固定权重 `0.1`，加权方式 `fixed`。`base` 使用相同 PatchTST 曲线主干，
但不计算辅助损失。二者除 auxiliary head/loss 外保持同参数。

固定训练配置：

```text
seq_len=132, pred_len=24, patch_len=36, stride=18
d_model=128, n_heads=8, e_layers=2, d_ff=2048
dropout=0.2, fc_dropout=0.2, batch=32, lr=3e-4
epochs=50, seeds=2019/2020/2021/2022/2023
```

## 3. 数据与目标口径

| 轨道 | 训练数据 | 峰幅目标 | 时间/周期目标 |
|---|---|---|---|
| raw | `sunspot_with_cycle_monthly_2026-10.csv` | 官方主峰日期处的 raw 月均 SSN | 官方 13m 周期边界定义的峰/谷/周期长度 |
| smooth13 | `sunspot_with_cycle_smoothed13_2026-04.csv` | 同一官方主峰日期处的 13m 平滑 SSN | 官方 13m 周期边界 |

raw 与 13m 分别训练、分别评估，不混合振幅标签，不取两条轨道平均。
13m 极值评估直接使用已平滑目标，不再做第二次 13 月平滑。

目标周期命名已改正：

| 新 config | 训练截止 | 测试段 | 实际目标周期 |
|---|---|---|---|
| `chrono_target_SC21_raw/smooth13.json` | 1976-05 | 1976-06–1987-05 | SC21 |
| `chrono_target_SC22_raw/smooth13.json` | 1986-03 | 1986-04–1997-03 | SC22 |
| `chrono_target_SC24_raw/smooth13.json` | 2008-12 | 2009-01–2019-12 | SC24 |

旧文件名的对应关系是：旧 `SC20` 实际目标 SC21，旧 `SC21` 实际目标 SC22，
旧 `SC24` 仍为 SC24。新实验不再使用旧名称。

## 4. 标签审计

raw/13m 的 CV5 和三组目标周期留出标签均通过：

```text
analysis/pr24_multitask_extrema/v0_labels/raw_cv5/
analysis/pr24_multitask_extrema/v0_labels/smooth13_cv5/
analysis/pr24_multitask_extrema/v0_labels/raw_target_SC21/
analysis/pr24_multitask_extrema/v0_labels/raw_target_SC22/
analysis/pr24_multitask_extrema/v0_labels/raw_target_SC24/
analysis/pr24_multitask_extrema/v0_labels/smooth13_target_SC21/
analysis/pr24_multitask_extrema/v0_labels/smooth13_target_SC22/
analysis/pr24_multitask_extrema/v0_labels/smooth13_target_SC24/
```

训练折的下一峰、下一谷、周期长度标签覆盖完整，val/test 端点的 mask 生效。

## 5. CV5 结果

每个配置五 seed，每 seed 五折。raw 的 seed2021 基线原先缺失，本次补跑后
五 seed 对照才完整。

| 轨道 | 模型 | Full MAE | Block24 MAE | Full 同向改善 seed | Block24 同向改善 seed |
|---|---|---:|---:|---:|---:|
| raw | PR24 base | 26.821 | 26.461 | — | — |
| raw | all4 | 26.789 | 26.478 | 4/5 | 3/5 |
| raw | 变化 | -0.121% | +0.061% |  |  |
| smooth13 | A0 13m base | 16.439 | 17.903 | — | — |
| smooth13 | all4 | 16.309 | 17.612 | 3/5 | 3/5 |
| smooth13 | 变化 | -0.790% | -1.626% |  |  |

完整数据：

```text
analysis/pr24_multitask_v0_cv5/cv5_seed_comparison.csv
analysis/pr24_multitask_v0_cv5/cv5_aggregate_comparison.csv
```

## 6. 时间顺序留出结果

表中每个数均为五 seed 均值。`curve delta` 为 all4 相对 base；
负值表示 all4 曲线误差更小。

| 轨道 | 目标 | 方法 | base MAE | all4 MAE | delta | base 峰时 | all4 峰时 |
|---|---|---|---:|---:|---:|---:|---:|
| raw | SC21 | update | 25.273 | 25.150 | -0.49% | 7.2 | 7.0 |
| raw | SC21 | recursive | 42.392 | 42.594 | +0.48% | 4.8 | 3.2 |
| raw | SC22 | update | 26.301 | 26.603 | +1.15% | 12.2 | 10.4 |
| raw | SC22 | recursive | 28.230 | 31.360 | +11.09% | 10.8 | 9.8 |
| raw | SC24 | update | 14.779 | 15.187 | +2.76% | 4.0 | 5.4 |
| raw | SC24 | recursive | 14.483 | 14.243 | -1.65% | 8.0 | 8.2 |
| smooth13 | SC21 | update | 14.939 | 16.749 | +12.12% | 6.2 | 6.8 |
| smooth13 | SC21 | recursive | 36.219 | 38.326 | +5.82% | 5.0 | 7.0 |
| smooth13 | SC22 | update | 14.021 | 15.261 | +8.84% | 3.8 | 3.0 |
| smooth13 | SC22 | recursive | 22.902 | 24.802 | +8.30% | 5.6 | 4.0 |
| smooth13 | SC24 | update | 8.554 | 8.206 | -4.07% | 4.0 | 4.8 |
| smooth13 | SC24 | recursive | 9.438 | 8.748 | -7.31% | 6.8 | 7.2 |

稳定性和汇总：

| 轨道/方法 | 15 个 seed-target 配对中 all4 胜出 | 平均曲线 delta |
|---|---:|---:|
| raw recursive | 7/15 | +3.53% |
| raw update | 5/15 | +1.26% |
| smooth13 recursive | 7/15 | +3.68% |
| smooth13 update | 7/15 | +5.65% |

完整数据：

```text
analysis/pr24_multitask_v0_chrono/chrono_seed_detail.csv
analysis/pr24_multitask_v0_chrono/chrono_aggregate.csv
analysis/pr24_multitask_v0_chrono/chrono_all4_vs_base.csv
analysis/pr24_multitask_v0_chrono/paired_seed_summary.csv
analysis/pr24_multitask_v0_chrono/track_level_summary.csv
```

## 7. 辅助头质量

CV5 五 seed 汇总：

| 轨道 | 峰幅 MAE | 峰时 MAE | 峰时 ±6m | 谷时 MAE | 谷时 ±6m | 周期长度 MAE |
|---|---:|---:|---:|---:|---:|---:|
| raw | 59.43 SSN | 33.92 月 | 10.0% | 33.14 月 | 8.6% | 14.03 月 |
| smooth13 | 48.54 SSN | 33.08 月 | 10.3% | 31.50 月 | 9.7% | 13.95 月 |

周期长度头相对训练折中位数：

| 范围 | 轨道 | 模型 MAE | 中位数 MAE | 模型 ±6m | 中位数 ±6m |
|---|---|---:|---:|---:|---:|
| CV5 | raw | 14.03 | 13.91 | 17.7% | 30.3% |
| CV5 | smooth13 | 13.95 | 13.92 | 15.9% | 30.4% |

时间顺序留出中，周期长度头对三个目标周期均明显差于训练折中位数：
raw 的 MAE 恶化为 42.9%/71.3%/36.8%，13m 为 18.6%/21.1%/23.6%。
因此该头没有达到“可由事件头直接控制模板长度”的门槛。

完整数据：

```text
analysis/pr24_multitask_v0_aux_summary.csv
analysis/pr24_multitask_v0_cycle_length/detail.csv
analysis/pr24_multitask_v0_cycle_length/summary.csv
```

## 8. 审计与错误修正

CV5 与 chrono 的机器审计均通过：

```text
CV5: expected_runs=50 checked_runs=50 result_dirs=50 config_files=50 errors=[]
expected_runs=60
checked_runs=60
result_dirs=60
config_files=60
errors=[]
```

审计文件：

```text
analysis/pr24_multitask_v0_cv5/audit.json
analysis/pr24_multitask_v0_chrono/audit.json
analysis/pr24_multitask_v0_chrono/{track}/TSC{cycle}/{variant}_seed*/run_audit.json
```

本次发现并处理的问题：

1. 原始 raw CV5 基线实际只有四个 seed，seed2021 结果不存在。
   已按原参数补跑五个 fold，补全后才形成五 seed 汇总。
2. 首个 chrono smoke 的审计脚本错误地用数据集文件名而非完整路径计算哈希。
   训练成功但审计先失败，因此没有进入评估；修正路径后复用同一有效训练结果。
3. 作业脚本原先在结果目录重名时会静默取第一个。现改为结果目录和 config
   都必须恰好一个，并校验 seed、模式、权重、数据/标签哈希和 `outer_val`。
4. 辅助头汇总把月误差命中率列带进峰幅行，产生空 NaN。现按月/SSN 单位分离，
   JSON 不再写入 NaN，并已重算全部 40 组辅助评估。
5. 旧 metadata 字段名 `next_peak_raw` 在 13m 轨道中语义不清。
   评估输出现按 `event_target_kind` 写成 `next_peak_raw` 或
   `next_peak_smooth13`；后续 metadata 使用 `next_peak_amplitude`。
6. 一次批量重算误把 CV5 和 chrono 的不同字段数传给同一个 `xargs`。
   命令在重定向阶段失败，没有生成或覆盖任何评估文件；拆分后重跑通过。

## 9. 资源使用

GPU：NVIDIA RTX 5090 32 GB。chrono 60 组使用 4 个 worker，
实际显存约 2.2–3.0 GB、GPU 利用率约 75%–100%，未发生 OOM。
chrono 主矩阵从约 13:57 跑到 14:12 UTC。另补跑 raw 基线 seed2021 五折。

## 10. 下一步

V0 给出明确约束，不是终点：

1. 不把当前周期长度头直接接到模板跨度；先保留为诊断输出。
2. V1 可以开始“峰幅/峰时条件化模板 + gated residual”，但先使用固定或外部
   R1B 峰幅，不能假设学习到的四事件头已经足够可靠。
3. raw 的峰时弱信号值得保留并单独消融；13m 不沿用该结论。
4. 四辅助头仍全部保留在后续研究范围内。若要继续改进，应分别尝试事件
   consistency、按单位归一化的权重、以及周期长度头的直接分类/区间监督，
   而不是只继续调一个统一 loss 权重。
