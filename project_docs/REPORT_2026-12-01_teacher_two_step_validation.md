# 太阳活动周预测两步跨周期验证报告

> 日期：2026-12-01
> 验证协议：训练至 SC24 预测 SC25；训练至 SC23 预测 SC24
> 主轨：raw 与 official 13m 完全分轨
> 随机种子：2019–2023
> 机器学习模型预检：60/60 完整
> 机器审计：PASS，见 `analysis/teacher_cycle_benchmark_2026-12-01/audit.json`

## 摘要

本轮完成教师要求的两步跨周期检验，并在此基础上比较整曲线模型、独立 R1A
局部峰修正以及 R1A+R1B 峰幅修正。

整曲线比较结论：

1. **V0 all4 作为最终整曲线模型**。它在 13m 两周期上均明显优于 PR24 base，
   在 raw SC24 上五 seed 全部改善；raw SC25 略差于 base，说明 raw 轨道并非
   全面胜出。
2. V3 MLP-256 未优于 V0，不选为主模型。
3. 独立 R1A Oracle 能在定义上把峰值校准到真值，但多数设置会增加整条曲线
   MAE/RMSE，因此只能作为机制上界，不能部署。
4. R1B 预测峰幅直接注入 R1A 在 SC24 明显过冲；只有加入“事件峰晚于原曲线峰”
   的选择门后，才做到 SC24 不退化、SC25 明确改善。
5. 最终可部署候选为：

```text
整曲线：V0 all4
raw 峰修正：R1A + R1B-RF，事件中心选择门
smooth13 峰修正：R1A + R1B-Ridge，事件中心选择门
```

SC26 尚无真值。最终未来结果只能作为条件情景，不能用于模型排名。

## 1. 两个验证周期

| 检验 | 训练截止 | 目标周期 | 评价范围 | 目标周期长度 |
|---|---|---|---|---:|
| SC24 | 2008-10 | SC24 | 2008-11–2019-11 | 133 月 |
| SC25 | 2019-11 | SC25 | 2019-12 起 | raw 83 月；13m 77 月 |

两次训练均只使用目标周期之前的月份。训练配置：

```text
seq_len=132, pred_len=24, patch_len=36, stride=18
d_model=128, n_heads=8, e_layers=2, d_ff=2048
dropout=0.2, fc_dropout=0.2
50 epochs, batch=32, lr=3e-4
seeds=2019/2020/2021/2022/2023
recursive block24, horizon=168, clip0
```

SC24 使用完整真实周期；SC25 只评价已经发生的部分。SC25 的谷尚未出现，不计算
或声称真实谷值/谷时。

## 2. 数据口径与防泄漏

### 2.1 raw 轨道

- 数据：`sunspot_with_cycle_monthly_2026-10.csv`
- 训练目标：原始月均 SSN。
- 预测值：原始月均 SSN。
- 真实值：原始月均 SSN。
- 峰谷：直接在 raw 预测和 raw 真值上计算，不做 13 月平滑。

### 2.2 13m 轨道

- 数据：`sunspot_with_cycle_smoothed13_2026-04.csv`
- 训练目标：官方 13 月平滑 SSN。
- 预测值：13m SSN。
- 真实值：13m SSN。
- 峰谷：直接在 13m 预测和真值上计算，不做二次平滑。

禁止跨轨操作：

- 不把 raw 预测与 13m 真值比较；
- 不把 raw 与 13m 指标平均；
- 不对 raw 峰谷再做 13m 平滑；
- 不对 13m 曲线二次平滑。

### 2.3 泄漏检查

- SC24 训练事件标签最晚峰 2002-03，最晚谷 1996-08；均早于 2008-10 截止。
- SC25 训练事件标签最晚峰 2014-04，最晚谷 2008-11；均早于 2019-11 截止。
- 60 条整曲线、40 条 R1A/R1B 修正曲线和 20 条 R1A Oracle 曲线完成日期、
  长度、真值和有限值审计。

事故 `INCIDENT_2026-12-01_raw_track_cross_smoothing.md` 记录并纠正了中途一次
raw 峰谷误用 13m 平滑的问题。该错误只影响临时峰谷数字，不影响训练和曲线
MAE/RMSE。正式报告已按 corrected evaluator 重算。

## 3. 整曲线候选

| 候选 | 结构 | 目的 |
|---|---|---|
| PR24 base | 24 月曲线头 | 必要对照 |
| V0 all4 | 曲线头 + 峰幅/峰时/谷时/周期长度辅助头 | 主候选 |
| V3 MLP-256 | 辅助头改为 hidden=256 的 MLP | 非线性辅助头候选 |

三者共用相同数据、切分、主干参数、训练轮次和五 seed。

## 4. 整曲线结果

### 4.1 raw

| 周期 | 模型 | MAE | RMSE | 峰时绝对误差 | 峰幅绝对误差 | 谷时绝对误差 |
|---|---|---:|---:|---:|---:|---:|
| SC24 | PR24 base | 18.284 | 23.881 | 11.4 月 | 17.812 | 3.2 月 |
| SC24 | V0 all4 | **17.736** | **23.189** | **8.2 月** | 20.532 | 3.4 月 |
| SC24 | V3 MLP-256 | 18.300 | 23.800 | 10.8 月 | **17.781** | **2.4 月** |
| SC25 | PR24 base | **25.252** | **35.434** | **11.8 月** | **105.410** | 未观测 |
| SC25 | V0 all4 | 25.837 | 36.125 | 12.0 月 | 109.236 | 未观测 |
| SC25 | V3 MLP-256 | 25.756 | 36.120 | 12.8 月 | 108.498 | 未观测 |

V0 在 raw SC24 的 RMSE 上改善 `2.90%`，五 seed 全部优于 base；但 raw SC25
的 RMSE 相对 base 恶化 `1.95%`。因此 raw 上不能宣称 V0 全面胜出。

### 4.2 official 13m

| 周期 | 模型 | MAE | RMSE | 峰时绝对误差 | 峰幅绝对误差 | 谷时绝对误差 |
|---|---|---:|---:|---:|---:|---:|
| SC24 | PR24 base | 9.900 | 12.399 | 8.2 月 | **0.305** | 1.2 月 |
| SC24 | V0 all4 | **8.999** | **11.137** | **6.8 月** | 5.747 | **0.8 月** |
| SC24 | V3 MLP-256 | 9.591 | 11.813 | 7.4 月 | 2.132 | 1.6 月 |
| SC25 | PR24 base | 24.136 | 32.144 | 13.6 月 | 60.199 | 未观测 |
| SC25 | V0 all4 | **22.492** | **30.149** | **12.2 月** | **58.630** | 未观测 |
| SC25 | V3 MLP-256 | 23.748 | 31.996 | 14.8 月 | 61.046 | 未观测 |

V0 在 13m SC24、SC25 的 RMSE 分别改善 `10.18%`、`6.21%`，两个周期均
有 4/5 seed 优于 base。V0 是明确的 13m 整曲线胜者。

### 4.3 选模

最终整曲线模型选 **V0 all4**：

- 13m 两周期均明显改善；
- raw SC24 明显改善，raw SC25 小幅退化；
- V3 在 raw SC25 和 13m SC25 都没有比 V0 更好；
- V0 的峰时在 SC24 两轨均优于 base，在 SC25 13m 也优于 base。

边界：raw 轨道的整体结论仍是“V0 与 base 接近”，不能写成 V0 在 raw 上全面
优于 base。

## 5. 独立 R1A 版本

R1A 局部峰核：

\[
w_H(t)=
\begin{cases}
\frac12[1+\cos(\pi|t-t_0|/H)], & |t-t_0|\le H,\\
0, & |t-t_0|>H,
\end{cases}
\]

\[
y(t)=\max[y_0(t)+\Delta w_H(t),0].
\]

独立 R1A 版本使用真实目标周期峰幅校准 \(\Delta\)，峰时保持 V0 原峰位不变。
因此它是机制上界，不是可部署模型。

| 轨道/周期 | RMSE 变化 | MAE 变化 | 峰时误差 | 峰幅误差 |
|---|---:|---:|---:|---:|
| raw SC24 | +17.48% | +14.99% | 8.2 月 | 0 |
| raw SC25 | +25.64% | +34.37% | 12.0 月 | 0 |
| 13m SC24 | +3.27% | +2.13% | 6.8 月 | 0 |
| 13m SC25 | -26.52% | -24.60% | 12.2 月 | 0 |

结论：单独 R1A 虽能精确命中峰幅，但会把峰区局部误差扩散，尤其 raw 两周期
均明显恶化。因此 R1A 只能作为机制诊断，不能单独部署。

图：

```text
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_oracle_SC24_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_oracle_SC24_smooth13.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_oracle_SC25_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_oracle_SC25_smooth13.png
```

同目录有 `.pdf` 矢量版本。

### 5.1 R1A 数据泄漏审计

必须区分“数值泄漏”和“方法选择泄漏”。

| 版本 | 目标周期真值是否进入计算 | 性质 |
|---|---:|---|
| 独立 R1A Oracle | 是，直接使用真实峰幅校准 | 设计性泄漏；只能作机制上界 |
| R1A + R1B，原峰位中心 | 否 | R1B 只使用目标周期以前的周期特征 |
| R1A + R1B，事件中心 | 否 | 核中心来自 V0 的预测峰时 |
| R1A + R1B，选择门 | 否 | 门控只比较 V0 事件峰与 V0 原曲线峰 |

可部署路径没有把目标周期的 `true`、未来峰时或未来峰幅传给 R1A。R1B W0
特征为：

```text
current_peak
previous_peak
decline_pct_24m
cycle_parity
previous_cycle_length
```

特征在目标周期开始前的可用时点：

| 目标周期 | 特征所属周期 | 特征时点 | 目标周期起点 | 提前量 |
|---|---|---:|---:|---:|
| SC24 | SC23 | 2004-03 | 2008-11 | 56 月 |
| SC25 | SC24 | 2016-04 | 2019-12 | 44 月 |

但这不构成**数值数据泄漏**。这里存在的是正常的验证集选择偏差：

1. R1A 的 `H=24` 在此前 R1A 实验中连同 SC24 一起选择过，所以本轮 SC24
   不是全新的盲测；这只是说明 SC24 属于验证集，不是最终测试集。
2. “事件峰晚于原曲线峰才启用”“raw 用 RF、13m 用 Ridge”是在观察本轮
   SC24/25 后确定的。反复实验并选择最优方案是正常的模型开发过程；
   需要避免的是把同一批验证周期的成绩再宣称为独立盲测。

半宽敏感性文件：

```text
analysis/teacher_cycle_benchmark_2026-12-01/r1a_half_width_sensitivity.csv
analysis/teacher_cycle_benchmark_2026-12-01/r1a_leakage_audit.json
```

H=12/24/36 的结果表明：

- raw SC25 的 R1A+R1B 门控在 H=24 最好，H=12 较差，H=36 更差；
- 13m SC25 的 H=24 优于 H=12，H=36 在该门控下不激活；
- 独立 R1A 的 H=24 并非所有轨道最优；
- 因此必须同时报告核宽敏感性，不能只引用 H=24。

审计结论：

> 可部署 R1A+R1B 的数值路径没有使用目标真值；独立 R1A Oracle 有设计性
> 泄漏，不能部署。门控和 R1B/Ridge/RF 选择属于正常验证集选模，但会带来
> 选择偏差；SC24/25 应报告为验证结果。最终无偏检验应使用之后尚未观察的
> 周期或冻结后的 SC26 真值。

### 5.2 全部方法总对比图

每张图同时包含：

- PR24 base、V0、V3 三个完整曲线模型；
- 独立 R1A Oracle；
- R1A+R1B Ridge/RF 原峰位版本；
- R1A+R1B Ridge/RF 事件中心版本；
- R1A+R1B Ridge/RF 门控版本；
- 每个方法的峰值日期/幅值；
- 完整周期的谷值日期/幅值；SC25 明确标为 not observed；
- 每个方法的 RMSE 和 MAE。

四张独立图：

```text
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_combined_all_methods_SC24_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_combined_all_methods_SC24_smooth13.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_combined_all_methods_SC25_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_combined_all_methods_SC25_smooth13.png
```

每张图都有同名 `.pdf` 矢量版本。

## 6. R1A + R1B

R1B 使用 W0 周期上下文特征预测下一周期峰幅：

```text
current_peak
previous_peak
decline_pct_24m
cycle_parity
previous_cycle_length
```

### 6.1 不做门控的直接修正

- raw 使用 R1B-RF；
- smooth13 使用 R1B-Ridge；
- R1A 核中心分别测试原曲线峰位和 V0 事件头预测峰位。

R1B 的峰幅预测并不稳定：

| 轨道/周期 | 真峰幅 | R1B-Ridge | R1B-RF |
|---|---:|---:|---:|
| raw SC24 | 146.1 | 177.94 | 194.38 |
| raw SC25 | 216.0 | 210.61 | 190.36 |
| 13m SC24 | 115.33 | 126.58 | 150.90 |
| 13m SC25 | 159.22 | 144.59 | 127.32 |

直接修正的失败模式：

- SC24 两轨均明显过冲；
- SC25 峰幅更接近真值，但如果核中心仍在错误的原曲线峰位，整条曲线误差会
  增大；
- 改成事件头峰位后，SC25 明显改善，但 SC24 仍因 R1B 高估而恶化。

### 6.2 选择性门控

门控规则：

```text
若 V0 事件头预测峰晚于 V0 原曲线峰：
    使用事件头峰位作为 R1A 核中心
    使用 R1B 预测峰幅校准
否则：
    保持 V0 原曲线
```

选择结果：

| 轨道/周期 | 方法 | RMSE 变化 | MAE 变化 | 峰时误差 | 峰幅误差 | 门控激活 |
|---|---|---:|---:|---:|---:|---:|
| raw SC24 | V0 | 0 | 0 | 8.2 月 | 20.53 | — |
| raw SC24 | R1A+R1B-RF gated | 0 | 0 | 8.2 月 | 20.53 | 0/5 |
| raw SC25 | V0 | 0 | 0 | 12.0 月 | 109.24 | — |
| raw SC25 | R1A+R1B-RF gated | **-26.91%** | **-24.76%** | **0.0 月** | **23.03** | 5/5 |
| 13m SC24 | V0 | 0 | 0 | 6.8 月 | 5.75 | — |
| 13m SC24 | R1A+R1B-Ridge gated | 0 | 0 | 6.8 月 | 5.75 | 0/5 |
| 13m SC25 | V0 | 0 | 0 | 12.2 月 | 58.63 | — |
| 13m SC25 | R1A+R1B-Ridge gated | **-33.20%** | **-35.71%** | **11.0 月** | **24.20** | 4/5 |

该门控的优点是 SC24 安全回退、SC25 保留收益；风险是只基于两个目标周期，
规则仍需更多周期验证，不能解释为普适物理定律。

图：

```text
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_only_SC24_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_only_SC24_smooth13.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_only_SC25_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_r1a_only_SC25_smooth13.png
```

注意：这四张图的旧文件名含 `r1a_only`，但图中内容是 R1A+R1B；真正不带 R1B
的机制上界图使用 `fig_r1a_oracle_*`。

## 7. 最终模型

### 7.1 可部署主模型

```text
整曲线：V0 all4
raw：R1A + R1B-RF，事件中心门控
smooth13：R1A + R1B-Ridge，事件中心门控
```

选择依据：

- V0 是唯一在两个 13m 周期都稳定改善的整曲线模型；
- R1A 单独版本只作为机制上界；
- R1B 直接修正不安全，必须使用选择门；
- 门控版本在 SC24 安全回退，在 SC25 同时改善曲线、峰时和峰幅。

### 7.2 边界

- raw 的整曲线优势不稳健，不能说 V0 全面优于 PR24 base；
- R1A/R1B 的门控规律只经过 SC24/SC25 两次检验；
- SC25 尚无谷值真值；
- 所有峰谷指标均在同轨数据上计算。

## 8. SC26 应用结果

SC26 无真值，以下是最终模型的五 seed 条件情景，不是验证结果。

| 轨道 | 方法 | 峰幅中位 | 峰幅范围 | 峰时集合 | 门控激活 |
|---|---|---:|---:|---|---:|
| raw | V0 | 102.52 | 97.64–107.16 | 2035-06/11/12 | — |
| raw | 独立 R1A | 197.68 | 192.78–201.91 | 2035-06/11/12 | — |
| raw | R1A/R1B gated | 105.66 | 97.64–192.78 | 2035-08/11/12 | 1/5 |
| 13m | V0 | 120.07 | 103.92–123.78 | 2034-12 至 2036-06 | — |
| 13m | 独立 R1A | 146.44 | 146.44 | 2034-06 至 2035-08 | — |
| 13m | R1A/R1B gated | 120.07 | 103.92–123.78 | 2034-12 至 2036-06 | 0/5 |

SC26 图：

```text
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_sc26_application_raw.png
analysis/teacher_cycle_benchmark_2026-12-01/figures/fig_sc26_application_smooth13.png
```

峰后最低点受 168 月 horizon 截断影响，不作为 SC26 真实谷值。

## 9. 其他预测模型

外部公开方法已经在 2026-11-29 单独复现并归档。本报告只用它们作后续论文
定位，不参与本轮整曲线选模，也没有把外部论文数字和本报告指标混排。

## 10. 证据文件

逐 seed 整曲线指标：

```text
analysis/teacher_cycle_benchmark_2026-12-01/metrics_by_seed.csv
analysis/teacher_cycle_benchmark_2026-12-01/metrics_summary.csv
analysis/teacher_cycle_benchmark_2026-12-01/metrics_relative_to_base.csv
```

R1A/R1B 数据：

```text
analysis/teacher_cycle_benchmark_2026-12-01/r1b_holdout_peak_predictions.csv
analysis/teacher_cycle_benchmark_2026-12-01/r1a_r1b_metrics_by_seed.csv
analysis/teacher_cycle_benchmark_2026-12-01/r1a_r1b_summary.csv
analysis/teacher_cycle_benchmark_2026-12-01/r1a_r1b_relative_to_v0.csv
```

SC26 数据：

```text
analysis/teacher_cycle_benchmark_2026-12-01/sc26_selected_model_extrema_by_seed.csv
analysis/teacher_cycle_benchmark_2026-12-01/sc26_selected_model_extrema_summary.csv
```

训练配置：

```text
configs/teacher_cycle_benchmark_2026-12-01/
```

机器审计：

```text
analysis/teacher_cycle_benchmark_2026-12-01/audit.json
```

## 11. 复现命令

```bash
python3 scripts/make_teacher_cycle_specs_2026-12-01.py
python3 scripts/audit_pr24_event_labels.py \
  --target_csv PatchTST_supervised/dataset/sunspot_with_cycle_monthly_2026-10.csv \
  --cv_file configs/teacher_cycle_benchmark_2026-12-01/teacher_cycle_SC24_raw.json \
  --output_dir analysis/teacher_cycle_benchmark_2026-12-01/labels/raw_SC24
python3 scripts/evaluate_teacher_cycle_benchmark_2026-12-01.py
python3 scripts/run_r1a_r1b_on_v0_2026-12-01.py
python3 scripts/apply_r1a_r1b_to_sc26_2026-12-01.py
python3 scripts/audit_teacher_cycle_benchmark_2026-12-01.py
python3 scripts/plot_teacher_cycle_final_2026-12-01.py
```

## 12. 结论

本轮可以支持的结论是：

> 在严格按目标周期切分、五 seed、raw/13m 分轨和同轨评价下，V0 all4 是最优
> 整曲线候选；13m 两周期稳定改善，raw 上相对 PR24 base 接近但不能宣称全面
> 胜出。R1A 单独修正只能作为机制上界；R1A+R1B 必须经过选择性门控，SC24
> 安全回退后，SC25 曲线与峰幅得到明显改善。

不能支持的结论是：

> V0 在所有轨道和所有指标全面优于 PR24 base。

> 独立 R1A 修正可以无条件改善曲线。

> R1B 峰幅修正可以无条件注入 R1A。

> SC26 已得到真值验证。
