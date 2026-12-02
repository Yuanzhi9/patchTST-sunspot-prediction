# B26M PR24 V3 MLP-256 真实未来预测

> **BASE 错误（事后审计）**：本页未来曲线沿用缺失 `model.eval()` 的递归
> 推理入口，Dropout 在推理时仍开启。V3 checkpoint 和训练历史有效，但本页
> 未来峰谷只保留为历史证据；正式图件改用 eval-mode 重建结果。
>
> 日期：2026-11-29  
> 分支：`exp/pr24-multitask-extrema`  
> 性质：V3 exploratory candidate 的全历史重训与真实未来外推  
> 状态：10/10 run 完成，机器审计通过；主配置仍未选择

## 1. 目的

对 raw 和 13m 两条独立数据轨道重新训练：

```text
PR24 curve head
+ four auxiliary heads
+ MLP-256 auxiliary head
+ fixed auxiliary weight 0.1
```

并从各轨道最新观测端点生成 168 月真实未来预测。该实验不根据尚未出现的
SC25 谷或 SC26 峰真值反向选择配置。

## 2. 配置

```text
seq_len=132, pred_len=24, patch_len=36, stride=18
d_model=128, n_heads=8, e_layers=2, d_ff=2048
dropout=0.2, fc_dropout=0.2, head_dropout=0
epochs=50, batch=32, lr=3e-4
mt_mode=all4, mt_aux_weight=0.1, mt_weighting=fixed
mt_consistency_weight=0
mt_head_hidden=256
seeds=2019/2020/2021/2022/2023
```

| 轨道 | 数据 | 最后观测 | horizon | 外推方式 |
|---|---|---|---:|---|
| raw | SILSO raw 月均 | 2026-10 | 168 月 | recursive block24, clip0 |
| smooth13 | 官方 13 月中心平滑 | 2026-04 | 168 月 | recursive block24, clip0 |

辅助头不直接改写推理曲线。未来曲线完全来自主曲线头的逐 block 递推。

## 3. 未来峰谷

峰谷先逐 seed 识别，再报告五 seed 中位日期和中位幅度。

| 轨道 | 谷中位 | 谷幅中位 | 谷幅 seed 范围 | 峰中位 | 峰幅中位 | 峰幅 seed 范围 |
|---|---|---:|---:|---|---:|---:|
| raw | 2030-09 | 4.94 | 0.49–11.39 | 2034-11 | 137.27 | 122.35–141.40 |
| smooth13 | 2030-08 | 1.97 | 0.00–11.39 | 2034-02 | 165.51 | 114.26–182.22 |

说明：

- raw 的峰幅是从完整历史+预测 raw 曲线做 13 月中心平滑后识别；
- 13m 的峰幅直接使用已平滑目标，不做二次平滑；
- 峰幅范围是五 seed 的训练随机性，不是校准概率区间；
- smooth13 的峰时和峰幅分散明显，不能把中位数写成确定点预测。

## 4. 与 V0 linear all4 的未来情景差异

| 轨道 | 配置 | 谷中位 | 谷幅 | 峰中位 | 峰幅 |
|---|---|---|---:|---|---:|
| raw | V0 linear all4 | 2030-08 | 2.48 | 2035-05 | 125.91 |
| raw | V3 MLP-256 all4 | 2030-09 | 4.94 | 2034-11 | 137.27 |
| 13m | V0 linear all4 | 2030-06 | 0.00 | 2034-08 | 135.22 |
| 13m | V3 MLP-256 all4 | 2030-08 | 1.97 | 2034-02 | 165.51 |

两配置对未来情景给出不同答案，说明未来峰谷仍依赖模型结构。因为没有
SC25 谷和 SC26 峰真值，这些差异不能判为谁更准确。

## 5. 图

每张图均单独输出 PNG/PDF：

```text
analysis/pr24_multitask_v3_mlp256_future/real_future_raw_V3_MLP256_origin2026-10.png
analysis/pr24_multitask_v3_mlp256_future/real_future_raw_V3_MLP256_origin2026-10.pdf
analysis/pr24_multitask_v3_mlp256_future/real_future_smooth13_V3_MLP256_origin2026-04.png
analysis/pr24_multitask_v3_mlp256_future/real_future_smooth13_V3_MLP256_origin2026-04.pdf
analysis/pr24_multitask_v3_mlp256_future/real_future_raw_V3_MLP256_vs_V0_all4_origin2026-10.png
analysis/pr24_multitask_v3_mlp256_future/real_future_raw_V3_MLP256_vs_V0_all4_origin2026-10.pdf
analysis/pr24_multitask_v3_mlp256_future/real_future_smooth13_V3_MLP256_vs_V0_all4_origin2026-04.png
analysis/pr24_multitask_v3_mlp256_future/real_future_smooth13_V3_MLP256_vs_V0_all4_origin2026-04.pdf
```

前两张图包含观测、五 seed 弱轨迹、10%–90% seed 范围、中位曲线和预测峰谷；
后两张图与 V0 linear all4 的五 seed 中位曲线并列。

## 6. 数据和审计

逐 seed 预测：

```text
analysis/pr24_multitask_future_v3_mlp256_candidates/raw_all4/
analysis/pr24_multitask_future_v3_mlp256_candidates/smooth13_all4/
```

汇总：

```text
analysis/pr24_multitask_v3_mlp256_future/future_extrema_by_seed.csv
analysis/pr24_multitask_v3_mlp256_future/future_extrema_aggregate.csv
analysis/pr24_multitask_v3_mlp256_future/audit.json
```

审计结果：

```text
status=PASS
expected_runs=10
checked_runs=10
horizon_months=168
block_size=24
figures_png=4
figures_pdf=4
errors=[]
```

审计覆盖 track、seed、all4、MLP-256、辅助权重、数据哈希、最后日期、
168 月 horizon、clip0 非负输出、首预测月、七个辅助 block、config/checkpoint
一一对应和全部图表存在性。

## 7. 结论边界

- 本结果完成“V3 MLP-256 重新训练并真实预测未来”的任务；
- 未来曲线是固定 origin 下的条件情景；
- 不能计算未来 MAE，也不能据此选择主配置；
- raw/13m 分开报告，不合并未来峰幅；
- V3 历史盲测中主曲线和周期长度的混合结果仍然有效，不能因未来曲线看起来
  合理而改写为全面胜出。
