# B26M PR24 多任务 V3 梯度权重筛选

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：PCGrad、GradNorm-style 代理均完成 seed2021/fold1–4 筛选  
> 主配置：未选择

## 1. 方法

### PCGrad

对以下任务分别求梯度：

```text
curve MSE
peak amplitude
peak time
trough time
cycle length
```

若梯度点积为负，则投影冲突任务梯度后再求和。

### GradNorm-style proxy

每个 batch 按任务梯度范数和相对初始损失计算动态权重，再训练共享主干。
这是批次级梯度范数平衡代理，不是原论文完整的跨 batch 训练进度 GradNorm。

## 2. 结果

raw、seed2021、fold1–4：

| 方法 | Full delta | Block24 delta | 峰时 delta | 谷时 delta | 峰幅 delta | 周期长度 delta | 通过 |
|---|---:|---:|---:|---:|---:|---:|---|
| PCGrad | -0.236% | -0.895% | -15.97% | -34.72% | -7.09% | +8.62% | 否 |
| GradNorm proxy | +2.495% | +0.266% | -19.99% | -34.71% | -2.18% | +5.59% | 否 |

PCGrad 的曲线、峰时、谷时和峰幅均改善，但周期长度恶化 8.62%，超过 5% 门。
GradNorm proxy 曲线变差，周期长度也超过门，直接淘汰。

因此按预登记门不扩五 seed。PCGrad 是后续周期长度头修复的优先候选，
但当前不是可部署方案。

## 3. 审计

```text
expected_runs=8
checked_runs=8
passed_modes=0
default_configuration=not_selected
errors=[]
```

数据：

```text
analysis/pr24_multitask_v3_grad/summary.csv
analysis/pr24_multitask_v3_grad/audit.json
analysis/pr24_multitask_v3_grad/pcgrad/
analysis/pr24_multitask_v3_grad/gradnorm_proxy/
```

## 4. 错误与限制

1. 两条 V3 梯度筛选曾在 V2 全量启动后短时间形成 8 路 GPU 并发，
   超过计划的 4 路。没有 OOM 或 Traceback，训练配置未改变；但吞吐受影响。
   该并发错误已写入 SOP。
2. GradNorm proxy 是简化实现，不能与完整 GradNorm 论文结论等价。
3. 只筛 raw 单 seed；不构成跨轨或五 seed 结论。
4. PCGrad 每个 batch 需多次求梯度，实测单 epoch 约 15–17 秒，
   约为普通训练的 4–5 倍。
