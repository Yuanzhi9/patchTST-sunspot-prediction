# B26M PR24 多任务 V3：辅助头拓扑筛选

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：raw/13m 内层筛选完成；不扩五 seed  
> 主配置：未选择

## 1. 目的

V1-A 和 V2 表明瓶颈主要在事件时间头。本轮比较：

- legacy linear auxiliary head；
- hidden=128 的单隐层 GELU MLP；
- hidden=256 的单隐层 GELU MLP。

只改辅助头结构，不改曲线主干、辅助权重和一致性损失。

## 2. 协议

```text
seed=2021
folds=1,2,3,4
track=raw: MLP128 / MLP256
track=smooth13: MLP256 confirmation
mt_mode=all4
mt_aux_weight=0.1 fixed
mt_consistency_weight=0
outer fold 5 = untouched
```

预登记门：

1. Full 与 Block24 都不恶化超过 1%；
2. 峰时、谷时 MAE 各改善至少 2%；
3. 峰幅不恶化超过 2%；
4. 周期长度不恶化超过 5%；
5. 扩五 seed 前，raw 和 13m 都必须通过。

## 3. 结果

| track | candidate | Full delta | Block24 delta | 峰时 delta | 谷时 delta | 峰幅 delta | 周期长度 delta | 通过 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| raw | MLP128 | +1.575% | +1.116% | -2.714% | -6.090% | -0.273% | +4.348% | 否 |
| raw | MLP256 | +0.567% | +0.022% | -3.769% | -12.606% | -1.349% | +3.944% | 是 |
| 13m | MLP256 | -1.485% | -0.374% | -4.421% | -18.327% | +0.130% | +10.912% | 否 |

解释：

- MLP128 因 Full/Block24 都超过 1% 曲线退化门被淘汰；
- MLP256 在 raw 上通过全部门槛，是 track-specific 候选；
- MLP256 在 13m 上虽然曲线、峰时、谷时改善，但周期长度恶化 10.9%，
  超过预登记 5% 门；
- 因 raw 与 13m 未同时通过，不扩五 seed，不跑 chrono。

这不是否定 MLP 头。raw 的方向性结果说明“非线性辅助头”值得保留为后续假设，
但当前证据不足以改主配置。

## 4. 审计

```text
expected_runs=12
checked_runs=12
raw_mlp256_passed=true
smooth13_mlp256_passed=false
default_configuration=not_selected
decision=stop_cross_track_expansion
errors=[]
```

数据：

```text
analysis/pr24_multitask_v3_topology/topology_summary.csv
analysis/pr24_multitask_v3_topology/audit.json
analysis/pr24_multitask_v3_topology/B26M-V3-MLP128-RAW_seed2021/
analysis/pr24_multitask_v3_topology/B26M-V3-MLP256-RAW_seed2021/
analysis/pr24_multitask_v3_topology/B26M-V3-MLP256-S13_seed2021/
```

## 5. 错误与边界

1. 本轮训练、配置和审计无运行错误。
2. 只做 seed2021/fold1–4；不得把 raw MLP256 的单 seed 方向写成五 seed 结论。
3. MLP256 raw 通过是在预设门下的内层结果，不是主配置选择。
4. 不因 raw 通过而在看到 13m 失败后追加 raw-only 五 seed；那会改变筛选协议。
