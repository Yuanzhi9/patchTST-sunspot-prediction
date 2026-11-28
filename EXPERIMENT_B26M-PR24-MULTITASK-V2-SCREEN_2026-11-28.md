# B26M PR24 多任务 V2：曲线—事件一致性内层筛选

> 日期：2026-11-28  
> 分支：`exp/pr24-multitask-extrema`  
> 状态：seed2021、fold1–4 筛选完成；0/2 权重通过；停止扩五 seed  
> 主配置：未选择

## 1. 目的

V1-A 表明当前事件时间头不足以稳定控制模板。V2 先尝试反向约束：
当标签中的下一峰或下一谷落在当前 24 月预测窗口内时，要求曲线中的
可微峰/谷位置与事件头预测一致。

## 2. 损失

对 all4：

```text
L = L_curve
  + 0.1 * L_aux
  + lambda_consistency * L_consistency
```

`L_consistency` 包含：

- 曲线 soft-argmax 峰位与峰时标签的一致性；
- soft 峰幅与峰幅标签的一致性；
- 曲线 soft-argmin 谷位与谷时标签的一致性。

只在事件目标位于当前 24 月 horizon 内时启用。softmax temperature 固定为
0.5，不根据外层测试调参。

## 3. 筛选协议

```text
track=raw
seed=2021
folds=1,2,3,4
mt_mode=all4
aux_weight=0.1 fixed
consistency_weight=0.05 / 0.1
outer fold 5 = untouched
```

基线为同 seed、同 fold1–4 的 V0 all4，不含 consistency loss。

## 4. 结果

| 候选 | Full MAE | Full delta | Block24 MAE | Block24 delta | 峰幅 MAE | 峰时 MAE | 谷时 MAE | 周期长度 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 all4 | 27.213 | — | 26.764 | — | 65.40 | 34.67 | 33.29 | 14.74 |
| consistency 0.05 | 27.190 | -0.083% | 26.724 | -0.148% | 65.50 | 34.66 | 33.28 | 14.76 |
| consistency 0.10 | 27.199 | -0.049% | 26.723 | -0.152% | 65.60 | 34.65 | 33.27 | 14.79 |

曲线指标只有小于 0.16% 的变化，不能视为机制改善。峰时和谷时有极小改善，
但峰幅和周期长度变差，未通过“所有辅助指标不退化”的筛选条件。

筛选门：

```text
Full 与 Block24 均改善: 2/2 candidate
四项辅助指标均不退化: 0/2 candidate
最终通过: 0/2
decision: stop_before_five_seed
```

因此不扩五 seed，不跑 chrono，不据此修改主配置。

## 5. 数据与审计

```text
analysis/pr24_multitask_v2_screen/screen_summary.csv
analysis/pr24_multitask_v2_screen/audit.json
analysis/pr24_multitask_v2_screen/B26M-V2-CW0050-RAW_seed2021/
analysis/pr24_multitask_v2_screen/B26M-V2-CW0100-RAW_seed2021/
```

审计：

```text
expected_runs=8
checked_runs=8
default_configuration=not_selected
passed_candidates=0
decision=stop_before_five_seed
errors=[]
```

## 6. 错误与限制

1. 内部 `des` 使用 `CW0050/CW0100` 表示权重 0.05/0.10，标签可读性一般；
   config 和目录中的 setting 保留了精确 `cw0.05/cw0.1`，审计已对拍。
2. 本轮只筛 raw、单 seed、fold1–4，不构成五 seed 或 13m 结论。
3. 一致性项只处理落在 24 月窗口内的峰谷；窗口外样本不贡献该损失。
4. 曲线 MAE 的微小改善不足以抵消峰幅/周期长度退化，不可称为有效。
