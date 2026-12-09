# 事后口径补充：seq_only_smooth

日期：2026-12-09  
性质：文档补正，不修改旧运行、配置、预测或指标。

## 1. 为什么补写

本实验 README 和 SC25 三组结果页原先只写了“仅平滑 SSN”、训练周期、epoch
和 seed，没有完整披露实际训练实现。读者无法仅凭结果文档复核该臂。

## 2. 实际训练实现

依据正式 `seq_only_smooth` run 的代码快照：

```text
runs/20261209T122812Z_seq_only_smooth_full/code_snapshot/train_patchtst_sc25.py
```

实际口径为：

- 输入：`log1p(causal_gaussian)`；
- 目标：`log1p(ssn_gaussian)`；
- 预测后：`expm1` 恢复 SSN 尺度；
- 损失：

```text
masked_mse + 0.25 * peak_loss + 0.01 * smooth_loss
```

峰值损失作用于每个训练周期预测曲线的最大值；平滑损失作用于相邻预测月差分。

## 3. 训练窗口平滑边界

训练输入的 Gaussian 平滑不是逐训练窗口重算，而是：

1. 取截至 SC25 最终起报点 `2019-11` 的全部历史；
2. 对整段历史做 `sigma=3.6, truncate=4.0` 的中心 Gaussian 平滑；
3. 再切出 SC12–SC24 各自的 132 月训练窗口。

Gaussian 核截断半径为 `int(4.0 * 3.6 + 0.5) = 14` 个月。因此较早训练窗口
的端点可能受到该训练起报点之后、但仍早于 `2019-11` 的观测影响。不能再说
这些训练窗口是严格逐窗口因果；SC25 最终预测输入本身结束于 `2019-11`。

## 4. 配置描述更正

旧 seed 配置写有：

```json
"input_series": "ssn_raw"
```

该字段对 `seq_only_smooth` 不准确。实际输入是因果中心 Gaussian 平滑序列的
`log1p`，不是 `ssn_raw` 的 `log1p`。原配置属于不可变运行记录，本 amendment
作为解释层，不回写旧配置。

总实验配置中的 `sequence_only.leakage_free = true` 也应解释为“SC25 最终
预测端点不晚于起报点”，不能涵盖上述历史训练窗口端点问题。

## 5. 影响与后续处理

- 旧指标和预测继续保留，不删除、不改写。
- SC25 三组表中的 `seq_only_smooth` 结果不得再作为严格逐窗口因果基准。
- 条件组使用 `ssn_raw`，不使用该单变量平滑训练输入。
- 路线 3 已改为每个训练窗口只用截至自身起报点的数据重新平滑。
- 要定量判断 `log1p`、损失和边界各自贡献，必须另立受控归因实验；本轮不补跑。
