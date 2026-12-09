# XPR25-R1-2026-12-09

> **状态：SUPERSEDED。** 该实验仅保留作错误诊断，不作为现役 SC25 结果。

## 状态

`COMPLETED_5SEED_MATCHED_SMOOTH_TRUTH_EVAL`：论文锚点和因果输入两组各
完成五个随机种子的 PatchTST SC25 直接预报。主评价已使用同口径 Gaussian
平滑真值覆盖 `2019-12` 至 `2025-07`，共 68 个月；13 月平滑稳健性对照
覆盖至 `2026-04`。

## 目标

使用 PatchTST 直接预报 SC25，曲线范围与熊 2021 正式稿一致：

```text
2019-11 至 2030-11
```

实际预测目标为 `2019-12` 至 `2030-11` 的 132 个月；评价绘图时可在开头
接上起报时已知的 `2019-11`。

## 分支

- `D0_seq_only`：只使用月序列的直接预报对照。
- `D1_precursor`：加入起报时因果可得的先兆条件，为本实验主分支。

## 当前闸门

预检已经完成：

1. 因果特征构造：PASS；
2. 数据管线日期对齐：PASS；
3. `results/patchtst_leakage_preflight.json`：PASS；
4. 输入数据和项目代码 SHA256：已记录；
5. 模型实现和首轮 5-seed 训练：已完成。

## 文档

- [实验计划](../../docs/PLAN_2026-12-09_XIONG_PATCHTST.md)
- [因果与泄漏契约](../../docs/CAUSALITY_AND_LEAKAGE_CONTRACT.md)
- [预尸检](../../docs/PREMORTEM_2026-12-09_XIONG_PATCHTST.md)
- [留档规范](../../docs/EXPERIMENT_ARCHIVE_PROTOCOL.md)
- [冻结与修正记录](AMENDMENTS.md)
- [因果 D1 输入](../../data/xiong_2021_sc25_causal_input.csv)
- [因果输入审计](../../results/xiong_2021_sc25_causal_input_audit.json)
- [初次结果报告](../../docs/RESULTS_2026-12-09_PATCHTST_SC25.md)
