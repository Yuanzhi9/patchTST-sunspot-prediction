# XIONG-PEAK-REPRO-2026-12-09

本项目从正式论文、原始 SSN/aa 和 WDC-SILSO 数据构建太阳活动周复现数据集，
并完成路线 1 的 PatchTST 直接预测实验。它与旧多任务 PatchTST 项目不共用
实验身份、配置或结果。

当前权威状态见：

- [文档索引](docs/README.md)
- [项目状态矩阵](docs/PROJECT_STATUS_2026-12-09.md)
- [错误与更正清单](docs/ERRORS_AND_CORRECTIONS_2026-12-09.md)
- [当日实验日志](docs/EXPERIMENT_LOG_2026-12-09.md)

现役结果：

```text
SC25：三组对照，当前顶层结果
SC24：三组重新训练回测
SC26：仅平滑 SSN 直接输出，目前是诊断性方法演示
SC25 路线 3：平滑 SSN + 斜率直接预测，已完成负结果
```

SC26 当前形式起报点 `2026-04` 的官方中心平滑值使用了截至 `2026-10` 的
原始资料，不能作为无泄漏实时预测。

入口：

```bash
python3 scripts/build_reproduction_dataset.py
python3 scripts/build_patchtst_datasets_ramaswamy.py
python3 scripts/audit_patchtst_leakage.py --experiment-id XPR25-R1-RAMASWAMY-2026-12-09
```

核对结果：

- [审计报告](docs/REPORT.md)
- [2022 年表 5/表 6 的 S1/S2 一致性审计](docs/AUDIT_2022_APJ_S1_S2.md)
- [完整复现方法](docs/REPRODUCTION_METHOD.md)
- [机器可读审计](results/audit.json)
- [周期级复现数据集](data/cycle_features_11_24.csv)
- [月度 SSN 数据集](data/monthly_ssn_1867-02_2020-10.csv)
- [月度 aa 数据集](data/monthly_aa_1869-01_2020-05.csv)
- [SC25 V3 因果输入](data/xiong_2021_sc25_causal_ramaswamy_input.csv)

实验文件：

- [路线 1 历史计划](docs/PLAN_2026-12-09_XIONG_PATCHTST.md)
- [因果与泄漏边界](docs/CAUSALITY_AND_LEAKAGE_CONTRACT.md)
- [实验留档规范](docs/EXPERIMENT_ARCHIVE_PROTOCOL.md)
- [预尸检](docs/PREMORTEM_2026-12-09_XIONG_PATCHTST.md)
- [实验登记表](experiments/registry.csv)
- [SC25 三组对照结果](docs/RESULTS_2026-12-09_PATCHTST_SC25_THREEWAY.md)
- [路线 3 SC25 结果](docs/RESULTS_2026-12-09_ROUTE3_SC25_SLOPE.md)
- [路线 3/4 计划](docs/PLAN_ROUTE3_ROUTE4_2026-12-09.md)
- [SC24 三组回测结果](docs/RESULTS_2026-12-09_PATCHTST_SC24_THREEWAY.md)
- [SC26 直接输出说明](docs/RESULTS_2026-12-09_SC26_SMOOTH_ONLY_DIRECT.md)
- [SC25 V3 因果组件](docs/RESULTS_2026-12-09_PATCHTST_SC25_V3.md)
- [SC26 弱/中/强分类撤回](docs/RETRACTION_SC26_SCENARIO.md)
- [V3 Markdown 报告](reports/PATCHTST_SC25_V3_REPORT.md)
- [V3 LaTeX 报告](reports/PATCHTST_SC25_V3_REPORT.tex)
- [V3 编译后 PDF](reports/PATCHTST_SC25_V3_REPORT.pdf)
- [SC24 数据样本图](results/sc24_dataset_used_academic.png)
- [SC25 三组图](results/patchtst_sc25_threeway_comparison_academic.png)
- [SC24 三组图](results/patchtst_sc24_threeway_academic.png)
- [SC26 原始直接输出图](results/sc26_smooth_only_raw_forecast.png)

被替代实验：

- `XPR25-R1-2026-12-09`
- `XPR25-R1-REFLECT-2026-12-09`

它们只保留作错误诊断，不作为现役结果。
