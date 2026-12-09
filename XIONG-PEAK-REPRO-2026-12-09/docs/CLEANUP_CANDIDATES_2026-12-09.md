# 清理完成记录

2026-12-09 经用户确认后，以下对象已实际删除。历史实验运行、错误审计和
替代关系文档保留。

### 已放弃的 Word 依赖

```text
node_modules/
package.json
package-lock.json
```

原因：曾计划生成 Word，后改为 LaTeX；当前脚本不依赖这些文件。

### 已撤回的 SC26 情景图

```text
results/sc26_smooth_only_scenarios_template.png
results/sc26_smooth_only_scenarios_template.pdf
results/sc26_smooth_only_scenarios_from_2026-04.csv
results/sc26_smooth_only_scenarios_template.json
results/sc26_smooth_only_multimodal_academic.png
results/sc26_smooth_only_multimodal_academic.pdf
results/sc26_smooth_only_multimodal_evaluation.json
```

原因：弱/中/强分类无依据，已撤回。若需要保留错误审计，可只保留清单中的
撤回说明和最终直接预测图。

### 已被替代的 SC25 图

```text
results/patchtst_sc25_paper_vs_causal.png
results/patchtst_sc25_paper_vs_causal.pdf
results/patchtst_sc25_ramaswamy_academic.png
results/patchtst_sc25_ramaswamy_academic.pdf
```

原因：当前顶层图是
`results/patchtst_sc25_threeway_comparison_academic.png/.pdf`。

### 重复真值文件

```text
data/silso_smooth13_truth_2019-12_2026-04.csv
```

原因：当前使用 `silso_smooth13_truth_2019-11_2026-04.csv`；旧文件为早期
起点版本。

## 保留

- V1/V2 实验运行目录：保留错误诊断链。
- V1/V2 README/AMENDMENTS：保留修正历史。
- 旧结果 JSON/CSV：用于追溯实验差异。
