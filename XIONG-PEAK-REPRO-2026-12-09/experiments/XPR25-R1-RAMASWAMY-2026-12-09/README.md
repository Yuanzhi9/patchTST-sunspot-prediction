# XPR25-R1-RAMASWAMY-2026-12-09

## 修复内容

在 V2 的反射边界中心 Gaussian 基础上，将因果偏度改为项目已审计的
Ramaswamy 定义：

```text
上一周期因果 Gaussian 轮廓
-> 周期内日历年均值
-> adjusted third moment
```

V2 使用月序列标准偏度，与论文的年均轮廓定义不一致，已保留为错误诊断实验。
本实验不覆盖 V2，独立训练和评价。

## 状态

`COMPLETED_5SEED_MATCHED_SMOOTH_TRUTH_EVAL`

修正后，两组 5-seed 中位峰值分别为论文锚点 `161.53`、因果输入 `161.03`，
异常断层消失。最终图和指标见
顶层三组图 `results/patchtst_sc25_threeway_comparison_academic.png` 和
组件指标 `results/patchtst_sc25_ramaswamy_metrics.csv`。
