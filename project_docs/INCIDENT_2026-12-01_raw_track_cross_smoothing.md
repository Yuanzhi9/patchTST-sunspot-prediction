# 事故记录：raw 峰谷指标误用 13 月平滑

> 日期：2026-12-01
> 严重级别：MAJOR
> 发现人：景修
> 状态：评估口径已修正；受影响的临时结果作废，训练与曲线 MAE/RMSE 不受影响

## 1. 发生了什么

在 2026-12-01 精确周期选模的临时汇报中，把 raw 轨道的预测曲线和真值又做了一次
13 月中心平滑，然后计算峰时和峰幅。这违反 raw/13m 双轨独立原则。

错误逻辑等价于：

```text
raw prediction -> 13m smoothing -> compare with raw truth -> 13m smoothing
```

而不是：

```text
raw prediction -> raw peak/trough -> compare with raw truth
```

## 2. 影响范围

受影响：

- 临时口头汇报中的 raw 峰时、峰幅误差；
- `figures/provisional_SC24_raw_curves.png` 对应的临时峰值解释；
- `figures/provisional_SC24_raw_metrics_by_seed.csv` 和
  `figures/provisional_SC24_raw_summary.csv` 中的峰谷指标。

未受影响：

- raw 训练数据和 raw 目标；
- 13m 训练数据和 13m 目标；
- 曲线逐月 MAE、RMSE、bias 和 R²；
- checkpoint、预测曲线和五 seed 配置。

## 3. 根因

旧的 `eval_cycle_extrema.py` 把“raw 月均曲线”与“周期级峰谷需在 13m 口径识别”
两个任务混在一个函数里。新选模评估复用了这一习惯，却没有在执行前断言当前
轨道。

## 4. 修正

正式评估改为：

```text
raw:      raw prediction vs raw truth，直接求峰谷
smooth13: smooth13 prediction vs smooth13 truth，不再二次平滑
```

正式评估脚本：

```text
scripts/evaluate_teacher_cycle_benchmark_2026-12-01.py
```

## 5. 防复发规则

1. 每个指标必须显式携带 `track=raw|smooth13`。
2. raw 轨道禁止调用 13m 平滑；13m 轨道禁止再次平滑。
3. raw 的曲线和峰谷必须与 raw 真值比较；13m 的曲线和峰谷必须与 13m 真值比较。
4. 禁止把 raw 与 13m 的 MAE、RMSE 或峰谷误差合并平均。
5. 正式出表前运行轨道一致性断言；失败则不生成汇总图和结论。
