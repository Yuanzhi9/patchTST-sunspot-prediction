# 26yuce raw 峰谷结果纠错标记

> 日期：2026-12-02
> 处理：保留所有原始文件，不删除、不覆盖。

以下文件的 raw 峰谷列不能作为 raw 月均峰谷：

- `future_extrema_summary.csv`
- `future_extrema_by_seed.csv`
- `tables/future_extrema_summary.csv`
- `tables/future_extrema_by_seed.csv`
- 使用上述汇总的全部 raw 图下峰谷标注

原因：

```text
raw 月均预测曲线
-> 又执行 rolling(13, center=True)
-> 计算峰谷
```

未受影响：

- `checkpoints/`
- `configs/`
- `logs/`
- `v0/raw/`
- `stage1_events/raw/`
- `forecasts/raw/`
- raw 整曲线 MAE/RMSE

新实验：`EXPERIMENT_B26M-SC26-AB_2026-12-02.md`
