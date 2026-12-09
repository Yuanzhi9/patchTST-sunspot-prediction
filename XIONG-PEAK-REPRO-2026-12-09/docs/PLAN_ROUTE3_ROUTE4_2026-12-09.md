# 路线 3/4 计划：SC25 平滑 SSN + 斜率

## 1. 登记信息

```text
experiment_id = XPR-R3-SC25-SLOPE-2026-12-09
branch = route3-smooth-ssn-slope-2026-12-09
route3 = ACTIVE
route4 = TODO_ONLY
```

路线 4 只登记待办，不进入本轮代码、配置、训练或结果。

## 2. 任务

老师提出的路线 3 是：每个历史月份输入 `(平滑 SSN, 斜率)`，模型输出未来
每月平滑 SSN。模型只做一次直接预测，不预测斜率，也不做峰值后处理。

历史上从 SC25 起报点看到的序列是：

```text
模型历史输入：2008-12 至 2019-11，132 个月
模型预测输出：2019-12 至 2030-11，132 个月
有平滑真值可评价：2019-12 至 2025-07，68 个月
```

## 3. 训练样本

使用 SC12–SC24 共 13 个完整周期训练，预测 SC25：

```text
输入 X：13 × 132 × 2
目标 Y：13 × 132
SC25 输入：1 × 132 × 2
SC25 输出：1 × 132
```

`2` 表示平滑 SSN 和斜率两列，不是两个模型或两个输出。

## 4. SSN 输入口径

每个窗口只使用不晚于其起报点的原始 SSN：

1. 读取截至起报点的全部原始 SSN；
2. 做 `sigma=3.6`、反射边界、`truncate=4.0` 的 Gaussian 平滑；
3. 截取截至起报点的最后 132 个月；
4. 用该窗口计算斜率。

SC25 起报点：

```text
2019-11 原始 SSN = 0.5
2019-11 因果 Gaussian 平滑值 = 1.4761
2019-11 斜率 = -0.1037 SSN/month
```

`1.4761` 是历史输入最后一点的平滑 SSN，不是预测值或 SC25 峰值。
源文件的 `ssn_gaussian` 在 2019-11 为 `2.1271`，含有之后月份参与的
中心平滑信息，因此不作为起报输入。训练目标仍使用完整 `ssn_gaussian` 标签。

## 5. 斜率口径

时间按月等间隔，`h=1 month`：

```text
中间点：g_i = (R_{i+1} - R_{i-1}) / 2
末点：  g_n = (3R_n - 4R_{n-1} + R_{n-2}) / 2
单位：  SSN/month
```

实现统一为：

```python
slope = np.gradient(smoothed_ssn, 1.0, edge_order=2)
```

窗口内部是中心差分；起报点只向过去看。

## 6. 正式数据集

```text
data/route3_sc25_slope_2026-12-09/route3_sc25_input_windows.csv
results/route3_sc25_dataset_audit.json
```

列结构：

```text
target_cycle, split, origin_date, index, date,
ssn_smoothed, slope_per_month
```

规模：

```text
13 个训练窗口 + 1 个 SC25 预测窗口
14 × 132 = 1848 行逐月数据
```

## 7. 二路并行

| arm | 输入 | 作用 |
|---|---|---|
| `r3_0_ssn` | 平滑 SSN | 同代码基线 |
| `r3_1_ssn_slope` | 平滑 SSN + 斜率 | 路线 3 主实验 |

两路使用同一窗口数据、同一网络、同一损失、同一组种子，只差斜率列。
运行时按 `arm × seed` 拆成独立 GPU 进程并行，以利用 RTX 5090；每个进程
使用独立 run 目录和随机种子。

## 8. 训练口径

- 实验与路线 1 独立，不加载其权重或归一化参数；
- SSN、斜率和目标分别只用 13 个训练窗口拟合标准化参数；
- 保留物理量，不额外做 `log1p`；
- PatchTST：`patch_len=11`、`stride=11`、`d_model=64`、4 heads、2 layers；
- 目标输出：132 个月平滑 SSN；
- 损失：仅训练目标的 masked MSE；
- 不使用峰值损失、平滑损失或预测后修正；
- `epochs=1500`，固定训练预算；
- 五个种子 `11, 22, 33, 44, 55`；
- 不使用早停，不用 SC25 真值选择 epoch 或种子；
- 报告五个种子的中位曲线，同时保留全部种子结果。

## 9. 评价

评价段为 `2019-12` 至 `2025-07`，报告：

- MAE
- RMSE
- Bias
- 预测峰值
- 预测峰时
- 峰值绝对误差
- 峰时误差

主比较为 `r3_1_ssn_slope` 对 `r3_0_ssn`。如果斜率没有稳定改善，如实记录
负结果。本轮结论只适用于 SC25，不提前扩展到其他周期。

## 10. 路线 4（待做）

路线 4 定义为：使用路线 3 的 `(SSN, slope)` 双通道 PatchTST 直接预测曲线，
再增加单独的峰值修正模块。

本轮不创建路线 4 的代码、配置、run 目录或结果。路线 3 数据与评价冻结后，
另立实验再讨论路线 4。

## 11. 留档

每个 `arm × seed` 独立运行，至少保留：

```text
config.json
code_manifest.sha256
data_manifest.sha256
environment.txt
command.txt
train.log
metrics.json
predictions.csv
predictions.sha256
summary.md
```

实验结束后更新状态、实验日志、登记表和 README。
