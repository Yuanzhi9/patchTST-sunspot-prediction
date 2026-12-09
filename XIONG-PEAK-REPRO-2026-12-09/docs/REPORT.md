# Xiong/Lu 正式稿复现数据集审计

## 结论

总体状态：`PASS_WITH_WARNINGS`。

数据集已从学姐提供的原始文件构建完成。论文表值作为 `paper_anchor`，
从原始序列复算的值作为 `recomputed`，两类值在周期表中分开保存。

本轮没有创建或训练 PatchTST。

## 输入

| 文件 | 内容 | SHA256 |
|---|---|---|
| `/output/data-aa/1867_today.csv` | 1867-02 至 2020-10 月均、13m、Gaussian 平滑及峰谷标记 | `ed8c72d358c6fa156b8df941f0503e862e2d84cc49ea782802d38b2a414c0992` |
| `/output/data-aa/aa_data.txt` | 1869-01-01 至 2020-05-01 的 ISGI 三小时 aa | `4f412c882d6715db43ac9ebec556986bee4d91137d6502c5c0f3f9fe8607b809` |

## 核心核对

- 月序列：1845 个月，`1867-02` 至 `2020-10`，无重复月。
- Gaussian 峰谷：SC11–SC25 谷值标记齐全，SC11–SC24 峰值标记齐全。
- `RI_min`：论文锚点与 Gaussian 曲线最大绝对差 `4.000e-08`。
- `RI_max`：论文锚点与 Gaussian 曲线最大绝对差 `0.047995`。
- Xiong 2021 峰值回归复现最大绝对差 `0.012514 SSN`。
- 2021/2022 SC25 正式曲线峰值锚点最大绝对差 `0.061182 SSN`。
- 周期上升期、下降期和总长度与论文一位小数结果的最大差
  `0.050000 年`。

## 警告项

1. 论文表使用 `skewness`，但没有在正文给出数值公式。数据集同时保存论文锚点、
   Ramaswamy 三阶矩年均复算值、逐月标准偏度诊断值。Ramaswamy 路线采用
   `γ = Σ(x-mean)^3 / [(N-1)σ^3]`，并按周期内日历年均值构造序列。
2. `aa_max` 的论文值无法由当前原始 aa 文件通过常见的逐月均值、13月平滑或
   三小时最大值口径精确重现。精确复现使用论文表值；开放数据复算使用
   “上一周期最后 4 年完整月份 aa 月均值的最大值”，并同时保留 13 月平滑
   最大值作敏感性口径。
3. 2022 正式稿中的 `R` 是 `sqrt(1-SSE/SST)`，不是 `R²`。按表 2 参数重算的
   平均 `R=0.9900`，论文为 `0.9918`；
   差异来自表中参数只公布到三位小数，不影响 SC25 峰值和峰时复现。
4. 2022 正式稿的表 5 与表 6 在 `S2` 上存在内部不一致。复现方法采用正式稿
   已发表形状参数：历史周期用表 2、SC24 用表 4、SC25 用表 6；不以复算值
   覆盖原文。具体差异只保存在错误审计中，不作为复现操作步骤。

## 输出

- `data/monthly_ssn_1867-02_2020-10.csv`
- `data/daily_aa_1869-01-01_2020-05-01.csv`
- `data/monthly_aa_1869-01_2020-05.csv`
- `data/cycle_features_11_24.csv`
- `data/xiong_2021_peak_training_samples_12_24.csv`
- `data/xiong_2021_sc25_input.csv`
- `data/xiong_2022_shape_training_samples_12_24.csv`
- `data/xiong_2022_sc25_shape_input.csv`
- `results/aa_max_candidate_comparison.csv`
- `results/xiong_2021_regression_coefficients.csv`
- `results/xiong_2021_peak_reproduction.csv`
- `results/xiong_2021_sc25_curve.csv`
- `results/xiong_2022_sc25_curve.csv`
- `results/formal_prediction_anchors.csv`
- `results/audit.json`

## 停止点

数据已可供下一步核对。未经景修确认，不启动 PatchTST。
