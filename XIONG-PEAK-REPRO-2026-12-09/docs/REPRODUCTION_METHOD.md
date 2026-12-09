# Xiong / Lu 正式稿复现方法

> 本文件描述论文数据和统计模型复现。PatchTST 当前实验状态见
> `docs/PROJECT_STATUS_2026-12-09.md`。

## 1. 目标

本项目只复现两篇正式稿的太阳活动周峰值和曲线：

1. Xiong et al. (2021), MNRAS 505, 1046-1052,
   DOI `10.1093/mnras/stab1159`。
2. Lu, Xiong et al. (2022), ApJ 924, 59,
   DOI `10.3847/1538-4357/ac3488`。

中文 Word 稿只用于解释参数含义，不作为数值锚点。

## 2. 输入数据

本项目只读取以下原始文件：

```text
/output/data-aa/1867_today.csv
/output/data-aa/aa_data.txt
```

### 2.1 SSN 数据

`1867_today.csv` 使用 `GB18030` 编码，读取后：

- `monthly` 映射为 `ssn_raw`；
- `smoothed` 映射为 `ssn_13m`；
- `gaussian smoothed` 映射为 `ssn_gaussian`；
- `g谷值` 标记 Gaussian 平滑序列的周期谷值；
- `g峰值` 标记 Gaussian 平滑序列的周期峰值。

项目不重新估计 `ssn_gaussian`，因为该列已经与论文表 1 的
`RI_max/RI_min` 对上。这样做是为了忠实复现学姐给出的正式数据。

### 2.2 aa 数据

`aa_data.txt` 是 ISGI 三小时 aa 原始值：

- 逐行解析日期和三小时 aa；
- `999` 视为缺测；
- 按日汇总为 `aa_day_mean/aa_day_max/aa_p90`；
- 按月汇总为 `aa_month_mean/aa_month_3h_max/aa_p90`；
- 覆盖率低于 80% 的日期或月份标记为不完整；
- 不做长段插值，不把缺测填成零。

## 3. 周期切分

Gaussian 谷值日期作为周期起点，下一个 Gaussian 谷值日期作为周期终点：

```text
cycle_start(n) = date[g谷值 == n]
cycle_end(n)   = date[g谷值 == n+1]
```

SC11–SC24 共 14 个完整周期。SC25 只有起始谷值和截至 2020-10 的局部数据，
因此不构造完整 SC25 实测标签。

每个周期计算：

- `RI_max_gaussian`：周期内 Gaussian 平滑 SSN 最大值；
- `RI_min_gaussian`：周期起始 Gaussian 谷值；
- 峰时、谷时、上升期、下降期、周期长度；
- 原始月序列和 Gaussian 月序列的偏度诊断值；
- Ramaswamy 年均序列三阶矩；
- 上一周期最后四年 aa 的月均最大值和 13 月平滑最大值。

论文表 1 的 `RI_max/RI_min/skewness/aa_max` 单独保存为 `*_paper` 列，
不从复算值覆盖。

## 4. 2021 峰值复现

### 4.1 模型形式

正式稿使用：

```text
RI_max(n) = 1 /
[
  b0
  + b1 aa_max(n-1) skewness(n-1)
  + b2 aa_max(n-1) RI_max(n-1)
  + b3 RI_min(n) skewness(n-1)
  + b4 RI_min(n) RI_max(n-1)
  + b5 aa_max(n-1)^2
]
```

### 4.2 数据集构建

每个目标周期构造一行：

```text
target_cycle
context_cycle = target_cycle - 1
aa_max_prev
skewness_prev
RI_max_prev
RI_min_target
target_RI_max
```

历史形状参数和正式前兆量来自论文表 1。SC12–SC24 共得到 13 条训练样本。

### 4.3 拟合与预测

1. 用目标周期的 `1/RI_max(n)` 作为回归响应；
2. 用普通最小二乘拟合六个系数的反比例回归；
3. 对 SC24、SC25 分别按顺序使用当时可见的历史周期重新拟合；
4. 代入正式锚点输入，得到峰值。

复现结果：

```text
SC24 predicted = 121.2865, paper = 121.2740
SC25 predicted = 140.1578, paper = 140.1562
```

误差来自论文表 1 和回归系数公开精度的限制。代码没有用 `RI_max(n)` 的
未来值作为预测输入。

## 5. 2021 完整曲线复现

正式稿使用改进 HWR：

```text
f(t) = a (t-t0)^3 / [exp((t-t0)^2/b^2) - c] + RI_min
```

SC25 使用：

```text
RI_min = 2.127115067
b      = 49.0460
c      = 0.7516
```

为使曲线峰值严格等于正式稿结果 `140.1562`，数值求解 `a`。生成
SC25 起始谷值之后 132 个月的曲线。

结果：

```text
peak = 140.1562
peak month = 2024-03
```

## 6. 2022 完整曲线复现

正式稿使用双对数正态峰-峰模型：

```text
f(t) = A1 exp(-((ln t-M1)/S1)^2)
     + A2 exp(-((ln t-M2)/S2)^2)
     + RI_min
```

SC25 的形状参数直接使用正式稿表 6：

```text
A1=79.750, M1=3.659, S1=0.812
A2=84.218, M2=4.132, S2=0.331
```

起始谷值：

```text
RI_min(25)=2.127115067
```

生成从 SC25 起始谷值开始、向后 132 个月的预测曲线。

结果：

```text
peak = 145.2388
peak month = 2024-10
paper peak = 145.3
```

## 7. S1/S2 的正确复现口径

2022 正式稿的 S1/S2 分两个阶段获得：

1. 每个历史周期使用 Gaussian 平滑月均 SSN，通过双对数正态模型的非线性
   最小二乘拟合得到六维形状参数，结果采用正式稿表 2。
2. 对 SC24 和 SC25，分别采用正式稿表 4 和表 6 的已发表形状参数。

复现时固定使用：

```text
历史周期 S1/S2 -> 正式稿表 2
SC24 S1/S2      -> 正式稿表 4
SC25 S1/S2      -> 正式稿表 6
```

SC25 最终采用：

```text
A1=79.750, M1=3.659, S1=0.812
A2=84.218, M2=4.132, S2=0.331
```

然后用第 6 节的双对数正态公式生成 SC25 曲线。表 2、表 4 和表 6 是正式
锚点，不由二次复算值替代。

## 8. 生成文件

一键构建：

```bash
python3 scripts/build_reproduction_dataset.py
```

主要输出：

```text
data/monthly_ssn_1867-02_2020-10.csv
data/daily_aa_1869-01-01_2020-05-01.csv
data/monthly_aa_1869-01_2020-05.csv
data/cycle_features_11_24.csv
data/xiong_2021_peak_training_samples_12_24.csv
data/xiong_2021_sc25_input.csv
data/xiong_2022_shape_training_samples_12_24.csv
data/xiong_2022_sc25_shape_input.csv
results/xiong_2021_peak_reproduction.csv
results/xiong_2021_sc25_curve.csv
results/xiong_2022_sc25_curve.csv
results/formal_prediction_anchors.csv
results/audit.json
```

## 9. 验证

构建脚本自动检查：

```text
SSN 行数和月份连续性
Gaussian 峰谷标记
RI_min 与论文锚点
RI_max 与论文锚点
周期长度与论文一位小数
aa 原始记录覆盖
aa 前兆窗口覆盖
2021 峰值复现
2021/2022 SC25 峰值锚点
模型样本数量
S1/S2 表 5/表 6 一致性
```

连续运行两次时，所有 CSV 的输出 SHA256 保持一致。

## 10. 边界

- 这是正式稿复现数据集，不是可用于实时起报的训练集。
- `RI_min(n)`、完整周期 `skewness(n-1)` 和最后一年的 `aa_max(n-1)`
  不能直接作为当前峰值后 24 个月的实时输入。
- 修正框架若要使用这些量，必须另建因果版本或明确标记为 Oracle。
- 本阶段不启动 PatchTST。
