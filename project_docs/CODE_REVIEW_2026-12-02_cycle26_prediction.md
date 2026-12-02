# SC26 预测完整代码索引与逐段说明

> 日期：2026-12-02
> 状态：只读审计说明；**未修复任何预测代码，未重生成任何结果**。
> 对应事故：`project_docs/project_roadmap.md` §二-0.1
> 代码包：`project_docs/cycle26_prediction_code_2026-12-02.tar.gz`

## 1. 先说结论

12 月 1 日正式 SC26 预测的代码链是完整可追溯的，但存在一个已确认的后处理错误：

```text
raw 曲线和 raw 逐月预测值是正确的
-> 汇总峰谷时又做了 13 个月中心平滑
-> 表、图和部分结论使用了平滑后的 raw 峰谷
```

本说明只帮助你逐段核实代码，不代表上述错误已修复。

## 2. 正式运行链

```text
scripts/run_26yuce_2026-12-01.sh
├─ scripts/train_forecast_pr24_multitask_final.py
│  └─ PatchTST_supervised/models/PatchTSTMultiTask.py
│     └─ PatchTST_supervised/layers/PatchTST_backbone.py
├─ scripts/train_forecast_stage1_event_final.py
│  └─ PatchTST_supervised/models/PatchTSTEventOnly.py
│     └─ PatchTST_supervised/layers/PatchTST_backbone.py
└─ scripts/assemble_sc26_v0_two_stage_peak_2026-12-01.py
   ├─ scripts/run_v3_two_stage_extended_2026-12-01.py  [只导入辅助函数]
   ├─ scripts/run_r1a_r1b_on_v0_2026-12-01.py         [峰核和校准函数]
   │  └─ scripts/evaluate_r1b_next.py                  [R1B 特征和模型]
   ├─ PatchTST_supervised/models/PatchTSTMultiTask.py  [加载 V0]
   ├─ PatchTST_supervised/models/PatchTSTEventOnly.py  [加载 Stage 1]
   └─ PatchTST_supervised/exp/exp_main.py               [只使用 checkpoint 加载器]
```

随后生成图：

```text
scripts/plot_sc26_table_style_2026-12-01.py
scripts/plot_sc26_family_evalmode_2026-12-01.py
scripts/plot_sc26_gated_vs_free_2026-12-01.py
```

## 3. 数据对象

周期 26 预测使用两条独立轨道。

| 轨道 | 输入文件 | 最后观测月 | 预测输出含义 |
|---|---|---|---|
| raw | `sunspot_with_cycle_monthly_2026-10.csv` | 2026-10 | 直接预测月均 SSN |
| smooth13 | `sunspot_with_cycle_smoothed13_2026-04.csv` | 2026-04 | 直接预测官方 13 月平滑 SSN |

模型输入特征固定为：

```text
month_sin, month_cos, ssn
```

V0 只让 SSN 分支产生曲线和辅助头表示；月份正弦、余弦是输入通道，但辅助头只读取
SSN 通道的表示。

## 4. 文件逐段说明

### 4.1 `scripts/run_26yuce_2026-12-01.sh`（101 行）

| 行段 | 作用 |
|---|---|
| 1–6 | Bash 严格模式；设置项目根目录和正式输出目录 `26yuce/` |
| 8–23 | 限制 BLAS 线程数；创建日志、配置、checkpoint、预测、图表目录 |
| 25–61 | `run_one()`：根据 `track` 选择 raw 或 smooth13 数据；调用 V0 或 Stage 1 训练脚本 |
| 63–75 | 导出函数和环境变量，供 `xargs` 子进程调用 |
| 77–89 | 对 `kind × track × seed` 组合启动任务；正式批次使用 8 路并发 |
| 91–95 | 依次运行五个汇总或绘图脚本 |

正式批次中的 `kind`：

- `v0`：完整曲线模型，带四个辅助事件输出；
- `stage1`：只预测峰幅、峰时、谷幅、谷时的独立事件模型。

正式 seed：

```text
2019, 2020, 2021, 2022, 2023
```

### 4.2 `scripts/train_forecast_pr24_multitask_final.py`（473 行）

这是 V0 曲线模型训练和递归未来预测脚本。

| 行段 | 代码块 | 含义 |
|---|---|---|
| 1–34 | 导入与常量 | 定义数据文件、周期边界文件、三个输入特征 |
| 36–42 | `sha256()` | 对数据文件计算哈希，写入配置供追溯 |
| 44–51 | `set_seed()` | 固定 Python、NumPy、PyTorch、CUDA 和 cuDNN 的随机性 |
| 53–80 | `make_model_args()` | 固定 PatchTST 参数：SL132、PL24、D128、8 头、2 层、FF2048、dropout 0.2 |
| 82–86 | `month_delta()` | 计算两个日期相差的月数 |
| 88–157 | `event_targets()` | 为每个训练窗口生成四项辅助标签和有效掩码 |
| 159–185 | `build_dataset()` | 构造滑动窗口 `x`、未来 24 月 `y`、事件标签 `aux`、`mask` |
| 187–205 | `aux_loss()` | 四个辅助头分别用 SmoothL1，只统计有效标签 |
| 207–417 | `train_one()` | 核心训练、checkpoint、配置、递归未来预测 |
| 419–473 | `main()` | 解析命令行、读取数据、标准化并调用 `train_one()` |

`event_targets()` 的四项 V0 辅助标签是：

```text
next_peak_amplitude
months_to_next_peak
months_to_next_trough
cycle_length
```

注意：V0 的第四个头是 `cycle_length`，不是 Stage 1 的谷幅。

训练 loss 是：

```text
curve_loss + 0.1 * aux_loss
```

其中 `curve_loss` 只取 SSN 通道，目标为未来 24 个月：

```python
curve = curve[:, -pred_len:, -1]
target = batch_y[:, -pred_len:, -1]
```

未来预测采用 block24 无重叠递归：

1. 每条曲线每次输出 24 个月；
2. 取其中实际可见的预测值；
3. 将值反标准化、执行 `max(value, 0)`；
4. 把新的 `month_sin/month_cos/ssn` 续回输入窗口；
5. 重复 7 次，得到 168 个月。

每个 24 月 block 同时输出 V0 辅助字段：

```text
next_peak_amplitude
months_to_next_peak
months_to_next_trough
cycle_length
```

文件：

- [train_forecast_pr24_multitask_final.py](/output/PR24-MULTITASK-EXTREMA/scripts/train_forecast_pr24_multitask_final.py)

### 4.3 `scripts/train_forecast_stage1_event_final.py`（333 行）

这是独立 Stage 1 事件模型训练脚本。

| 行段 | 代码块 | 含义 |
|---|---|---|
| 1–35 | 导入与常量 | 引入 EventOnly 模型，并复用 V0 脚本的数据路径和随机种子函数 |
| 46–70 | `model_args()` | PatchTST 主干与 V0 相同；额外使用 64 维事件头 |
| 72–89 | `event_loss()` | 四个事件目标分别计算 SmoothL1 |
| 91–158 | `stage1_event_targets()` | 生成真正的四事件标签 |
| 160–332 | `main()` | 读取数据、训练 50 epoch、保存 checkpoint、预测最新窗口 |

Stage 1 四项标签是：

```text
peak_amplitude
monotonic peak time
trough_amplitude
trough time
```

对应代码语义：

```python
targets[:, 0] = standardized peak amplitude
targets[:, 1] = peak time in years
targets[:, 2] = standardized trough amplitude
targets[:, 3] = trough time in years
```

预测输出会转换成：

```text
峰幅：反标准化后的 SSN
峰时：模型值 × 12，得到月数
谷幅：反标准化后的 SSN
谷时：模型值 × 12，得到月数
```

文件：

- [train_forecast_stage1_event_final.py](/output/PR24-MULTITASK-EXTREMA/scripts/train_forecast_stage1_event_final.py)

### 4.4 `PatchTST_supervised/models/PatchTSTMultiTask.py`（167 行）

| 行段 | 含义 |
|---|---|
| 1–36 | 定义可用的辅助头模式 `none/amp/peak_time/trough_time/all/all4` |
| 38–110 | 构造 PatchTST 主干预和辅助头 |
| 112–167 | `forward()`：先做 RevIN，再切 patch，进 Transformer，输出曲线和辅助值 |

关键区别：

- `curve` 是未来 24 月完整曲线；
- `aux` 固定为四列；
- 辅助头只读取 SSN 通道的平均池化 patch 表示；
- 若使用 64 维隐藏层，则辅助头是 `Linear-GELU-Dropout-Linear`。

### 4.5 `PatchTST_supervised/models/PatchTSTEventOnly.py`（111 行）

| 行段 | 含义 |
|---|---|
| 13–76 | 构造共享 PatchTST 主干 |
| 77–100 | 四个独立 `64 -> 1` 事件头 |
| 101–111 | 只取 SSN 分支的表示，拼接四个事件输出 |

它不输出完整月曲线，只输出四维事件向量：

```text
峰幅, 峰时, 谷幅, 谷时
```

### 4.6 `PatchTST_supervised/layers/PatchTST_backbone.py`（379 行）

| 类/行段 | 含义 |
|---|---|
| `PatchTST_backbone` 16–88 | RevIN、切 patch、编码器、flatten head、反归一化 |
| `Flatten_Head` 90–126 | 将 patch 表示映射到 24 月输出 |
| `TSTiEncoder` 128–175 | channel-independent patch embedding 和位置编码 |
| `TSTEncoder` 177–199 | 堆叠 Transformer 编码层 |
| `TSTEncoderLayer` 201–270 | 自注意力、残差、LayerNorm/BatchNorm、前馈网络 |
| `_MultiheadAttention` 272–323 | Q/K/V 投影和多头注意力 |
| `_ScaledDotProductAttention` 325–379 | 缩放点积注意力 |

这块是标准 PatchTST 主干，SC26 的改动不在 Transformer 中，而在训练目标、辅助头和
后续峰修正。

### 4.7 `scripts/run_r1a_r1b_on_v0_2026-12-01.py`（504 行）

正式 SC26 汇总只直接使用本文件的 R1B 加载、峰核和校准函数；`main()` 是历史周期验证。

| 行段 | 代码块 | 含义 |
|---|---|---|
| 13–19 | 常量 | 训练种子 2019–2023；R1A 半宽 24；历史验证 raw 用 RF、13m 用 Ridge |
| 22–29 | `load_r1b()` | 动态加载 `evaluate_r1b_next.py` |
| 32–39 | `raised_cosine_kernel()` | 生成以事件峰为中心、半宽 24 月的平滑核 |
| 42–59 | `calibrate_peak()` | 迭代调整 `delta`，使峰区最高值等于 R1B 目标 |
| 62–123 | 曲线与事件指标 | 计算 MAE、RMSE、bias、R²、峰谷时间和幅值误差 |
| 125–186 | `r1b_predictions()` | 在 SC24/SC25 上生成 Ridge/RF 峰幅和真值误差 |
| 188–504 | `main()` | 历史验证、R1A/R1B 各种组合、CSV 汇总 |

峰核数学：

```text
w_H(t) = 0.5 * [1 + cos(pi * |t-t0| / H)],  |t-t0| <= H
w_H(t) = 0,                                   |t-t0| > H
```

当前 `H=24`，核覆盖事件峰前后共 49 个位置，端点权重为 0，实际有 47 个位置权重非零。

峰校准：

```text
corrected(t) = max(baseline(t) + delta * w_H(t), 0)
```

`calibrate_peak()` 只保证修正后的全局最大值等于目标值，不保证最大值一定出现在核中心。

### 4.8 `scripts/evaluate_r1b_next.py`（321 行）

这是 R1B 峰幅供给器。

| 行段 | 代码块 | 含义 |
|---|---|---|
| 17–25 | 常量 | 周期上下文文件、种子、目标周期 |
| 27–35 | `w0_features()` | 定义 W0 特征 |
| 37–54 | `make_model()` | Ridge(alpha=10) 或 RF(300 棵、深度 3) |
| 56–79 | 编码/解码 | 支持 log1p、raw、ratio 三种目标表示 |
| 81–104 | `fit_predict()` | 拟合、预测、还原物理 SSN |
| 106–321 | `main()` | SC19–24 时间顺序实验、汇总和审计输出 |

W0 特征：

```text
current_peak
previous_peak
decline_pct_24m
cycle_parity
previous_cycle_length
```

在 SC26 调用中，Ridge 的目标是：

```text
raw:      212.58506557993766
smooth13: 165.23739332734448
```

### 4.9 `scripts/run_v3_two_stage_extended_2026-12-01.py`（1366 行）

SC26 汇总不执行它的 `main()`，只动态导入并使用这些辅助函数：

| 行段 | 代码块 | 含义 |
|---|---|---|
| 177–190 | `physical_events()` | 事件模型输出反标准化，月份年单位换算为月 |
| 186–189 | `predicted_event_masks()` | 只有峰/谷时间在 1–24 月内才视为有效事件 |
| 192–248 | `local_event_correction()` | Stage 2 在 24 月 block 内移动峰谷并软调幅 |
| 414–442 | `raised_cosine_kernel()` | 峰修正核 |
| 424–441 | `calibrate_peak()` | 版本略有不同的峰幅校准循环 |
| 443–452 | `nearest_event_center()` | 从多个事件候选中寻找离 V0 峰最近的一个 |
| 817–1366 | `main()` | V3 跨周期实验；SC26 正式运行不调用 |

Stage 2 的位移上限：

```text
峰时局部移动最多 6 个月
谷时局部移动最多 8 个月
软幅修正只乘 0.25/0.10
```

这是 block 内的 `two-stage` 修正，与最后的 R1A/R1B gated 峰修正不是同一层。

### 4.10 `scripts/assemble_sc26_v0_two_stage_peak_2026-12-01.py`（1031 行）

这是最重要的 SC26 汇总脚本。

| 行段 | 代码块 | 含义 |
|---|---|---|
| 1–83 | 常量 | 输出目录、五 seed、horizon168、block24、R1A 半宽24、六种方法 |
| 85–103 | 动态加载 | 加载 V3 辅助函数和 R1B 模块 |
| 105–142 | `config_for/load_model` | 按 seed、track 和模型类型加载唯一 config/checkpoint |
| 144–154 | `prepare_data` | 读取 raw/smooth13 数据并拟合 StandardScaler |
| 156–205 | `sc26_r1b_predictions` | 使用 SC25 上下文生成 SC26 Ridge/RF 峰幅目标 |
| 207–210 | `phase_row` | 生成新的 `[month_sin, month_cos, z_ssn]` 递归输入 |
| 212–304 | `recursive_scenario` | 24 月递归预测；可叠加 Stage 1 两阶段修正 |
| 307–330 | `apply_peak_event` | 在最近事件中心施加 R1A/R1B 峰修正 |
| 333–372 | `official_extrema` | 峰谷汇总；**这里错误地平滑了 raw** |
| 375–437 | 校验函数 | 检查 168 行、NaN、负值、门控精确目标 |
| 439–473 | 绘图辅助 | 年度平均、坐标轴、PNG/PDF 保存 |
| 475–722 | `plot_triplet` | 三联图：曲线、年均、峰时/峰幅与文献比较 |
| 724–1028 | `main()` | 加载模型、生成六种情景、写 CSV/图/audit |
| 1030–1031 | 入口 | `python script.py` 时运行 `main()` |

正式生成的六种情景：

1. `V0`；
2. `V0 + R1A/R1B Ridge gated`；
3. `V0 + R1A/R1B Ridge free`；
4. `V0 + two-stage`；
5. `V0 + two-stage + R1A/R1B Ridge event`；
6. `V0 + two-stage + R1A/R1B RF event`。

最终门控源码含义：

```python
if v0_event_center > v0_peak:
    corrected = calibrate_peak(
        v0_values,
        raised_cosine_kernel(v0_event_center, H=24),
        ridge_target,
    )
else:
    corrected = v0_values.copy()
```

这里判断的是 `V0 辅助头预测峰位` 与 `V0 曲线全局最大峰位` 的先后，不比较
振幅、修正误差或置信度。

同一脚本第 350–355 行是已确认错误：

```python
if track == "raw":
    target = combined["ssn"].rolling(
        13, center=True, min_periods=13
    ).mean()
else:
    target = combined["ssn"]
```

它没有修改 raw 预测 CSV，只修改了峰谷汇总口径。

### 4.11 `scripts/plot_sc26_table_style_2026-12-01.py`（319 行）

| 行段 | 含义 |
|---|---|
| 56–78 | PNG/PDF 保存、读取五 seed band 文件 |
| 80–310 | 绘制 raw 或 smooth13 的曲线、峰标记和表格式图 |
| 301–308 | 图注明确写 raw 的峰谷使用 13m 平滑 |
| 313–319 | 对两条轨道分别生成图 |

因此图上的曲线确实是 raw 预测，但下方表格的峰幅来自被平滑的汇总。

### 4.12 `scripts/plot_sc26_family_evalmode_2026-12-01.py`（203 行）

| 行段 | 含义 |
|---|---|
| 1–63 | 定义六种方法与样式 |
| 79–202 | 读取 band 和汇总，绘制六种 SC26 情景 |
| 145–171 | 用汇总中的峰谷中位和范围标记点 |
| 193–198 | 图注说明 raw 表内极值为平滑口径 |

### 4.13 `scripts/plot_sc26_gated_vs_free_2026-12-01.py`（162 行）

| 行段 | 含义 |
|---|---|
| 1–63 | 定义 gated/free/V0/two-stage 的曲线样式 |
| 64–161 | 读取 band 和汇总，突出 gated/free 差异并画峰谷表 |

这个图用来证明 gated 和 free 的差异来自门控。两条曲线本身来自正确的 raw
预测 CSV，但下方峰谷数字来自受污染汇总。

### 4.14 `PatchTST_supervised/exp/exp_main.py`（500 行）

SC26 汇总只使用第 26–48 行的 `_load_checkpoint()`：

1. 优先使用新版 PyTorch 的安全加载；
2. 项目 checkpoint 含 NumPy 对象时，显式使用 `weights_only=False`；
3. 文件其余部分是历史实验框架，不是本次 SC26 主路径。

## 5. 方法数据流

### 5.1 V0

```text
raw/13m 历史序列
-> StandardScaler
-> 132 月窗口
-> PatchTST
-> 24 月曲线 + 4 个辅助值
-> 递归续接 7 次
-> 168 月 V0 预测
```

### 5.2 Stage 1

```text
raw/13m 历史序列
-> PatchTST
-> 峰幅、峰时、谷幅、谷时
```

### 5.3 Two-stage

```text
V0 的每个 24 月 block
-> Stage 1 预测峰谷
-> 仅当事件在 1–24 月内
-> 局部移动和软幅修正
-> 续回递归输入
```

### 5.4 R1B

```text
SC25 在起报点可见的周期特征
-> Ridge/RF
-> SC26 峰幅目标
```

### 5.5 R1A

```text
V0 峰值或事件峰位
-> 半宽 24 月 raised-cosine 核
-> 迭代 delta
-> 局部峰幅达到 R1B 目标
```

### 5.6 gated

```text
V0 辅助事件峰 > V0 曲线峰 ?
├─ 是：在事件中心施加 R1A + R1B
└─ 否：逐点复制 V0
```

### 5.7 free

```text
总是以 V0 原峰位为中心施加 R1A + R1B
```

## 6. 你自己核实时优先检查的地方

1. `26yuce/forecasts/raw/v0_seed*.csv` 是原始 raw 月均预测；
2. `26yuce/v0/raw/aux_blocks_seed*.csv` 是门控使用的 V0 辅助峰时；
3. `26yuce/r1b_sc26_peak_predictions_checked.csv` 是 Ridge/RF 峰幅；
4. `assemble_sc26...py` 第 794–830 行是正式门控；
5. `run_r1a...py` 第 32–59 行是峰核和校准；
6. `assemble_sc26...py` 第 350–355 行是 raw 二次平滑错误；
7. `26yuce/future_extrema_summary.csv` 是受污染汇总，不是 raw 原始峰谷；
8. `project_docs/project_roadmap.md` §二-0.1 是本次事故总记录。

## 7. 完整源码包

`cycle26_prediction_code_2026-12-02.tar.gz` 包含：

- 正式训练入口；
- V0、Stage 1、汇总和绘图脚本；
- R1A/R1B 与 R1B 峰幅代码；
- 汇总脚本实际导入的 V3 辅助代码；
- PatchTST 多任务、事件模型、backbone 和 checkpoint 加载器；
- 本说明文件。

该归档只用于代码审查，不修改任何原文件，也不包含 checkpoint 或预测结果。
