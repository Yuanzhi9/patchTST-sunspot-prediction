# XIONG-PEAK-REPRO-2026-12-09

## 项目定位

本项目只复现熊雅婷参与发表的太阳活动周峰值与完整曲线正式论文，不与
`PR24-MULTITASK-EXTREMA` 或其他 PatchTST 多任务分支共用实验身份、配置或结果。

正式文献：

1. Xiong, Y., Lu, J., Zhao, K., Sun, M., & Gao, Y. (2021).
   Forecasting solar cycle 25 using comprehensive precursor combination and
   multiple regression technique. MNRAS, 505, 1046-1052.
   DOI: 10.1093/mnras/stab1159
2. Lu, J. Y., Xiong, Y. T., Zhao, K., Wang, M., Li, J. Y., Peng, G. S., &
   Sun, M. (2022). A Novel Bimodal Forecasting Model for Solar Cycle 25.
   ApJ, 924, 59.
   DOI: 10.3847/1538-4357/ac3488

中文 Word 稿只作解释材料，不作为正式数值锚点。

## 当前阶段

路线 1 已形成三组核心实验。路线 2 仍未开展。

- SC25 三组对比：论文锚点、因果先兆、仅平滑 SSN；当前顶层结果以
  `XPR25-R1-SEQONLY-2026-12-09` 为准。
- SC24 三组重新训练：论文参数、因果参数、仅平滑 SSN；当前结果以
  `XPR24-R1-SMOOTH-2026-12-09` 为准。
- SC26 仅平滑 SSN：当前图只是方法演示，因中心 13 月平滑起报边界含未来
  观测，不得作为无泄漏实时预测。
- 不调用旧多任务分支的模型、配置、结果或实验身份。
- 模型启动前必须先通过因果与泄漏预检。
- 所有实验必须先在 `experiments/registry.csv` 登记，再建立独立运行目录。

唯一现役状态入口：
`docs/PROJECT_STATUS_2026-12-09.md`。

## 数据源

只读源数据：

```text
/output/data-aa/1867_today.csv
/output/data-aa/aa_data.txt
/output/BASE-2026-11-M-P132/PatchTST_supervised/dataset/SILSO/SN_m_tot_V2.0_through_2026-10.txt
/output/BASE-2026-11-M-P132/PatchTST_supervised/dataset/SILSO/SN_ms_tot_V2.0_source_through_2026-10.txt
```

- `1867_today.csv` 使用 `GB18030` 编码。
- `aa_data.txt` 是 ISGI 三小时 aa 原始记录。
- 不在源目录内生成、覆盖或重命名文件。

## 三层数据规则

所有周期特征必须标注来源层级：

1. `paper_anchor`：正式论文表中直接给出的数值，用于精确复现。
2. `recomputed`：从 `data-aa` 原始序列自行计算的数值，用于开放数据复算。
3. `derived`：由前两层数据进一步生成的曲线、标签和模型输入。

禁止把 `paper_anchor` 和 `recomputed` 混成一列且不标来源。

## 目录约定

```text
data/          构建后的 CSV 数据
scripts/       数据构建、审计和后续实验脚本
results/       数值结果、预测曲线和模型产物
docs/          协议、报告和讨论记录
experiments/   实验登记、冻结配置、运行日志和产物索引
reports/       LaTeX / Markdown 正式报告
```

- 原始文件不复制进仓库，只记录路径与 SHA256。
- 生成文件使用 `YYYY-MM-DD` 或数据覆盖区间命名。
- 临时检查放 `/tmp`，实验证据不得只留在 `/tmp`。
- 中间文件只保留可重新生成的派生物；不手工修改生成 CSV。
- 已完成的实验运行目录不得覆盖；修正实验使用新的 run id 或新的实验 id。
- 代码、配置、数据、随机种子、命令和日志必须进入运行档案，不能只留在终端。

## PatchTST 当前权威实验

```text
SC25 顶层对比       XPR25-R1-SEQONLY-2026-12-09
SC25 因果组件       XPR25-R1-RAMASWAMY-2026-12-09
SC24 回测           XPR24-R1-SMOOTH-2026-12-09
SC26 方法演示       XPR26-R1-SMOOTH-2026-12-09
```

`XPR25-R1-2026-12-09` 和 `XPR25-R1-REFLECT-2026-12-09` 是已被替代的
错误诊断实验，不得作为现役 SC25 结果。

## 特征口径

正式论文核心前兆量：

```text
RI_max(n-1)    上一周期高斯平滑峰值
RI_min(n)      待预测周期起始谷值
skewness(n-1)  上一周期完整轮廓偏度
aa_max(n-1)    上一周期最后四年内地磁 aa 的最大值
```

2022 正式稿的 `S1/S2` 是双对数正态轮廓梯度参数，不是月序列线性回归斜率。
正式稿只用 `aa_max`，不使用 `aa_min`。

## 因果边界

- `RI_min(n)`、完整周期 `skewness(n-1)` 和最后一个四年的 `aa_max(n-1)`
  在目标周期开始前未必可得。
- 任何“直接替换现有修正特征”的实验必须另建因果版本，不能把事后量伪装成
  起报时刻已知量。
- 正式论文原方法复现和可用于实时起报的改编必须分开报告。
- 带先兆条件的 SC25 模型使用原始 `ssn_raw`；仅序列 SC25 模型使用截至
  起报点的中心 Gaussian 反射边界序列。
- 源文件中的 `ssn_gaussian` 是全序列中心平滑标签，不得直接作为 SC25
  起报输入。
- 任何中心平滑输入都要核对平滑窗口末端是否晚于起报点。
- 训练和目标归一化只能拟合训练段；不得使用 SC25 未来段估计任何统计量。
- `2019-11` 之后的 SC25 实测数据属于封存评价集，只能用于输出锁定后的评价。

## 验证规则

构建数据后至少检查：

1. 日期连续、无重复月份；
2. Gaussian 峰谷标志与论文周期边界一致；
3. 论文 `RI_max/RI_min` 与派生数据逐周期比较；
4. `aa_data.txt` 覆盖每个四年前兆窗口；
5. 所有输入文件和输出文件记录 SHA256；
6. 审计结论分为 `PASS`、`WARN`、`FAIL`，不得用“基本一致”代替阈值。
7. PatchTST 启动前必须运行泄漏预检，并确认所有模型输入日期不晚于起报时刻。
8. 运行前后都要记录代码、配置和输入数据的 SHA256。

## 正式稿内部不一致

2022 正式稿表 5 的 `S2` 回归式按论文给出的系数和 SC25 输入直接复算，
不能得到表 6 的 `S2=0.331`。该问题必须保留在审计记录中，不得静默修正公式。

忠实原文的复现口径：

```text
历史周期形状参数 -> 表 2
SC24 形状参数    -> 表 4
SC25 形状参数    -> 表 6
```

表 5 只记录为论文公式。若公式复算值和表 2/4/6 冲突，以已发表的
表 2/4/6 作为模型标签，不自行反推或篡改原文结果。

## 停止条件

- 源数据路径或编码不符：停止。
- 出现重复月份、周期错位或峰谷标志缺失：停止。
- 论文锚点与原始数据出现结构性偏移：停止并报告。
- 未经景修核对：不得启动 PatchTST 训练。
- 因果或泄漏预检不是 `PASS`：停止。
- 运行配置、随机种子或数据来源无法复核：停止。
