# 太阳黑子周期预测中如何证明“效果更好”：证据边界与论文材料

> 日期：2026-11-29  
> 性质：定向文献调研、现有证据审计与论文材料清单  
> 读者：论文/毕业论文审稿人及项目作者  
> 结论强度：只使用已核验文献的题目、摘要和本项目已有审计结果；未读全文的论文不写具体实现细节

## 摘要

太阳周期预测文献并不存在一套可以直接横向拼接的统一排行榜。不同研究分别预测峰幅、峰时或整条曲线，使用的数据包括 raw 月均和 13 个月平滑值，起报阶段从小期前、峰后到任意历史窗口，验证方式也从全序列拟合、单周期留出到多周期滚动预测不等。因此，本项目要证明“效果更好”，必须先证明比较是公平的：相同数据版本、相同 forecast origin、相同 horizon、相同目标定义和相同评价指标。现有结果已经支持一个有限但真实的判断：事件监督能够明显优于训练折内的气候中位数，V3 MLP-256 在 raw 内层门槛上改善了峰时、谷时和峰幅；但尚未证明在相同盲测条件下超过物理前兆、DTW analog 或低参数周期模型。未来 168 月曲线目前只能作为条件情景，不能在没有真值时称为“更准确”。

## 1. 研究问题

RQ1：太阳周期预测论文通常如何定义数据、起报点、预测期和评价指标？哪些数字可以比较，哪些不能？

RQ2：本项目 V0–V3、峰值修正和两步走事件模型目前能够支持哪一级“改善”表述？

RQ3：要把“我们的方法更好”写成可审稿的证据，最少还需要哪些基线、消融、统计检验和图表？

## 2. 检索方法

检索日期为 2026-11-29。使用 OpenAlex、Crossref 和 arXiv API，按五个视角检索：

1. 太阳周期预测综述与物理解释；
2. LSTM、TCN、N-BEATS、Informer 等数据驱动预测；
3. 峰幅、峰时、周期长度和极区场前兆；
4. raw 月均与 13 个月平滑数据口径；
5. 时间序列预测评价、rolling-origin 验证和多任务学习机制。

纳入与本项目直接相关的综述、代表性预测模型和评价方法论文。只使用能够由 Crossref、OpenAlex 或 arXiv 核验的文献。对于只有题录、没有摘要或全文证据的论文，不据此写具体性能结论。最终形成 20 篇核验文献的定向语料。

| 证据类型 | 在本项目中的用途 | 不能推出什么 |
|---|---|---|
| 物理/预测综述 | 确定前兆、外推和模型方法的边界 | 不能替代同数据的定量比较 |
| 跨周期盲测 | 最接近真实预测能力 | 历史周期结果仍未必外推到 2026 端点 |
| 固定快照未来情景 | 展示后续极小期和峰的条件分布 | 没有真值时不能计算 accuracy |
| 单周期拟合或后报 | 检查表示能力 | 不能写成泛化性能 |
| 本项目消融与五 seed | 支持机制和稳定性判断 | 未经外部基线不能写成文献领先 |

## 3. 分类框架

文献按三个正交问题组织：

| 维度 | 分支 A | 分支 B | 对本项目的含义 |
|---|---|---|---|
| 预测目标 | 峰幅/峰时/周期长度 | 整条周期曲线 | 曲线 MAE、峰幅误差、峰时误差必须分栏 |
| 方法信息来源 | 物理前兆/发电机模型 | 纯时间序列/机器学习 | 只有同起点、同信息集才能比 |
| 验证设计 | 拟合或单周期后报 | 时间顺序/跨周期盲测 | 盲测结果优先于拟合误差 |

评价方法不单独作为模型分支，而作为贯穿三个维度的约束：所有主张都必须说明数据版本、origin、horizon 和指标。

## 4. 预测目标不同，数字不可直接横比

综述性研究把太阳周期预测分为前兆、外推和物理模型三类；Petrovay 指出，在前几个周期的整体表现中，前兆方法优于外推方法，极区场前兆是少数持续落在合理范围内的方案 [1]。Bhowmik 等进一步把数据驱动和物理模型放在同一综述中，认为成功方案总体支持 Babcock–Leighton 发电机和磁通量输运框架 [3]。这说明纯时间序列模型的合理挑战对象不是“所有物理模型”，而首先是同信息集下的气候学、低参数外推和 analog。

具体模型论文的目标也不一致。Wang 等用 LSTM 预测 13 个月平滑 SSN，同时报告单步 RMSE 和多步峰幅相对误差 [5]；Su 等用 N-BEATS 报告整段曲线 RMSE 与“平均绝对时间滞后” MATL [7]；Zhao 等的 TCN 论文报告 13 个月平滑序列的逐月拟合 MAE/RMSE，再给出 Cycle 25 峰幅和峰时 [8]；Dang 等则用月均 SSN 比较传统模型、深度模型和集成模型，报告 RMSE/MAE 以及未来周期峰幅 [9]。这些结果分别衡量逐月幅度、横轴时间偏移、峰幅和曲线整体，不能把其中一个数字直接当成另一个数字的对照组。

尤其要警惕拟合误差和盲预测误差混用。Zhao 等摘要中的 `MAE=1.74、RMSE=2.34` 是 13 个月平滑序列的拟合误差，不能拿来和本项目十年外推的 MAE 直接比较 [8]；Soman 和 Sabarinath 则明确在冻结数据和跨 Cycle 20–24 的验证上报告 RMSE，并给出 Cycle 25/26 的条件外推 [10]。前者说明模型能贴合序列，后者才更接近本项目需要的跨周期盲测证据。

## 5. 数据口径和起报点决定比较是否公平

13 个月中心平滑是太阳周期极值和曲线论文的常见口径，Wang 等、Su 等的模型都直接使用 SILSO 13 个月平滑月值 [5,7]；另一部分研究使用 raw 月均，且它的可观测端点比中心平滑序列晚约六个月 [9,13]。因此 raw 与 13m 不是同一预测任务：raw 回答单月最高活动强度，13m 回答周期尺度平滑强度。把两条轨道的 MAE 平均或拿其中一条轨道挑选更有利的周期，都会破坏口径一致性。

起报阶段也比模型名称更重要。Petrovay 的综述把“下一峰幅度和可选峰时”限定为周期开始后不久的预测问题 [1]；Kumar 等说明极区场与下一周期峰幅的关系在极向场反转后逐步增强，并给出 Cycle 25 的早期约束 [20]；Pesnell 对 Cycle 24 的复盘同样强调长期预测仍高度依赖前兆 [21]。本项目当前 raw 起点为 2026-10、13m 起点为 2026-04，SC25 主峰已经过去，但离下一极小期仍有时距。这个起报阶段既不是“极小期极区场前兆”，也不是“SC26 上升相增长率”阶段，所以不能把不同阶段文献的最佳结果当成同场竞争。

## 6. 评价方法要求多指标和盲测

时间序列评价研究反复说明，单一 MAE/RMSE 不足以支持广泛结论。Hewamalage 等指出，机器学习论文常见的数据切分、误差计算和统计检验错误会产生虚假的“竞争性”结果 [15]；Liemohn 等以空间物理为例指出，应同时报告精度、偏差、离散性、关联和极值表现，并用 reference model 计算 skill [16]；Tashman 系统讨论了 out-of-sample 预测评价和 rolling-origin 设计 [14]。对本项目而言，最低证据组合应是：

```text
整段曲线：MAE、RMSE、bias、R²
峰幅：绝对误差、相对误差、逐周期误差
峰时/谷时：月误差、±6/12 月命中率、平均绝对时间滞后
长时距：1–24、25–60、61–132、133–168 月的分 horizon 误差
稳定性：五 seed 均值、标准差、最差周期
技能：相对气候中位数和曲线-only PatchTST 的 skill score
```

`R²` 可以补充但不能代替 MAE 和事件误差；MAE 小也可能峰时错得很远。相反，峰时命中也不能掩盖整条曲线退化。评价必须预先规定主指标、保护指标和失败门槛，避免看到结果后挑一个最好看的指标。

## 7. 多任务和事件监督目前能支持什么

多任务学习通过共享表示利用相关任务信息，但不同任务可能互相冲突 [19]。Gradient Surgery/PCGrad 针对负点积的任务梯度做投影，以减轻冲突 [18]。这为“曲线头 + 峰幅/峰时/谷时/周期长度头”提供了机制依据，但不保证每个任务都改善；本项目 PCGrad 的结果正好显示峰时、谷时、峰幅改善，而周期长度恶化，属于条件性收益而非全面胜出。

PatchTST 的贡献是把长历史切成 patch 并采用 channel-independent 表示，在通用长期预测基准上提高效率与精度 [17]。但通用 benchmark 的成功不自动迁移到只有约 24 个完整太阳周期的任务。对本项目而言，PatchTST 是共享主干，研究问题却是“共享主干是否因事件监督而获得跨周期泛化”，必须用消融回答。

## 8. 本项目现有证据

### 8.1 数据和验证基础设施

已经具备：

- raw 与 13m 两套独立数据、scaler、标签和评价；
- 五 seed、CV5 和 SC21/22/24 时间顺序留出；
- 168 月 recursive block24、`clip0` 的真实未来预测协议；
- 配置、数据哈希、结果目录、图和审计脚本；
- 峰幅、峰时、谷幅、谷时、周期长度的单位分离；
- 失败结果和 post-hoc/exploratory 标签留痕。

这部分已经达到“可复核实验”的门槛，但还不是“相对文献领先”的证据。

### 8.2 事件监督

两步走 Stage 1 的五 seed CV5 已完成。相对每个训练折的气候中位数：

| 轨道 | 任务 | 模型平均 MAE | 中位数平均 MAE | 平均变化 | 五 seed 区间 |
|---|---|---:|---:|---:|---:|
| raw | 峰幅 | 57.71 | 79.63 | -21.47% | -24.31% 至 -18.09% |
| raw | 峰时 | 26.07 月 | 35.04 月 | -26.09% | -28.59% 至 -23.16% |
| raw | 谷时 | 21.12 月 | 34.12 月 | -38.55% | -40.02% 至 -37.24% |
| raw | 谷幅 | 7.92 | 7.52 | **+6.26%** | +1.01% 至 +11.33% |
| 13m | 峰幅 | 47.65 | 55.75 | -13.47% | -16.33% 至 -9.67% |
| 13m | 峰时 | 25.80 月 | 34.89 月 | -26.62% | -30.00% 至 -23.66% |
| 13m | 谷时 | 20.57 月 | 34.17 月 | -40.30% | -42.63% 至 -38.34% |
| 13m | 谷幅 | 5.54 | 5.51 | **+2.70%** | -2.31% 至 +6.68% |

可以支持的表述是：事件头相对无信息的气候中位数具有明显技能，峰时和谷时方向在五 seed 上一致。不能支持的表述是：这些误差已经优于文献中的极区场前兆、DTW analog 或周期级 RF，因为尚未在相同 origin、目标周期和样本覆盖上比较。

SC21/22/24 chrono `30/30` 已完成。相对同一时间顺序盲测中的 V0 all4 事件头，Stage 1 的峰时 MAE 在 raw/13m 上分别改善 `28.04%/14.98%`，谷时分别改善 `34.98%/21.85%`；峰幅则分别变差 `2.83%` 和 `19.06%`。这进一步把正面结论限定为“事件时间”，而不是“所有事件都更准”。

### 8.3 V3 MLP-256 多任务

seed2021、fold1–4 的内层筛选显示：

| 轨道 | Full | Block24 | 峰时 | 谷时 | 峰幅 | 周期长度 | 预登记门 |
|---|---:|---:|---:|---:|---:|---:|---|
| raw | +0.567% | +0.022% | -3.769% | -12.606% | -1.349% | +3.944% | 通过 |
| 13m | -1.485% | -0.374% | -4.421% | -18.327% | +0.130% | +10.912% | 未通过 |

五 seed 后 raw 的 CV5 Full/Block24 相对 curve-only base 仍分别恶化约 `0.68%/1.47%`；13m 相对 base 约改善 `0.16%/1.31%`，但对 V0 linear all4 仍变差。因此 V3 的现有证据支持“事件头和部分时间顺序盲测有候选价值”，不支持“主曲线稳定超过曲线-only PatchTST”。

### 8.4 曲线结构修正

V1-B、R1A/R1B 和选择性部署已证明局部峰区存在可修正空间，也能产生明显改善的个别周期和曲线图。但 V1-B 是 post-hoc learned gate，依赖 R1B forecast-origin 审计，且只有三个目标周期；V5 的启用率仅 `15.83%`。这些结果适合写成“机制证据”和“条件部署”，不能写成端到端模型的全面胜出。

### 8.5 真实未来预测

raw/13m 的 V3 MLP-256 全历史重训和 168 月真实未来预测正在运行。即使完成，SC26 真值尚未出现，因此只能报告：

```text
固定 origin 下的条件情景
五 seed 中位轨迹和训练随机性范围
预测峰/谷的中位日期与幅度
```

不能报告未来预测 MAE、命中率或“比另一条未来曲线更准确”。未来曲线是否改善，只能用已经揭晓的历史周期盲测来支撑。

## 9. “效果更好”的四级证据阶梯

| 等级 | 可以说什么 | 当前状态 |
|---|---|---|
| L0：模型内部 | 某 seed/fold 的 MAE 下降 | 有，但不能当主结论 |
| L1：本项目基线 | 同数据、同 origin、同指标下优于曲线-only/base 或气候中位数 | 部分有；事件监督较强，主曲线不稳定 |
| L2：严格跨周期 | SC21/22/24 全部或多数同向，五 seed 一致，有统计和失败边界 | Stage 1 chrono 正在补齐；V 系列多数混合 |
| L3：相对文献方法 | 与低参数模型、RF/Ridge、DTW analog、物理前兆在同一协议下比较 | 尚未完成 |
| L4：未来端点 | SC25 谷、SC26 峰的未来真值揭晓后评分 | 当前不可得 |

推荐把论文贡献写成 L1–L2 的方法与机制，而不是未经比较的 L3/L4“最先进”。

## 10. 最低可审稿材料包

### 10.1 结果表

1. 主表：每 track 一行一个方法，列包括 MAE、RMSE、bias、R²、峰幅误差、峰时误差、谷时误差、周期长度误差；
2. 逐周期表：SC21、SC22、SC24 分别为一行，并保留最差周期；
3. 五 seed 表：mean、std、方向一致的 seed 数；
4. 消融表：curve-only、四辅助头 linear、四辅助头 MLP-256、Stage 1 event-only、Stage 2 曲线生成；
5. 外部基线表：气候中位数、低参数周期模型、RF/Ridge、DTW analog，若数据允许再加物理前兆。

### 10.2 图

1. 历史周期观测、base/优化五 seed 中位和 seed 范围；
2. 峰幅误差和峰时误差的逐周期点图或 dumbbell 图；
3. 随 lead time 变化的 MAE 曲线；
4. 目标周期 × 指标的热图；
5. 消融柱图必须同时显示曲线主指标和事件保护指标；
6. 未来 168 月情景图必须明确写“conditional scenario”，不画不存在的真值。

### 10.3 统计和稳定性

1. 对同 seed、同周期、同 horizon 的配对误差做方向统计；
2. 只报告均值不够，还要报告最差周期和 seed 间方差；
3. 使用 bootstrap 时按周期或连续时间块重采样，不能逐月独立重采样来虚增样本量；
4. 预登记主指标与保护指标，避免事后挑选；
5. “显著”一词只在完成检验后使用，否则写“改善”“同向”“不一致”。

### 10.4 可复现材料

- 固定数据快照和 SHA-256；
- forecast origin 表；
- 训练/验证/测试切分文件；
- 完整 config；
- checkpoint；
- 五 seed 原始输出；
- 审计 JSON；
- 每个失败批次的纠错记录。

## 11. 建议的论文表述

可以写：

> 在同一 forecast-origin 协议和五 seed 下，事件辅助监督将峰时 MAE 相比训练折气候中位数降低 X%，并在 raw/13m 两条数据轨道上方向一致；但该结果尚不能外推到物理前兆模型。

也可以写：

> V3 MLP-256 在 raw 内层筛选中满足预设曲线与事件保护门槛，但五 seed CV5 主曲线未超过 curve-only 基线；13m 的主要收益伴随周期长度误差增加。因此我们将其定位为条件性机制证据。

不应写：

> 我们的模型全面优于现有太阳周期预测方法。

不应写：

> 未来曲线显示模型预测更准确。

更准确的版本是：

> 在固定起点下，模型给出以某日期和峰值为中位的条件情景；其历史准确性由 SC21–24 盲测结果约束，未来真值尚未揭晓。

## 12. 当前最值得补的实验

优先级从高到低：

1. 完成 Stage 1 的 SC21/22/24 chrono，并汇总五 seed；
2. 在相同 origin、相同数据和相同目标上运行气候中位数、低参数周期模型、W0-RF/Ridge；
3. 复现或获取 DTW analog 的同协议结果；
4. 做 curve-only 与 event-only 的同主干、同参数量消融；
5. 评估 Stage 2 使用“预测事件”而不是 oracle 事件时的误差传播；
6. 为未来峰谷给出 bootstrap 或历史 analog 区间，并检查覆盖率；
7. 补逐周期和分 horizon 图，避免整段平均掩盖峰谷失败；
8. 最后再讨论是否申请物理前兆比较，因为数据端点和 origin 必须严格一致。

## 13. 结论

RQ1：太阳周期论文没有统一可拼接的排行榜。主要差异来自预测目标、raw/13m 口径、起报阶段、horizon、验证切分和指标，尤其不能把曲线拟合 RMSE 与峰幅或峰时误差混比。

RQ2：本项目已有可复核的数据切分、五 seed、跨周期留出、事件监督和完整审计。现有最强证据是事件头明显优于气候中位数，以及 V3 在 raw 上改善峰时、谷时、峰幅；主曲线稳定胜出、13m 周期长度和未来端点准确性仍未成立。

RQ3：要把“效果更好”写成审稿人接受的结论，必须补齐同协议外部基线、curve-only/四头/两步走消融、逐周期和分 horizon 结果、统计不确定性、校准区间和失败边界。现在可以写“条件性机制改善”，还不能写“相对文献全面更优”。

## 参考文献

[1] K. Petrovay, "Solar cycle prediction," Living Reviews in Solar Physics, 2020.  
[2] D. Nandy, "Progress in Solar Cycle Predictions: Sunspot Cycles 24–25 in Perspective," Solar Physics, 2021.  
[3] P. Bhowmik, J. Jiang, L. Upton, A. Lemerle, and D. Nandy, "Physical Models for Solar Cycle Predictions," Space Science Reviews, 2023.  
[4] B. B. Karak, "Solar cycle prediction: challenges, progress, and future perspectives," Reviews of Modern Plasma Physics, 2026.  
[5] Q.-J. Wang, J.-C. Li, and L.-Q. Guo, "Solar cycle prediction using a long short-term memory deep learning model," Research in Astronomy and Astrophysics, 2021.  
[6] A. Prasad, S. Roy, and A. Sarkar, "Prediction of solar cycle 25 using deep learning based long short-term memory forecasting technique," Advances in Space Research, 2021.  
[7] X. Su, B. Liang, S. Feng, W. Dai, and Y. Yang, "Solar Cycle 25 Prediction Using N-BEATS," The Astrophysical Journal, 2023.  
[8] C. Zhao et al., "Solar Cycle Prediction Using TCN Deep Learning Model with One-Step Pattern," arXiv:2503.00806, 2025.  
[9] Y. Dang, Z. Chen, H. Li, and H. Shu, "A Comparative Study of Non-deep Learning, Deep Learning, and Ensemble Learning Methods for Sunspot Number Prediction," Applied Artificial Intelligence, 2022.  
[10] V. Soman and A. Sabarinath, "Analog-Based Forecasting of Solar Cycles Using Dynamic Time Warping and Residual Bootstrapping: Real-Time Application to Cycle 25," Solar Physics, 2026.  
[11] K. Gerçeker, A. Kılçık, A. Özgüç, and V. B. Yurchyshyn, "Simplex Projection Predictions of the Remainder of Solar Cycle 25 and the Next Solar Cycle 26 Based on the Monthly Mean Sunspot Numbers," Solar Physics, 2025.  
[12] J. Cao, T. Xu, L. Deng, and X. Zhou, "An Improved Prediction of Solar Cycles 25 and 26 Using the Informer Model: Gnevyshev Peaks and North–South Asymmetry," The Astrophysical Journal, 2024.  
[13] F. Clette and L. Lefèvre, "The New Sunspot Number: Assembling All Corrections," Solar Physics, 2016.  
[14] L. J. Tashman, "Out-of-sample tests of forecasting accuracy: an analysis and review," International Journal of Forecasting, 2000.  
[15] H. Hewamalage, K. Ackermann, and C. Bergmeir, "Forecast evaluation for data scientists: common pitfalls and best practices," Data Mining and Knowledge Discovery, 2022.  
[16] M. W. Liemohn et al., "RMSE is not enough: Guidelines to robust data-model comparisons for magnetospheric physics," Journal of Atmospheric and Solar-Terrestrial Physics, 2021.  
[17] Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers," ICLR, 2023.  
[18] T. Yu et al., "Gradient Surgery for Multi-Task Learning," NeurIPS, 2020.  
[19] Y. Zhang and Q. Yang, "A Survey on Multi-Task Learning," IEEE Transactions on Knowledge and Data Engineering, 2021.  
[20] P. Kumar, A. Biswas, and B. B. Karak, "Physical link of polar field buildup with the Waldmeier effect broadens the scope of early solar cycle prediction," MNRAS Letters, 2022.  
[21] W. D. Pesnell, "Lessons learned from predictions of Solar Cycle 24," Journal of Space Weather and Space Climate, 2020.
