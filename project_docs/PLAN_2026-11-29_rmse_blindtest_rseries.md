# 后续比较计划：RMSE、严格盲测与 R 系列融合

> 日期：2026-11-29  
> 状态：计划，尚未执行全部比较  
> 目标：把“效果更好”从局部经验判断升级为可复核、可解释的证据

## 1. 总目标

最终需要同时回答三个问题：

1. 在完全相同的数据和预测设定下，候选模型是否优于气候中位数、PR24 base 和已有 R 系列？
2. 改善是整段曲线的改善，还是只发生在峰区；RMSE 是否显示大误差风险下降？
3. 换成严格历史盲测后，结论是否仍成立？

## 2. RMSE 统一补算

### 2.1 公式和用途

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2}
\]

RMSE 与 SSN 同单位，对大误差的惩罚比 MAE 更重。它不是显著性检验，应与 MAE、bias、R²、峰时/峰幅误差一起报告。

### 2.2 必须计算的候选

- 气候中位数；
- PR24 curve-only base；
- V0 linear all4；
- V3 MLP-256 all4；
- Stage 1 event-only；
- R1A Oracle peak correction；
- R1B Ridge/RF predicted peak correction；
- V1-B learned gate；
- Stage 2 analytic event-conditioned correction；
- Stage 2 learned residual；
- V5 selective deployment。

PR132 单独成表，不与 PR24 混合。

### 2.3 必须计算的误差范围

- 完整预测区间 RMSE；
- 峰区 ±3/±6 月 RMSE；
- 谷区 ±3/±6 月 RMSE；
- 分 lead/horizon RMSE；
- 每个周期分别计算，不能只报五 seed 总计；
- 最差周期和最差 seed。

### 2.4 输出表

主表至少包含：

```text
track, target, split, candidate, data_version, origin, horizon,
n_windows, MAE, RMSE, bias, R2,
peak_amplitude_error, peak_time_error,
trough_amplitude_error, trough_time_error
```

另出逐周期表、逐 seed 表和分 lead 表。

## 3. 与文献数值比较的规则

文献数值不能直接拼成一个排行榜。必须标注：

- 数据版本：raw 月均、官方 13m 或自建平滑；
- 预测目标：逐月曲线、峰幅、峰时或整周期形状；
- forecast origin；
- horizon；
- 验证方式：拟合、postcast、跨周期盲测；
- 指标：MAE、RMSE、MATL、峰幅误差等；
- 样本周期。

文献比较分两张表：

### 3.1 同协议比较

只放入数据、origin、horizon 和指标真正一致的方法。可以进行排名。

### 3.2 文献背景比较

不同协议的数字只列入口径和适用条件，不直接宣称谁超过谁。最强的证据不是引用别人论文里的 RMSE，而是在本项目协议下复现一个公开方法。

优先复现顺序：

1. 气候中位数；
2. 低参数周期模型；
3. W0-Ridge / W0-RF；
4. DTW analog；
5. N-BEATS 或代表性 LSTM/TCN 基线；
6. 物理前兆（数据端点允许时）。

## 4. 严格跨周期盲测

现有时序 chrono 已避免训练使用目标周期，但仍使用后来整理的数据版本，属于“固定版本历史伪实时验证”。下一阶段补更强的审计。

### 4.1 必须固定的内容

- 数据文件及 SHA-256；
- 数据截止日期；
- 训练、inner-val、outer-test 边界；
- scaler 拟合范围；
- event label 构造范围；
- 模型超参数；
- 随机种子；
- 预测冻结时间。

### 4.2 每次盲测流程

```text
选择目标周期
→ 只加载 origin 以前的数据
→ 在训练段拟合 scaler
→ 只用训练段和 inner-val 训练/选模
→ 冻结模型和预测
→ 与目标周期真值比较
→ 记录完整曲线、峰谷和分 horizon 误差
```

至少覆盖 SC21、SC22、SC24。所有 seed 必须使用相同数据边界。

### 4.3 平滑数据边界

raw 和 13m 分开：

- raw 只使用 origin 前已观测月；
- 官方 13m 中心平滑值必须截至其实际可用发布端点；
- 若在完整历史+预测曲线上事后平滑，只能作为条件曲线，并明确说明；
- 不允许把目标周期的未来观测用于平滑输入。

### 4.4 限制

如果无法取得历史 vintage 数据，只能写“固定最终数据版本上的时间顺序盲测”，不能写“完全等同当年实时预报”。

## 5. R 系列纳入比较矩阵

R 系列不是旁支，而是峰区修正的直接前序证据。

### 5.1 三类 R 证据

| 方法 | 输入 | 性质 | 用途 |
|---|---|---|---|
| R1A Oracle | 真实峰幅/峰时 | 不可部署上界 | 估计峰区可修正空间 |
| R1B Ridge/RF | 预测峰幅 | 可部署候选 | 检验周期上下文峰幅信息 |
| V1-B/V5 gate | R1A/R1B + 条件特征 | post-hoc/选择性部署 | 判断何时启用修正 |

### 5.2 必须统一的对照

```text
PR24 base
PR24 + R1A Oracle
PR24 + R1B Ridge
PR24 + R1B RF
Stage1 predicted events + local correction
Stage1 events + R1B amplitude
Stage1 events + R1B amplitude + selective gate
Stage2 learned residual
```

所有候选使用相同 target、seed、origin 和 evaluation method。

### 5.3 周期差异必须保留

R1B 峰幅误差在 SC21/22/24 差异很大，禁止用平均值掩盖单周期崩坏。至少报告：

- 逐周期峰幅误差；
- 逐周期峰时变化；
- 种子胜出数；
- 最差周期；
- 修正启用率；
- 修正后主峰/谷值退化率。

## 6. “先预测曲线，再修峰”是否允许

允许，但要区分三种情况。

### 情况 A：可部署的后处理

```text
历史观测 → PR24 曲线
历史观测 → 预测峰时/峰幅
预测峰 + 预测曲线 → 局部修正
```

峰时和峰幅都在 forecast origin 前可得到，因此可部署。

### 情况 B：事件先行的两步走

```text
历史观测 → 先预测峰时/峰幅/谷时/谷幅
预测事件 → 曲线生成或残差修正
```

这属于当前两步走路线，同样可部署。

### 情况 C：Oracle 修正

```text
历史观测 → PR24 曲线
目标周期真实峰时/峰幅 → 修正
```

真实峰在起报时未知，因此只能作为上界，不能作为模型。

## 7. 最终可支持的结论格式

只有以下条件满足后，才能写“更好”：

1. 同数据、同 origin、同 horizon；
2. 同时报告 MAE 和 RMSE；
3. 主曲线和峰谷保护指标不矛盾；
4. 多数目标周期和 seed 同向；
5. 最差周期没有灾难性退化；
6. 严格盲测仍成立；
7. 与至少一个已有外部方法或公开基线比较。

推荐最终表述：

> 在固定数据版本、相同 forecast origin 和 horizon 下，候选模型相对指定基线同时改善了 RMSE、峰区误差和跨周期稳定性；未比较的数据口径不作为排名依据。

## 8. 执行顺序

1. 补算所有候选 RMSE；
2. 统一 R1A/R1B/Stage1/Stage2 的逐周期表；
3. 复现最低限度的公开基线；
4. 运行固定快照严格盲测；
5. 生成主表、逐周期表、RMSE/MAE 图和误差传播图；
6. 最后再写“效果更好”的论文表述。
