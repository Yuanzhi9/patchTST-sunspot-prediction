# PR24/PR132 多任务辅助头 V2 方案

> 日期：2026-11-28
> 状态：V0–V5 均已完成审计验证，包括 V1-A/V1-B、V2 全量、V3 拓扑与
> 梯度权重、V4 PR132 全量和 V5 选择性部署；主配置未选择
> 依据：`EXPERIMENT_B26M-PR24-MULTITASK_2026-11-27.md`、
> `EXPERIMENT_B26M-PR24-MULTITASK-FUTURE_2026-11-27.md`

## 1. 当前结论

原四头方案已经完成了第一轮实现和一部分验证，但还没有做彻底。

已完成的“做了”：

- 24 月曲线头；
- 峰幅辅助头；
- 到下一主峰的时间辅助头；
- 到下一谷的时间辅助头；
- 固定权重和不确定度权重的联合损失；
- PR24 raw 五折五 seed；
- PR24 raw/13m 全历史真实预测；
- R1A H=12/24/36 与 R1B Ridge/RF 的未来峰值修正。

尚未完成或未验证透的部分：

| 项目 | 当前状态 | 缺口 |
|---|---|---|
| 周期长度头 | 未训练 | 数据中有标签，但模型没有输出和评价 |
| 13m 多任务历史盲测 | 未完成 | 只做了全历史未来预测，没有 CV5/chrono |
| PR132 四头版 | 未启动 | 没有 132 月直接曲线和周期长度联合训练 |
| 辅助头结构 | 单层线性头 | 只有 mean-pooled SSN 表示，没有 head topology 消融 |
| 峰/谷与曲线一致性 | 未做 | 各头只共享主干，没有显式一致性约束 |
| 权重方法 | 部分完成 | 固定 0.03/0.1/0.3 和不确定度；没有 GradNorm/PCGrad 五 seed |
| 递归训练 | 未闭合 | 辅助损失仍主要来自 teacher-forced 24 月块 |
| 双峰/平顶 | 未进入主损失 | 13m 向下压平顶时 H12 已出现不可行 |
| 选择性部署 | 未实现 | 当前修正默认开启 |

## 2. 关键诊断

当前结果说明：

1. 峰时辅助监督有跨周期信号：SC20/21/24 的峰时误差 4.8/10.8/8.0 →
   4.4/8.4/6.8 月。
2. 峰幅辅助头本身弱：联合模型下一周期峰幅 MAE 约 59 SSN。
3. 单纯加辅助 loss 没有稳定改善曲线：CV5 Block24 26.461 → 26.797。
4. 但显式 R1B 峰幅 + R1A 局部修正后，曲线形状更像正常周期。
5. 13m 多任务中心峰 153.9 已高于 R1B 目标 127–140，说明“轮廓尺度”和
   “周期峰幅”仍然是两个未统一的对象。

因此 V2 的核心不是继续给辅助头加权重，而是让辅助头真正控制曲线生成。

## 3. 推荐主线

```text
SSN 历史 + 周期上下文
        ↓
PatchTST shared trunk
        ├─ 曲线残差头
        └─ 周期事件头
             A  : 下一主峰幅度
             Tp : 到下一主峰时间
             Tv : 到下一谷时间
             L  : 周期长度
        ↓
事件条件曲线生成器
  template = HWR/R1A(A, Tp, L, raw/13m)
  final = template + gated residual
        ↓
曲线与事件头互相约束
```

### 3.1 为什么不是只加一个 normalized shape head

直接把 24 月块除以峰幅会错误处理“不含峰”的窗口。V2 应先生成与当前预测
起点对应的周期模板，再让 PatchTST 学习模板无法表达的局部残差。这样：

- R1B 负责绝对峰幅；
- 周期头负责相位/长度；
- PatchTST 负责局部轮廓、肩部和不规则性；
- 残差有门控，上下文不足时可以退化为模板。

### 3.2 四个头都要保留，但职责改变

四头不再只是 loss 附加项：

- 峰幅头：输出模板尺度；
- 峰时头：输出模板峰位；
- 谷时头：输出周期切换位置；
- 周期长度头：控制完整周期模板跨度，主要用于 PR132；PR24 只使用其条件投影。

## 4. 分阶段实验

### V0：完整性修复

1. 增加 `cycle_length` 独立头；
2. raw 与 13m 分别做 CV5 + 实际目标周期 SC21/22/24 chrono；
3. 不改变曲线主干，只补齐缺口；
4. 评价周期长度头是否能超过训练折中位数，以及是否能改善条件轮廓。

不通过：保留为描述性输出，不接曲线生成。

执行结果（2026-11-28）：已完成 raw/13m 独立 CV5、以实际目标周期命名的
SC21/SC22/SC24 chrono 和 60 组 base/all4 审计。四辅助输出没有稳定改善曲线；
周期长度头未超过训练折中位数，按本条约束保留为描述性输出。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V0_2026-11-28.md`。

### V1：事件条件曲线生成

实现：

```text
R1B A + event heads (Tp, Tv)
        -> HWR/R1A template
PatchTST
        -> residual delta
final = template + gate * delta
```

对照：

- PR24 baseline；
- R1B/R1A 后处理；
- 模板 + 无残差；
- 模板 + 无门控残差；
- 模板 + 门控残差。

主要门槛：

- 主峰和谷时不能由残差任意改写；
- 曲线 MAE 不恶化 >5%；
- 2/3 周期峰幅、峰时方向一致；
- 五 seed 不能由单 seed 主导。

执行结果（2026-11-28）：V1-A 零训练筛选完成。60 条 base/all4 曲线、
3660 个模板/门控结果、80 个完整 width=24 候选中，0 个通过完整门槛。
13m 有曲线和峰幅改善线索，但峰时 0/3 target 改善；raw 最差 target
曲线退化超过 10%。因此不启动 V1-B 残差头训练。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V1A_2026-11-28.md`。

V1-B 使用 leave-one-target-cycle-out RandomForest 学习残差 gate：48 个组中
27 个优于 baseline，oracle gate 可改善 43 个组；但它是 post-hoc 门控，
且依赖尚待定性的 R1B forecast-origin。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V1B_2026-11-28.md`。

### V2：曲线—事件一致性

只在事件落在当前预测窗口内时启用：

```text
A_head ↔ differentiable_peak(curve)
Tp_head ↔ differentiable_peak_time(curve)
Tv_head ↔ differentiable_trough_time(curve)
```

不允许用 soft-argmax 替代所有时间头；soft-argmax 只作一致性项。多峰/平顶
使用宽峰区或分布标签，不能硬压到单点。

执行结果（2026-11-28）：raw、seed2021、fold1–4 完成 consistency weight
0.05/0.10 筛选。曲线 MAE 仅改善 0.05%–0.15%，峰幅和周期长度变差，
0/2 通过，已停止扩五 seed。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V2-SCREEN_2026-11-28.md`。

随后将 0.05 扩到 raw/13m 五 seed + chrono：CV5 两轨都只有 1/5 seed 的
Full 改善，chrono 仅 raw SC21 两项一致；不再扩展固定 consistency weight。
详见 `EXPERIMENT_B26M-PR24-MULTITASK-V2-FULL_2026-11-28.md`。

### V3：损失与权重

损失拆成：

```text
L = L_curve_full
  + λ_peak_region * L_peak_region
  + λ_trough_region * L_trough_region
  + λ_A * L_A
  + λ_Tp * L_Tp
  + λ_Tv * L_Tv
  + λ_L * L_L
  + λ_consistency * L_consistency
```

先固定统一尺度权重；再加：

- uncertainty weighting；
- GradNorm；
- PCGrad/梯度冲突消解。

每条都必须五 seed 和 chrono，不以外层测试调 λ。

#### V3 当前辅助头拓扑筛选门

raw、seed2021、fold1–4 的 MLP-128/256 筛选结果：

- MLP-128 淘汰：Full/Block24 分别退化 1.58%/1.12%，超过 1% 曲线门；
- MLP-256 暂留：Full/Block24 退化 0.57%/0.02%，峰时/谷时 MAE
  改善 3.77%/12.63%，峰幅改善 1.34%，周期长度退化 3.95%。

后续扩展必须同时满足：

1. Full 与 Block24 均不恶化超过 1%；
2. 峰时与谷时 MAE 各改善至少 2%；
3. 峰幅不恶化超过 2%；
4. 周期长度不恶化超过 5%；
5. 五 seed 后不能由单 seed 决定方向。

先做 13m、seed2021、fold1–4 的同门筛选；通过后再扩 raw/13m 五 seed
和 chrono。主配置仍不选择。

执行结果（2026-11-28）：MLP128 淘汰；MLP256 在 raw 通过预设门，
但 13m 的周期长度 MAE 恶化 10.91%，未通过。按“raw/13m 同时通过才扩展”
规则，不扩五 seed、不跑 chrono。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V3-TOPOLOGY_2026-11-28.md`。

景修随后要求把 MLP256 作为 exploratory candidate 跑完全量。五 seed CV5
相对 V0 linear all4 变差：raw Full/Block24 `+0.80%/+1.40%`，
13m `+0.63%/+0.32%`。chrono 有混合改善，但 13m SC24 recursive
恶化 7.52%。原预登记结论不变，主配置仍未选择。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V3-FULL_2026-11-28.md`。

梯度方法同时筛选：PCGrad 的 Full/Block24 为 `-0.24%/-0.90%`，
峰时/谷时/峰幅改善，但周期长度恶化 8.62%；GradNorm-style proxy
曲线变差且周期长度恶化 5.59%。两者均未通过。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V3-GRAD_2026-11-28.md`。

### V4：PR132 全量版

```text
曲线头：132 月
峰幅头
峰时头
谷时头
周期长度头
事件条件模板/残差
```

PR132 是完整周期形状和周期长度头的自然落点。raw 与 13m 分开训练，不合并评价。

执行结果（2026-11-28）：PR132 base/all4 在 raw/13m 五 seed CV5 和 chrono
全部完成。all4 的 Full 与 direct-cycle 在两轨均差于 base，只有 2/10
track-seed 配对改善；chrono 呈混合结果。主配置未选择。详见
`EXPERIMENT_B26M-PR24-MULTITASK-V4_2026-11-28.md`。

### V5：选择性部署

只有同时满足以下条件才启用模板/修正：

- R1B 峰幅处在训练支持范围；
- 峰区不是不可分双峰；
- 模板峰时不明显偏离曲线主峰；
- 内层验证曲线、峰区、谷区均不退化。

否则退回未条件化 PatchTST 曲线。

执行结果（2026-11-28）：用双峰稳定性、事件峰位、R1B 训练支持范围和
模板峰误差四项门完成 120 条选择性部署结果。只有 SC21 部分 seed 启用，
SC22/SC24 因 stable double 全部回退 baseline；启用率 15.83%，收益有限。
详见 `EXPERIMENT_B26M-PR24-MULTITASK-V5-SELECTIVE_2026-11-28.md`。

## 5. 评价矩阵

| 模型 | PR24 raw | PR24 13m | PR132 raw | PR132 13m |
|---|---:|---:|---:|---:|
| 曲线-only | 必须 | 必须 | 必须 | 必须 |
| 四头联合 | 必须 | 必须 | 必须 | 必须 |
| 事件条件模板 | 必须 | 必须 | 必须 | 必须 |
| 模板+残差 | 必须 | 必须 | 必须 | 必须 |
| 选择性部署 | 必须 | 必须 | 必须 | 必须 |

每个单元至少报告：曲线 MAE、峰幅、峰时、谷幅、谷时、周期长度、
五 seed 方向、递归与 observed-update 差异。

## 6. 技能评审

- 类型：New Setting，不是 Novel Method。
- 故事：四个周期事件头从辅助 loss 升级为曲线生成条件，检验小样本太阳周期
  预测中“事件分解 + 轮廓残差”是否优于单曲线 MSE。
- 主要致命风险：
  1. 多任务辅助头已有大量通用工作；必须把贡献落在太阳周期事件定义、
     raw/13m 双轨和递归盲测，而不是“用了多任务”。
  2. 范围容易膨胀；必须按 V0–V5 分阶段，禁止一次改完。
- 当前判断：Accept with Revisions，worth pursuing，pending V0/V1 的
  validation experiment。

## 7. 文献依据

1. Jawed et al., “Multi-step Forecasting via Multi-task Learning,” 2019：
   主任务与辅助序列的多任务加权可以改善时序预测。
2. Jawed and Schmidt-Thieme, “Auxiliary Quantile Forecasting with Linear
   Networks,” 2022：辅助分位数任务可改善主任务的确定性预测。
3. Hari et al., “Asymmetric Peak-Aware Loss for Peak-Critical Time Series
   Forecasting,” 2026：峰区加权能改善峰值指标，但要接受整体误差权衡。
4. Liu et al., “Loss-Balanced Task Weighting to Reduce Negative Transfer
   in Multi-Task Learning,” 2019：平均改善不代表每个任务都改善。
5. Yu et al., “Gradient Surgery for Multi-Task Learning,” 2020：
   任务梯度冲突需要显式处理。
6. Oreshkin et al., “N-BEATS,” 2020：低维 basis + 残差是可解释时序建模的
   成熟路线。

截至本次检索，没有找到直接把太阳周期四事件头用于 PR24/PR132 条件轮廓的
重叠工作。结论只能表述为“未检索到直接重叠工作”，不能宣称首次。

## 8. 首批执行顺序

```text
1. V0：补齐周期长度头和 13m 历史盲测
2. V1：R1B/R1A 模板 + gated residual
3. V2：曲线—事件一致性
4. V3：权重方法
5. V4：PR132 全量
6. V5： selective deployment
```

在线性辅助头没有补齐 13m 盲测前，不重新扩大 PR24 权重搜索。

当前下一门：V1-A/V2 screen 均未通过，先决定是改进事件时间头，还是转向
V3/V4 的独立假设；不得把本轮固定 gate 当作主配置。
