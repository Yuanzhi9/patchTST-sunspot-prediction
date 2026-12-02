# B26M-SC26-AB — SC26 raw 重训与 R1B 配置 A/B

| 字段 | 内容 |
|---|---|
| 日期 | 2026-12-02 |
| 实验 ID | `B26M-SC26-AB` |
| 类型 | raw 全历史重训 + R1B A/B 对照 |
| 状态 | `COMPLETE_AUDIT_PASS_PENDING_REVIEW` |
| 起报点 | 2026-10 |
| 种子 | 2019–2023 |
| 主数据 | `sunspot_with_cycle_monthly_2026-10.csv` |
| SHA256 | `675f5ab2bc88ef7a92734b8d87d1fbc6f12be587f4f4f9652a6a7b58d4eff69c` |
| 输出目录 | `sc26_ab_2026-12-02/` |

## 目的

重新训练 raw V0，并在相同 V0、相同门控、相同起报点上比较两种 R1B
下降特征：

- A：保留 2026-12-01 方案中的平滑下降比例；
- B：将下降比例也改为 raw 月均值计算，形成完整 raw 特征轨。

A 是复现对照，B 是 raw 全分轨候选。

## 配置

V0：

```text
seq_len=132
pred_len=24
patch_len=36
stride=18
d_model=128
n_heads=8
e_layers=2
d_ff=2048
dropout=0.2
fc_dropout=0.2
epochs=50
batch_size=32
learning_rate=3e-4
horizon=168
block_size=24
output=clip0
```

V0 五 seed 使用 5 路并行启动；运行时 GPU 利用率约 100%、显存约 3.7 GB，
全部完成 50/50 epoch，无 OOM 或进程崩溃。

R1B：

```text
target=target_peak_raw
model=Ridge(alpha=10)
target_representation=raw
features=current_peak_raw, previous_peak_raw, decline feature,
         cycle_parity, previous_cycle_length
```

A 与 B 唯一差异：

```text
A: decline_pct_24m     = (smooth peak - causal13m at origin) / smooth peak
B: decline_pct_24m_raw = (raw peak - raw at origin) / raw peak
```

## R1B 结果

| 变体 | 目标 | 起报 | 训练数 | 预测 raw 峰 | 真值 | 绝对误差 |
|---|---|---|---:|---:|---:|---:|
| A | SC24 | 2004-03 | 21 | 177.936 | 146.1 | 31.836 |
| A | SC25 | 2016-04 | 22 | **210.609** | 216.0 | **5.391** |
| A | SC26 | 2026-10 | 23 | **212.585** | 未知 | — |
| B | SC24 | 2004-03 | 21 | 204.489 | 146.1 | 58.389 |
| B | SC25 | 2016-04 | 22 | **232.924** | 216.0 | 16.924 |
| B | SC26 | 2026-10 | 23 | **219.020** | 未知 | — |

判断：

1. A 精确复现了此前的 `210.61` SC25 结果。
2. B 的特征口径更纯，但在 SC24/SC25 两个已知周期上都比 A 差。
3. 不能因为 B“更像纯 raw”就自动选 B；现有历史证据支持 A。
4. 两者都只经过两个已知周期的峰幅验证，不能证明 SC26 泛化。

## SC26 曲线

全部峰谷直接取自 raw 月均曲线，没有再平滑。

| 方法 | 谷中位 | 峰中位 | 峰范围 | 门控激活 |
|---|---:|---|---:|---:|
| V0 | 2030-08 / 0.00 | 2035-12 / 102.52 | 97.64–107.16 | — |
| A gated | 2030-08 / 0.00 | 2035-12 / **105.66** | 97.64–212.59 | 1/5 |
| A free | 2030-08 / 0.00 | 2035-12 / **212.59** | 212.59 | 5/5 |
| B gated | 2030-08 / 0.00 | 2035-12 / **105.66** | 97.64–219.02 | 1/5 |
| B free | 2030-08 / 0.00 | 2035-12 / **219.02** | 219.02 | 5/5 |

gated 中位约 105.66，是因为五 seed 中只有 seed 2023 通过门控；其余四个 seed
保持 V0。因此不能把 gated 中位理解为一个稳定点预测。free 曲线展示“无条件采用
R1B 峰幅”的情景，不代表门控主模型。

### 峰顶为什么不是“只抬一个点”

R1A 的实现是：

```text
corrected(t) = max[V0(t) + delta * raised_cosine(t; center, H=24), 0]
```

核在事件中心及其前后 24 个月内非零。raw seed 2023 的 A/B 修正实际改变
47 个逐月值，范围分别为 2033-11–2037-09。因此 R1A 会同时抬高峰顶和两侧
肩部，改变峰区局部形状。它不是“只替换最高点、其余曲线完全不动”。

若要求只改最高点，应该使用 point replacement 方法；但该方法会产生不连续的
尖刺，也不是当前 R1A。图中右侧放大面板专门显示 seed 2023 的完整 R1A 支撑区，
并标出事件中心和各分支目标峰幅。

独立峰区审计图：

- `sc26_ab_2026-12-02/figures/fig05_sc26_ab_peak_zoom.png`
- `sc26_ab_2026-12-02/figures/fig05_sc26_ab_peak_zoom.pdf`

上图放大 2032–2039，并在下方面板逐月显示各方法相对 V0 的增量。增量呈平滑
钟形，不是随机尖峰；但最大增量约 115–122 SSN，确实会显著改变整个峰区轮廓。

## 泄漏与完整性审计

`sc26_ab_2026-12-02/audit.json`: `PASS`

- V0：5/5 模型完成，全部 50/50 epoch。
- 每条曲线 168 行，NaN=0，负值=0。
- A/B SC26 目标遮蔽检查：6/6 通过。
- A/B SC24/SC25/SC26 截断到各自起报点重建：
  6/6 通过，预测差严格为 0。
- 训练集中最新目标日期均早于对应起报点。
- 当前周期 raw 峰使用起报点以前的月均值重新核对。
- SC26 无未来真值，目标没有进入特征、拟合或门控。
- raw 峰谷无平滑。

## 结论

本轮最可信的结论是：

1. `210.61` 的 SC25 结果已在全新 V0 重训中再次精确复现。
2. 按相同 A 配置外推到 SC26，R1B raw 峰目标为 `212.59`。
3. raw 全分轨 B 的 SC26 目标为 `219.02`，但历史两个周期的峰幅误差均更差。
4. 门控仍不稳定，SC26 结果必须同时报告 V0 分支、gated 范围和 free 情景。
5. 当前结果可以用于条件性 SC26 情景，不能宣称未来精度。

## 产物

- `sc26_ab_2026-12-02/figures/SC26_AB_raw_forecast.png`
- `sc26_ab_2026-12-02/figures/SC26_AB_raw_forecast.pdf`
- `sc26_ab_2026-12-02/curves/curve_summary.csv`
- `sc26_ab_2026-12-02/r1b/r1b_AB_predictions.csv`
- `sc26_ab_2026-12-02/audit.json`
- `scripts/run_sc26_ab_2026-12-02.sh`
- `scripts/build_sc26_ab_2026-12-02.py`

本次未使用 skill。
