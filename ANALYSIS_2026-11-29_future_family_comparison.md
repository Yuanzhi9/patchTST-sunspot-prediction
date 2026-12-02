# PR24 未来情景方法族对比

> **BASE 错误（事后审计）**：本页 baseline、V 系列、R 系列和两步走曲线都
> 受到旧递归推理未调用 `model.eval()` 的影响。本文保留作历史对照；正式
> 方法族图改用 `analysis/pr24_evalmode_future_2026-11-29/figures/`。
>
> 日期：2026-11-29  
> 性质：baseline、V 系列、R 系列和两步走未来中位曲线对比  
> 边界：SC25 谷和 SC26 峰没有未来真值，不能据此判模型优劣

## 1. 目的

在同一 forecast origin 和 168 月 horizon 下，比较四条技术路线的中位未来情景：

1. PR24 curve-only baseline；
2. V 系列多任务模型；
3. R 系列峰区修正；
4. 两步走事件条件化曲线。

raw 与 13m 分开，不平均、不共用峰幅。

## 2. Baseline 配置与操作

Baseline 是 PR24 curve-only：

```text
model = PatchTST
features = MS
seq_len = 132
pred_len = 24
patch_len = 36
stride = 18
d_model = 128
n_heads = 8
e_layers = 2
d_ff = 2048
dropout = 0.2
fc_dropout = 0.2
learning_rate = 3e-4
batch_size = 32
epochs = 50
seeds = 2019/2020/2021/2022/2023
```

特点：

- 只有 24 月主曲线头；
- 没有峰幅、峰时、谷时、周期长度辅助头；
- 辅助 loss 权重为 0；
- 不取验证集早停，全历史固定 50 epoch 重训；
- raw 使用 SILSO 月均 SSN；
- 13m 使用官方 13 月中心平滑 SSN，单独训练。

操作方式：

```text
输入最近 132 月
→ 输出未来 24 月
→ 把预测接回历史
→ 再预测下一个 24 月
→ 重复 7 次
→ 得到 168 月未来情景
```

正式外推最后执行 `clip0`，峰值按 raw/13m 各自口径重新识别。

## 3. 各曲线来源

| 方法族 | 图中代表 | 实际来源 |
|---|---|---|
| Baseline | PR24 base | 曲线-only PR24 五 seed 中位 |
| V 系列 | V0 linear all4 | PR24 + 四辅助头，linear head |
| V 系列 | V3 MLP-256 | PR24 + 四辅助头，MLP-256 head |
| R 系列 | R1A+R1B Ridge H24 | 早期 multitask 轮廓 + R1B Ridge 峰幅 + R1A 局部修正 |
| R 系列 | R1A+R1B RF H24 | 早期 multitask 轮廓 + R1B RF 峰幅 + R1A 局部修正 |
| 两步走 | Two-stage | Stage 1 预测峰时/峰幅 + Stage 2 局部修正 |

R 系列当前使用的底层轮廓是较早的 multitask profile，不是本次 PR24 base；
因此它反映的是已有 R 路线本身的情景水平，不能把峰幅差异全部归因于 R1A。

## 4. 中位曲线峰谷

下表峰谷从每一条中位曲线本身识别，不是先逐 seed 识别再对日期取中位数。

### raw，origin 2026-10

| 方法 | 峰时 | 峰幅 | 谷时 | 谷幅 |
|---|---|---:|---|---:|
| PR24 base | 2035-03 | 127.1 | 2030-04 | 0.0 |
| V0 linear all4 | 2035-01 | 124.4 | 2030-08 | 2.7 |
| V3 MLP-256 | 2035-05 | 128.2 | 2030-07 | 7.6 |
| R1A+R1B Ridge H24 | 2035-01 | 194.1 | 2030-08 | 2.3 |
| R1A+R1B RF H24 | 2035-01 | 179.2 | 2030-08 | 2.3 |
| 两步走 | 2035-04 | 140.1 | 2030-04 | 0.0 |

### 13m，origin 2026-04

| 方法 | 峰时 | 峰幅 | 谷时 | 谷幅 |
|---|---|---:|---|---:|
| PR24 base | 2034-12 | 146.1 | 2030-05 | 3.5 |
| V0 linear all4 | 2034-08 | 135.2 | 2030-06 | 4.6 |
| V3 MLP-256 | 2034-02 | 159.6 | 2030-08 | 3.3 |
| R1A+R1B Ridge H24 | 2034-10 | 139.8 | 2030-05 | 2.5 |
| R1A+R1B RF H24 | 2035-05 | 127.0 | 2030-05 | 2.5 |
| 两步走 | 2035-03 | 153.8 | 2030-05 | 3.5 |

## 5. 图的完整地址

```text
analysis/pr24_future_family_comparison/future_family_comparison_raw_origin2026-10.png
analysis/pr24_future_family_comparison/future_family_comparison_raw_origin2026-10.pdf
analysis/pr24_future_family_comparison/future_family_comparison_smooth13_origin2026-04.png
analysis/pr24_future_family_comparison/future_family_comparison_smooth13_origin2026-04.pdf
```

数据：

```text
analysis/pr24_future_family_comparison/future_family_extrema.csv
```

## 6. 当前解读

- raw 中，R1A+R1B 把峰幅推到 `179–194`，明显高于 baseline、V3 和两步走；
- 13m 中，R1A+R1B 反而把峰幅压到 `127–140`，低于 V3 和两步走；
- V3 与两步走峰位接近，峰幅处于中间水平；
- 谷时集中在 2030 年附近，方法间差异较小；
- 未来峰幅高度仍高度依赖峰值源，不能仅凭“曲线更像完整周期”判定更准确。

所有曲线都是情景，不是已验证预报。
